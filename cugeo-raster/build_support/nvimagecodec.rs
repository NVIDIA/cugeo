// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Headers the nvImageCodec adapter translation unit includes, relative to the
/// crate root; each is a Cargo rerun input of the adapter.
pub(crate) const NVIMAGECODEC_HEADERS: &[&str] = &[
    "kernels/io/io_common.hpp",
    "kernels/io/nvimgcodec/encode.hpp",
    "kernels/io/nvimgcodec/module_loader.hpp",
    "kernels/io/nvimgcodec/scalar_decode.hpp",
    "kernels/io/nvimgcodec/sha256.hpp",
];

fn find_nvimagecodec_root() -> Option<PathBuf> {
    if let Some(root) = env::var_os("NVIMGCODEC_ROOT") {
        return Some(PathBuf::from(root));
    }
    find_python_nvidia_root("nvimgcodec", "nvimgcodec.h")
}

fn build_nvimagecodec(cuda_root: &Path, contract: &ProductionContract) {
    println!("cargo:rerun-if-env-changed=CXX");
    let root = find_nvimagecodec_root().unwrap_or_else(|| {
        panic!(
            "nvImageCodec was not found; set NVIMGCODEC_ROOT to a directory containing include/nvimgcodec.h and libnvimgcodec.so.0"
        )
    });
    let root = root
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolve {}: {error}", root.display()));
    let library = root.join("libnvimgcodec.so.0");
    assert!(library.exists(), "{} is missing", library.display());
    let source = Path::new(contract.required("native.cpp.source.nvimagecodec"));
    rerun_if_adapter_changed(source, NVIMAGECODEC_HEADERS);
    println!("cargo:rerun-if-env-changed=NVIMGCODEC_ROOT");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("nvimgcodec_io.o");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let mut command = Command::new(&cxx);
    command.args(contract.list("native.cpp.flags"));
    command.args(contract.list("native.cpp.flags.nvimagecodec"));
    let status = command
        .arg(format!("-I{}", cuda_root.join("include").display()))
        .arg(format!("-I{}", root.join("include").display()))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("failed to run {cxx}: {error}"));
    assert!(status.success(), "nvImageCodec adapter compilation failed");
    let archive = out.join("libcugeo_raster_nvimagecodec.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("run ar");
    assert!(status.success(), "nvImageCodec adapter archive failed");

    let link = out.join("libnvimgcodec.so");
    let _ = fs::remove_file(&link);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&library, &link).expect("create nvImageCodec linker symlink");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_nvimagecodec");
    println!("cargo:rustc-link-lib=dylib=nvimgcodec");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    link_optional_runtime(&root);
    println!(
        "cargo:rustc-env=CUGEO_RASTER_NVIMAGECODEC_ROOT={}",
        root.display()
    );
}
