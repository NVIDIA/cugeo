// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Headers the nvJPEG2000 adapter translation unit includes, relative to the
/// crate root; each is a Cargo rerun input of the adapter.
pub(crate) const NVJPEG2K_HEADERS: &[&str] = &[
    "kernels/io/io_common.hpp",
    "kernels/io/nvjpeg2k/encode.hpp",
    "kernels/io/nvjpeg2k/lanes.hpp",
];

fn find_nvjpeg2k_root() -> Option<PathBuf> {
    if let Some(root) = env::var_os("NVJPEG2K_ROOT") {
        return Some(PathBuf::from(root));
    }
    find_python_nvidia_root("nvjpeg2k", "nvjpeg2k.h")
}

fn build_nvjpeg2k(cuda_root: &Path, contract: &ProductionContract) {
    println!("cargo:rerun-if-env-changed=CXX");
    println!("cargo:rerun-if-env-changed=NVJPEG2K_ROOT");
    let root = find_nvjpeg2k_root().unwrap_or_else(|| {
        panic!("nvJPEG2000 was not found; set NVJPEG2K_ROOT to a directory containing include/nvjpeg2k.h and lib/libnvjpeg2k.so.0")
    });
    let root = root
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolve {}: {error}", root.display()));
    let library = root.join("lib/libnvjpeg2k.so.0");
    assert!(library.exists(), "{} is missing", library.display());
    let source = Path::new(contract.required("native.cpp.source.nvjpeg2k"));
    rerun_if_adapter_changed(source, NVJPEG2K_HEADERS);
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("nvjpeg2k_io.o");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let mut command = Command::new(&cxx);
    command.args(contract.list("native.cpp.flags"));
    command.args(contract.list("native.cpp.flags.nvjpeg2k"));
    let status = command
        .arg(format!("-I{}", cuda_root.join("include").display()))
        .arg(format!("-I{}", root.join("include").display()))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("failed to run {cxx}: {error}"));
    assert!(status.success(), "nvJPEG2000 adapter compilation failed");
    let archive = out.join("libcugeo_raster_nvjpeg2k.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("run ar");
    assert!(status.success(), "nvJPEG2000 adapter archive failed");
    let link = out.join("libnvjpeg2k.so");
    let _ = fs::remove_file(&link);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&library, &link).expect("create nvJPEG2000 linker symlink");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_nvjpeg2k");
    println!("cargo:rustc-link-lib=dylib=nvjpeg2k");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    link_optional_runtime(&root.join("lib"));
    println!("cargo:rustc-env=CUGEO_RASTER_NVJPEG2K_ROOT={}", root.display());
}
