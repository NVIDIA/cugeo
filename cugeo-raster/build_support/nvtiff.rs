// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Headers the nvTIFF adapter translation unit includes, relative to the crate
/// root; each is a Cargo rerun input of the adapter.
pub(crate) const NVTIFF_HEADERS: &[&str] = &[
    "kernels/io/io_common.hpp",
    "kernels/io/nvtiff/allocator.hpp",
    "kernels/io/nvtiff/encode.hpp",
    "kernels/io/nvtiff/enqueue.hpp",
];

fn build_nvtiff(cuda_root: &Path, contract: &ProductionContract) {
    println!("cargo:rerun-if-env-changed=CXX");
    let root = env::var_os("NVTIFF_ROOT")
        .map(PathBuf::from)
        .or_else(|| find_python_nvidia_root("nvtiff", "nvtiff.h"))
        .unwrap_or_else(|| {
            panic!(
                "nvTIFF was not found; set NVTIFF_ROOT to a directory containing include/nvtiff.h and lib/libnvtiff.so.0"
            )
        });
    let root = root
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolve {}: {error}", root.display()));
    let library = root.join("lib/libnvtiff.so.0");
    assert!(library.exists(), "{} is missing", library.display());
    let source = Path::new(contract.required("native.cpp.source.nvtiff"));
    rerun_if_adapter_changed(source, NVTIFF_HEADERS);
    println!("cargo:rerun-if-env-changed=NVTIFF_ROOT");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("nvtiff_io.o");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let mut command = Command::new(&cxx);
    command.args(contract.list("native.cpp.flags"));
    let status = command
        .arg(format!("-I{}", cuda_root.join("include").display()))
        .arg(format!("-I{}", root.join("include").display()))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("failed to run {cxx}: {error}"));
    assert!(status.success(), "nvTIFF adapter compilation failed");
    let archive = out.join("libcugeo_raster_nvtiff.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("run ar");
    assert!(status.success(), "nvTIFF adapter archive failed");

    let link = out.join("libnvtiff.so");
    let _ = fs::remove_file(&link);
    #[cfg(unix)]
    std::os::unix::fs::symlink(&library, &link).expect("create nvTIFF linker symlink");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_nvtiff");
    println!("cargo:rustc-link-lib=dylib=nvtiff");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    link_optional_runtime(&root.join("lib"));
}
