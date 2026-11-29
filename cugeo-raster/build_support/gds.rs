// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Headers the cuFile adapter translation unit includes, relative to the crate
/// root; each is a Cargo rerun input of the adapter.
pub(crate) const GDS_HEADERS: &[&str] = &["kernels/io/cufile_cleanup.hpp"];

fn build_gds(cuda_root: &Path, contract: &ProductionContract) {
    let header = cuda_root.join("include/cufile.h");
    let library = cuda_root.join("lib64/libcufile.so");
    require_file(&header, "cuFile header");
    require_file(&library, "cuFile shared library");
    let source = Path::new(contract.required("native.cpp.source.gds"));
    rerun_if_adapter_changed(source, GDS_HEADERS);
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("cufile_io.o");
    let cxx = env::var("CXX").unwrap_or_else(|_| "c++".into());
    let status = Command::new(&cxx)
        .args(contract.list("native.cpp.flags"))
        .arg(format!("-I{}", cuda_root.join("include").display()))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("failed to run {cxx}: {error}"));
    assert!(status.success(), "cuFile adapter compilation failed");
    let archive = out.join("libcugeo_raster_gds.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("run ar");
    assert!(status.success(), "cuFile adapter archive failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_gds");
    println!("cargo:rustc-link-lib=dylib=cufile");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    link_optional_runtime(&cuda_root.join("lib64"));
}
