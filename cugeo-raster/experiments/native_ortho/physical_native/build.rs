// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn main() {
    println!("cargo:rerun-if-env-changed=CUGEO_NATIVE_ERFA_PREFIX");
    let prefix = std::env::var("CUGEO_NATIVE_ERFA_PREFIX")
        .expect("set isolated pinned CUGEO_NATIVE_ERFA_PREFIX");
    assert!(
        std::path::Path::new(&prefix)
            .join("lib/liberfa.a")
            .is_file(),
        "missing isolated native liberfa.a"
    );
    println!("cargo:rustc-link-search=native={prefix}/lib");
    println!("cargo:rustc-link-lib=static=erfa");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rerun-if-changed=nvtx.cpp");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    assert!(std::process::Command::new("c++")
        .args(["-std=c++17", "-O2", "-fPIC", "-c", "nvtx.cpp", "-o"])
        .arg(out.join("nvtx.o"))
        .arg(format!("-I{cuda}/include"))
        .status()
        .unwrap()
        .success());
    assert!(std::process::Command::new("ar")
        .arg("rcs")
        .arg(out.join("libphysical_nvtx.a"))
        .arg(out.join("nvtx.o"))
        .status()
        .unwrap()
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=physical_nvtx");
    println!("cargo:rustc-link-lib=dl");
}
