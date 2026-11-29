// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn build_rmm(cuda_root: &Path, contract: &ProductionContract) {
    const RMM_COMMIT: &str = "42d059f127b4a2aef21367930a0491de3a01bfc7";
    let bundle = env::var_os("RMM_ROOT").map(PathBuf::from).unwrap_or_else(|| {
        panic!(
            "the rmm feature requires explicit RMM_ROOT; point it at a bundle containing librmm/ and rapids_logger/"
        )
    });
    let bundle = bundle
        .canonicalize()
        .unwrap_or_else(|error| panic!("resolve RMM_ROOT {}: {error}", bundle.display()));
    println!("cargo:rerun-if-env-changed=RMM_ROOT");
    let rmm = bundle.join("librmm");
    let logger = bundle.join("rapids_logger");
    let version = rmm.join("include/rmm/version_config.hpp");
    let cccl_version = rmm.join("include/rapids/cuda/std/__cccl/version.h");
    let commit = rmm.join("GIT_COMMIT");
    let rmm_library = rmm.join("lib64/librmm.so");
    let logger_library = logger.join("lib64/librapids_logger.so");
    require_exact_line(
        &version,
        "#define RMM_VERSION_MAJOR 26",
        "RMM major version",
    );
    require_exact_line(&version, "#define RMM_VERSION_MINOR 8", "RMM minor version");
    require_exact_line(&version, "#define RMM_VERSION_PATCH 0", "RMM patch version");
    require_exact_line(
        &cccl_version,
        "#define CCCL_VERSION 3004003",
        "CCCL version",
    );
    require_exact_line(&commit, RMM_COMMIT, "RMM source commit");
    require_exact_line(&logger.join("VERSION"), "0.2.3", "rapids-logger version");
    require_file(&rmm_library, "pinned RMM shared library");
    require_file(&logger_library, "pinned rapids-logger shared library");

    let source = Path::new(contract.required("cuda.source.rmm"));
    println!("cargo:rerun-if-changed={}", source.display());
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("rmm_adapter_cuda.o");
    let nvcc = nonempty_env("CUDACXX")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda_root.join("bin/nvcc"));
    let status = Command::new(&nvcc)
        .args(contract.list("cuda.flags.rmm"))
        .arg(format!("-I{}", cuda_root.join("include").display()))
        .arg(format!("-I{}", rmm.join("include").display()))
        .arg(format!("-I{}", rmm.join("include/rapids").display()))
        .arg(format!("-I{}", logger.join("include").display()))
        .arg(format!("-DCUGEO_RASTER_RMM_GIT_COMMIT=\"{RMM_COMMIT}\""))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()
        .unwrap_or_else(|error| panic!("failed to run {}: {error}", nvcc.display()));
    assert!(status.success(), "RMM adapter compilation failed");
    let archive = out.join("libcugeo_raster_rmm.a");
    let status = Command::new("ar")
        .args(["crus"])
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("run ar");
    assert!(status.success(), "RMM adapter archive failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        rmm.join("lib64").display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        logger.join("lib64").display()
    );
    println!("cargo:rustc-link-lib=static:+whole-archive=cugeo_raster_rmm");
    println!("cargo:rustc-link-lib=dylib=rmm");
    println!("cargo:rustc-link-lib=dylib=rapids_logger");
    println!("cargo:rustc-link-lib=dylib=dl");
    link_optional_runtime(&rmm.join("lib64"));
    link_optional_runtime(&logger.join("lib64"));
    // librmm's $ORIGIN RUNPATH cannot find rapids-logger in RMM_ROOT's
    // separate development directory. Keep it as a direct dependency of test
    // and example executables; wheel builds colocate both DSOs instead.
    link_development_runtime_library("rapids_logger");
    println!("cargo:rustc-env=CUGEO_RASTER_RMM_ROOT={}", bundle.display());
}
