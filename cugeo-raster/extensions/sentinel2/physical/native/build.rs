// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, path::PathBuf, process::Command};

fn main() {
    let prefix = PathBuf::from(
        std::env::var_os("CUGEO_SENTINEL2_ERFA_PREFIX")
            .expect("CUGEO_SENTINEL2_ERFA_PREFIX must name a private ERFA 2.0.1 installation"),
    );
    assert!(prefix.is_absolute() && prefix.join("lib/liberfa.a").is_file());
    assert!(prefix.join("include/erfa.h").is_file());
    println!(
        "cargo:rustc-link-search=native={}",
        prefix.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=erfa");
    println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
    println!("cargo:rustc-link-arg=-Wl,-z,defs");
    println!("cargo:rerun-if-env-changed=CUGEO_SENTINEL2_ERFA_PREFIX");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        build_device();
    }
}

fn build_device() {
    let contract = PathBuf::from(
        std::env::var_os("CUGEO_RASTER_PRODUCTION_CONTRACT")
            .expect("core production contract required"),
    );
    let include = PathBuf::from(
        std::env::var_os("CUGEO_RASTER_CORE_INCLUDE")
            .expect("installed core and PROJ header directory required"),
    );
    assert!(
        contract.is_absolute()
            && include.is_absolute()
            && include
                .join("cugeo/raster/detail/terrain_ray.cuh")
                .is_file()
            && include
                .join("cugeo/proj/experimental/device/route.cuh")
                .is_file()
    );
    let text = std::fs::read_to_string(&contract).expect("read core production contract");
    let values: BTreeMap<_, _> = text
        .lines()
        .filter(|line| !line.starts_with('#') && !line.trim().is_empty())
        .map(|line| {
            line.split_once('=')
                .expect("core production contract key=value")
        })
        .collect();
    assert_eq!(values["cuda.ptx"], "lowest-configured");
    let configured = std::env::var("CUGEO_RASTER_CUDA_ARCHS")
        .unwrap_or_else(|_| values["cuda.architectures.default"].to_owned());
    let mut architectures = configured
        .split(',')
        .map(|v| v.parse::<u32>().expect("numeric CUDA architecture"))
        .collect::<Vec<_>>();
    architectures.sort_unstable();
    architectures.dedup();
    assert!(!architectures.is_empty() && architectures[0] != 0);
    let cuda = PathBuf::from(
        std::env::var_os("CUDA_HOME")
            .or_else(|| std::env::var_os("CUDA_PATH"))
            .unwrap_or_else(|| "/usr/local/cuda".into()),
    );
    assert!(
        cuda.join("include/cuda_runtime_api.h").is_file(),
        "selected CUDA toolkit is missing headers"
    );
    let library = [cuda.join("lib64"), cuda.join("lib")]
        .into_iter()
        .find(|path| path.join("libcudart.so").is_file())
        .expect("selected CUDA toolkit is missing libcudart.so");
    let compiler = std::env::var_os("CUDACXX")
        .map(PathBuf::from)
        .unwrap_or_else(|| cuda.join("bin/nvcc"));
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let object = out.join("direct.o");
    let mut command = Command::new(compiler);
    command
        .args(values["cuda.flags"].split(';'))
        .args(["-Xcompiler", "-fvisibility=hidden"])
        .arg(format!("-I{}", include.display()));
    for sm in &architectures {
        command.args(["-gencode", &format!("arch=compute_{sm},code=sm_{sm}")]);
    }
    command.args([
        "-gencode",
        &format!("arch=compute_{0},code=compute_{0}", architectures[0]),
    ]);
    assert!(command
        .args(["-c", "cuda/direct.cu", "-o"])
        .arg(&object)
        .status()
        .expect("compile optional physical CUDA")
        .success());
    assert!(Command::new("ar")
        .arg("crs")
        .arg(out.join("libcugeo_sentinel2_device.a"))
        .arg(object)
        .status()
        .expect("archive optional physical CUDA")
        .success());
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", library.display());
    println!("cargo:rustc-link-lib=static=cugeo_sentinel2_device");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rerun-if-changed=cuda/direct.cu");
    println!("cargo:rerun-if-changed={}", include.display());
    println!("cargo:rerun-if-changed={}", contract.display());
    for key in [
        "CUGEO_RASTER_PRODUCTION_CONTRACT",
        "CUGEO_RASTER_CORE_INCLUDE",
        "CUGEO_RASTER_CUDA_ARCHS",
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDACXX",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
}
