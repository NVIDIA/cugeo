// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn run() {
    println!("cargo:rerun-if-changed=config/production-build.txt");
    let contract = ProductionContract::load(Path::new("config/production-build.txt"));
    assert_eq!(
        contract.required("schema"),
        "cugeo.raster.production-build-v1"
    );
    assert_eq!(contract.required("abi.version"), "8");
    assert_eq!(contract.required("rust.source_root"), "src");
    assert_eq!(contract.required("native.include_paths"), "include");
    println!("cargo:rerun-if-changed=VERSION");
    println!("cargo:rerun-if-changed=include/cugeo/raster/raster.h");
    configure_elf_exports(&contract);
    build_uncertainty_math(&contract);

    if env::var_os("CARGO_FEATURE_CUDA").is_some() {
        let cuda_root = cuda_toolkit_root();
        build_cuda(&cuda_root, &contract);
        if env::var_os("CARGO_FEATURE_NVIMAGECODEC").is_some() {
            build_nvimagecodec(&cuda_root, &contract);
        }
        if env::var_os("CARGO_FEATURE_NVJPEG2K").is_some() {
            build_nvjpeg2k(&cuda_root, &contract);
        }
        if env::var_os("CARGO_FEATURE_NVTIFF").is_some() {
            build_nvtiff(&cuda_root, &contract);
        }
        if env::var_os("CARGO_FEATURE_NVCOMP").is_some() {
            build_nvcomp(&cuda_root, &contract);
        }
        if env::var_os("CARGO_FEATURE_GDS").is_some() {
            build_gds(&cuda_root, &contract);
        }
        if env::var_os("CARGO_FEATURE_RMM").is_some() {
            build_rmm(&cuda_root, &contract);
        }
    }
    link_cugeo_proj();
}

// These remain one build-script module so organization adds no build-time
// dependency and cannot change Cargo rerun or discovery semantics.
include!("elf.rs");
include!("cuda.rs");
include!("rmm.rs");
include!("nvimagecodec.rs");
include!("nvjpeg2k.rs");
include!("nvtiff.rs");
include!("nvcomp.rs");
include!("gds.rs");
include!("cugeo_proj.rs");

fn build_uncertainty_math(contract: &ProductionContract) {
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    for path in [
        "kernels/rpc_uncertainty.c",
        "kernels/cuda/rpc_uncertainty_math.h",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-env-changed=CC");
    let status = Command::new(env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(contract.list("native.c.flags.uncertainty"))
        .args(["-c", contract.required("native.c.source.uncertainty"), "-o"])
        .arg(out.join("rpc_uncertainty.o"))
        .status()
        .expect("compile native uncertainty arithmetic");
    assert!(
        status.success(),
        "uncertainty arithmetic compilation failed"
    );
    let status = Command::new("ar")
        .arg("crs")
        .arg(out.join("libcugeo_raster_uncertainty.a"))
        .arg(out.join("rpc_uncertainty.o"))
        .status()
        .expect("archive uncertainty arithmetic");
    assert!(status.success(), "uncertainty arithmetic archive failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=cugeo_raster_uncertainty");
}

/// Emits the Cargo rerun inputs of one native adapter: its contract source and
/// the headers its translation unit includes.
fn rerun_if_adapter_changed(source: &Path, headers: &[&str]) {
    println!("cargo:rerun-if-changed={}", source.display());
    for header in headers {
        println!("cargo:rerun-if-changed={header}");
    }
}

struct ProductionContract {
    values: BTreeMap<String, String>,
}

impl ProductionContract {
    fn load(path: &Path) -> Self {
        let source = fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut values = BTreeMap::new();
        for (index, raw) in source.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (key, value) = line
                .split_once('=')
                .unwrap_or_else(|| panic!("{}:{} is not key=value", path.display(), index + 1));
            assert!(
                !key.is_empty(),
                "{}:{} has an empty key",
                path.display(),
                index + 1
            );
            assert!(
                values.insert(key.to_owned(), value.to_owned()).is_none(),
                "{}:{} duplicates key {key}",
                path.display(),
                index + 1
            );
        }
        Self { values }
    }

    fn required(&self, key: &str) -> &str {
        self.values
            .get(key)
            .unwrap_or_else(|| panic!("production build contract is missing {key}"))
    }

    fn list<'a>(&'a self, key: &str) -> impl Iterator<Item = &'a str> {
        self.required(key)
            .split(';')
            .filter(|value| !value.is_empty())
    }
}
