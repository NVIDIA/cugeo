// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

fn main() {
    let prefix =
        PathBuf::from(std::env::var_os("CUGEO_RASTER_PREFIX").expect("installed prefix required"));
    assert!(prefix.is_absolute());
    assert!(prefix.join("lib/libcugeo_raster.so").is_file());
    assert!(prefix.join("include/cugeo/raster/raster.h").is_file());
    println!(
        "cargo:rustc-link-search=native={}",
        prefix.join("lib").display()
    );
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    println!("cargo:rustc-link-arg=-Wl,-z,defs");
    println!("cargo:rerun-if-env-changed=CUGEO_RASTER_PREFIX");
}
