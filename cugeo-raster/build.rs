// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod build_support;
#[allow(unused_imports)] // Re-exported for the build-script discovery harness.
pub(crate) use build_support::{
    resolve_cugeo_proj_library, GDS_HEADERS, NVIMAGECODEC_HEADERS, NVJPEG2K_HEADERS, NVTIFF_HEADERS,
};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(cugeo_native_ortho)");
    build_support::run();
}
