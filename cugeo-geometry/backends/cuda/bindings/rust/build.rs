// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generates `raw` and the layout test from the C headers (`tools/abi_build.rs`).

include!("../../../../tools/abi_build.rs");

fn main() {
    generate_abi_mirrors(&[
        "cugeo_geometry_cuda_raw.rs",
        "cugeo_geometry_cuda_layout.rs",
        "cugeo_geometry_cuda_layout_probe.c",
    ]);
}
