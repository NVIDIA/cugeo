// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generates the cugeo-geometry-cudf C ABI mirror, the status-class and refusal-class
//! renderings and the layout test from the C headers and the status-class
//! tables (`tools/abi_build.rs`).

include!("../../tools/abi_build.rs");

fn main() {
    generate_abi_mirrors(&[
        "cugeo_geometry_cudf_api.rs",
        "cugeo_geometry_cudf_status_classes.rs",
        "failure_refusal_classes.rs",
        "file_query_refusal_classes.rs",
        "fragment_refusal_classes.rs",
        "status_classes.json",
        "cugeo_geometry_cudf_layout.rs",
        "cugeo_geometry_cudf_layout_probe.c",
        "cugeo_geometry_cudf_layout_pins.c",
    ]);
}
