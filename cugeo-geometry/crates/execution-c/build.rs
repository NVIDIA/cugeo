// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generates the fragment header's layout test (`tools/abi_build.rs`).

include!("../../tools/abi_build.rs");

fn main() {
    generate_abi_mirrors(&[
        "fragment_layout.rs",
        "fragment_layout_probe.c",
        "fragment_layout_pins.c",
    ]);
}
