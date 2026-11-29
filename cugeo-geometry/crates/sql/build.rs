// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Generates `SqlCode::of_binder` from the refusal-class table (`tools/abi_build.rs`).

include!("../../tools/abi_build.rs");

fn main() {
    generate_abi_mirrors(&["binder_codes.rs"]);
}
