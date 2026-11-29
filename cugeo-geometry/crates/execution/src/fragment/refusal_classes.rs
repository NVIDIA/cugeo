// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fragment refusal class of each planner refusal reason the fragment runtime raises. The build
//! script renders them from `crates/execution/contracts/refusal-classes.toml`
//! (`tools/abi_mirrors.py`).

include!(concat!(env!("OUT_DIR"), "/fragment_refusal_classes.rs"));
