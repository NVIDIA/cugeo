// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SQL code of each binder diagnostic. The build script renders `SqlCode::of_binder` from
//! `crates/execution/contracts/refusal-classes.toml` (`tools/abi_mirrors.py`).

include!(concat!(env!("OUT_DIR"), "/binder_codes.rs"));
