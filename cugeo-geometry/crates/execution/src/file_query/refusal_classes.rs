// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The refusal class of each SQL code, planner refusal reason and native status. The build script
//! renders them from `crates/execution/contracts/refusal-classes.toml` and
//! `backends/cudf/contracts/status-classes.toml` (`tools/abi_mirrors.py`).

include!(concat!(env!("OUT_DIR"), "/file_query_refusal_classes.rs"));
