// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SQL-free common-code classification and refusal-class metadata. The build script renders them
//! from `crates/execution/contracts/refusal-classes.toml` (`tools/abi_mirrors.py`).

include!(concat!(env!("OUT_DIR"), "/failure_refusal_classes.rs"));
