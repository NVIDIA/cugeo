// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared allocations, streams and primary contexts for CUDA tests.
#[allow(dead_code)]
#[path = "../../tests/common/cuda_runtime.rs"]
mod runtime;

pub(crate) use runtime::*;
