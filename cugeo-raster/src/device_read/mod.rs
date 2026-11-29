// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral device-read ownership seams.
//!
//! The plan remains pointer-free, preparation owns bounded backend resources,
//! the pool owns its explicit concurrency rule, and execution retains every
//! asynchronous lifetime through fallible close. Backend-specific completion
//! stays in the backend leaves.

include!("model.rs");
include!("plan.rs");
include!("preparation.rs");
include!("pool.rs");
include!("execution.rs");

#[cfg(test)]
include!("tests.rs");
