// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The installed SDK library: ownership, consumers, interop, memory and proximity.

#[path = "../support/arrow.rs"]
mod arrow;
#[path = "../support/cuda.rs"]
mod cuda;
#[path = "../../examples/support/mod.rs"]
mod fixture;

mod consumers_installed;
mod filegdb_installed;
mod installed;
mod interop_installed;
mod memory_installed;
mod proximity_installed;
