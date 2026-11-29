// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native batch planner and executor for model-sized JPEG2000 windows.
//!
//! The planner detects windows sharing a codec tile, decodes each tile once,
//! and gathers the requested chips directly into caller-owned device memory.
//! Windows that cross tile boundaries remain valid and use independent ROI
//! decodes through the same explicit nvJPEG2000 backend.

use crate::band_selection::BandSelection;
#[cfg(test)]
use crate::jpeg2000_pool::PoolAcquisition;
use crate::jpeg2000_pool::{Pool, PoolConfig, PoolInfo};
use crate::jpeg2000_prepared::Jpeg2000ScratchLimit;
use crate::memory_resource::{MemoryAdmissionLease, MemoryResource};
use crate::nvjpeg2k::{BatchDecoder, BatchLane, BatchMemory};
use crate::{Error, Jpeg2000Source, Result, Window};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::jpeg2000_batch_accounting::{self as accounting, Account, Charge, MAX_AUTO_LANES};

include!("ffi.rs");
include!("spec.rs");
include!("plan.rs");
include!("alloc.rs");
include!("pool.rs");
include!("pending.rs");
include!("submit.rs");

#[cfg(test)]
mod tests {
    include!("tests.rs");
}
