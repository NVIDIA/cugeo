// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct nvTIFF ownership and prepared multi-region device reads.
//!
//! The public batch contract accepts one native TIFF base image, unchanged
//! UInt8 or UInt16 C3 pixels, and caller-owned pitched-BIP CUDA destinations. One
//! prepared decoder submits the complete region/descriptor arrays through
//! exactly one nvTIFF support probe and one `nvtiffDecode`; it never splits,
//! converts, allocates an output, or falls back.

use crate::codec_error::check_status;
use crate::cuda::current_context;
use crate::device_read::{
    DeviceReadRequest, DeviceReadRequestSpec, DeviceReadResult, DeviceReadStatus,
};
use crate::io::{
    BlockLayout, ByteOrder, Compression, ContainerFormat, Dataset, DatasetInfo, ImageInfo,
    ImageRole, PhotometricInterpretation, PlanarConfiguration, SampleFormat, SampleType,
};
use crate::memory::{required_extent_bytes, Layout, Residency};
use crate::memory_resource::{MemoryResource, MemoryResourceInfo};
use crate::{DataType, Error, Result};
use std::collections::HashSet;
#[cfg(test)]
use std::ffi::CString;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[cfg(test)]
use crate::io::Window;
#[cfg(test)]
use crate::memory::RasterViewMut;
#[cfg(test)]
use std::sync::atomic::{AtomicBool, Ordering};

const NVTIFF_STATUS_BATCH_INCOMPATIBLE: c_int = 14;
const NVTIFF_STATUS_ALLOCATOR_FAILURE: c_int = 5;
const NVTIFF_ALLOCATOR_GENERATION_EXHAUSTED: c_int = 2001;
const NVTIFF_ALLOCATOR_GENERATION_MISMATCH: c_int = 2002;

#[cfg(test)]
static FAIL_NEXT_BATCH_WAIT: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static FAIL_NEXT_BATCH_CLOSE: AtomicBool = AtomicBool::new(false);

include!("ffi.rs");
include!("plan.rs");
include!("batch_prepared.rs");
include!("allocator.rs");
include!("receipt.rs");
include!("execution.rs");
include!("decode.rs");
include!("prepared.rs");
include!("pool.rs");
include!("validate.rs");
include!("native.rs");
mod window_sampling;
pub use window_sampling::{NvTiffWindowExecution, NvTiffWindowPrepared, NvTiffWindowReceipt};

#[cfg(test)]
mod tests {
    use crate::codec_test_support::{DeviceAllocation, TestStream};

    include!("tests/contract.rs");
    include!("tests/support.rs");
    include!("tests/live.rs");
}
