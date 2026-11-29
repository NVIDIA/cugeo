// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Batched nvCOMP Deflate reads of tiled TIFF windows into caller-owned CUDA
//! rasters.
//!
//! Every tile is checked before any caller byte is written: the RFC 1950
//! header on the host, then nvCOMP's per-chunk status, the exact decompressed
//! size, and the Adler-32 trailer on the device. A request whose tiles do not
//! all pass is reported as failed and its destination is left untouched.

use crate::diagnostics::{align_up, elapsed_ns};
use crate::io::{
    BlockLayout, ByteOrder, Compression, ImageInfo, ImageRole, PhotometricInterpretation,
    PlanarConfiguration, SampleFormat, SampleType,
};
use crate::memory::Residency;
use crate::memory_resource::{MemoryResource, MemoryResourceInfo};
use crate::tiff::{NativeDeviceRaster, NativeDeviceRasterMut};
use crate::{Error, RasterSource, Result, Window};
use std::collections::HashMap;
use std::ffi::{c_int, c_uint, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const ZLIB_HEADER_BYTES: usize = 2;
const ZLIB_TRAILER_BYTES: usize = 4;
const INPUT_SLOT_ALIGNMENT: usize = 16;
const TILE_ARENA_ALIGNMENT: usize = 256;
const DEVICE_SCRATCH_ALIGNMENT: usize = TILE_ARENA_ALIGNMENT;
const PINNED_STAGING_ALIGNMENT: usize = 64;
const STAGING_SLACK_BYTES: usize = 256;
const ARENA_SLACK_BYTES: usize = 64 << 10;
const ALLOCATION_GRANULE: usize = 2 << 20;
const SIZE_OVERFLOW: &str = "nvCOMP Deflate size overflows";
const MAX_TILE_BYTES: usize = 64 << 20;
const CUDA_HOST_ALLOC_DEFAULT: c_uint = 0;
const CUDA_ERROR_NOT_READY: c_int = 600;

const CODE_OK: u32 = 0;
const CODE_ZLIB_HEADER_INVALID: u32 = 1;
const CODE_NVCOMP_STATUS: u32 = 2;
const CODE_SIZE_MISMATCH: u32 = 3;
const CODE_CHECKSUM_MISMATCH: u32 = 4;
const CODE_STREAM_TOO_SHORT: u32 = 5;

include!("ffi.rs");
include!("types.rs");
include!("scratch.rs");
include!("bank.rs");
include!("reader.rs");
include!("support.rs");
include!("plan.rs");

#[cfg(test)]
mod tests {
    include!("tests.rs");
}
