// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-bounded, file-backed orthorectification orchestration.
//!
//! This is a library convenience and acceptance driver over the reusable
//! [`RasterSource`], terrain-window, geometry, and sampling primitives; those
//! primitives remain the primary API for custom orchestration. Backend
//! selection is explicit: there is no `auto` mode and no runtime fallback.
//! The prepared device convenience supports explicit native-TIFF host decode
//! plus H2D staging and, when compiled, the narrower direct nvTIFF image lane.
//! Other device codec, allocator, and compute combinations remain visibly
//! unsupported.

use crate::diagnostics::elapsed_ns;
use crate::mapped_file::read_native_packed;
#[cfg(feature = "cuda")]
use crate::memory::Layout;
use crate::ortho::{
    OrthorectifyFailureCounts, OrthorectifyPlan, OrthorectifyReceipt, OrthorectifyTile,
};
#[cfg(feature = "cuda")]
use crate::raster::DataType;
use crate::raster::RasterMut;
use crate::scheduler::{ByteBreakdown, TileShape};
use crate::terrain::{TerrainDataType, TerrainView};
use crate::tiff::{ImageInfo, NativeSampleType, RasterSource};
use crate::warp::PixelStatus;
use crate::window::PixelWindow;
use crate::{ComputeReceipt, Error, Result};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

include!("model.rs");
include!("staging.rs");
include!("receipt.rs");
include!("diagnostics.rs");
include!("geometry.rs");
include!("planning.rs");
#[cfg(feature = "cuda")]
include!("device_geometry.rs");
include!("execution.rs");
include!("host.rs");
include!("device.rs");
