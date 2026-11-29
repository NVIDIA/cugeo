// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
pub(crate) mod coordinate_facts;
#[cfg(feature = "cuda")]
#[cfg_attr(not(feature = "orthorect"), allow(dead_code))]
pub(crate) mod coordinates;
#[cfg(feature = "cuda")]
mod device_resource;
#[cfg(feature = "cuda")]
pub(crate) use device_resource::ProjDeviceResource;

use crate::raster_grid::{apply_transform, inverse_transform, validate_geo_grid, GeoGrid};
use crate::warp::{
    checked_logical_bytes, compute_receipt, direct_route, exact_layout, exact_mut_layout,
    ComputeBackend, ComputeReceipt, ComputeRoute,
};
use crate::{
    AffinePlan, DataType, Error, PixelStatus, Raster, RasterMut, Result, SourceWindow, WarpOptions,
};
use std::ffi::c_void;
use std::ptr;
#[cfg(feature = "cuda")]
use std::rc::Rc;
#[cfg(all(test, feature = "cuda"))]
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::cuda::{self, CoordinateMap};
use crate::diagnostics::elapsed_ns;
use crate::proj_abi::{
    self, cugeo_proj_plan_release, cugeo_proj_transform_host, ProjBuffer, StatusBuffer, TransformIo,
};
#[cfg(feature = "cuda")]
use crate::raster::validate_layout;

include!("proj_ffi.rs");
include!("reproject_plan.rs");
include!("host_warp.rs");
include!("reproject_prepared.rs");
include!("transform.rs");
