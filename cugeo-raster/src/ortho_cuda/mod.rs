// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CUDA ownership and orchestration for W1 orthorectification.
//!
//! Geometry and image sampling intentionally remain two phases. Geometry owns
//! the prepared object's single active sequence until sampling completes (or
//! the geometry is released), while every raster and scratch allocation remains
//! caller owned. The only host synchronization is the documented geometry
//! result boundary and explicit execution wait/release.

use crate::cuda;
use crate::cugeo_proj::coordinates::{CoordinateExecution, CoordinateStage};
use crate::diagnostics::align_up;
use crate::ortho::{
    OrthorectifyFailureCounts, OrthorectifyGeometryReceipt, OrthorectifyPlan, OrthorectifyReceipt,
    OrthorectifyTile,
};
use crate::ortho_vertical::VerticalStage;
use crate::proj_abi::{cugeo_proj_abi_version, ABI_VERSION as CUGEO_PROJ_ABI_VERSION};
use crate::terrain::TerrainDataType;
use crate::warp::invert_affine_transform;
use crate::window::{PixelWindow, RasterExtent, SamplingFootprint};
use crate::{AffinePlan, ComputeReceipt, Error, Interpolation, Result};
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::mem::{align_of, size_of};
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

include!("ortho_cuda_abi.rs");
include!("ortho_cuda_prepared.rs");
include!("ortho_cuda_geometry.rs");
include!("ortho_cuda_execution.rs");
include!("ortho_cuda_validate.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proj_abi::{CrsPlanOptions, ProjBuffer, StatusBuffer, TransformIo};
    use crate::terrain::{TerrainGrid, TerrainOptions, TerrainPlan};

    include!("ortho_cuda_tests.rs");
}
