// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host orthorectification orchestration.
//!
//! Geometry and image sampling are deliberately separate. Geometry transforms
//! a bounded destination tile through terrain and a sensor model, then reduces
//! the surviving source coordinates to an exact image ROI. Sampling consumes
//! that immutable geometry and a caller-owned view rooted at the reported ROI.

use crate::diagnostics::elapsed_ns;
use crate::ortho_vertical::VerticalRoute;
pub use crate::ortho_vertical::{TerrainVerticalDatum, RPC_GROUND_CRS};

use crate::crs::CoordinatePlan;
use crate::raster::{DataType, Raster, RasterMut};
pub use crate::rpc::{RpcFootprint, RpcModel, GEOTIFF_RPC_VALUE_COUNT};
pub use crate::sensor::{SensorKind, SensorModel, SensorModelHandle, SensorReceipt, SensorResult};
pub use crate::terrain::{
    TerrainCoordinateResult, TerrainDataType, TerrainFailure, TerrainGrid, TerrainOptions,
    TerrainPlan, TerrainSampleResult, TerrainScratchLayout, TerrainUnit, TerrainUnits,
    TerrainVerticalReference, TerrainView,
};
use crate::warp::{
    checked_logical_bytes, compute_receipt, direct_route, exact_layout, exact_mut_layout,
    ComputeBackend, ComputeReceipt, ComputeRoute, Interpolation, PixelStatus, WarpOptions,
};
use crate::window::{CoordinateWindowAccumulator, PixelWindow, RasterExtent, SamplingFootprint};
use crate::{Error, Result};
use std::sync::Arc;
use std::time::Instant;

include!("ortho_model.rs");
include!("ortho_plan.rs");
include!("ortho_host_sample.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rpc::{RpcModel, GEOTIFF_RPC_VALUE_COUNT};
    use crate::terrain::{
        TerrainDataType, TerrainGrid, TerrainOptions, TerrainUnit, TerrainVerticalReference,
    };

    include!("ortho_tests.rs");
}
