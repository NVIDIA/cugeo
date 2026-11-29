// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sealed, output-tile-driven convenience workflow for file-backed composites.
//!
//! This module is a library acceptance driver over reusable
//! [`crate::RasterSource`], scene-geometry, and [`crate::CompositeHostSession`]
//! primitives. Those lower-level
//! APIs remain the extensible core. This convenience adapter submits retained
//! native file sources immediately to a session; it does not retain an aligned
//! scene stack, use GDAL, spill, or imply that a host stage is GPU accelerated.

use crate::composite::{
    CandidateStatus, CompositeCandidate, CompositeOutputMut, CompositePlan, CompositeReceipt,
    CompositeTile,
};
use crate::reducer::{
    Provenance, ReducerSpec, ReducerStatus, NO_SCENE_ID, NO_SCENE_ORDINAL, NO_TIMESTAMP,
};
#[cfg(feature = "orthorect")]
use crate::scene::SceneId;
use crate::scene::{
    CandidateRasterSchema, GeometryKind, PixelBounds, RegisteredScene, SceneImagerySource,
    SceneRegistration, SceneRegistry, SceneRegistryBuilder,
};
use crate::scheduler::{
    ByteBoundedSchedule, ByteBoundedScheduler, ByteBreakdown, LiveAllocation, ScheduleError,
    ScheduledTile, TileRegion, TileShape,
};
use crate::{
    DataType, Error, Interpolation, PixelStatus, Raster, RasterMut, Result, SourceWindow, Tile,
    WarpOptions,
};
#[cfg(feature = "orthorect")]
use crate::{
    NativeRasterMut, NativeSampleType, OrthorectifyDetailedStatus, OrthorectifyPlan,
    OrthorectifyTile, PixelWindow, TerrainDataType, TerrainView,
};
use std::collections::HashSet;
#[cfg(feature = "orthorect")]
use std::collections::{HashMap, VecDeque};
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const PIPELINE_ALIGNMENT: usize = 8;
const SCENE_CONTROL_ALLOWANCE_BYTES: usize = 256;

include!("model.rs");
include!("receipt.rs");
include!("memory.rs");
include!("sources.rs");
include!("candidate.rs");
include!("candidate_ortho.rs");
include!("candidate_coordinate.rs");
include!("candidate_fields.rs");
include!("planning.rs");
include!("source_validation.rs");
include!("execution.rs");
