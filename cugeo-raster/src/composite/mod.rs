// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded-memory host orchestration for streaming temporal composites.
//!
//! This module deliberately consumes one already-aligned candidate tile at a
//! time. It owns no raster source and never materializes a scene cube. The
//! caller-owned workspace reported by [`CompositePlan::state_layout`] is the
//! complete pixel-dependent reducer state for a session.

use crate::memory::Layout;
pub use crate::reducer::{
    AccumulationPrecision, BestPixelSpec, GapFillSpec, KeyDirection, OrdinalPreference,
    OutputPrecision, Provenance, QuantileSpec, Reducer, ReducerCandidate, ReducerCandidateValues,
    ReducerHostSession, ReducerKind, ReducerOutput, ReducerOutputMut, ReducerRasterOutputMut,
    ReducerSpec, ReducerStateLayout, ReducerStatus, ReducerStatusOutputMut, StateRegion,
    StateRegionKind, TiePolicy, TimePreference, VarianceMode, NO_SCENE_ID, NO_SCENE_ORDINAL,
    NO_TIMESTAMP, REDUCER_STATE_ALIGNMENT,
};
use crate::{DataType, Error, PixelStatus, Raster, RasterMut, Result};
use std::collections::HashSet;
use std::time::{Duration, Instant};

include!("composite_plan.rs");
include!("composite_io_types.rs");
include!("composite_receipt.rs");
include!("composite_host_session.rs");
include!("composite_host_validation.rs");
include!("composite_util.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reducer::TiePolicy;

    include!("composite_tests.rs");
}
