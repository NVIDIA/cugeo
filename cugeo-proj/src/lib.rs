// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! cugeo-proj's Rust-owned planning, execution, and C ABI core.

mod buffer;
mod convergence;
pub use convergence::utm_convergence;
#[cfg(feature = "cuda")]
mod cuda;
mod cuda_arguments;
mod error;
mod ffi;
mod generated;
mod geocentric;
mod grid;
mod host_threads;
mod local_frame;
mod lowering;
mod math;
mod operation;
mod plan;
mod proj;
#[cfg(feature = "qualification-telemetry")]
mod qualification_telemetry;
mod registry;
mod resolution;
#[cfg(test)]
mod test_allocations;
#[cfg(test)]
mod test_directory;
#[cfg(test)]
mod test_grid;

pub use buffer::{Buffer, BufferMut, Validity, ValidityMut};
pub use cuda_arguments::UtmProfile;
pub use error::{Error, Result};
pub use grid::{GeodeticGrid, GridKind, PreparedGrid, Registration, Subgrid};
pub use local_frame::{Wgs84EnuAnchor, Wgs84EnuFrame};
pub use lowering::{TransverseMercatorOrigin, TransverseMercatorSelection};
pub use math::{utm_forward, utm_inverse};
pub use operation::{Method, CUDA_ARGUMENT_LAYOUT_VERSION};
pub use plan::{
    Direction, Explain, HostTransformResult, Plan, RowStatus, SelectedOperationStage, Stage,
};
pub use proj::crs::preparation::{PreparationInfo, PreparationOptions};
pub use proj::{
    AuthorityMatch, AxisInfo, Crs, CrsFamily, CrsInfo, CrsRuntime, TransverseMercatorAlgorithm,
    WktVersion,
};
pub use registry::{capabilities_json, registry};
pub use resolution::{
    candidates, resolve, AreaOfInterest, AreaOfUse, AxisOrder, Candidate, CandidatePin,
    ChoiceEntry, DatabaseIdentity, Ellipsoid, EpochChoice, Executor, GridDigest, GridGeometry,
    GridReference, GridRequirement, HelmertParameters, HelmertRates, HostTransform, IdentityOwner,
    InstantiatedCrs, LoadedRecord, OperationPin, OperationStage, OperationStageKind, OrderedChoice,
    OrderedEntry, Ordinate, Parameter, PinDifference, PipelineError, ProjectionStep,
    RecordDifference, RecordedOperation, RecordedRequest, RecordedStage, Rejection,
    RejectionReason, Resolution, ResolutionRequest, ResolvedEpoch, ResolvedOperationRecord,
    ResourceDirectory, Route, RouteCandidate, RouteChoice, RouteGrid, RouteStep, RouteStepKind,
    RowChoice, RowFailure, SkipReason, SkippedCandidate, StepIdentity, StepUnits, UnitConversion,
    VerticalGridShift, RECORD_SCHEMA_VERSION,
};

/// Unstable implementation details for isolated backend experiments.
///
/// This module is absent from default builds. Its contents may change or be
/// removed without a compatibility transition.
#[cfg(feature = "experimental-plan-export")]
pub mod experimental {
    pub use crate::ffi::{
        geocentric_normalization, geocentric_polar_height, GeocentricNormalization,
        GeocentricPolarHeight,
    };
    pub use crate::operation::CudaPlanWire;

    /// The loaded PROJ library's cached release label.
    pub fn proj_version() -> &'static str {
        crate::proj::ProjTransform::proj_version()
    }
}

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ABI_VERSION: u32 = 12;
pub const ARGUMENT_LAYOUT_VERSION: u32 = CUDA_ARGUMENT_LAYOUT_VERSION;

const _: () = assert!(include_str!("../VERSION").as_bytes().len() > 1);
