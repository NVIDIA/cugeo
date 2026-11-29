// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolution of a coordinate operation request to exactly one PROJ operation.
//!
//! Resolution takes PROJ's first candidate that satisfies fixed rules. It
//! rejects ballpark candidates and candidates whose grids are absent from the
//! resource directory. It never skips a candidate because cugeo-proj cannot
//! execute it. Without a pin, it then evaluates PROJ's per-point choice over
//! that candidate's area of use, narrowed by the area of interest: when PROJ
//! picks one candidate throughout, resolution selects it. When PROJ picks
//! more than one, resolution carries PROJ's list to execution as a
//! [`RowChoice`], and each row runs the candidate PROJ picks for it.

#[cfg(any(feature = "cuda", test))]
mod device;
mod epoch;
mod factory;
mod host;
mod pick;
mod pin;
mod projection;
mod record;
mod rectangle;
mod rejection;
mod resources;
mod route;
mod select;
mod stages;

#[cfg(feature = "cuda")]
pub(crate) use device::PreparedChoice;
#[cfg(feature = "cuda")]
pub use device::PreparedRoute;
pub use epoch::{EpochChoice, ResolvedEpoch};
pub use host::{AxisOrder, HostTransform, RowFailure};
pub use pick::{ChoiceEntry, CrsBox, OrderedChoice, OrderedEntry, PickRegion, RowChoice};
pub use pin::{CandidatePin, OperationPin};
pub use projection::Executor;
pub use record::{
    GridDigest, IdentityOwner, LoadedRecord, RecordDifference, RecordedOperation, RecordedRequest,
    RecordedStage, ResolvedOperationRecord, RECORD_SCHEMA_VERSION,
};
pub(crate) use resources::canonical_path;
pub use resources::ResourceDirectory;
pub(crate) use route::{adjust_longitude, ForwardPreparation};
pub use route::{
    GridGeometry, ProjectionStep, Route, RouteCandidate, RouteChoice, RouteGrid, RouteStep,
    RouteStepKind, StepUnits,
};
pub(crate) use select::resolve_in;
pub use select::{candidates, resolve};
pub use stages::{
    Ellipsoid, GridReference, HelmertParameters, HelmertRates, OperationStage, OperationStageKind,
    Parameter, PipelineError, UnitConversion, VerticalGridShift,
};

use crate::proj::crs::preparation::{heap_fields, HeapStorage};
use crate::proj::TransverseMercatorAlgorithm;
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

/// A geographic area of interest in degrees.
///
/// `west` may exceed `east` for an area that crosses the antimeridian.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AreaOfInterest {
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}

impl AreaOfInterest {
    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Result<Self> {
        let longitude = |value: f64| value.is_finite() && (-180.0..=180.0).contains(&value);
        let latitude = |value: f64| value.is_finite() && (-90.0..=90.0).contains(&value);
        if !longitude(west) || !longitude(east) || !latitude(south) || !latitude(north) {
            return Err(Error::InvalidArgument(
                "area of interest bounds must be finite degrees within longitude and latitude limits"
                    .into(),
            ));
        }
        if south > north {
            return Err(Error::InvalidArgument(
                "area of interest south bound exceeds its north bound".into(),
            ));
        }
        Ok(Self {
            west,
            south,
            east,
            north,
        })
    }
}

impl fmt::Display for AreaOfInterest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "west {}, south {}, east {}, north {}",
            self.west, self.south, self.east, self.north
        )
    }
}

/// The area of use of a candidate operation, in degrees, as PROJ reports it.
/// `west` exceeds `east` for an area that crosses the antimeridian. An area
/// without a geographic bounding box has every bound -1000, and PROJ's
/// per-point choice never picks its operation.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AreaOfUse {
    pub name: String,
    pub west: f64,
    pub south: f64,
    pub east: f64,
    pub north: f64,
}

impl AreaOfUse {
    /// PROJ's area name marks an offshore area. PROJ picks an offshore
    /// candidate for a point only when it is the first candidate whose area
    /// contains the point; it never replaces a pick by one.
    fn offshore(&self) -> bool {
        self.name.contains("- offshore")
    }
}

#[derive(Debug, Clone)]
pub struct ResolutionRequest<'a> {
    pub preparation: Option<crate::PreparationOptions>,
    pub source: &'a str,
    pub target: &'a str,
    pub area_of_interest: Option<AreaOfInterest>,
    pub resources: Option<&'a ResourceDirectory>,
    pub pin: Option<&'a OperationPin>,
    pub epoch: Option<EpochChoice>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GridRequirement {
    pub name: String,
    pub available: bool,
    pub path: Option<PathBuf>,
}

/// One CRS axis in the CRS's own order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ordinate {
    pub name: String,
    pub abbreviation: String,
    pub direction: String,
    pub unit: String,
    pub unit_to_si: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepIdentity {
    pub name: String,
    pub operation: Option<String>,
    pub method: Option<String>,
    pub method_name: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Candidate {
    pub rank: usize,
    pub name: String,
    /// The operation's own authority code. PROJ supplies none for operations
    /// that it synthesizes.
    pub identifier: Option<String>,
    /// PROJ pipeline string. It is the only structure PROJ exposes for
    /// operations that it synthesizes for compound CRS requests.
    pub definition: String,
    /// The same operation with longitude/easting first, as PROJ normalizes it
    /// for visualization. Empty when PROJ exports no pipeline.
    pub always_xy_definition: String,
    pub stages: std::result::Result<Vec<OperationStage>, PipelineError>,
    pub accuracy_metres: Option<f64>,
    /// `None` when PROJ reports no area; such a candidate applies everywhere.
    pub area_of_use: Option<AreaOfUse>,
    pub ballpark: bool,
    pub instantiable: bool,
    pub grids: Vec<GridRequirement>,
    pub steps: Vec<StepIdentity>,
    /// The entries of PROJ's per-point list for this candidate, placed in the
    /// source CRS. Resolution places them only when PROJ would choose per
    /// point.
    #[serde(skip)]
    pub(crate) pieces: Vec<pick::AreaPiece>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum SkipReason {
    Ballpark,
    MissingGrids {
        grids: Vec<String>,
    },
    NotInstantiable,
    /// PROJ's per-point choice picks the candidate of rank `by` at every point
    /// of the checked region.
    ReplacedPerPoint {
        by: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SkippedCandidate {
    pub rank: usize,
    pub name: String,
    #[serde(flatten)]
    pub reason: SkipReason,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatabaseIdentity {
    /// The version of the loaded PROJ library.
    pub proj_version: String,
    /// `PROJ.VERSION` from the PROJ database.
    pub database_proj_version: String,
    pub epsg_version: String,
    pub proj_data_version: String,
}

/// A CRS as PROJ instantiates it from a requested definition, in the way
/// `proj_create_crs_to_crs` reads that definition. A record verifies it under
/// PROJ's equivalence (`PJ_COMP_EQUIVALENT`) and its epoch exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstantiatedCrs {
    /// PROJ's PROJJSON export of the CRS, without a coordinate epoch.
    pub projjson: serde_json::Value,
    /// The coordinate epoch, in decimal years, of a definition that is
    /// coordinate metadata with an epoch; `None` otherwise.
    pub coordinate_epoch: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Resolution {
    #[serde(skip)]
    pub(crate) preparation: crate::PreparationInfo,
    #[serde(skip)]
    coordinate_kinds: [rectangle::CoordinateKind; 2],
    pub source: String,
    pub target: String,
    pub source_crs: InstantiatedCrs,
    pub target_crs: InstantiatedCrs,
    pub area_of_interest: Option<AreaOfInterest>,
    pub resource_directory: Option<PathBuf>,
    pub source_ordinates: Vec<Ordinate>,
    pub target_ordinates: Vec<Ordinate>,
    pub pin: Option<OperationPin>,
    pub selected: Candidate,
    pub skipped: Vec<SkippedCandidate>,
    pub candidate_count: usize,
    /// The rows the resolution serves when PROJ chooses an operation for
    /// each point. Without a row choice, the selected candidate's area in
    /// the source CRS, narrowed by the area of interest; with one, the area
    /// of interest. Rows outside it fail with `OUT_OF_DOMAIN`. `None` when
    /// every row is served: a pin, a single candidate, or a region that holds
    /// every row.
    pub pick_region: Option<PickRegions>,
    /// PROJ's per-point choice when it picks more than one candidate over
    /// the served rows. Each row then runs the candidate PROJ picks for it,
    /// and `selected` is PROJ's first usable candidate, which only rows that
    /// PROJ picks it for run.
    pub row_choice: Option<RowChoice>,
    /// PROJ's list when it has several candidates and every served row runs
    /// `selected`: the operations its retry walks when `selected` fails a
    /// row, `selected` the only prepared one. `None` with a row choice, a
    /// pin or a single candidate.
    pub alternatives: Option<RowChoice>,
    pub epoch: ResolvedEpoch,
    pub database: DatabaseIdentity,
    /// The algorithm the resolving PROJ context gives a `tmerc` or `utm`
    /// stage without an `algo` parameter. Route and host lowering of those
    /// stages use it.
    pub transverse_mercator_default: TransverseMercatorAlgorithm,
}

/// The checked region of a resolution in each row axis order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PickRegions {
    pub native: PickRegion,
    pub always_xy: PickRegion,
}

heap_fields!(AreaOfUse => name);
heap_fields!(GridRequirement => name, path);
heap_fields!(Ordinate => name, abbreviation, direction, unit);
heap_fields!(StepIdentity => name, operation, method, method_name);
heap_fields!(Candidate => name, identifier, definition, always_xy_definition, stages,
    area_of_use, grids, steps, pieces);
heap_fields!(SkippedCandidate => name, reason);
heap_fields!(DatabaseIdentity => proj_version, database_proj_version, epsg_version, proj_data_version);
heap_fields!(InstantiatedCrs => projjson);
heap_fields!(PickRegions => native, always_xy);
heap_fields!(Resolution => source, target, source_crs, target_crs, resource_directory,
    source_ordinates, target_ordinates, pin, selected, skipped, pick_region, row_choice, alternatives,
    epoch, database);

impl HeapStorage for SkipReason {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Self::MissingGrids { grids } => grids.heap_bytes(),
            _ => Ok(0),
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match self {
            Self::MissingGrids { grids } => grids.clone_bytes(),
            _ => Ok(0),
        }
    }
}

impl Resolution {
    /// Creation facts; later public mutations and clones do not re-run admission.
    pub fn memory_info(&self) -> crate::PreparationInfo {
        self.preparation
    }

    /// The rows the selected operation serves in `axis_order`, or `None` for
    /// every row.
    pub fn pick_region(&self, axis_order: AxisOrder) -> Option<&PickRegion> {
        self.pick_region.as_ref().map(|regions| match axis_order {
            AxisOrder::AlwaysXy => &regions.always_xy,
            AxisOrder::Native => &regions.native,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum RejectionReason {
    NoOperation,
    OnlyBallpark,
    MissingGrids {
        rank: usize,
        name: String,
        grids: Vec<String>,
    },
    NotInstantiable {
        rank: usize,
        name: String,
    },
    PinNotFound {
        pin: OperationPin,
        same_name: Vec<PinDifference>,
    },
    PinAmbiguous {
        pin: OperationPin,
        ranks: Vec<usize>,
    },
    PinnedCandidateUnusable {
        rank: usize,
        name: String,
        skip: SkipReason,
    },
    EpochRequired {
        rank: usize,
        name: String,
        stages: Vec<usize>,
    },
    ReferenceEpochUnavailable {
        rank: usize,
        name: String,
        detail: String,
    },
    PerRowChoiceUnavailable {
        detail: String,
    },
    PerPointRegionUnavailable {
        rank: usize,
        name: String,
        detail: String,
    },
}

impl RejectionReason {
    /// The selected or pinned candidate is usable once its absent grids are
    /// supplied.
    fn is_missing_resource(&self) -> bool {
        matches!(
            self,
            Self::MissingGrids { .. }
                | Self::PinnedCandidateUnusable {
                    skip: SkipReason::MissingGrids { .. },
                    ..
                }
        )
    }
}

/// A candidate whose name matches a candidate pin but whose other fields differ.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PinDifference {
    pub rank: usize,
    pub fields: Vec<&'static str>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rejection {
    pub source: String,
    pub target: String,
    pub area_of_interest: Option<AreaOfInterest>,
    pub resource_directory: Option<PathBuf>,
    #[serde(flatten)]
    pub reason: RejectionReason,
}

#[cfg(test)]
mod tests;
