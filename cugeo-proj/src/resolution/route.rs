// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// ForwardPreparation and adjust_longitude are adapted from fwd_prepare of
// PROJ's fwd.cpp and adjlon of adjlon.cpp; see THIRD_PARTY_NOTICES.md.

//! Resolved operations lowered to typed steps for device execution.
//!
//! Each step reproduces the arithmetic of the PROJ step it comes from,
//! including PROJ's per-step input preparation and output finalization for
//! the step's declared units. The lowering accepts a bounded set of methods
//! and parameters and rejects everything else with its reason.

use super::host::AxisOrder;
use super::stages::{
    parse_stages, Ellipsoid, HelmertParameters, OperationStage, OperationStageKind, Parameter,
    UnitConversion,
};
use super::{OrderedChoice, Resolution};
use crate::grid::{PreparedGrid, Subgrid};
use crate::lowering::TransverseMercatorSelection;
use crate::lowering::{lower_route_projection, ProjectionProfile};
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::{heap_fields, HeapStorage, Preparation};
use crate::proj::TransverseMercatorAlgorithm;
use crate::registry::HelmertConvention;
use crate::{Error, Result};
use serde::Serialize;
use std::f64::consts::{FRAC_PI_2, PI};

/// PROJ's `DEG_TO_RAD`.
pub(crate) const DEGREES_TO_RADIANS: f64 = 0.017453292519943296;

/// PROJ's `ARCSEC_TO_RAD`.
const ARCSECONDS_TO_RADIANS: f64 = DEGREES_TO_RADIANS / 3600.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ForwardPreparation {
    /// Check HUGE_VAL before angular ranges, allowing 1e-12 radians beyond either pole.
    Symmetric,
    /// Check angular ranges before a HUGE_VAL height, with a strict southern pole boundary.
    SouthPoleStrict,
}

impl ForwardPreparation {
    pub(crate) fn current() -> Self {
        if crate::proj::ProjTransform::runtime_version() >= (9, 9, 0) {
            Self::SouthPoleStrict
        } else {
            Self::Symmetric
        }
    }

    /// Prepare geodetic radians and a metre height as the selected PROJ
    /// forward driver does, including the order of range and HUGE_VAL checks.
    pub(crate) fn radians(
        self,
        coordinate: &mut [f64],
    ) -> std::result::Result<(), super::RowFailure> {
        let [longitude, latitude, height] = coordinate[..3].try_into().unwrap();
        let numerical = super::RowFailure::Numerical { proj_error: 0 };
        let outside = super::RowFailure::OutsideOperationDomain;
        match self {
            Self::Symmetric => {
                if coordinate[..3].contains(&f64::INFINITY) {
                    return Err(numerical);
                }
                if latitude.abs() - FRAC_PI_2 > 1e-12 || longitude.abs() > 10.0 {
                    return Err(outside);
                }
                coordinate[1] = latitude.clamp(-FRAC_PI_2, FRAC_PI_2);
                coordinate[0] = adjust_longitude(longitude);
            }
            Self::SouthPoleStrict => {
                if latitude.abs() > FRAC_PI_2 {
                    if longitude == f64::INFINITY || latitude == f64::INFINITY {
                        return Err(numerical);
                    }
                    // PROJ's negative branch subtracts the positive half-pi:
                    // https://github.com/OSGeo/PROJ/blob/9.9.0/src/fwd.cpp
                    if (latitude > 0.0 && latitude - FRAC_PI_2 > 1e-12)
                        || (latitude < 0.0 && latitude - FRAC_PI_2 < -1e-12)
                    {
                        return Err(outside);
                    }
                    coordinate[1] = latitude.clamp(-FRAC_PI_2, FRAC_PI_2);
                }
                if longitude.abs() > PI {
                    if longitude.abs() > 10.0 {
                        return Err(outside);
                    }
                    coordinate[0] = adjust_longitude(longitude);
                }
                if height == f64::INFINITY {
                    return Err(numerical);
                }
            }
        }
        coordinate[0] = adjust_longitude((coordinate[0] - 0.0) - 0.0);
        Ok(())
    }
}

/// PROJ's `adjlon`, with its 1e-12-radian allowance at the antimeridian.
pub(crate) fn adjust_longitude(longitude: f64) -> f64 {
    if longitude.abs() < PI + 1e-12 {
        return longitude;
    }
    let mut value = longitude + PI;
    value -= 2.0 * PI * (value / (2.0 * PI)).floor();
    value - PI
}

/// The coordinate units that PROJ declares on each side of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StepUnits {
    Whatever,
    Degrees,
    Radians,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteStep {
    /// Index of the stage in the selected pipeline.
    pub stage: usize,
    /// True when PROJ runs the step's inverse.
    pub inverse: bool,
    pub left: StepUnits,
    pub right: StepUnits,
    pub skip_prepare: bool,
    pub skip_finalize: bool,
    pub kind: RouteStepKind,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum RouteStepKind {
    /// `output[axis] = input[source[axis]] * sign[axis]` for the first
    /// `count` axes. Remaining axes are unchanged.
    AxisSwap {
        count: usize,
        source: [usize; 3],
        sign: [f64; 3],
    },
    /// Multiply horizontal ordinates by `xy_factor` and the height by
    /// `z_factor`, or divide by them for the inverse.
    UnitConvert { xy_factor: f64, z_factor: f64 },
    /// Add, or for the inverse subtract, the interpolated grid value times
    /// `multiplier`. `grids` indexes the route grids in PROJ's search order.
    /// PROJ skips the shift when the batch time is outside the stage's time
    /// window; `applies` records that decision.
    VerticalGridShift {
        grids: Vec<usize>,
        multiplier: f64,
        applies: bool,
    },
    /// Geodetic radians and metres to geocentric metres, or the inverse.
    /// The ellipsoid quantities are derived as PROJ derives them.
    Cartesian {
        semi_major_metres: f64,
        eccentricity_squared: f64,
        reciprocal_semi_major: f64,
        semi_minor_ratio: f64,
        second_eccentricity_squared: f64,
    },
    /// PROJ's approximate-rotation Helmert with its parameters evaluated at
    /// `observation_epoch`. `rotation` is row-major after the convention is
    /// applied, and `scale` is the factor `1 + ppm * 1e-6`.
    Helmert {
        observation_epoch: f64,
        translation_metres: [f64; 3],
        rotation: [[f64; 3]; 3],
        scale: f64,
        translation_only: bool,
    },
    /// Save the height of the row. The route holds one saved height per row.
    Push,
    /// Restore the saved height of the row.
    Pop,
    /// One PROJ projection stage run by a registered projection profile. The
    /// geographic side is longitude and latitude in radians, and the projected
    /// side is metres, as in the PROJ stage.
    Projection(ProjectionStep),
}

/// A projection stage lowered to its registered profile.
#[derive(Clone, Serialize)]
pub struct ProjectionStep {
    pub profile: String,
    pub direction: Direction,
    /// The profile's row domain in degrees and projected metres. Rows outside
    /// it fail with `OUT_OF_DOMAIN`.
    pub domain: serde_json::Value,
    /// The algorithm PROJ runs for a Transverse Mercator stage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transverse_mercator: Option<TransverseMercatorSelection>,
    #[serde(skip)]
    pub(crate) lowered: ProjectionProfile,
}

heap_fields!(RouteStep => kind);
impl HeapStorage for RouteStepKind {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Self::VerticalGridShift { grids, .. } => grids.heap_bytes(),
            Self::Projection(step) => step.heap_bytes(),
            _ => Ok(0),
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match self {
            Self::VerticalGridShift { grids, .. } => grids.clone_bytes(),
            Self::Projection(step) => step.clone_bytes(),
            _ => Ok(0),
        }
    }
}

heap_fields!(ProjectionStep => profile, domain, lowered);

impl std::fmt::Debug for ProjectionStep {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProjectionStep")
            .field("profile", &self.profile)
            .field("direction", &self.direction)
            .field("domain", &self.domain)
            .field("transverse_mercator", &self.transverse_mercator)
            .finish_non_exhaustive()
    }
}

impl PartialEq for ProjectionStep {
    fn eq(&self, other: &Self) -> bool {
        let wire = |step: &Self| {
            step.lowered.cuda.as_ref().map(|cuda| {
                (
                    cuda.method,
                    cuda.direction,
                    cuda.variant,
                    cuda.parameters.map(f64::to_bits),
                )
            })
        };
        self.profile == other.profile
            && self.direction == other.direction
            && self.domain == other.domain
            && self.transverse_mercator == other.transverse_mercator
            && self.lowered.zone == other.lowered.zone
            && self.lowered.south == other.lowered.south
            && wire(self) == wire(other)
    }
}

/// Lower a projection stage to its registered profile.
/// `transverse_mercator_default` is the algorithm of the resolving PROJ
/// context for a `tmerc` or `utm` stage that names none.
pub(super) fn projection_step(
    stage: &OperationStage,
    parameters: &[Parameter],
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<ProjectionStep> {
    let mut definition = String::new();
    if stage.inverse {
        budget.append(&mut definition, "inv ")?;
    }
    budget.append(&mut definition, "proj=")?;
    budget.append(&mut definition, &stage.method)?;
    for parameter in parameters {
        budget.append(&mut definition, " ")?;
        budget.append(&mut definition, &parameter.key)?;
        if let Some(value) = &parameter.value {
            budget.append(&mut definition, "=")?;
            budget.append(&mut definition, value)?;
        }
    }
    let lowered = lower_route_projection(
        &SelectedOperationStage {
            index: stage.index,
            inverse: stage.inverse,
            projection: budget.string(&stage.method)?,
            definition,
        },
        transverse_mercator_default,
        budget,
    )
    .map_err(|error| match error {
        Error::ResourceLimit(_) => error,
        error => budget.error(
            Error::Unsupported,
            format_args!(
                "stage {} ({}) has no device form: {error}",
                stage.index, stage.method
            ),
        ),
    })?;
    Ok(ProjectionStep {
        profile: budget.string(&lowered.profile_id)?,
        direction: lowered.direction,
        domain: budget.cloned(&lowered.domain)?,
        transverse_mercator: lowered.transverse_mercator,
        lowered,
    })
}

/// A grid's node lattice in radians, computed as PROJ computes it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GridGeometry {
    pub west: f64,
    pub east: f64,
    pub south: f64,
    pub north: f64,
    pub resolution_x: f64,
    pub resolution_y: f64,
    pub inverse_resolution_x: f64,
    pub inverse_resolution_y: f64,
    pub width: u32,
    pub height: u32,
    pub full_world_longitude: bool,
    pub nodata: Option<f32>,
}

impl GridGeometry {
    fn new(subgrid: &Subgrid) -> Self {
        let west = subgrid.west_degrees * DEGREES_TO_RADIANS;
        let north = subgrid.north_degrees * DEGREES_TO_RADIANS;
        let resolution_x = subgrid.step_east_degrees * DEGREES_TO_RADIANS;
        let resolution_y = subgrid.step_south_degrees * DEGREES_TO_RADIANS;
        let east = (subgrid.west_degrees
            + subgrid.step_east_degrees * f64::from(subgrid.columns - 1))
            * DEGREES_TO_RADIANS;
        let south = (subgrid.north_degrees
            - subgrid.step_south_degrees * f64::from(subgrid.rows - 1))
            * DEGREES_TO_RADIANS;
        Self {
            west,
            east,
            south,
            north,
            resolution_x,
            resolution_y,
            inverse_resolution_x: 1.0 / resolution_x,
            inverse_resolution_y: 1.0 / resolution_y,
            width: subgrid.columns,
            height: subgrid.rows,
            full_world_longitude: east - west + resolution_x >= 2.0 * std::f64::consts::PI - 1e-10,
            nodata: subgrid.nodata,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RouteGrid {
    #[serde(flatten)]
    pub prepared: PreparedGrid,
    pub interpolation: &'static str,
    pub geometry: GridGeometry,
}

/// The steps of one candidate of a route with a row choice:
/// `steps[first_step..first_step + step_count]` of the route.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteCandidate {
    pub rank: usize,
    pub name: String,
    pub first_step: usize,
    pub step_count: usize,
}

/// PROJ's per-point choice in the rows' axis order, and the steps of each
/// candidate it picks; `OrderedChoice::choose` indexes `candidates`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteChoice {
    #[serde(flatten)]
    pub table: OrderedChoice,
    pub candidates: Vec<RouteCandidate>,
}

/// The selected operation as a bounded schedule of typed steps, or, with a
/// row choice, the schedules of each candidate that rows run.
#[derive(Debug, Clone, Serialize)]
pub struct Route {
    pub axis_order: AxisOrder,
    /// 3 when rows carry a height, 2 when they carry x and y only. Two-ordinate
    /// rows enter the route with a height of 0, as in PROJ, and leave without
    /// one.
    pub dimensions: usize,
    pub time: f64,
    pub(crate) forward_preparation: ForwardPreparation,
    pub steps: Vec<RouteStep>,
    pub grids: Vec<RouteGrid>,
    /// The rows the route serves, in the rows' axis order; rows outside fail
    /// with `OUT_OF_DOMAIN`, cause `OUTSIDE_IMPLEMENTATION_LIMITS`, before the
    /// first step. `None` serves every row.
    pub region: Option<super::PickRegion>,
    /// With a row choice, each row runs only the steps of the candidate PROJ
    /// picks for it, and a row for which PROJ has no operation fails with
    /// `OUT_OF_DOMAIN`, cause `OUTSIDE_IMPLEMENTATION_LIMITS`, before the
    /// first step. Without one, every row runs
    /// every step.
    pub choice: Option<RouteChoice>,
    /// Without a row choice, PROJ's list when it has several operations, the
    /// selected one slot 0: its retry classifies a row the selected operation
    /// rejects ([`super::RowChoice`]).
    pub alternatives: Option<OrderedChoice>,
}

impl Route {
    /// Bytes of grid samples that device execution needs.
    pub fn grid_sample_bytes(&self) -> usize {
        self.grids
            .iter()
            .map(|grid| grid.prepared.sample_bytes)
            .sum()
    }
}

fn unsupported(
    stage: &OperationStage,
    reason: impl std::fmt::Display,
    budget: &Preparation,
) -> Error {
    budget.error(
        Error::Unsupported,
        format_args!(
            "stage {} ({}) has no device form: {reason}",
            stage.index, stage.method
        ),
    )
}

pub(super) enum UnitScale {
    One,
    PiOver(u32),
    Ratio(u32, u32),
}

pub(super) fn unit(
    stage: &OperationStage,
    name: &str,
    budget: &Preparation,
) -> Result<(f64, StepUnits, UnitScale)> {
    match name {
        "deg" => Ok((
            DEGREES_TO_RADIANS,
            StepUnits::Degrees,
            UnitScale::PiOver(180),
        )),
        "rad" => Ok((1.0, StepUnits::Radians, UnitScale::One)),
        "m" => Ok((1.0, StepUnits::Whatever, UnitScale::One)),
        "ft" => Ok((0.3048, StepUnits::Whatever, UnitScale::Ratio(381, 1250))),
        "us-ft" => Ok((
            1200.0 / 3937.0,
            StepUnits::Whatever,
            UnitScale::Ratio(1200, 3937),
        )),
        other => Err(unsupported(stage, format_args!("unit {other}"), budget)),
    }
}

pub(super) fn unit_conversion(
    stage: &OperationStage,
    units: &UnitConversion,
    budget: &Preparation,
) -> Result<RouteStep> {
    if units.t_in.is_some() || units.t_out.is_some() {
        return Err(unsupported(stage, "time unit conversion", budget));
    }
    let mut left = StepUnits::Whatever;
    let mut right = StepUnits::Whatever;
    let mut xy_factor = 1.0;
    if let Some(name) = &units.xy_in {
        let (factor, units, _) = unit(stage, name, budget)?;
        xy_factor = factor;
        left = units;
    }
    if let Some(name) = &units.xy_out {
        let (factor, units, _) = unit(stage, name, budget)?;
        xy_factor /= factor;
        right = units;
    }
    for name in [&units.z_in, &units.z_out].into_iter().flatten() {
        if name != "m" {
            return Err(unsupported(
                stage,
                format_args!("height unit {name}"),
                budget,
            ));
        }
    }
    let z_factor = 1.0;
    Ok(RouteStep {
        stage: stage.index,
        inverse: stage.inverse,
        left,
        right,
        skip_prepare: true,
        skip_finalize: false,
        kind: RouteStepKind::UnitConvert {
            xy_factor,
            z_factor,
        },
    })
}

pub(super) fn axis_swap(
    stage: &OperationStage,
    order: &[i8],
    budget: &Preparation,
) -> Result<RouteStep> {
    let count = order.len();
    if !(2..=3).contains(&count) {
        return Err(unsupported(
            stage,
            format_args!("{count} swapped axes"),
            budget,
        ));
    }
    let mut axis = [0usize; 3];
    let mut sign = [1.0f64; 3];
    for (index, value) in order.iter().enumerate() {
        let position = usize::from(value.unsigned_abs());
        if !(1..=count).contains(&position) {
            return Err(unsupported(stage, format_args!("axis {value}"), budget));
        }
        axis[index] = position - 1;
        sign[index] = f64::from(value.signum());
    }
    if (0..count).any(|index| axis[index + 1..count].contains(&axis[index])) {
        return Err(unsupported(stage, "repeated axis", budget));
    }
    let (mut source, mut gather_sign) = ([0, 1, 2], [1.0; 3]);
    for index in 0..count {
        if stage.inverse {
            source[axis[index]] = index;
            gather_sign[axis[index]] = sign[index];
        } else {
            source[index] = axis[index];
            gather_sign[index] = sign[index];
        }
    }
    Ok(RouteStep {
        stage: stage.index,
        inverse: stage.inverse,
        left: StepUnits::Whatever,
        right: StepUnits::Whatever,
        skip_prepare: true,
        skip_finalize: true,
        kind: RouteStepKind::AxisSwap {
            count,
            source,
            sign: gather_sign,
        },
    })
}

fn cartesian(
    stage: &OperationStage,
    ellipsoid: &Ellipsoid,
    budget: &Preparation,
) -> Result<RouteStep> {
    let (semi_major, inverse_flattening) = match ellipsoid {
        Ellipsoid::Named { name } => match name.as_str() {
            "GRS80" => (6378137.0, 298.257222101),
            "WGS84" => (6378137.0, 298.257223563),
            "bessel" => (6377397.155, 299.1528128),
            other => {
                return Err(unsupported(
                    stage,
                    format_args!("ellipsoid {other}"),
                    budget,
                ))
            }
        },
        Ellipsoid::InverseFlattening {
            semi_major_metres,
            inverse_flattening,
        } => (*semi_major_metres, *inverse_flattening),
        Ellipsoid::SemiMinor { .. } => {
            return Err(unsupported(
                stage,
                "a semi-minor axis ellipsoid definition",
                budget,
            ))
        }
    };
    let in_range = semi_major > 0.0
        && semi_major.is_finite()
        && inverse_flattening > 1.0
        && inverse_flattening.is_finite();
    if !in_range {
        return Err(unsupported(
            stage,
            "ellipsoid parameters out of range",
            budget,
        ));
    }
    let flattening = 1.0 / inverse_flattening;
    let eccentricity_squared = 2.0 * flattening - flattening * flattening;
    let angular_eccentricity = eccentricity_squared.sqrt().asin();
    let second_eccentricity = angular_eccentricity.tan();
    Ok(RouteStep {
        stage: stage.index,
        inverse: stage.inverse,
        left: StepUnits::Radians,
        right: StepUnits::Whatever,
        skip_prepare: false,
        skip_finalize: false,
        kind: RouteStepKind::Cartesian {
            semi_major_metres: semi_major,
            eccentricity_squared,
            reciprocal_semi_major: 1.0 / semi_major,
            semi_minor_ratio: 1.0 - flattening,
            second_eccentricity_squared: second_eccentricity * second_eccentricity,
        },
    })
}

fn helmert(stage: &OperationStage, parameters: &HelmertParameters, time: f64) -> RouteStep {
    let reference_epoch = parameters.reference_epoch.unwrap_or(0.0);
    let rotation_0 = parameters
        .rotation_arcseconds
        .map(|value| value * ARCSECONDS_TO_RADIANS);
    let (translation_rate, rotation_rate, scale_rate) = match &parameters.rates {
        Some(rates) => (
            rates.translation_metres_per_year,
            rates
                .rotation_arcseconds_per_year
                .map(|value| value * ARCSECONDS_TO_RADIANS),
            rates.scale_ppm_per_year,
        ),
        None => ([0.0; 3], [0.0; 3], 0.0),
    };
    let no_rotation = rotation_0
        .iter()
        .chain(&rotation_rate)
        .all(|value| *value == 0.0);
    let observation_epoch = if time == f64::INFINITY {
        reference_epoch
    } else {
        time
    };
    let dt = observation_epoch - reference_epoch;
    let translation =
        [0, 1, 2].map(|axis| parameters.translation_metres[axis] + translation_rate[axis] * dt);
    let [f, t, p] = [0, 1, 2].map(|axis| rotation_0[axis] + rotation_rate[axis] * dt);
    let scale_ppm = parameters.scale_ppm + scale_rate * dt;
    let mut rotation = [[1.0, p, -t], [-p, 1.0, f], [t, -f, 1.0]];
    if parameters.convention == Some(HelmertConvention::PositionVector) {
        for row in 0..3 {
            for column in row + 1..3 {
                let value = rotation[row][column];
                rotation[row][column] = rotation[column][row];
                rotation[column][row] = value;
            }
        }
    }
    RouteStep {
        stage: stage.index,
        inverse: stage.inverse,
        left: StepUnits::Whatever,
        right: StepUnits::Whatever,
        skip_prepare: false,
        skip_finalize: false,
        kind: RouteStepKind::Helmert {
            observation_epoch,
            translation_metres: translation,
            rotation,
            scale: 1.0 + scale_ppm * 1e-6,
            translation_only: no_rotation && scale_ppm == 0.0,
        },
    }
}

fn stack_step(
    stage: &OperationStage,
    ordinates: &[u8],
    push: bool,
    budget: &Preparation,
) -> Result<RouteStep> {
    if ordinates != [3] {
        return Err(unsupported(
            stage,
            format_args!("a stack of ordinates {ordinates:?}; only the height (v_3) is supported"),
            budget,
        ));
    }
    Ok(RouteStep {
        stage: stage.index,
        inverse: stage.inverse,
        left: StepUnits::Whatever,
        right: StepUnits::Whatever,
        skip_prepare: true,
        skip_finalize: true,
        kind: if push != stage.inverse {
            RouteStepKind::Push
        } else {
            RouteStepKind::Pop
        },
    })
}

/// Reject a push and pop sequence that a one-height stack per row cannot
/// reproduce exactly.
fn validate_stack(steps: &[RouteStep], budget: &Preparation) -> Result<()> {
    let mut depth = 0usize;
    for step in steps {
        match step.kind {
            RouteStepKind::Push if depth == 0 => depth = 1,
            RouteStepKind::Pop if depth == 1 => depth = 0,
            RouteStepKind::Push | RouteStepKind::Pop => {
                return Err(budget.error(Error::Unsupported, format_args!("stage {} nests or unbalances the height stack; only one saved height per row is supported", step.stage)))
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(budget.error(
            Error::Unsupported,
            format_args!("the selected pipeline saves a height that it never restores"),
        ));
    }
    Ok(())
}

impl Resolution {
    /// Lower the selected operation, or with a row choice each of its
    /// candidates, to typed device steps and prepare the grids that its steps
    /// bind.
    ///
    /// Grids are verified against `expected` digests when given. Lowering
    /// fails for any stage without a device form.
    pub fn prepare_route(
        &self,
        axis_order: AxisOrder,
        expected: Option<&[super::GridDigest]>,
    ) -> Result<Route> {
        let budget = Preparation::new(None, 0)?;
        self.prepare_route_in(axis_order, expected, &budget)
    }

    pub(crate) fn prepare_route_in(
        &self,
        axis_order: AxisOrder,
        expected: Option<&[super::GridDigest]>,
        budget: &Preparation,
    ) -> Result<Route> {
        let (time, definitions) = self.execution_inputs(axis_order, budget)?;
        let dimensions = self.source_ordinates.len();
        let prepared = match &self.row_choice {
            Some(_) => Vec::new(),
            None => self.prepare_grids_in(expected, budget)?,
        };
        let mut grids: Vec<RouteGrid> = Vec::new();
        let mut steps = Vec::new();
        let mut candidates = budget.vector(definitions.len())?;
        for definition in definitions {
            let first_step = steps.len();
            let lowered = lower_steps(
                definition,
                time,
                &prepared,
                &mut grids,
                self.transverse_mercator_default,
                budget,
            )?;
            budget.extend(&mut steps, lowered)?;
            budget.push(&mut candidates, first_step..steps.len())?;
        }
        let choice = self
            .row_choice
            .as_ref()
            .map(|choice| {
                Ok::<_, Error>(RouteChoice {
                    table: choice.ordered_in(axis_order, budget)?,
                    candidates: budget.try_collect(
                        choice
                            .candidates
                            .iter()
                            .zip(candidates)
                            .map(|(candidate, steps)| {
                                Ok::<_, Error>(RouteCandidate {
                                    rank: candidate.rank,
                                    name: budget.string(&candidate.name)?,
                                    first_step: steps.start,
                                    step_count: steps.len(),
                                })
                            }),
                    )?,
                })
            })
            .transpose()?;
        Ok(Route {
            axis_order,
            dimensions,
            time,
            forward_preparation: ForwardPreparation::current(),
            steps,
            grids,
            region: self
                .pick_region(axis_order)
                .map(|region| budget.cloned(region))
                .transpose()?,
            choice,
            alternatives: self
                .alternatives
                .as_ref()
                .map(|alternatives| alternatives.ordered_in(axis_order, budget))
                .transpose()?,
        })
    }
}

/// The typed steps of one pipeline. Grids its steps bind are added to
/// `grids` from `prepared`.
fn lower_steps(
    definition: &str,
    time: f64,
    prepared: &[PreparedGrid],
    grids: &mut Vec<RouteGrid>,
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<Vec<RouteStep>> {
    let stages = parse_stages(definition, budget)?.map_err(|error| {
        budget.error(
            Error::Unsupported,
            format_args!("the selected pipeline has no typed form: {error}"),
        )
    })?;
    let mut steps = budget.vector(stages.len())?;
    for stage in &stages {
        let step = match &stage.kind {
            OperationStageKind::AxisSwap { order } => axis_swap(stage, order, budget)?,
            OperationStageKind::UnitConvert(units) => unit_conversion(stage, units, budget)?,
            OperationStageKind::VerticalGridShift(shift) => {
                let mut indices = budget.vector(shift.grids.len())?;
                for reference in &shift.grids {
                    let Some(grid) = prepared.iter().find(|grid| grid.name == reference.name)
                    else {
                        if reference.optional {
                            continue;
                        }
                        return Err(unsupported(
                            stage,
                            format_args!("grid {} was not prepared", reference.name),
                            budget,
                        ));
                    };
                    let [subgrid] = grid.grid.subgrids.as_slice() else {
                        return Err(unsupported(
                            stage,
                            format_args!("grid {} has several subgrids", reference.name),
                            budget,
                        ));
                    };
                    let index = match grids
                        .iter()
                        .position(|bound| bound.prepared.name == grid.name)
                    {
                        Some(index) => index,
                        None => {
                            budget.push(
                                grids,
                                RouteGrid {
                                    prepared: budget.cloned(grid)?,
                                    interpolation: "bilinear",
                                    geometry: GridGeometry::new(subgrid),
                                },
                            )?;
                            grids.len() - 1
                        }
                    };
                    budget.push(&mut indices, index)?;
                }
                let reference_epoch = shift.reference_epoch.unwrap_or(0.0);
                let final_epoch = shift.final_epoch.unwrap_or(0.0);
                let applies = final_epoch == 0.0
                    || reference_epoch == 0.0
                    || (time < reference_epoch && final_epoch > reference_epoch);
                RouteStep {
                    stage: stage.index,
                    inverse: stage.inverse,
                    left: StepUnits::Radians,
                    right: StepUnits::Radians,
                    skip_prepare: false,
                    skip_finalize: false,
                    kind: RouteStepKind::VerticalGridShift {
                        grids: indices,
                        multiplier: shift.multiplier,
                        applies,
                    },
                }
            }
            OperationStageKind::Untyped { reason, .. } => {
                return Err(unsupported(stage, reason, budget))
            }
            OperationStageKind::Cartesian { ellipsoid } => cartesian(stage, ellipsoid, budget)?,
            OperationStageKind::Helmert(parameters) => helmert(stage, parameters, time),
            OperationStageKind::Noop => continue,
            OperationStageKind::Push { ordinates } => stack_step(stage, ordinates, true, budget)?,
            OperationStageKind::Pop { ordinates } => stack_step(stage, ordinates, false, budget)?,
            OperationStageKind::Projection { parameters } => RouteStep {
                stage: stage.index,
                inverse: stage.inverse,
                left: StepUnits::Radians,
                right: StepUnits::Whatever,
                skip_prepare: true,
                skip_finalize: true,
                kind: RouteStepKind::Projection(projection_step(
                    stage,
                    parameters,
                    transverse_mercator_default,
                    budget,
                )?),
            },
        };
        budget.push(&mut steps, step)?;
    }
    validate_stack(&steps, budget)?;
    Ok(steps)
}

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;
