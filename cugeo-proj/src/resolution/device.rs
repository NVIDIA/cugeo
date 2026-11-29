// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed launch values for routes and their prepared device resources.
//!
//! The wire structures mirror `include/cugeo/proj/device_route_experimental.h`.

use super::route::{
    ForwardPreparation, Route, RouteCandidate, RouteStep, RouteStepKind, StepUnits,
};
use super::OrderedChoice;
use super::PickRegion;
use crate::operation::CudaPlanWire;
use crate::proj::crs::preparation::{HeapStorage, Preparation};
use crate::{Error, Result};

pub(crate) const ROUTE_AXIS_SWAP: u32 = 1;
pub(crate) const ROUTE_UNIT_CONVERT: u32 = 2;
pub(crate) const ROUTE_VERTICAL_GRID_SHIFT: u32 = 3;
pub(crate) const ROUTE_CARTESIAN: u32 = 4;
pub(crate) const ROUTE_HELMERT: u32 = 5;
pub(crate) const ROUTE_PUSH: u32 = 6;
pub(crate) const ROUTE_POP: u32 = 7;
pub(crate) const ROUTE_PROJECTION: u32 = 8;
pub(crate) const ROUTE_REGION: u32 = 9;
const REGION_BOXES: usize = 4;

const STEP_INVERSE: u32 = 1 << 0;
const STEP_SKIP_PREPARE: u32 = 1 << 1;
const STEP_SKIP_FINALIZE: u32 = 1 << 2;
const STEP_APPLIES: u32 = 1 << 3;
const STEP_SOUTH_POLE_STRICT: u32 = 1 << 4;

const GRID_FULL_WORLD: u32 = 1 << 0;
const GRID_HAS_NODATA: u32 = 1 << 1;

/// Bytes of internal scratch per row: three fp64 ordinates, one saved fp64
/// height, a status, a failure cause, and the status of the last projection
/// step.
#[cfg(feature = "cuda")]
pub(crate) const SCRATCH_BYTES_PER_ROW: usize = 4 * 8 + 3;

/// Bytes of internal scratch per row of a route with a row choice: also the
/// two fp64 ordinates of a projection step's own rows, and the row's
/// candidate.
#[cfg(feature = "cuda")]
pub(crate) const CHOICE_SCRATCH_BYTES_PER_ROW: usize = SCRATCH_BYTES_PER_ROW + 2 * 8 + 1;

/// The candidate of a choice entry or fallback that rows do not run.
const NO_CANDIDATE: u32 = u32::MAX;
const ENTRY_OFFSHORE: u32 = 1 << 0;
const ENTRY_UNKNOWN_AREA_NAME: u32 = 1 << 1;
const ENTRY_PRIORITY: u32 = 1 << 2;

/// One entry of PROJ's per-point list. Mirrors `RouteChoiceEntry` in
/// `kernels/cuda/operations/route.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChoiceEntryWire {
    /// `[min_x, min_y, max_x, max_y]` in the rows' axis order.
    pub bounds: [f64; 4],
    pub pseudo_area: f64,
    /// -1 when PROJ reports no accuracy.
    pub accuracy: f64,
    pub candidate: u32,
    pub flags: u32,
}

/// The steps of one candidate. Mirrors `RouteSegment` in `route.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RouteSegmentWire {
    pub first_step: u32,
    pub step_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RouteGridWire {
    pub west: f64,
    pub east: f64,
    pub south: f64,
    pub north: f64,
    pub inverse_resolution_x: f64,
    pub inverse_resolution_y: f64,
    pub samples: *const f32,
    pub width: u32,
    pub height: u32,
    pub nodata: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AxisSwapWire {
    pub count: u32,
    pub source: [u32; 3],
    pub sign: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UnitConvertWire {
    pub xy_factor: f64,
    pub z_factor: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct VerticalGridShiftWire {
    pub multiplier: f64,
    pub grid_first: u32,
    pub grid_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CartesianWire {
    pub semi_major: f64,
    pub eccentricity_squared: f64,
    pub reciprocal_semi_major: f64,
    pub semi_minor_ratio: f64,
    pub second_eccentricity_squared: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct HelmertWire {
    pub translation: [f64; 3],
    /// Row-major.
    pub rotation: [f64; 9],
    pub scale: f64,
    pub translation_only: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ProjectionWire {
    /// Index of the step's plan in the prepared route's projection plans.
    pub plan: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RegionWire {
    /// `[min_x, min_y, max_x, max_y]` per box, in the rows' axis order.
    pub boxes: [[f64; 4]; REGION_BOXES],
    pub count: u32,
    /// 1 or 2 when that ordinate is normalized longitude, 0 otherwise.
    pub longitude_axis: u32,
}

/// Step parameters. `RouteStepWire::kind` selects the member.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union StepParametersWire {
    pub axis_swap: AxisSwapWire,
    pub unit_convert: UnitConvertWire,
    pub vertical_grid_shift: VerticalGridShiftWire,
    pub cartesian: CartesianWire,
    pub helmert: HelmertWire,
    pub projection: ProjectionWire,
    pub region: RegionWire,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RouteStepWire {
    pub kind: u32,
    pub flags: u32,
    pub left: u32,
    pub right: u32,
    pub parameters: StepParametersWire,
}

fn units(value: StepUnits) -> u32 {
    match value {
        StepUnits::Whatever => 0,
        StepUnits::Degrees => 1,
        StepUnits::Radians => 2,
    }
}

fn step_wire(
    step: &RouteStep,
    preparation: ForwardPreparation,
    grid_first: usize,
    projection: usize,
) -> Result<RouteStepWire> {
    let mut flags = 0;
    for (set, flag) in [
        (step.inverse, STEP_INVERSE),
        (step.skip_prepare, STEP_SKIP_PREPARE),
        (step.skip_finalize, STEP_SKIP_FINALIZE),
        (
            preparation == ForwardPreparation::SouthPoleStrict,
            STEP_SOUTH_POLE_STRICT,
        ),
    ] {
        if set {
            flags |= flag;
        }
    }
    // Zeroed so that bytes outside the active parameter member are defined.
    let mut wire: RouteStepWire = unsafe { std::mem::zeroed() };
    wire.flags = flags;
    wire.left = units(step.left);
    wire.right = units(step.right);
    match &step.kind {
        RouteStepKind::AxisSwap {
            count,
            source,
            sign,
        } => {
            wire.kind = ROUTE_AXIS_SWAP;
            wire.parameters.axis_swap = AxisSwapWire {
                count: *count as u32,
                source: source.map(|axis| axis as u32),
                sign: *sign,
            };
        }
        RouteStepKind::UnitConvert {
            xy_factor,
            z_factor,
        } => {
            wire.kind = ROUTE_UNIT_CONVERT;
            wire.parameters.unit_convert = UnitConvertWire {
                xy_factor: *xy_factor,
                z_factor: *z_factor,
            };
        }
        RouteStepKind::VerticalGridShift {
            grids,
            multiplier,
            applies,
        } => {
            wire.kind = ROUTE_VERTICAL_GRID_SHIFT;
            if *applies {
                wire.flags |= STEP_APPLIES;
            }
            wire.parameters.vertical_grid_shift = VerticalGridShiftWire {
                multiplier: *multiplier,
                grid_first: u32::try_from(grid_first)
                    .map_err(|_| Error::Unsupported("route grid table is too large".into()))?,
                grid_count: grids.len() as u32,
            };
        }
        RouteStepKind::Cartesian {
            semi_major_metres,
            eccentricity_squared,
            reciprocal_semi_major,
            semi_minor_ratio,
            second_eccentricity_squared,
        } => {
            wire.kind = ROUTE_CARTESIAN;
            wire.parameters.cartesian = CartesianWire {
                semi_major: *semi_major_metres,
                eccentricity_squared: *eccentricity_squared,
                reciprocal_semi_major: *reciprocal_semi_major,
                semi_minor_ratio: *semi_minor_ratio,
                second_eccentricity_squared: *second_eccentricity_squared,
            };
        }
        RouteStepKind::Helmert {
            translation_metres,
            rotation,
            scale,
            translation_only,
            ..
        } => {
            wire.kind = ROUTE_HELMERT;
            wire.parameters.helmert = HelmertWire {
                translation: *translation_metres,
                rotation: [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|index| rotation[index / 3][index % 3]),
                scale: *scale,
                translation_only: u32::from(*translation_only),
                reserved: 0,
            };
        }
        RouteStepKind::Push => wire.kind = ROUTE_PUSH,
        RouteStepKind::Pop => wire.kind = ROUTE_POP,
        RouteStepKind::Projection(_) => {
            wire.kind = ROUTE_PROJECTION;
            wire.parameters.projection = ProjectionWire {
                plan: u32::try_from(projection).map_err(|_| {
                    Error::Unsupported("route has too many projection steps".into())
                })?,
                reserved: 0,
            };
        }
    }
    Ok(wire)
}

fn region_wire(region: &PickRegion) -> Result<RouteStepWire> {
    if region.boxes.len() > REGION_BOXES {
        return Err(Error::Unsupported(format!(
            "the route's checked region has {} boxes, and a region step holds {REGION_BOXES}",
            region.boxes.len()
        )));
    }
    let mut wire: RouteStepWire = unsafe { std::mem::zeroed() };
    wire.kind = ROUTE_REGION;
    let mut parameters = RegionWire {
        boxes: [[0.0; 4]; REGION_BOXES],
        count: region.boxes.len() as u32,
        longitude_axis: match (region.normalizes_longitude, region.longitude_axis) {
            (true, Some(axis)) => axis as u32 + 1,
            _ => 0,
        },
    };
    for (slot, bounds) in parameters.boxes.iter_mut().zip(&region.boxes) {
        *slot = [bounds.min_x, bounds.min_y, bounds.max_x, bounds.max_y];
    }
    wire.parameters.region = parameters;
    Ok(wire)
}

/// The row choice of a route on the wire.
pub(crate) struct ChoiceWire {
    pub entries: Vec<ChoiceEntryWire>,
    /// 1 or 2 when that ordinate is longitude in degrees, 0 otherwise.
    pub longitude_axis: u32,
    pub fallback: u32,
    /// One per candidate, indexed as the entries index candidates.
    pub segments: Vec<RouteSegmentWire>,
}

/// The wire values of a route.
pub(crate) struct RouteWire {
    /// Steps that every row runs, then with a choice the segments of each
    /// candidate.
    pub steps: Vec<RouteStepWire>,
    /// Steps before the first segment.
    pub prefix: usize,
    pub choice: Option<ChoiceWire>,
    /// Without a choice, PROJ's alternatives ([`Route::alternatives`]),
    /// which have no segments.
    pub alternatives: Option<ChoiceWire>,
    /// Grid table entries. Each grid shift step reads `grid_count`
    /// consecutive entries in PROJ's search order.
    pub grids: Vec<RouteGridWire>,
    /// Projection plans in step order. A projection step names its plan by
    /// index.
    pub projections: Vec<CudaPlanWire>,
}

impl HeapStorage for RouteWire {
    fn heap_bytes(&self) -> Result<usize> {
        use crate::proj::crs::preparation::{add, product};
        let mut bytes = product(self.steps.capacity(), std::mem::size_of::<RouteStepWire>())?;
        bytes = add(
            bytes,
            product(self.grids.capacity(), std::mem::size_of::<RouteGridWire>())?,
        )?;
        bytes = add(
            bytes,
            product(
                self.projections.capacity(),
                std::mem::size_of::<CudaPlanWire>(),
            )?,
        )?;
        for choice in self.choice.iter().chain(self.alternatives.iter()) {
            bytes = add(
                bytes,
                product(
                    choice.entries.capacity(),
                    std::mem::size_of::<ChoiceEntryWire>(),
                )?,
            )?;
            bytes = add(
                bytes,
                product(
                    choice.segments.capacity(),
                    std::mem::size_of::<RouteSegmentWire>(),
                )?,
            )?;
        }
        Ok(bytes)
    }
}

/// Lower route steps to wire values, led by a region step when the route has
/// a checked region. `samples[index]` is the device sample pointer of route
/// grid `index`.
pub(crate) fn route_wire(
    route: &Route,
    samples: &[*const f32],
    budget: &Preparation,
) -> Result<RouteWire> {
    if samples.len() != route.grids.len() {
        return Err(budget.error(
            Error::InvalidArgument,
            format_args!("one device sample pointer is required per route grid"),
        ));
    }
    let mut steps = budget.vector(route.steps.len() + 1)?;
    if let Some(region) = &route.region {
        steps.push(region_wire(region)?);
    }
    let prefix = steps.len();
    let mut table = Vec::new();
    let mut projections = Vec::new();
    for step in &route.steps {
        steps.push(step_wire(
            step,
            route.forward_preparation,
            table.len(),
            projections.len(),
        )?);
        if let RouteStepKind::Projection(projection) = &step.kind {
            budget.push(&mut projections, projection.lowered.resolve_cuda()?)?;
        }
        if let RouteStepKind::VerticalGridShift { grids, .. } = &step.kind {
            for index in grids {
                let geometry = &route.grids[*index].geometry;
                let mut flags = 0;
                if geometry.full_world_longitude {
                    flags |= GRID_FULL_WORLD;
                }
                if geometry.nodata.is_some() {
                    flags |= GRID_HAS_NODATA;
                }
                budget.push(
                    &mut table,
                    RouteGridWire {
                        west: geometry.west,
                        east: geometry.east,
                        south: geometry.south,
                        north: geometry.north,
                        inverse_resolution_x: geometry.inverse_resolution_x,
                        inverse_resolution_y: geometry.inverse_resolution_y,
                        samples: samples[*index],
                        width: geometry.width,
                        height: geometry.height,
                        nodata: geometry.nodata.unwrap_or(0.0),
                        flags,
                    },
                )?;
            }
        }
    }
    let choice = route
        .choice
        .as_ref()
        .map(|choice| choice_wire(&choice.table, &choice.candidates, prefix, budget))
        .transpose()?;
    let alternatives = route
        .alternatives
        .as_ref()
        .map(|table| choice_wire(table, &[], prefix, budget))
        .transpose()?;
    Ok(RouteWire {
        prefix: if choice.is_some() {
            prefix
        } else {
            steps.len()
        },
        steps,
        choice,
        alternatives,
        grids: table,
        projections,
    })
}

fn choice_wire(
    table: &OrderedChoice,
    candidates: &[RouteCandidate],
    prefix: usize,
    budget: &Preparation,
) -> Result<ChoiceWire> {
    let index = |value: usize| {
        u32::try_from(value)
            .ok()
            .filter(|&value| value < u32::from(u8::MAX))
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "the route's row choice has more than {} candidates",
                    u8::MAX
                ))
            })
    };
    let candidate = |slot: Option<usize>| slot.map_or(Ok(NO_CANDIDATE), index);
    Ok(ChoiceWire {
        entries: budget.try_collect(table.entries.iter().map(|entry| {
            let mut flags = 0;
            for (set, flag) in [
                (entry.offshore, ENTRY_OFFSHORE),
                (entry.unknown_area_name, ENTRY_UNKNOWN_AREA_NAME),
                (entry.priority, ENTRY_PRIORITY),
            ] {
                if set {
                    flags |= flag;
                }
            }
            Ok(ChoiceEntryWire {
                bounds: [
                    entry.bounds.min_x,
                    entry.bounds.min_y,
                    entry.bounds.max_x,
                    entry.bounds.max_y,
                ],
                pseudo_area: entry.pseudo_area,
                accuracy: entry.accuracy,
                candidate: candidate(entry.candidate)?,
                flags,
            })
        }))?,
        longitude_axis: table.longitude_axis.map_or(0, |axis| axis as u32 + 1),
        fallback: candidate(table.fallback)?,
        segments: budget.try_collect(candidates.iter().map(|candidate| {
            Ok(RouteSegmentWire {
                first_step: u32::try_from(prefix + candidate.first_step)
                    .map_err(|_| Error::Unsupported("the route has too many steps".into()))?,
                step_count: u32::try_from(candidate.step_count)
                    .map_err(|_| Error::Unsupported("the route has too many steps".into()))?,
            })
        }))?,
    })
}

#[cfg(feature = "cuda")]
pub(crate) use prepared::PreparedChoice;
#[cfg(feature = "cuda")]
pub use prepared::PreparedRoute;

#[cfg(feature = "cuda")]
mod prepared {
    use super::super::host::AxisOrder;
    use super::super::{GridDigest, Resolution};
    use super::*;
    use crate::cuda::{self as gpu, DeviceAllocation, DeviceResource};
    use crate::grid::{device_grid, DeviceGrid};
    use std::sync::Arc;

    unsafe extern "C" {
        fn cugeo_proj_route_preload(message: *mut std::ffi::c_char, capacity: usize) -> i32;
    }

    /// A row choice bound to a CUDA context: its entries in device memory,
    /// and the step segments of its candidates.
    pub(crate) struct PreparedChoice {
        pub entries: DeviceAllocation,
        pub entry_count: usize,
        pub longitude_axis: u32,
        pub fallback: u32,
        pub segments: Vec<RouteSegmentWire>,
    }

    /// A route bound to one CUDA context with its device grids, grid table,
    /// step table, and projection plans.
    pub struct PreparedRoute {
        pub(crate) context: usize,
        /// 2 when rows carry no height.
        pub(crate) dimensions: usize,
        pub(crate) steps: Vec<RouteStepWire>,
        /// Steps that every row runs before the choice.
        pub(crate) prefix: usize,
        pub(crate) choice: Option<PreparedChoice>,
        /// Without a choice, PROJ's alternatives, which classify a row the
        /// route rejects; they have no segments.
        pub(crate) alternatives: Option<PreparedChoice>,
        pub(crate) scratch_bytes_per_row: usize,
        /// Host copies of the projection plans, which enqueue passes by value
        /// to the projection kernels.
        pub(crate) projections: Vec<CudaPlanWire>,
        pub(crate) step_table: DeviceAllocation,
        pub(crate) grid_table: DeviceAllocation,
        pub(crate) grid_count: usize,
        pub(crate) explain: String,
        /// Workspaces of the route take their scratch from this resource.
        pub(crate) resource: DeviceResource,
        _grids: Vec<Arc<DeviceGrid>>,
        owned_grid_host_bytes: usize,
    }

    impl HeapStorage for PreparedRoute {
        fn heap_bytes(&self) -> Result<usize> {
            use crate::proj::crs::preparation::{add, product};
            let mut bytes = product(self.steps.capacity(), std::mem::size_of::<RouteStepWire>())?;
            bytes = add(
                bytes,
                product(
                    self.projections.capacity(),
                    std::mem::size_of::<CudaPlanWire>(),
                )?,
            )?;
            bytes = add(
                bytes,
                product(
                    self._grids.capacity(),
                    std::mem::size_of::<Arc<DeviceGrid>>(),
                )?,
            )?;
            bytes = add(bytes, self.owned_grid_host_bytes)?;
            if let Some(choice) = &self.choice {
                bytes = add(
                    bytes,
                    product(
                        choice.segments.capacity(),
                        std::mem::size_of::<RouteSegmentWire>(),
                    )?,
                )?;
            }
            add(bytes, self.explain.heap_bytes()?)
        }
    }

    impl Resolution {
        /// Lower the selected operation, upload its grids to `context` from
        /// `resource`, and load its kernels. `context` must be current.
        pub(crate) fn prepare_route_cuda(
            &self,
            axis_order: AxisOrder,
            expected: Option<&[GridDigest]>,
            context: usize,
            resource: DeviceResource,
            budget: &Preparation,
        ) -> Result<PreparedRoute> {
            if context == 0 {
                return Err(Error::InvalidArgument(
                    "an explicit CUDA context is required".into(),
                ));
            }
            gpu::validate_context(context)?;
            resource.admit(context)?;
            let route = self.prepare_route_in(axis_order, expected, budget)?;
            gpu::invoke(|message, capacity| unsafe {
                cugeo_proj_route_preload(message, capacity)
            })?;
            let mut preload_count = 0usize;
            for step in &route.steps {
                if let RouteStepKind::Projection(projection) = &step.kind {
                    crate::plan::require_profile_cuda_proj_versions(
                        std::slice::from_ref(&projection.lowered),
                        crate::proj::ProjTransform::proj_version(),
                    )?;
                    let _device = budget.reserve(gpu::preload_requested_bytes())?;
                    gpu::preload(&projection.lowered.resolve_cuda()?, context, &resource)?;
                    preload_count += 1;
                }
            }
            let uploads = budget.try_collect(
                route
                    .grids
                    .iter()
                    .map(|grid| device_grid(&grid.prepared.grid, context, &resource, budget)),
            )?;
            let grid_upload_count = uploads.iter().filter(|(_, uploaded)| *uploaded).count();
            let owned_grid_host_bytes = crate::proj::crs::preparation::product(
                grid_upload_count,
                crate::proj::crs::preparation::arc_control_bytes::<DeviceGrid>()?,
            )?;
            let grid_upload_bytes: usize = uploads
                .iter()
                .filter(|(_, uploaded)| *uploaded)
                .map(|(grid, _)| grid.bytes())
                .sum();
            let grids = budget.collect(uploads.into_iter().map(|(grid, _)| grid))?;
            let samples = budget.collect(grids.iter().map(|grid| grid.samples()))?;
            let RouteWire {
                steps,
                prefix,
                choice,
                alternatives,
                grids: table,
                projections,
            } = route_wire(&route, &samples, budget)?;
            let projection_steps = projections.len();
            let scratch_bytes_per_row = if choice.is_some() {
                CHOICE_SCRATCH_BYTES_PER_ROW
            } else {
                SCRATCH_BYTES_PER_ROW
            };
            let entry_bytes = |wire: &Option<ChoiceWire>| {
                wire.as_ref()
                    .map_or(0, |wire| std::mem::size_of_val(wire.entries.as_slice()))
            };
            let choice_bytes = entry_bytes(&choice) + entry_bytes(&alternatives);
            let table_bytes = std::mem::size_of_val(table.as_slice());
            let step_bytes = std::mem::size_of_val(steps.as_slice());
            let device_grid_bytes: usize = grids.iter().map(|grid| grid.bytes()).sum();
            let memory = budget.object([
                ("grid_sample_bytes", device_grid_bytes.into()),
                ("grid_table_bytes", table_bytes.into()),
                ("step_table_bytes", step_bytes.into()),
                ("choice_table_bytes", choice_bytes.into()),
                ("workspace_bytes_per_row", scratch_bytes_per_row.into()),
            ])?;
            let explanation = budget.object([
                (
                    "schema",
                    budget.text("cugeo.proj.route-prepared-explain.v1")?,
                ),
                ("backend", budget.text("cuda-c")?),
                ("execution", budget.text("staged")?),
                (
                    "source_digest",
                    budget.text(env!("CUGEO_PROJ_CUDA_SOURCE_SHA256"))?,
                ),
                (
                    "cuda_architectures",
                    budget.text(env!("CUGEO_PROJ_CUDA_ARCHS"))?,
                ),
                (
                    "compiler_options",
                    budget.value(&["-O3", "--prec-div=true", "--prec-sqrt=true"])?,
                ),
                ("context_bound", true.into()),
                (
                    "preparation_allocation_count",
                    (preload_count
                        + grid_upload_count
                        + usize::from(table_bytes != 0)
                        + usize::from(step_bytes != 0)
                        + usize::from(choice_bytes != 0))
                    .into(),
                ),
                (
                    "preparation_allocated_bytes",
                    (preload_count * gpu::preload_requested_bytes()
                        + grid_upload_bytes
                        + table_bytes
                        + step_bytes
                        + choice_bytes)
                        .into(),
                ),
                (
                    "preparation_host_to_device_transfer_bytes",
                    (grid_upload_bytes + table_bytes + step_bytes + choice_bytes).into(),
                ),
                (
                    "preparation_wait_count",
                    (preload_count
                        + if resource.as_ptr().is_null() {
                            0
                        } else {
                            grid_upload_count
                                + usize::from(table_bytes != 0)
                                + usize::from(step_bytes != 0)
                                + usize::from(choice_bytes != 0)
                        })
                    .into(),
                ),
                ("route", budget.value(&route)?),
                ("device_memory", memory),
                (
                    "kernel_launches_per_enqueue",
                    (steps.len() + 2 * projection_steps + 3 + usize::from(choice.is_some())).into(),
                ),
            ])?;
            let explain = budget.json_string(&explanation, true)?;
            let table_host =
                unsafe { std::slice::from_raw_parts(table.as_ptr().cast::<u8>(), table_bytes) };
            budget.retain(table_bytes)?;
            let grid_table = resource.upload(table_host)?;
            let step_host =
                unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), step_bytes) };
            budget.retain(step_bytes)?;
            let step_table = resource.upload(step_host)?;
            let upload = |wire: Option<ChoiceWire>| {
                wire.map(|wire| {
                    let entry_host = unsafe {
                        std::slice::from_raw_parts(
                            wire.entries.as_ptr().cast::<u8>(),
                            std::mem::size_of_val(wire.entries.as_slice()),
                        )
                    };
                    budget.retain(entry_host.len())?;
                    Ok(PreparedChoice {
                        entries: resource.upload(entry_host)?,
                        entry_count: wire.entries.len(),
                        longitude_axis: wire.longitude_axis,
                        fallback: wire.fallback,
                        segments: wire.segments,
                    })
                })
                .transpose()
            };
            let choice = upload(choice)?;
            let alternatives = upload(alternatives)?;
            Ok(PreparedRoute {
                context,
                dimensions: route.dimensions,
                steps,
                prefix,
                choice,
                alternatives,
                scratch_bytes_per_row,
                projections,
                step_table,
                grid_table,
                grid_count: table.len(),
                explain,
                resource,
                _grids: grids,
                owned_grid_host_bytes,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// A pair whose rows all run one selected operation among several of
    /// PROJ's carries PROJ's list on the wire: no segments, the selected
    /// operation slot 0 and the others unprepared.
    #[test]
    fn a_selected_route_carries_proj_alternatives_without_segments() {
        use super::super::{resolve, AxisOrder, ResolutionRequest};
        let resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:5365",
            target: "EPSG:32631",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap();
        assert!(resolution.row_choice.is_none());
        let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
        let wire = route_wire(&route, &[], &Preparation::new(None, 0).unwrap()).unwrap();
        assert!(wire.choice.is_none());
        let alternatives = wire.alternatives.expect("PROJ's alternatives on the wire");
        assert!(alternatives.segments.is_empty());
        assert!(alternatives
            .entries
            .iter()
            .any(|entry| entry.candidate == 0));
        assert!(alternatives
            .entries
            .iter()
            .any(|entry| entry.candidate == NO_CANDIDATE));
        assert!(alternatives
            .entries
            .iter()
            .all(|entry| entry.candidate == 0 || entry.candidate == NO_CANDIDATE));
    }

    #[test]
    fn a_row_choice_runs_each_candidate_segment_after_the_region_step() {
        use super::super::{resolve, AreaOfInterest, AxisOrder, ResolutionRequest};
        let resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:4326",
            target: "EPSG:4269",
            area_of_interest: Some(AreaOfInterest::new(-170.0, 15.0, -60.0, 50.0).unwrap()),
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap();
        let choice = resolution
            .row_choice
            .as_ref()
            .expect("PROJ picks per point");
        let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
        let wire = route_wire(&route, &[], &Preparation::new(None, 0).unwrap()).unwrap();
        assert_eq!(wire.prefix, 1, "the region step leads");
        assert_eq!(wire.steps[0].kind, ROUTE_REGION);
        let rows = wire.choice.expect("a choice on the wire");
        assert_eq!(rows.segments.len(), choice.candidates.len());
        let mut next = wire.prefix;
        for segment in &rows.segments {
            assert_eq!(segment.first_step as usize, next);
            next += segment.step_count as usize;
        }
        assert_eq!(next, wire.steps.len());
        assert_eq!(rows.longitude_axis, 1);
        assert_eq!(rows.entries.len(), choice.entries.len());
        let table = choice.ordered(AxisOrder::AlwaysXy);
        for (entry, wire) in table.entries.iter().zip(&rows.entries) {
            assert_eq!(
                wire.candidate,
                entry.candidate.map_or(NO_CANDIDATE, |slot| slot as u32)
            );
            assert_eq!(wire.bounds[0], entry.bounds.min_x);
            assert_eq!(wire.accuracy, entry.accuracy);
        }
        assert_eq!(
            rows.fallback,
            table.fallback.map_or(NO_CANDIDATE, |slot| slot as u32)
        );
    }

    #[test]
    fn wire_layouts_match_the_cuda_header() {
        assert_eq!(size_of::<RouteGridWire>(), 72);
        assert_eq!(offset_of!(RouteGridWire, samples), 48);
        assert_eq!(offset_of!(RouteGridWire, flags), 68);
        assert_eq!(size_of::<AxisSwapWire>(), 40);
        assert_eq!(offset_of!(AxisSwapWire, sign), 16);
        assert_eq!(size_of::<UnitConvertWire>(), 16);
        assert_eq!(size_of::<VerticalGridShiftWire>(), 16);
        assert_eq!(size_of::<CartesianWire>(), 40);
        assert_eq!(size_of::<HelmertWire>(), 112);
        assert_eq!(offset_of!(HelmertWire, scale), 96);
        assert_eq!(offset_of!(RouteStepWire, parameters), 16);
        assert_eq!(size_of::<ProjectionWire>(), 8);
        assert_eq!(size_of::<RegionWire>(), 136);
        assert_eq!(offset_of!(RegionWire, count), 128);
        assert_eq!(size_of::<RouteStepWire>(), 152);
        assert_eq!(size_of::<ChoiceEntryWire>(), 56);
        assert_eq!(offset_of!(ChoiceEntryWire, candidate), 48);
        assert_eq!(offset_of!(ChoiceEntryWire, flags), 52);
        assert_eq!(size_of::<RouteSegmentWire>(), 8);
        assert_eq!(offset_of!(RouteSegmentWire, step_count), 4);
    }
}
