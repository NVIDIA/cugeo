// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The stack steps follow fwd_prepare and fwd_finalize of PROJ's fwd.cpp and
// adjlon of adjlon.cpp; see THIRD_PARTY_NOTICES.md.

use super::factory::{PjObject, ResolutionContext};
use super::route::{
    axis_swap, projection_step, unit_conversion, ForwardPreparation, DEGREES_TO_RADIANS,
};
use super::stages::{parse_stages, pipeline_segment, OperationStageKind};
use super::{
    OperationStage, OrderedChoice, PickRegion, Resolution, ResolvedEpoch, ResourceDirectory,
};
use crate::host_threads;
use crate::lowering::HostDomain;
use crate::plan::Direction;
use crate::proj::crs::preparation::{heap_fields, HeapStorage, Preparation};
use crate::{Buffer, BufferMut, Error, Result, RowStatus, Validity, ValidityMut};
use serde::Serialize;
use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

use crate::proj::{
    TransverseMercatorAlgorithm, PROJ_ERR_COORD_TRANSFM_INVALID_COORD,
    PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN,
};

const PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID: i32 = 2052;
const PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA: i32 = 2053;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AxisOrder {
    /// Longitude or easting first, as with pyproj `always_xy=True`.
    AlwaysXy,
    /// The axis order that each CRS declares.
    Native,
}

/// Why a non-null row failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "cause", rename_all = "snake_case")]
pub enum RowFailure {
    InvalidInput,
    OutsideOperationDomain,
    OutsideGrid,
    GridNodata,
    Numerical { proj_error: i32 },
    OutsideImplementationLimits,
}

impl RowFailure {
    /// The row status that this cause reports.
    pub fn status(self) -> RowStatus {
        match self {
            Self::InvalidInput => RowStatus::InvalidInput,
            Self::OutsideOperationDomain
            | Self::OutsideGrid
            | Self::GridNodata
            | Self::OutsideImplementationLimits => RowStatus::OutOfDomain,
            Self::Numerical { .. } => RowStatus::NumericalFailure,
        }
    }

    /// Whether PROJ's own check rejects the row, as an operation-domain or
    /// grid failure; PROJ's retry runs other operations on such a row.
    pub(crate) const fn rejected_by_proj(self) -> bool {
        matches!(
            self,
            Self::OutsideOperationDomain | Self::OutsideGrid | Self::GridNodata
        )
    }

    /// This cause's `cugeo_proj_row_failure` value; 0, `NONE`, belongs to
    /// successful and null rows.
    pub const fn code(self) -> u8 {
        match self {
            Self::InvalidInput => 1,
            Self::OutsideOperationDomain => 2,
            Self::OutsideGrid => 3,
            Self::GridNodata => 4,
            Self::Numerical { .. } => 5,
            Self::OutsideImplementationLimits => 6,
        }
    }
}

/// A resolved operation prepared for execution through PROJ on the host.
pub struct HostTransform {
    pub(crate) preparation: crate::PreparationInfo,
    /// Independent workers, reserved during bounded preparation or grown on
    /// first multithreaded use by an unbounded transform.
    executors: Vec<RouteExecutor>,
    time: f64,
    thread_limit: usize,
    dimensions: usize,
    rectangle: super::rectangle::RectangleProof,
    selected: Option<Arc<SelectedHost>>,
    direction: Direction,
}

impl HeapStorage for HostTransform {
    fn heap_bytes(&self) -> Result<usize> {
        self.preparation_storage(true)
    }
}

struct SelectedHost {
    resolution: Resolution,
    axis_order: AxisOrder,
    stages: std::result::Result<Vec<OperationStage>, super::PipelineError>,
}

/// One stage of host execution, in pipeline order. `P` is a PROJ pipeline
/// definition before preparation and the PROJ operation after it.
enum HostStage<P> {
    /// Consecutive pipeline steps that PROJ runs.
    Proj(P),
    /// A pipeline `push` or `pop` step, run as PROJ runs it on the values
    /// that the row saved.
    Stack(StackStep),
    Projection {
        operation: P,
        stage: usize,
        domain: Box<HostDomain>,
        direction: Direction,
        reverse_domain: Option<Box<HostDomain>>,
    },
}

impl<P: HeapStorage> HeapStorage for HostStage<P> {
    fn heap_bytes(&self) -> Result<usize> {
        match self {
            Self::Proj(operation) => operation.heap_bytes(),
            Self::Stack(_) => Ok(0),
            Self::Projection {
                operation,
                domain,
                reverse_domain,
                ..
            } => {
                let domain = domain.heap_bytes()?;
                let reverse = reverse_domain.heap_bytes()?;
                operation
                    .heap_bytes()?
                    .checked_add(domain)
                    .and_then(|bytes| bytes.checked_add(reverse))
                    .ok_or_else(crate::proj::crs::preparation::exhausted)
            }
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match self {
            Self::Proj(operation) => operation.clone_bytes(),
            Self::Stack(_) => Ok(0),
            Self::Projection {
                operation,
                domain,
                reverse_domain,
                ..
            } => {
                let domain = domain.clone_bytes()?;
                let reverse = reverse_domain.clone_bytes()?;
                operation
                    .clone_bytes()?
                    .checked_add(domain)
                    .and_then(|bytes| bytes.checked_add(reverse))
                    .ok_or_else(crate::proj::crs::preparation::exhausted)
            }
        }
    }
}

impl HeapStorage for PjObject {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(0)
    }
}

heap_fields!(SelectedHost => resolution, stages);
heap_fields!(RouteExecutor => region, choice, retry, saved, routes);

impl<P> HostStage<P> {
    fn map<Q>(
        &self,
        proj: impl FnOnce(&P) -> Result<Q>,
        budget: &Preparation,
    ) -> Result<HostStage<Q>> {
        Ok(match self {
            Self::Proj(operation) => HostStage::Proj(proj(operation)?),
            Self::Stack(step) => HostStage::Stack(*step),
            Self::Projection {
                operation,
                stage,
                domain,
                direction,
                reverse_domain,
            } => HostStage::Projection {
                operation: proj(operation)?,
                stage: *stage,
                domain: budget.cloned(domain)?,
                direction: *direction,
                reverse_domain: budget.cloned(reverse_domain)?,
            },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct StackStep {
    /// Whether the step saves the ordinates; otherwise it restores them.
    push: bool,
    /// By ordinate index, the cell of the row's saved values that holds the
    /// ordinate the step saves or restores. Every row runs the same steps in
    /// the same order, so a `pop` restores from the cell of the `push` that
    /// PROJ's stack would pop.
    cells: [Option<usize>; 4],
    units: StackUnits,
    preparation: ForwardPreparation,
}

/// What PROJ does to the coordinate around a `push` or `pop` step, by the
/// units that the step takes from its neighbours in the pipeline. Every
/// step applies the selected runtime's preparation and HUGE_VAL checks.
#[derive(Clone, Copy, Debug, PartialEq)]
enum StackUnits {
    /// Nothing more.
    Unchanged,
    /// Angular units: run the runtime's angular forward preparation before
    /// the step and finalize the height after it.
    Radians,
    /// Projected units: after the step, every ordinate is finalized.
    Projected,
}

struct RouteExecutor {
    region: Option<PickRegion>,
    /// The candidate each row runs, as an index into `routes`. Without a
    /// choice, every row runs the only route.
    choice: Option<OrderedChoice>,
    /// PROJ's list that its retry walks for a row a route rejects: the
    /// choice, or the alternatives of the only route.
    retry: Option<OrderedChoice>,
    /// The saved-value cells of a block of rows, row after row.
    saved: Vec<f64>,
    // Fields drop in declaration order. PROJ reads the context while it
    // destroys the operations, so the operations must drop first.
    routes: Vec<Vec<HostStage<PjObject>>>,
    context: ResolutionContext,
}

// Each executor is used by one thread at a time.
unsafe impl Send for RouteExecutor {}

impl RouteExecutor {
    fn new(
        context: ResolutionContext,
        routes: &[Vec<HostStage<String>>],
        region: Option<PickRegion>,
        choice: Option<OrderedChoice>,
        alternatives: Option<OrderedChoice>,
        budget: &Preparation,
    ) -> Result<Self> {
        let routes = budget.try_collect(routes.iter().map(|stages| {
            budget.try_collect(stages.iter().map(|stage| {
                stage.map(
                    |definition| context.create_operation(definition, budget),
                    budget,
                )
            }))
        }))?;
        let cells = routes
            .iter()
            .flatten()
            .filter_map(|stage| match stage {
                HostStage::Stack(step) => step.cells.iter().flatten().max().map(|cell| cell + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        Ok(Self {
            region,
            retry: if choice.is_some() {
                budget.cloned(&choice)?
            } else {
                alternatives
            },
            choice,
            saved: {
                let count = BLOCK_ROWS
                    .checked_mul(cells)
                    .ok_or_else(crate::proj::crs::preparation::exhausted)?;
                let mut saved = budget.vector(count)?;
                saved.resize(count, 0.0);
                saved
            },
            routes,
            context,
        })
    }

    fn clone_for_worker(&self, budget: &Preparation) -> Result<Self> {
        let context = self.context.clone_for_worker(budget)?;
        let routes = budget.try_collect(self.routes.iter().map(|stages| {
            budget.try_collect(stages.iter().map(|stage| {
                stage.map(
                    |operation| context.clone_operation(operation, budget),
                    budget,
                )
            }))
        }))?;
        Ok(Self {
            region: budget.cloned(&self.region)?,
            choice: budget.cloned(&self.choice)?,
            saved: budget.cloned(&self.saved)?,
            retry: budget.cloned(&self.retry)?,
            routes,
            context,
        })
    }
}

/// The rows of one route transform, or a contiguous part of them. Rows have
/// two or three ordinates.
struct RouteRows<'a> {
    input: Vec<Buffer<'a>>,
    output: Vec<BufferMut<'a>>,
    validity: Option<Validity<'a>>,
    status: &'a mut [RowStatus],
    failures: Option<&'a mut [Option<RowFailure>]>,
}

impl host_threads::RowParts for RouteRows<'_> {
    fn rows(&self) -> usize {
        self.status.len()
    }

    fn split_at(self, mid: usize) -> Result<(Self, Self)> {
        let mut input = crate::proj::crs::preparation::vector(self.input.len())?;
        let mut input_tail = crate::proj::crs::preparation::vector(self.input.len())?;
        for buffer in self.input {
            let (head, tail) = buffer.split_at(mid);
            input.push(head);
            input_tail.push(tail);
        }
        let mut output = crate::proj::crs::preparation::vector(self.output.len())?;
        let mut output_tail = crate::proj::crs::preparation::vector(self.output.len())?;
        for buffer in self.output {
            let (head, tail) = buffer.split_at(mid);
            output.push(head);
            output_tail.push(tail);
        }
        let (validity, validity_tail) = match self.validity.map(|bits| bits.split_at(mid)) {
            Some((head, tail)) => (Some(head), Some(tail)),
            None => (None, None),
        };
        let (status, status_tail) = self.status.split_at_mut(mid);
        let (failures, failures_tail) = match self.failures.map(|causes| causes.split_at_mut(mid)) {
            Some((head, tail)) => (Some(head), Some(tail)),
            None => (None, None),
        };
        Ok((
            Self {
                input,
                output,
                validity,
                status,
                failures,
            },
            Self {
                input: input_tail,
                output: output_tail,
                validity: validity_tail,
                status: status_tail,
                failures: failures_tail,
            },
        ))
    }
}

impl Resolution {
    /// Check the conditions that every execution of the resolution shares,
    /// and return the batch time and, for `axis_order`, the pipeline of each
    /// candidate that rows run: those of the row choice, or the selected one.
    pub(super) fn execution_inputs(
        &self,
        axis_order: AxisOrder,
        budget: &Preparation,
    ) -> Result<(f64, Vec<&str>)> {
        budget.scoped(|| {
        let (source, target) = (self.source_ordinates.len(), self.target_ordinates.len());
        if source != target || !(2..=3).contains(&source) {
            return Err(budget.error(Error::Unsupported, format_args!(
                "route execution requires a source and target CRS with the same number of ordinates, two or three; {} has {source} and {} has {target}",
                self.source, self.target
            )));
        }
        let time = match &self.epoch {
            ResolvedEpoch::Supplied { decimal_year }
            | ResolvedEpoch::ReferenceEpoch { decimal_year, .. } => *decimal_year,
            ResolvedEpoch::NotRequired => f64::INFINITY,
            ResolvedEpoch::Undetermined { reason } => {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                "the route needs a coordinate epoch unless its time dependence is known: {reason}"
            ),
                ))
            }
        };
        let candidates = match &self.row_choice {
            Some(choice) => budget.collect(choice.candidates.iter())?,
            None => budget.collect([&self.selected])?,
        };
        let mut definitions = budget.vector(candidates.len())?;
        for candidate in candidates {
            let missing: Vec<&str> = budget.collect(
                candidate
                    .grids
                    .iter()
                    .filter(|grid| {
                        !grid.available || !grid.path.as_ref().is_some_and(|path| path.is_file())
                    })
                    .map(|grid| grid.name.as_str()),
            )?;
            if !missing.is_empty() {
                return Err(budget.error(
                    Error::MissingResource,
                    format_args!(
                        "the resolved operation requires grids that are not present: {}",
                        crate::proj::crs::preparation::Joined(&missing, ", ")
                    ),
                ));
            }
            budget.discard(missing)?;
            let definition = match axis_order {
                AxisOrder::AlwaysXy => &candidate.always_xy_definition,
                AxisOrder::Native => &candidate.definition,
            };
            if definition.is_empty() {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!("PROJ exports no pipeline for \"{}\"", candidate.name),
                ));
            }
            budget.push(&mut definitions, definition.as_str())?;
        }
        Ok((time, definitions))

        })
    }

    /// Prepare the selected operation for host execution.
    ///
    /// A row outside the resolution's checked region fails with
    /// [`RowFailure::OutsideImplementationLimits`] before PROJ runs. With a
    /// row choice, each row runs the candidate that PROJ picks for it, and a
    /// row for which PROJ has no operation fails with the same cause.
    ///
    /// Each projection stage that lowers to a registered profile gates its
    /// rows by the profile's domain, as device execution does. Every step of
    /// the pipeline runs once per row. A two-dimensional pair requires every
    /// projection stage to lower, and every `push` and `pop` step to have a
    /// typed form and to restore only what the row saved. Preparation fails
    /// before execution when a grid is
    /// absent, when the route's time dependence is unknown and no epoch was
    /// supplied, or when the source and target CRSs differ in their number of
    /// ordinates. `options` admits requested first-party construction storage
    /// including declared retained inputs. The result owns its selection and
    /// contexts; creation facts exclude unknown opaque PROJ storage and do not
    /// attribute later execution to preparation. No device work is performed.
    pub fn prepare_host(
        &self,
        axis_order: AxisOrder,
        options: Option<crate::PreparationOptions>,
    ) -> Result<HostTransform> {
        let budget = Preparation::options(options)?;
        let mut host = budget.scoped(|| self.prepare_host_in(axis_order, &budget))?;
        host.preparation = budget.info(
            options.unwrap_or_default().retained_input_bytes,
            self.heap_bytes()?,
        );
        Ok(host)
    }

    pub(crate) fn prepare_host_in(
        &self,
        axis_order: AxisOrder,
        budget: &Preparation,
    ) -> Result<HostTransform> {
        let (time, definitions) = self.execution_inputs(axis_order, budget)?;
        let rectangle = super::rectangle::RectangleProof::new(
            self,
            axis_order,
            &definitions,
            Direction::Forward,
            budget,
        )?;
        let selected = budget.arc(SelectedHost {
            resolution: budget.cloned(self)?,
            axis_order,
            stages: parse_stages(definitions[0], budget)?,
        })?;
        let dimensions = self.source_ordinates.len();
        let resources = self
            .resource_directory
            .as_deref()
            .map(|path| ResourceDirectory::new_in(path, budget))
            .transpose()?;
        let context = ResolutionContext::new(resources.as_ref(), budget)?;
        let routes = budget.try_collect(definitions.iter().map(|definition| {
            host_stages(
                &context,
                definition,
                dimensions,
                self.transverse_mercator_default,
                budget,
            )
        }))?;
        let thread_limit = host_threads::thread_limit()?;
        let executor = RouteExecutor::new(
            context,
            &routes,
            self.pick_region(axis_order)
                .map(|region| budget.cloned(region))
                .transpose()?,
            self.row_choice
                .as_ref()
                .map(|choice| choice.ordered_in(axis_order, budget))
                .transpose()?,
            self.alternatives
                .as_ref()
                .map(|alternatives| alternatives.ordered_in(axis_order, budget))
                .transpose()?,
            budget,
        )?;
        let (executors, thread_limit) =
            budget.workers(executor, thread_limit, RouteExecutor::clone_for_worker)?;
        Ok(HostTransform {
            preparation: crate::PreparationInfo::default(),
            executors,
            time,
            thread_limit,
            dimensions,
            rectangle,
            selected: Some(selected),
            direction: Direction::Forward,
        })
    }
}

/// The host stages of `definition`, whose operations `context` creates.
/// PROJ runs the steps between domain checks and stack steps, each in the
/// units it has in the whole pipeline; the executor runs `push` and `pop`
/// steps, so that a saved ordinate crosses a domain check. A pipeline without
/// a projection stage is one PROJ stage. A three-dimensional pair runs as one
/// PROJ stage without domain checks, as PROJ alone, when its pipeline has no
/// typed form, when a projection stage does not lower, when a `pop` step
/// could restore an ordinate that the row did not save, or when PROJ treats
/// the coordinate around a stack step in a way that no [`StackUnits`]
/// reproduces; a two-dimensional pair fails instead.
fn host_stages(
    context: &ResolutionContext,
    definition: &str,
    dimensions: usize,
    transverse_mercator_default: TransverseMercatorAlgorithm,
    budget: &Preparation,
) -> Result<Vec<HostStage<String>>> {
    budget.scoped(|| {
    let unreadable = |error| {
        budget.error(
            Error::Unsupported,
            format_args!("the selected pipeline has no typed form: {error}"),
        )
    };
    let ungated = || budget.collect([HostStage::Proj(budget.string(definition)?)]);
    let stages = match parse_stages(definition, budget)? {
        Ok(stages) => stages,
        Err(error) if dimensions == 2 => return Err(unreadable(error)),
        Err(_) => return ungated(),
    };
    if !stages
        .iter()
        .any(|stage| matches!(stage.kind, OperationStageKind::Projection { .. }))
    {
        return ungated();
    }
    let mut host = Vec::new();
    let mut start = 0;
    let proj = |host: &mut Vec<_>, start: usize, end: usize| -> Result<()> {
        if start < end {
            let segment = pipeline_segment(definition, start..end, budget)?.map_err(unreadable)?;
            budget.push(host, HostStage::Proj(segment))?;
        }
        Ok(())
    };
    let mut open: [Vec<usize>; 4] = Default::default();
    let mut next_cell = 0;
    for stage in &stages {
        let refusal = match &stage.kind {
            OperationStageKind::Push { ordinates } | OperationStageKind::Pop { ordinates } => {
                let push = matches!(stage.kind, OperationStageKind::Push { .. }) != stage.inverse;
                let mut cells = [None; 4];
                let mut refusal = None;
                for slot in ordinates.iter().map(|ordinate| usize::from(ordinate - 1)) {
                    cells[slot] = if push {
                        budget.push(&mut open[slot], next_cell)?;
                        next_cell += 1;
                        Some(next_cell - 1)
                    } else {
                        open[slot].pop()
                    };
                    if cells[slot].is_none() {
                        refusal = Some(budget.error(
                            Error::Unsupported,
                            format_args!(
                                "stage {} restores an ordinate that the row did not save",
                                stage.index
                            ),
                        ));
                    }
                }
                proj(&mut host, start, stage.index)?;
                let segment = pipeline_segment(definition, stage.index..stage.index + 1, budget)?
                    .map_err(unreadable)?;
                let units = stack_units(context, &segment, budget)?;
                start = stage.index + 1;
                match units {
                    Some(units) => {
                        budget.push(&mut host, HostStage::Stack(StackStep {
                            push,
                            cells,
                            units,
                            preparation: ForwardPreparation::current(),
                        }))?;
                        refusal
                    }
                    None => Some(budget.error(Error::Unsupported, format_args!(
                        "PROJ treats the coordinate around stage {} in units that host execution does not reproduce", stage.index))),
                }
            }
            OperationStageKind::Untyped { reason, .. }
                if matches!(stage.method.as_str(), "push" | "pop") =>
            {
                Some(budget.error(
                    Error::Unsupported,
                    format_args!("stage {} has no typed form: {reason}", stage.index),
                ))
            }
            OperationStageKind::Projection { parameters } => {
                match projection_step(stage, parameters, transverse_mercator_default, budget) {
                    Ok(step) => {
                        let domain = HostDomain::new(&step.lowered)?;
                        proj(&mut host, start, stage.index)?;
                        budget.push(
                            &mut host,
                            HostStage::Projection {
                                operation: pipeline_segment(
                                    definition,
                                    stage.index..stage.index + 1,
                                    budget,
                                )?
                                .map_err(unreadable)?,
                                stage: stage.index,
                                domain: budget.boxed(domain)?,
                                direction: step.direction,
                                reverse_domain: None,
                            },
                        )?;
                        start = stage.index + 1;
                        None
                    }
                    Err(error) => Some(error),
                }
            }
            _ => None,
        };
        if let Some(error) = refusal {
            return if dimensions == 2 || matches!(error, Error::ResourceLimit(_)) {
                Err(error)
            } else {
                ungated()
            };
        }
    }
    proj(&mut host, start, stages.len())?;
    Ok(host)

        })
}

impl HostTransform {
    /// Creation facts; execution and other operations do not reattribute preparation.
    pub fn memory_info(&self) -> crate::PreparationInfo {
        self.preparation
    }

    /// Prepare the inverse of this exact selected 2D operation, retaining its
    /// original CRS, epoch, resources, axes and restrictions. The result owns
    /// independent PROJ executors and outlives this host and its resolution.
    /// Unsupported stages, per-row choices and unpreservable restrictions
    /// return `Unsupported` before execution. Calls sharing a host serialize.
    pub fn prepare_inverse(&self, options: Option<crate::PreparationOptions>) -> Result<Self> {
        let budget = Preparation::options(options)?;
        let mut inverse = budget.scoped_with(
            || self.prepare_inverse_in(&budget),
            |host| host.preparation_storage(false),
        )?;
        inverse.preparation = budget.info(
            options.unwrap_or_default().retained_input_bytes,
            self.heap_bytes()?,
        );
        inverse.preparation.external_retained_bytes = if budget.limited() {
            Some(self.selected.heap_bytes()?)
        } else {
            None
        };
        Ok(inverse)
    }

    pub(crate) fn shared_selection_bytes(&self) -> Result<usize> {
        self.selected.heap_bytes()
    }

    pub(crate) fn preparation_storage(&self, new_selection: bool) -> Result<usize> {
        let storage = self
            .executors
            .heap_bytes()?
            .checked_add(self.rectangle.heap_bytes()?)
            .ok_or_else(crate::proj::crs::preparation::exhausted)?;
        storage
            .checked_add(if new_selection {
                self.selected.heap_bytes()?
            } else {
                0
            })
            .ok_or_else(crate::proj::crs::preparation::exhausted)
    }

    pub(crate) fn prepare_inverse_in(&self, budget: &Preparation) -> Result<Self> {
        let unsupported = |reason: &str| {
            budget.error(
                Error::Unsupported,
                format_args!("missing capability: selected host inverse: {reason}"),
            )
        };
        let selected = self
            .selected
            .as_ref()
            .ok_or_else(|| unsupported("no retained selection"))?;
        if self.dimensions != 2 || selected.resolution.row_choice.is_some() {
            return Err(unsupported("requires one two-dimensional operation"));
        }
        if !selected.resolution.selected.grids.is_empty() {
            return Err(unsupported("resource-binding stages"));
        }
        let stages = selected
            .stages
            .as_ref()
            .map_err(|_| unsupported("untyped pipeline"))?;
        let mut reverse_domains = budget.vector(stages.len())?;
        reverse_domains.resize(stages.len(), None);
        for stage in stages {
            match &stage.kind {
                OperationStageKind::Noop => {}
                OperationStageKind::AxisSwap { order } if order.len() == 2 => {
                    axis_swap(stage, order, budget)?;
                }
                OperationStageKind::UnitConvert(units) => {
                    unit_conversion(stage, units, budget)?;
                }
                OperationStageKind::Projection { parameters } => {
                    let mut reverse = budget.cloned(stage)?;
                    reverse.inverse = !reverse.inverse;
                    let step = projection_step(
                        &reverse,
                        parameters,
                        selected.resolution.transverse_mercator_default,
                        budget,
                    )?;
                    if !matches!(
                        step.lowered.method,
                        crate::Method::Utm | crate::Method::WebMercator
                    ) || step.lowered.method == crate::Method::Utm && step.lowered.cuda.is_some()
                    {
                        return Err(unsupported("projection has no admitted reversible form"));
                    }
                    reverse_domains[stage.index] = Some(HostDomain::new(&step.lowered)?);
                }
                _ => return Err(unsupported("stage has no admitted reversible form")),
            }
        }
        let direction = if self.direction == Direction::Forward {
            Direction::Inverse
        } else {
            Direction::Forward
        };
        let definition = match selected.axis_order {
            AxisOrder::AlwaysXy => &selected.resolution.selected.always_xy_definition,
            AxisOrder::Native => &selected.resolution.selected.definition,
        };
        let rectangle = super::rectangle::RectangleProof::new(
            &selected.resolution,
            selected.axis_order,
            &[definition],
            direction,
            budget,
        )?;
        rectangle.require_program(budget)?;
        let mut executor = self.executors[0].clone_for_worker(budget)?;
        for route in &mut executor.routes {
            route.reverse();
            for stage in route {
                if let HostStage::Projection {
                    stage,
                    reverse_domain,
                    ..
                } = stage
                {
                    *reverse_domain = reverse_domains[*stage]
                        .map(|domain| budget.boxed(domain))
                        .transpose()?;
                }
            }
        }
        let (executors, thread_limit) =
            budget.workers(executor, self.thread_limit, RouteExecutor::clone_for_worker)?;
        Ok(Self {
            preparation: crate::PreparationInfo::default(),
            executors,
            time: self.time,
            thread_limit,
            dimensions: self.dimensions,
            rectangle,
            selected: Some(Arc::clone(selected)),
            direction,
        })
    }

    /// Certify a closed rectangle `[min_first, min_second, max_first, max_second]`
    /// in this executor's input axes and units. Success proves mathematical
    /// definition and continuity through the selected operation in one permitted chart; it
    /// returns no envelope. Point and line rectangles are included. Malformed
    /// bounds or a three-dimensional executor return `InvalidArgument`;
    /// unproved domains return `Unsupported`. This synchronous metadata query
    /// selects no operation, transforms no rows and makes no CUDA calls.
    /// Retained implementation and selection restrictions apply. Numerical
    /// accuracy and row failures remain separate contracts: callers must
    /// check every required coordinate row even after a successful proof.
    pub fn certify_rectangle(&self, bounds: [f64; 4]) -> Result<()> {
        self.rectangle
            .certify(self.dimensions, self.executors[0].region.as_ref(), bounds)
    }

    pub(crate) fn host_working_bytes(&self, rows: usize) -> Result<usize> {
        use crate::proj::crs::preparation::{add, product};
        let workers = host_threads::maximum_workers(rows, self.thread_limit);
        let additional = workers.saturating_sub(self.executors.len());
        let copies = product(
            additional,
            add(
                std::mem::size_of::<RouteExecutor>(),
                self.executors[0].clone_bytes()?,
            )?,
        )?;
        let replacement = if workers > self.executors.capacity() {
            product(workers, std::mem::size_of::<RouteExecutor>())?
        } else {
            0
        };
        let parts = if workers > 1 {
            product(workers, std::mem::size_of::<RouteRows<'_>>())?
        } else {
            0
        };
        // Each split replaces one descriptor pair by two. A new pair can
        // overlap the old pair while the existing Vecs are consumed.
        let descriptors = product(
            product(if workers > 1 { workers + 1 } else { 1 }, self.dimensions)?,
            add(
                std::mem::size_of::<Buffer<'_>>(),
                std::mem::size_of::<BufferMut<'_>>(),
            )?,
        )?;
        let block_records = if rows == 0 {
            0
        } else {
            product(
                workers,
                add(
                    std::mem::size_of::<[[f64; 4]; BLOCK_ROWS]>(),
                    add(
                        std::mem::size_of::<[RowState; BLOCK_ROWS]>(),
                        std::mem::size_of::<[usize; BLOCK_ROWS]>(),
                    )?,
                )?,
            )?
        };
        add(
            add(add(add(copies, replacement)?, parts)?, descriptors)?,
            block_records,
        )
    }

    /// 2 when rows carry x and y, 3 when they also carry a height.
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    /// Transform rows of `dimensions()` ordinates. Two-ordinate rows enter the
    /// operation with a height of 0, as in PROJ.
    ///
    /// Every row receives a status. Null and failed rows receive quiet NaN in
    /// every output ordinate. `failures` receives the cause of each failed
    /// non-null row.
    #[allow(clippy::too_many_arguments)]
    pub fn transform(
        &mut self,
        input: Vec<Buffer<'_>>,
        output: Vec<BufferMut<'_>>,
        validity: Option<Validity<'_>>,
        mut output_validity: Option<ValidityMut<'_>>,
        status: &mut [RowStatus],
        failures: Option<&mut [Option<RowFailure>]>,
    ) -> Result<()> {
        let count = status.len();
        if input.len() != self.dimensions || output.len() != self.dimensions {
            return Err(Error::InvalidArgument(format!(
                "rows of this transform have {} ordinates",
                self.dimensions
            )));
        }
        if input.iter().any(|buffer| buffer.len() != count)
            || output.iter().any(|buffer| buffer.len() != count)
            || failures
                .as_ref()
                .is_some_and(|causes| causes.len() != count)
        {
            return Err(Error::InvalidArgument(
                "all coordinate, status, and failure counts must match".into(),
            ));
        }
        let reservation = host_threads::reserve_helpers(count, self.thread_limit);
        let workers = 1 + reservation.helpers();
        let additional = workers.saturating_sub(self.executors.len());
        if additional != 0 {
            let budget = &Preparation::new(None, 0)?;
            let mut copies = Vec::new();
            copies
                .try_reserve_exact(additional)
                .map_err(|_| crate::proj::crs::preparation::exhausted())?;
            for _ in 0..additional {
                copies.push(self.executors[0].clone_for_worker(budget)?);
            }
            self.executors
                .try_reserve_exact(workers - self.executors.len())
                .map_err(|_| crate::proj::crs::preparation::exhausted())?;
            self.executors.append(&mut copies);
        }
        let rows = RouteRows {
            input,
            output,
            validity,
            status: &mut *status,
            failures,
        };
        let time = self.time;
        let direction = self.direction;
        host_threads::run_parts(
            &mut self.executors[..1 + reservation.helpers()],
            rows,
            |executor, rows| executor.transform_rows(time, direction, rows),
        )?;
        if let Some(bits) = output_validity.as_mut() {
            for (row, row_status) in status.iter().enumerate() {
                bits.set(row, *row_status != RowStatus::NullInput);
            }
        }
        Ok(())
    }
}

/// Rows run in blocks of this many, one stage at a time over the block, so
/// that consecutive PROJ calls do not depend on each other.
const BLOCK_ROWS: usize = 64;

#[derive(Clone, Copy)]
enum RowState {
    Running,
    Null,
    Failed(RowFailure),
}

impl RouteExecutor {
    fn transform_rows(&mut self, time: f64, direction: Direction, rows: RouteRows<'_>) {
        let RouteRows {
            input,
            mut output,
            validity,
            status,
            mut failures,
        } = rows;
        let mut points = [[0.0; 4]; BLOCK_ROWS];
        let mut states = [RowState::Null; BLOCK_ROWS];
        let mut routes = [0usize; BLOCK_ROWS];
        let cells = self.saved.len() / BLOCK_ROWS;
        for first in (0..status.len()).step_by(BLOCK_ROWS) {
            let block = first..status.len().min(first + BLOCK_ROWS);
            for (slot, row) in block.clone().enumerate() {
                states[slot] = if !validity.as_ref().is_none_or(|bits| bits.get(row)) {
                    RowState::Null
                } else {
                    let [x, y, z] = [0, 1, 2].map(|axis| {
                        input
                            .get(axis)
                            .map_or(0.0, |buffer| unsafe { buffer.get(row) })
                    });
                    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                        RowState::Failed(RowFailure::InvalidInput)
                    } else if direction == Direction::Forward
                        && self
                            .region
                            .as_ref()
                            .is_some_and(|region| !region.contains(x, y))
                    {
                        RowState::Failed(RowFailure::OutsideImplementationLimits)
                    } else if let Some(route) = self
                        .choice
                        .as_ref()
                        .map_or(Some(0), |choice| choice.choose(x, y))
                    {
                        routes[slot] = route;
                        points[slot] = [x, y, z, time];
                        RowState::Running
                    } else {
                        RowState::Failed(RowFailure::OutsideImplementationLimits)
                    }
                };
            }
            for (route, stage) in self
                .routes
                .iter()
                .enumerate()
                .flat_map(|(route, stages)| stages.iter().map(move |stage| (route, stage)))
            {
                for slot in 0..block.len() {
                    if let (RowState::Running, true) = (states[slot], routes[slot] == route) {
                        if let Err(failure) = apply(
                            &self.context,
                            stage,
                            direction,
                            &mut points[slot],
                            &mut self.saved,
                            slot * cells..(slot + 1) * cells,
                        ) {
                            states[slot] = RowState::Failed(failure);
                        }
                    }
                }
            }
            for (slot, row) in block.enumerate() {
                let state = match states[slot] {
                    RowState::Running => match finite(points[slot]) {
                        Ok(_)
                            if direction == Direction::Inverse
                                && self.region.as_ref().is_some_and(|region| {
                                    !region.contains(points[slot][0], points[slot][1])
                                }) =>
                        {
                            RowState::Failed(RowFailure::OutsideImplementationLimits)
                        }
                        Ok(_) => RowState::Running,
                        Err(failure) => RowState::Failed(failure),
                    },
                    state => state,
                };
                let (values, row_status, failure) = match state {
                    RowState::Running => {
                        let [x, y, z, _] = points[slot];
                        ([x, y, z], RowStatus::Ok, None)
                    }
                    RowState::Null => ([f64::NAN; 3], RowStatus::NullInput, None),
                    RowState::Failed(failure)
                        if failures.is_some()
                            && direction == Direction::Forward
                            && failure.rejected_by_proj() =>
                    {
                        let [x, y, z] = [0, 1, 2].map(|axis| {
                            input
                                .get(axis)
                                .map_or(0.0, |buffer| unsafe { buffer.get(row) })
                        });
                        let cause = self.retried(
                            [x, y, z, time],
                            routes[slot],
                            failure,
                            slot * cells..(slot + 1) * cells,
                        );
                        ([f64::NAN; 3], failure.status(), Some(cause))
                    }
                    RowState::Failed(failure) => ([f64::NAN; 3], failure.status(), Some(failure)),
                };
                for (buffer, value) in output.iter_mut().zip(values) {
                    unsafe { buffer.set(row, value) };
                }
                status[row] = row_status;
                if let Some(causes) = failures.as_deref_mut() {
                    causes[row] = failure;
                }
            }
        }
    }
}

impl RouteExecutor {
    /// The cause of a forward row that route `first` rejected with PROJ's own
    /// rejection `cause`, after PROJ's retry: `cause`, or the last resort's
    /// rejection, when every operation the retry runs is prepared and rejects
    /// the row too; `OutsideImplementationLimits` when one is not prepared,
    /// transforms the row or fails it otherwise. A row that no entry of the
    /// retry list holds ran PROJ's last resort, which PROJ does not retry, and
    /// keeps `cause`; so does a route without a list. The CUDA route applies
    /// the same rule. `cells` are the row's saved-value cells.
    fn retried(
        &mut self,
        point: [f64; 4],
        first: usize,
        cause: RowFailure,
        cells: std::ops::Range<usize>,
    ) -> RowFailure {
        let limits = RowFailure::OutsideImplementationLimits;
        let Some(table) = self.retry.clone() else {
            return cause;
        };
        if table.best(point[0], point[1], &[]).is_none() {
            return cause;
        }
        let mut tried = vec![(first, cause)];
        for _ in 0..2 {
            let excluded: Vec<usize> = tried.iter().map(|(slot, _)| *slot).collect();
            let Some(entry) = table.best(point[0], point[1], &excluded) else {
                break;
            };
            let Some(slot) = entry.candidate else {
                return limits;
            };
            match self.rejection(slot, point, cells.clone()) {
                Some(rejection) => tried.push((slot, rejection)),
                None => return limits,
            }
        }
        let Some(last) = table.fallback else {
            return limits;
        };
        match tried.iter().find(|(slot, _)| *slot == last) {
            Some((_, rejection)) => *rejection,
            None => self.rejection(last, point, cells).unwrap_or(limits),
        }
    }

    /// The rejection with which route `slot` fails the row when it is PROJ's
    /// own; `None` when the route transforms the row, fails it otherwise, or
    /// is not prepared.
    fn rejection(
        &mut self,
        slot: usize,
        mut point: [f64; 4],
        cells: std::ops::Range<usize>,
    ) -> Option<RowFailure> {
        let Self {
            routes,
            context,
            saved,
            ..
        } = self;
        for stage in routes.get(slot)? {
            if let Err(failure) = apply(
                context,
                stage,
                Direction::Forward,
                &mut point,
                saved,
                cells.clone(),
            ) {
                return failure.rejected_by_proj().then_some(failure);
            }
        }
        None
    }
}

/// Run one stage on one row, with PROJ operations of `context`. `saved[row]`
/// holds the row's saved-value cells.
fn apply(
    context: &ResolutionContext,
    stage: &HostStage<PjObject>,
    direction: Direction,
    point: &mut [f64; 4],
    saved: &mut [f64],
    row: std::ops::Range<usize>,
) -> std::result::Result<(), RowFailure> {
    match stage {
        HostStage::Proj(operation) => {
            *point = proj_outcome(context.transform(operation, direction, *point))?;
        }
        HostStage::Stack(step) => {
            stack_step(*step, point, &mut saved[row])?;
        }
        HostStage::Projection {
            operation,
            domain,
            direction: original,
            reverse_domain,
            ..
        } => {
            if direction == Direction::Forward {
                projection_input(**domain, *original, *point)?;
                *point = proj_outcome(context.transform(operation, direction, *point))?;
                if *original == Direction::Inverse {
                    projection_output(**domain, *point)?;
                }
            } else {
                let reverse = reverse_domain
                    .as_deref()
                    .copied()
                    .expect("inverse preparation validates projection domains");
                let effective = if *original == Direction::Forward {
                    Direction::Inverse
                } else {
                    Direction::Forward
                };
                if *original == Direction::Inverse {
                    projection_output(**domain, *point)?;
                }
                projection_input(reverse, effective, *point)?;
                *point = proj_outcome(context.transform(operation, direction, *point))?;
                if effective == Direction::Inverse {
                    projection_output(reverse, *point)?;
                }
                projection_input(**domain, *original, *point)?;
            }
        }
    }
    Ok(())
}

fn projection_input(
    domain: HostDomain,
    direction: Direction,
    point: [f64; 4],
) -> std::result::Result<(), RowFailure> {
    let [x, y, ..] = finite(point)?;
    let rejection = if direction == Direction::Inverse {
        domain.input_rejection(direction, x, y)
    } else {
        let (longitude, latitude) =
            domain.snap_derived_geographic((x / DEGREES_TO_RADIANS, y / DEGREES_TO_RADIANS));
        domain.input_rejection(direction, longitude, latitude)
    };
    rejection.map_or(Ok(()), Err)
}

fn projection_output(domain: HostDomain, point: [f64; 4]) -> std::result::Result<(), RowFailure> {
    let [x, y, ..] = finite(point)?;
    let (longitude, latitude) =
        domain.snap_geographic((x / DEGREES_TO_RADIANS, y / DEGREES_TO_RADIANS));
    if domain.geographic_contains(longitude, latitude) {
        Ok(())
    } else {
        Err(RowFailure::OutsideImplementationLimits)
    }
}

/// The outcome of one PROJ call: its coordinate, or the failure that its
/// error code or HUGE_VAL output means.
fn proj_outcome(
    outcome: std::result::Result<[f64; 4], i32>,
) -> std::result::Result<[f64; 4], RowFailure> {
    match outcome {
        // A PROJ pipeline stops at a step that returns HUGE_VAL, so the
        // stages after this one do not run either.
        Ok(value) if value[0] == f64::INFINITY => Err(RowFailure::Numerical { proj_error: 0 }),
        Ok(value) => Ok(value),
        Err(code) => Err(proj_failure(code)),
    }
}

fn proj_failure(code: i32) -> RowFailure {
    match code {
        PROJ_ERR_COORD_TRANSFM_INVALID_COORD | PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN => {
            RowFailure::OutsideOperationDomain
        }
        PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID => RowFailure::OutsideGrid,
        PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA => RowFailure::GridNodata,
        code => RowFailure::Numerical { proj_error: code },
    }
}

/// Run a `push` or `pop` step as PROJ's pipeline runs it, in the step's
/// units. PROJ's string parser turns an inverse `push` into a `pop` and an
/// inverse `pop` into a `push`, so every stack step runs forward.
fn stack_step(
    step: StackStep,
    point: &mut [f64; 4],
    saved: &mut [f64],
) -> std::result::Result<(), RowFailure> {
    if step.units == StackUnits::Radians {
        step.preparation.radians(point)?;
    } else if point[..3].contains(&f64::INFINITY) {
        return Err(RowFailure::Numerical { proj_error: 0 });
    }
    for (slot, cell) in step.cells.into_iter().enumerate() {
        if let Some(cell) = cell {
            if step.push {
                saved[cell] = point[slot];
            } else {
                point[slot] = saved[cell];
            }
        }
    }
    // PROJ finalizes an ordinate as `1 * (value + 0)`, which turns -0 into +0.
    let finalized = match step.units {
        StackUnits::Unchanged => 0..0,
        StackUnits::Radians => 2..3,
        StackUnits::Projected => 0..3,
    };
    for ordinate in &mut point[finalized] {
        *ordinate += 0.0;
    }
    Ok(())
}

/// The [`StackUnits`] with which [`stack_step`] reproduces PROJ on probe
/// coordinates, or `None` when not exactly one does. `segment` is the
/// pipeline that runs only the step, in its units in the whole pipeline. Run
/// alone, the step saves to a stack that nothing reads or restores from an
/// empty one, so it leaves the coordinate to its preparation and
/// finalization, as a step with no cells does.
fn stack_units(
    context: &ResolutionContext,
    segment: &str,
    budget: &Preparation,
) -> Result<Option<StackUnits>> {
    const PROBES: [[f64; 4]; 6] = [
        [-0.0, -0.0, -0.0, 0.0],
        [0.5, 0.25, 3.0, 0.0],
        [11.0, 0.25, 3.0, 0.0],
        [0.5, 2.0, 3.0, 0.0],
        [4.0, FRAC_PI_2 + 5e-13, -0.0, 0.0],
        [0.5, 0.25, f64::INFINITY, 0.0],
    ];
    let operation = context.create_operation(segment, budget)?;
    let bits = |outcome: std::result::Result<[f64; 4], RowFailure>| {
        outcome.map(|point| point.map(f64::to_bits))
    };
    let proj: Vec<_> = PROBES
        .iter()
        .map(|probe| {
            bits(proj_outcome(context.transform(
                &operation,
                Direction::Forward,
                *probe,
            )))
        })
        .collect();
    let matching: Vec<StackUnits> = [
        StackUnits::Unchanged,
        StackUnits::Radians,
        StackUnits::Projected,
    ]
    .into_iter()
    .filter(|&units| {
        let step = StackStep {
            push: true,
            cells: [None; 4],
            units,
            preparation: ForwardPreparation::current(),
        };
        PROBES.iter().zip(&proj).all(|(probe, proj)| {
            let mut point = *probe;
            let host = stack_step(step, &mut point, &mut []).map(|()| point);
            bits(host) == *proj
        })
    })
    .collect();
    Ok(match matching[..] {
        [units] => Some(units),
        _ => None,
    })
}

/// A coordinate whose x, y, and z are finite, as a domain check and the row
/// output require.
fn finite(point: [f64; 4]) -> std::result::Result<[f64; 4], RowFailure> {
    if point[..3].iter().all(|ordinate| ordinate.is_finite()) {
        Ok(point)
    } else {
        Err(RowFailure::Numerical { proj_error: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{resolve, AreaOfInterest, EpochChoice, ResolutionRequest};
    use super::*;
    use crate::test_allocations::allocations;
    use crate::test_directory::TemporaryDirectory;
    use crate::test_grid::{GeographicGrid, NODATA};
    use std::fs;

    fn undulation(longitude: f64, latitude: f64) -> f64 {
        10.0 + 0.5 * longitude + 0.25 * latitude
    }

    const EGM96_GRID: GeographicGrid = GeographicGrid {
        west: -2.0,
        north: 2.0,
        step: 1.0,
        columns: 5,
        rows: 5,
    };

    #[test]
    fn inverse_retains_complete_input_metadata_and_executed_direction() {
        let directory = TemporaryDirectory::new("inverse-metadata");
        let resources = ResourceDirectory::new(directory.path()).unwrap();
        let mut resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:4326",
            target: "EPSG:32631",
            area_of_interest: Some(AreaOfInterest::new(1.0, 40.0, 5.0, 50.0).unwrap()),
            resources: Some(&resources),
            pin: None,
            epoch: Some(EpochChoice::Supplied {
                decimal_year: 2020.25,
            }),
        })
        .unwrap();
        let expected = serde_json::to_value(&resolution).unwrap();
        let host = resolution.prepare_host(AxisOrder::Native, None).unwrap();
        resolution.selected.definition = "+proj=unavailable".into();
        resolution.source_crs.projjson = serde_json::Value::Null;
        let inverse = host.prepare_inverse(None).unwrap();
        drop(host);
        drop(resolution);
        let selected = inverse.selected.as_ref().unwrap();
        assert_eq!(
            serde_json::to_value(&selected.resolution).unwrap(),
            expected
        );
        assert_eq!(selected.axis_order, AxisOrder::Native);
        assert_eq!(inverse.direction, Direction::Inverse);
        assert_eq!(inverse.time, 2020.25);
        let forward = inverse.prepare_inverse(None).unwrap();
        assert_eq!(forward.direction, Direction::Forward);
        assert_eq!(
            serde_json::to_value(&forward.selected.as_ref().unwrap().resolution).unwrap(),
            expected
        );
    }

    /// The EGM96 route alone: without PROJ's alternatives, whose retry would
    /// classify the grid's failures as implementation limits
    /// (`retried_grid_failures_are_implementation_limits`).
    fn egm96_resolution(directory: &TemporaryDirectory) -> Resolution {
        Resolution {
            alternatives: None,
            ..egm96_alternatives(directory)
        }
    }

    fn egm96_alternatives(directory: &TemporaryDirectory) -> Resolution {
        let resources = ResourceDirectory::new(directory.path()).unwrap();
        resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:4326+5773",
            target: "EPSG:4979",
            area_of_interest: None,
            resources: Some(&resources),
            pin: None,
            epoch: None,
        })
        .unwrap()
    }

    struct Rows {
        values: [Vec<f64>; 3],
        status: Vec<RowStatus>,
        validity: Vec<bool>,
        failures: Vec<Option<RowFailure>>,
    }

    fn run(transform: &mut HostTransform, rows: &[[f64; 3]], present: &[bool]) -> Rows {
        let count = rows.len();
        let input: [Vec<f64>; 3] = [0, 1, 2].map(|axis| rows.iter().map(|row| row[axis]).collect());
        let mut bits = vec![0u8; count.div_ceil(8)];
        for (row, valid) in present.iter().enumerate() {
            if *valid {
                bits[row / 8] |= 1 << (row % 8);
            }
        }
        let mut output_bits = vec![0u8; count.div_ceil(8)];
        let mut values = [vec![0.0; count], vec![0.0; count], vec![0.0; count]];
        let mut status = vec![RowStatus::Ok; count];
        let mut failures = vec![None; count];
        {
            let [x, y, z] = &mut values;
            transform
                .transform(
                    input.iter().map(|axis| Buffer::contiguous(axis)).collect(),
                    vec![
                        BufferMut::contiguous(x),
                        BufferMut::contiguous(y),
                        BufferMut::contiguous(z),
                    ],
                    Some(Validity::new(&bits, 0, count).unwrap()),
                    Some(ValidityMut::new(&mut output_bits, 0, count).unwrap()),
                    &mut status,
                    Some(&mut failures),
                )
                .unwrap();
        }
        Rows {
            values,
            status,
            validity: (0..count)
                .map(|row| output_bits[row / 8] & (1 << (row % 8)) != 0)
                .collect(),
            failures,
        }
    }

    /// PROJ's list for EGM96 heights holds operations that cugeo-proj does
    /// not prepare, which PROJ's retry runs on a row outside the selected
    /// grid: that row's cause is an implementation limit, its status
    /// unchanged; with the alternatives removed it is the grid's own cause.
    #[test]
    fn retried_grid_failures_are_implementation_limits() {
        let directory = TemporaryDirectory::new("host-egm96-retry");
        EGM96_GRID.write(
            &directory.path().join("us_nga_egm96_15.tif"),
            |longitude, latitude| undulation(longitude, latitude) as f32,
        );
        let resolution = egm96_alternatives(&directory);
        assert!(resolution.alternatives.is_some());
        // docs/operations.md: host preparation admits owned retry storage
        // while reporting opaque PROJ storage separately.
        assert!(matches!(
            resolution.prepare_host(
                AxisOrder::AlwaysXy,
                Some(crate::PreparationOptions {
                    memory_budget_bytes: Some(1),
                    retained_input_bytes: 0,
                })
            ),
            Err(Error::ResourceLimit(_))
        ));
        let capacity = 8 << 20;
        let mut transform = resolution
            .prepare_host(
                AxisOrder::AlwaysXy,
                Some(crate::PreparationOptions {
                    memory_budget_bytes: Some(capacity),
                    retained_input_bytes: 0,
                }),
            )
            .unwrap();
        let facts = transform.memory_info();
        assert!(facts
            .requested_retained_bytes
            .is_some_and(|bytes| bytes > 0));
        assert!(facts
            .requested_peak_bytes
            .is_some_and(|bytes| bytes <= capacity));
        assert_eq!(facts.opaque_proj_bytes, None);
        let rows = [[0.5, 1.25, 100.0], [5.0, 0.0, 0.0]];
        let present = [true, true];
        let retried = run(&mut transform, &rows, &present);
        let alone = run(
            &mut egm96_resolution(&directory)
                .prepare_host(AxisOrder::AlwaysXy, None)
                .unwrap(),
            &rows,
            &present,
        );
        assert_eq!(retried.status, [RowStatus::Ok, RowStatus::OutOfDomain]);
        assert_eq!(retried.values[0][0], rows[0][0]);
        assert_eq!(retried.values[1][0], rows[0][1]);
        assert!(
            (retried.values[2][0] - (rows[0][2] + undulation(rows[0][0], rows[0][1]))).abs()
                <= 1e-9
        );
        assert_eq!(retried.status, alone.status);
        assert_eq!(
            retried.failures,
            [None, Some(RowFailure::OutsideImplementationLimits)]
        );
        assert_eq!(alone.failures, [None, Some(RowFailure::OutsideGrid)]);
    }

    #[test]
    fn geoid_route_adds_the_interpolated_undulation() {
        let directory = TemporaryDirectory::new("host-egm96");
        EGM96_GRID.write(
            &directory.path().join("us_nga_egm96_15.tif"),
            |longitude, latitude| undulation(longitude, latitude) as f32,
        );
        let resolution = egm96_resolution(&directory);
        let mut transform = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
        let rows = run(
            &mut transform,
            &[
                [0.5, 1.25, 100.0],
                [-1.75, -0.5, -20.0],
                [0.0, 0.0, 0.0],
                [f64::NAN, 0.0, 0.0],
                [0.0, 0.0, f64::INFINITY],
                [5.0, 0.0, 0.0],
            ],
            &[true, true, false, true, true, true],
        );
        for (row, (longitude, latitude, height)) in [(0.5, 1.25, 100.0), (-1.75, -0.5, -20.0)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(rows.status[row], RowStatus::Ok);
            assert_eq!(rows.values[0][row], longitude);
            assert_eq!(rows.values[1][row], latitude);
            let expected = height + undulation(longitude, latitude);
            assert!(
                (rows.values[2][row] - expected).abs() <= 1e-9,
                "row {row}: {} != {expected}",
                rows.values[2][row]
            );
        }
        assert_eq!(
            rows.status[2..],
            [
                RowStatus::NullInput,
                RowStatus::InvalidInput,
                RowStatus::InvalidInput,
                RowStatus::OutOfDomain
            ]
        );
        assert_eq!(rows.validity, [true, true, false, true, true, true]);
        assert_eq!(
            rows.failures,
            [
                None,
                None,
                None,
                Some(RowFailure::InvalidInput),
                Some(RowFailure::InvalidInput),
                Some(RowFailure::OutsideGrid)
            ]
        );
        for row in 2..6 {
            for axis in 0..3 {
                assert!(rows.values[axis][row].is_nan());
            }
        }
    }

    #[test]
    fn multithreaded_route_rows_match_one_thread_bit_for_bit() {
        let _budget = host_threads::WHOLE_BUDGET.lock().unwrap();
        let directory = TemporaryDirectory::new("host-threads");
        EGM96_GRID.write(
            &directory.path().join("us_nga_egm96_15.tif"),
            |longitude, latitude| {
                if longitude >= 1.0 && latitude <= -1.0 {
                    NODATA
                } else {
                    undulation(longitude, latitude) as f32
                }
            },
        );
        let resolution = egm96_resolution(&directory);
        let count = 5 * host_threads::MINIMUM_ROWS_PER_THREAD + 3;
        let rows: Vec<[f64; 3]> = (0..count)
            .map(|row| {
                let longitude = -3.0 + 6.0 * row as f64 / count as f64;
                let latitude = -3.0 + 6.0 * ((row * 7919) % count) as f64 / count as f64;
                if row % 89 == 0 {
                    [f64::NAN, latitude, 0.0]
                } else {
                    [longitude, latitude, 10.0]
                }
            })
            .collect();
        let present: Vec<bool> = (0..count).map(|row| row % 101 != 7).collect();
        let mut serial = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
        serial.thread_limit = 1;
        let expected = run(&mut serial, &rows, &present);
        assert_eq!(serial.executors.len(), 1);
        let mut threaded = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
        threaded.thread_limit = 4;
        let actual = run(&mut threaded, &rows, &present);
        assert_eq!(threaded.executors.len(), 4);
        for axis in 0..3 {
            let bits = |values: &[f64]| {
                values
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                bits(&actual.values[axis]),
                bits(&expected.values[axis]),
                "axis {axis}"
            );
        }
        assert_eq!(actual.status, expected.status);
        assert_eq!(actual.validity, expected.validity);
        assert_eq!(actual.failures, expected.failures);
        for failure in [
            None,
            Some(RowFailure::InvalidInput),
            Some(RowFailure::OutsideGrid),
            Some(RowFailure::GridNodata),
        ] {
            assert!(expected.failures.contains(&failure), "{failure:?}");
        }
        assert!(expected.status.contains(&RowStatus::NullInput));
    }

    #[test]
    fn nodata_nodes_are_excluded_and_an_all_nodata_cell_fails() {
        let directory = TemporaryDirectory::new("host-nodata");
        EGM96_GRID.write(
            &directory.path().join("us_nga_egm96_15.tif"),
            |longitude, latitude| {
                if longitude >= 1.0 && latitude <= -1.0 {
                    NODATA
                } else {
                    undulation(longitude, latitude) as f32
                }
            },
        );
        let mut transform = egm96_resolution(&directory)
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap();
        let rows = run(
            &mut transform,
            &[[1.5, -1.5, 0.0], [0.5, -1.5, 0.0], [-1.5, 1.5, 0.0]],
            &[true, true, true],
        );
        assert_eq!(rows.status[0], RowStatus::OutOfDomain);
        assert_eq!(rows.failures[0], Some(RowFailure::GridNodata));
        assert_eq!(rows.status[1], RowStatus::Ok);
        let remaining = (undulation(0.0, -1.0) + undulation(0.0, -2.0)) / 2.0;
        assert!(
            (rows.values[2][1] - remaining).abs() <= 1e-9,
            "{}",
            rows.values[2][1]
        );
        assert_eq!(rows.status[2], RowStatus::Ok);
    }

    #[test]
    fn native_axis_order_uses_the_declared_order() {
        let directory = TemporaryDirectory::new("host-native");
        EGM96_GRID.write(
            &directory.path().join("us_nga_egm96_15.tif"),
            |longitude, latitude| undulation(longitude, latitude) as f32,
        );
        let mut transform = egm96_resolution(&directory)
            .prepare_host(AxisOrder::Native, None)
            .unwrap();
        let rows = run(&mut transform, &[[1.25, 0.5, 100.0]], &[true]);
        assert_eq!(rows.status, [RowStatus::Ok]);
        assert_eq!((rows.values[0][0], rows.values[1][0]), (1.25, 0.5));
        assert!((rows.values[2][0] - (100.0 + undulation(0.5, 1.25))).abs() <= 1e-9);
    }

    #[test]
    fn grids_prepare_against_their_recorded_digests() {
        let directory = TemporaryDirectory::new("host-prepare");
        let grid = directory.path().join("us_nga_egm96_15.tif");
        EGM96_GRID.write(&grid, |longitude, latitude| {
            undulation(longitude, latitude) as f32
        });
        let resolution = egm96_resolution(&directory);
        let mut transform = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
        let rows = run(&mut transform, &[[0.5, 1.25, 0.0]], &[true]);
        assert_eq!(rows.status[0], RowStatus::Ok);
        let record = resolution.record().unwrap();
        let prepared = resolution.prepare_grids(Some(&record.grids)).unwrap();
        assert_eq!(prepared.len(), 1);
        assert_eq!(prepared[0].name, "us_nga_egm96_15.tif");
        assert_eq!(prepared[0].grid.sha256, record.grids[0].sha256);
        assert_eq!(prepared[0].sample_bytes, 5 * 5 * 4);
        assert_eq!(
            prepared[0].grid.kind,
            Some(crate::GridKind::VerticalOffsetGeographicToVertical)
        );
        assert_eq!(prepared[0].grid.subgrids[0].nodata, Some(NODATA));

        EGM96_GRID.write(&grid, |_, _| 1.0);
        let error = resolution.prepare_grids(Some(&record.grids)).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
        let error = error.to_string();
        assert!(error.contains("the record requires"), "{error}");
    }

    #[test]
    fn a_grid_deleted_after_resolution_is_a_missing_resource() {
        let directory = TemporaryDirectory::new("host-deleted");
        let grid = directory.path().join("us_nga_egm96_15.tif");
        EGM96_GRID.write(&grid, |_, _| 0.0);
        let resolution = egm96_resolution(&directory);
        let record = resolution.record().unwrap();
        fs::remove_file(&grid).unwrap();
        let error = resolution.record().unwrap_err();
        assert!(matches!(error, Error::MissingResource(_)), "{error:?}");
        assert!(error.to_string().contains("us_nga_egm96_15.tif"), "{error}");
        let error = resolution.prepare_grids(Some(&record.grids)).unwrap_err();
        assert!(matches!(error, Error::MissingResource(_)), "{error:?}");
    }

    #[test]
    fn removed_grid_fails_before_execution() {
        let directory = TemporaryDirectory::new("host-removed");
        let grid = directory.path().join("us_nga_egm96_15.tif");
        EGM96_GRID.write(&grid, |_, _| 0.0);
        let resolution = egm96_resolution(&directory);
        fs::remove_file(&grid).unwrap();
        let error = resolution
            .prepare_host(AxisOrder::AlwaysXy, None)
            .err()
            .unwrap();
        assert!(matches!(error, Error::MissingResource(_)), "{error:?}");
        let error = error.to_string();
        assert!(error.contains("us_nga_egm96_15.tif"), "{error}");
    }

    #[test]
    fn pairs_of_different_ordinate_counts_are_rejected() {
        let resolution = resolve(&ResolutionRequest {
            preparation: None,
            source: "EPSG:4979",
            target: "EPSG:4326",
            area_of_interest: None,
            resources: None,
            pin: None,
            epoch: None,
        })
        .unwrap();
        let error = resolution
            .prepare_host(AxisOrder::AlwaysXy, None)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("the same number of ordinates"), "{error}");
    }

    #[test]
    fn regional_route_evaluates_the_frame_stage_at_the_batch_epoch() {
        let directory = TemporaryDirectory::new("host-regional");
        let grid = GeographicGrid {
            west: -82.0,
            north: 28.0,
            step: 0.5,
            columns: 5,
            rows: 5,
        };
        grid.write(&directory.path().join("us_noaa_g2018u0.tif"), |_, _| -25.0);
        let resources = ResourceDirectory::new(directory.path()).unwrap();
        let resolve_at = |epoch| {
            resolve(&ResolutionRequest {
                preparation: None,
                source: "EPSG:6318+5703",
                target: "EPSG:9754",
                area_of_interest: Some(AreaOfInterest::new(-81.0, 26.0, -80.0, 27.0).unwrap()),
                resources: Some(&resources),
                pin: None,
                epoch: Some(epoch),
            })
            .unwrap()
        };
        let point = [-80.25, 26.25, 10.0];
        let mut outputs = Vec::new();
        for epoch in [
            EpochChoice::Supplied {
                decimal_year: 2006.0429245276637,
            },
            EpochChoice::Supplied {
                decimal_year: 2010.0,
            },
            EpochChoice::ReferenceEpoch,
        ] {
            let mut transform = resolve_at(epoch)
                .prepare_host(AxisOrder::AlwaysXy, None)
                .unwrap();
            let rows = run(&mut transform, &[point], &[true]);
            assert_eq!(rows.status, [RowStatus::Ok]);
            outputs.push([rows.values[0][0], rows.values[1][0], rows.values[2][0]]);
        }
        assert_eq!(outputs[1], outputs[2]);
        let degrees_to_metres = 111_000.0;
        let east =
            (outputs[0][0] - outputs[1][0]) * degrees_to_metres * 26.25f64.to_radians().cos();
        let north = (outputs[0][1] - outputs[1][1]) * degrees_to_metres;
        let horizontal = east.hypot(north);
        assert!((0.03..0.08).contains(&horizontal), "{horizontal}");
    }

    fn stages_of(definition: &str, dimensions: usize) -> Result<Vec<HostStage<String>>> {
        let budget = &Preparation::new(None, 0).unwrap();

        let context = ResolutionContext::new(None, budget)?;
        let default = context.default_transverse_mercator_algorithm()?;
        host_stages(&context, definition, dimensions, default, budget)
    }

    fn stack_units_of(definition: &str) -> Vec<StackUnits> {
        stages_of(definition, 3)
            .unwrap()
            .iter()
            .filter_map(|stage| match stage {
                HostStage::Stack(step) => Some(step.units),
                _ => None,
            })
            .collect()
    }

    fn host_transform(definition: &str, dimensions: usize) -> HostTransform {
        let budget = &Preparation::new(None, 0).unwrap();

        let context = ResolutionContext::new(None, budget).unwrap();
        let default = context.default_transverse_mercator_algorithm().unwrap();
        let stages = host_stages(&context, definition, dimensions, default, budget).unwrap();
        HostTransform {
            preparation: crate::PreparationInfo::default(),
            executors: vec![
                RouteExecutor::new(context, &[stages], None, None, None, budget).unwrap(),
            ],
            time: f64::INFINITY,
            thread_limit: 1,
            dimensions,
            rectangle: super::super::rectangle::RectangleProof::without_crs(),
            selected: None,
            direction: Direction::Forward,
        }
    }

    /// PROJ's run of the whole pipeline once from `row`, with its failure
    /// classified by the failure causes `cugeo_proj_host_transform_3d`
    /// documents.
    fn whole_pipeline_outcome(
        definition: &str,
        row: [f64; 3],
    ) -> std::result::Result<[f64; 3], RowFailure> {
        let budget = &Preparation::new(None, 0).unwrap();
        let context = ResolutionContext::new(None, budget).unwrap();
        let operation = context.create_operation(definition, budget).unwrap();
        let [x, y, z] = row;
        match context.transform(&operation, Direction::Forward, [x, y, z, f64::INFINITY]) {
            Ok([x, y, z, _]) if [x, y, z].iter().all(|value| value.is_finite()) => Ok([x, y, z]),
            Ok(_) => Err(RowFailure::Numerical { proj_error: 0 }),
            Err(
                PROJ_ERR_COORD_TRANSFM_INVALID_COORD
                | PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN,
            ) => Err(RowFailure::OutsideOperationDomain),
            Err(PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID) => Err(RowFailure::OutsideGrid),
            Err(PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA) => Err(RowFailure::GridNodata),
            Err(code) => Err(RowFailure::Numerical { proj_error: code }),
        }
    }

    /// Where a test places a row relative to the route's domain checks.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Placement {
        /// Inside every domain check: the row has PROJ's outcome.
        Inside,
        /// Outside a domain check that PROJ does not apply: an implementation
        /// limit.
        Outside,
    }

    /// Run `rows` on the host route of `definition` and require each row's
    /// status and failure first, then PROJ's output bits for the rows that
    /// succeed.
    fn assert_rows_match_proj(definition: &str, rows: &[([f64; 3], Placement)]) {
        let coordinates: Vec<[f64; 3]> = rows.iter().map(|(row, _)| *row).collect();
        let mut transform = host_transform(definition, 3);
        let host = run(&mut transform, &coordinates, &vec![true; rows.len()]);
        for (index, &(row, placement)) in rows.iter().enumerate() {
            let expected = match placement {
                Placement::Inside => whole_pipeline_outcome(definition, row),
                Placement::Outside => Err(RowFailure::OutsideImplementationLimits),
            };
            let actual = [0, 1, 2].map(|axis| host.values[axis][index]);
            match expected {
                Ok(expected) => {
                    assert_eq!(host.status[index], RowStatus::Ok, "{row:?}");
                    assert_eq!(host.failures[index], None, "{row:?}");
                    assert_eq!(
                        actual.map(f64::to_bits),
                        expected.map(f64::to_bits),
                        "{row:?}: PROJ {expected:?}, host {actual:?}"
                    );
                }
                Err(failure) => {
                    assert_eq!(host.failures[index], Some(failure), "{row:?}");
                    assert_eq!(host.status[index], failure.status(), "{row:?}");
                    assert!(actual.iter().all(|value| value.is_nan()), "{row:?}");
                }
            }
        }
    }

    /// `points` in degrees and metres, carried into the source CRS of a
    /// route by PROJ running `forward`.
    fn source_rows(
        forward: &str,
        points: &[[f64; 3]],
        placement: Placement,
    ) -> Vec<([f64; 3], Placement)> {
        points
            .iter()
            .map(|&point| {
                let row = whole_pipeline_outcome(forward, point)
                    .unwrap_or_else(|failure| panic!("{point:?}: {failure:?}"));
                (row, placement)
            })
            .collect()
    }

    fn grid(longitudes: &[f64], latitudes: &[f64], heights: &[f64]) -> Vec<[f64; 3]> {
        let mut points = Vec::new();
        for &longitude in longitudes {
            for &latitude in latitudes {
                for &height in heights {
                    points.push([longitude, latitude, height]);
                }
            }
        }
        points
    }

    const UTM_32_FROM_DEGREES: &str = "+proj=pipeline +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=utm +zone=32 +ellps=WGS84";

    #[test]
    fn a_saved_height_crosses_domain_checks_as_in_the_whole_pipeline() {
        let definition = "+proj=pipeline +step +proj=push +v_3 +step +inv +proj=utm +zone=32 +ellps=WGS84 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=120 +y=-80 +z=45 +step +inv +proj=cart +ellps=WGS84 +step +proj=pop +v_3 +step +proj=utm +zone=32 +ellps=WGS84";
        assert_eq!(
            stack_units_of(definition),
            [StackUnits::Projected, StackUnits::Radians]
        );
        let mut rows = source_rows(
            UTM_32_FROM_DEGREES,
            &grid(
                &[6.5, 9.0, 11.5],
                &[0.5, 30.0, 70.0, 83.5],
                &[-430.25, -0.0, 0.0, 1_234.5, 8_848.0],
            ),
            Placement::Inside,
        );
        rows.extend(source_rows(
            UTM_32_FROM_DEGREES,
            &grid(&[30.0], &[45.0], &[0.0, 1_234.5]),
            Placement::Inside,
        ));
        rows.extend(source_rows(
            UTM_32_FROM_DEGREES,
            &grid(&[9.0], &[-10.0], &[0.0, 1_234.5]),
            Placement::Inside,
        ));
        rows.extend([
            ([-500_000.0, 5_300_000.0, 1_234.5], Placement::Inside),
            ([1_500_000.0, 5_300_000.0, 0.0], Placement::Inside),
        ]);
        assert_rows_match_proj(definition, &rows);
    }

    #[test]
    fn a_selected_route_matches_the_whole_pipeline_bit_for_bit() {
        let resolve_pair = |source, target| {
            resolve(&ResolutionRequest {
                preparation: None,
                source,
                target,
                area_of_interest: None,
                resources: None,
                pin: None,
                epoch: None,
            })
            .unwrap()
            .selected
            .always_xy_definition
        };
        let forward = resolve_pair("EPSG:4326", "EPSG:28992");
        // The Amersfoort / RD New stage's registered domain is longitudes
        // 3.2 to 7.22 and latitudes 50.75 to 53.7 degrees.
        let mut rows = source_rows(
            &forward,
            &grid(
                &[3.6, 4.5, 5.4, 6.3, 6.9],
                &[51.0, 51.8, 52.6, 53.4],
                &[-0.0, 0.0, 1_234.5],
            ),
            Placement::Inside,
        );
        rows.extend([
            ([3_000_000.0, 455_000.0, 0.0], Placement::Outside),
            ([155_000.0, 3_000_000.0, 1_234.5], Placement::Outside),
            ([-1_500_000.0, -900_000.0, 0.0], Placement::Outside),
        ]);
        for target in ["EPSG:3857", "EPSG:4326"] {
            let definition = resolve_pair("EPSG:28992", target);
            assert_eq!(
                stack_units_of(&definition),
                [StackUnits::Radians, StackUnits::Radians],
                "{target}"
            );
            assert_rows_match_proj(&definition, &rows);
        }
    }

    #[test]
    fn a_reused_stack_route_transforms_a_block_without_allocating() {
        const ROWS: usize = 64;
        let definition = "+proj=pipeline +step +proj=push +v_3 +step +inv +proj=utm +zone=32 +ellps=WGS84 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=120 +y=-80 +z=45 +step +inv +proj=cart +ellps=WGS84 +step +proj=pop +v_3 +step +proj=utm +zone=32 +ellps=WGS84";
        let mut transform = host_transform(definition, 3);
        let x: Vec<f64> = (0..ROWS)
            .map(|row| 400_000.0 + 2_000.0 * row as f64)
            .collect();
        let y = [5_300_000.0; ROWS];
        let z: Vec<f64> = (0..ROWS).map(|row| 10.0 * row as f64).collect();
        let mut outputs = [[0.0; ROWS]; 3];
        let mut status = [RowStatus::Ok; ROWS];
        let mut call = |transform: &mut HostTransform| {
            let [out_x, out_y, out_z] = &mut outputs;
            let input = vec![
                Buffer::contiguous(&x),
                Buffer::contiguous(&y),
                Buffer::contiguous(&z),
            ];
            let output = vec![
                BufferMut::contiguous(out_x),
                BufferMut::contiguous(out_y),
                BufferMut::contiguous(out_z),
            ];
            allocations(|| {
                transform
                    .transform(input, output, None, None, &mut status, None)
                    .unwrap()
            })
            .1
        };
        call(&mut transform);
        assert_eq!(call(&mut transform), 0);
        assert!(status.iter().all(|row| *row == RowStatus::Ok));
        assert_eq!(outputs[2].map(f64::to_bits), {
            let mut heights = [0.0; ROWS];
            heights.copy_from_slice(&z);
            heights.map(f64::to_bits)
        });
    }

    #[test]
    fn nested_saves_restore_last_in_first_out() {
        let definition = "+proj=pipeline +step +inv +proj=utm +zone=32 +ellps=WGS84 +step +proj=push +v_3 +step +proj=unitconvert +z_in=km +z_out=m +step +proj=push +v_3 +step +proj=unitconvert +z_in=km +z_out=m +step +proj=pop +v_3 +step +proj=unitconvert +z_in=km +z_out=m +step +proj=pop +v_3 +step +proj=utm +zone=32 +ellps=WGS84";
        let rows = source_rows(
            UTM_32_FROM_DEGREES,
            &grid(&[7.0, 11.0], &[30.0, 60.0], &[1.5, 2.25]),
            Placement::Inside,
        );
        assert_rows_match_proj(definition, &rows);
    }

    #[test]
    fn stack_steps_take_the_units_of_their_neighbours() {
        let cartesian = "+proj=pipeline +step +proj=cart +ellps=WGS84 +step +proj=push +v_3 +step +proj=helmert +x=120 +y=-80 +z=45 +step +proj=pop +v_3 +step +inv +proj=cart +ellps=WGS84 +step +proj=utm +zone=32 +ellps=WGS84";
        assert_eq!(
            stack_units_of(cartesian),
            [StackUnits::Unchanged, StackUnits::Unchanged]
        );
        let projected = "+proj=pipeline +step +proj=utm +zone=32 +ellps=WGS84 +step +proj=push +v_3 +step +proj=unitconvert +z_in=km +z_out=m +step +proj=pop +v_3";
        assert_eq!(
            stack_units_of(projected),
            [StackUnits::Projected, StackUnits::Projected]
        );
    }

    #[test]
    fn stack_steps_prepare_and_finalize_as_in_the_whole_pipeline() {
        let row = |height| {
            (
                [9f64.to_radians(), 48f64.to_radians(), height],
                Placement::Inside,
            )
        };
        let rows = [row(10.0), row(1e307), row(-0.0)];
        for definition in [
            "+proj=pipeline +step +proj=utm +zone=32 +ellps=WGS84 +step +proj=push +v_3 +step +proj=unitconvert +z_in=km +z_out=m +step +proj=pop +v_3",
            "+proj=pipeline +step +proj=utm +zone=32 +ellps=WGS84 +step +inv +proj=pop +v_3 +step +proj=unitconvert +z_in=km +z_out=m +step +inv +proj=push +v_3",
        ] {
            assert!(whole_pipeline_outcome(definition, rows[1].0).is_err(), "{definition}");
            assert_rows_match_proj(definition, &rows);
        }
    }

    #[test]
    fn angular_stack_preparation_matches_the_runtime_at_both_poles() {
        let limit = FRAC_PI_2 + 1e-12;
        for (sign, translation_z) in [(-1.0, 6_358_000.0), (1.0, -6_355_000.0)] {
            let definition = format!(
                "+proj=pipeline +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=6378137 +y=333333 +z={translation_z} +step +inv +proj=cart +ellps=WGS84 +step +proj=pop +v_3 +step +proj=utm +zone=31 +ellps=WGS84"
            );
            let rows: Vec<_> = [
                f64::from_bits(FRAC_PI_2.to_bits() - 1),
                FRAC_PI_2,
                f64::from_bits(FRAC_PI_2.to_bits() + 1),
                f64::from_bits(limit.to_bits() - 1),
                limit,
                f64::from_bits(limit.to_bits() + 1),
                f64::MAX,
            ]
            .map(|latitude| ([0.0, sign * latitude, 100.0], Placement::Inside))
            .into_iter()
            .collect();
            assert_rows_match_proj(&definition, &rows);
        }
    }

    #[test]
    fn angular_stack_preparation_keeps_range_and_overflow_check_order() {
        let definition = "+proj=pipeline +step +proj=unitconvert +z_in=km +z_out=m +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=6378137 +y=333333 +z=6358000 +step +inv +proj=cart +ellps=WGS84 +step +proj=pop +v_3 +step +proj=utm +zone=31 +ellps=WGS84";
        let rows = [
            ([0.0, 0.25, f64::MAX], Placement::Inside),
            ([0.0, -FRAC_PI_2 - 1e-13, f64::MAX], Placement::Inside),
            ([0.0, FRAC_PI_2 + 1e-13, f64::MAX], Placement::Inside),
            ([0.0, 2.0, f64::MAX], Placement::Inside),
            ([11.0, 0.25, f64::MAX], Placement::Inside),
        ];
        assert_rows_match_proj(definition, &rows);
    }

    #[test]
    fn a_pop_without_a_saved_ordinate_refuses_gates() {
        let definition = "+proj=pipeline +step +proj=pop +v_3 +step +inv +proj=utm +zone=32 +ellps=WGS84 +step +proj=push +v_3";
        assert!(matches!(
            stages_of(definition, 2),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            stages_of(definition, 3).unwrap().as_slice(),
            [HostStage::Proj(whole)] if whole == definition
        ));
    }
}
