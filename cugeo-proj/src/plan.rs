// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::buffer::{Buffer, BufferMut, Validity, ValidityMut};
use crate::host_threads;
use crate::lowering::{
    lower_operation, CrsIdentity, HostDomain, ProjectionProfile, TransverseMercatorSelection,
};
use crate::math::central_meridian_degrees;
#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
use crate::operation::CudaPlanWire;
#[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
use crate::operation::CudaStageSequence;
use crate::operation::Method;
use crate::proj::crs::preparation::{heap_fields, HeapStorage, Preparation};
use crate::proj::ProjTransform;
use crate::registry::profile as registry_profile;
use crate::registry::registry_digest;
use crate::resolution::RowFailure;
use crate::{Error, PreparationInfo, PreparationOptions, Result, VERSION};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::sync::Mutex;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Forward = 1,
    Inverse = 2,
    Composition = 3,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum RowStatus {
    Ok = 0,
    NullInput = 1,
    InvalidInput = 2,
    OutOfDomain = 3,
    NumericalFailure = 4,
}

pub type HostTransformResult = (Vec<f64>, Vec<f64>, Vec<RowStatus>, Vec<bool>);

#[derive(Debug, Clone, Serialize)]
pub struct Stage {
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method_profile: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_geographic_crs: Option<String>,
    /// The algorithm PROJ runs for a Transverse Mercator projection stage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transverse_mercator: Option<TransverseMercatorSelection>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SelectedOperationStage {
    pub index: usize,
    pub inverse: bool,
    pub projection: String,
    pub definition: String,
}

heap_fields!(SelectedOperationStage => projection, definition);
heap_fields!(Stage => method_profile, base_geographic_crs);

impl HeapStorage for crate::registry::AreaOfUse {
    fn heap_bytes(&self) -> Result<usize> {
        match &self.longitude_degrees {
            crate::registry::LongitudeDomain::Range(_) => Ok(0),
            crate::registry::LongitudeDomain::Union(values) => values.union.heap_bytes(),
        }
    }
    fn clone_bytes(&self) -> Result<usize> {
        match &self.longitude_degrees {
            crate::registry::LongitudeDomain::Range(_) => Ok(0),
            crate::registry::LongitudeDomain::Union(values) => values.union.clone_bytes(),
        }
    }
}

impl HeapStorage for HostDomain {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(0)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Explain {
    pub schema: &'static str,
    pub package_version: &'static str,
    pub source_crs: String,
    pub target_crs: String,
    pub direction: Direction,
    pub always_xy: bool,
    pub dimensions: u32,
    pub target_coordinate_kind: &'static str,
    pub target_axis_order: &'static str,
    pub target_x_unit_to_metre: Option<f64>,
    pub target_y_unit_to_metre: Option<f64>,
    pub method_profile: String,
    pub stage_graph: Vec<Stage>,
    pub selected_operation_stages: Vec<SelectedOperationStage>,
    pub absorbed_normalization_stages: Vec<SelectedOperationStage>,
    pub zone: u8,
    pub hemisphere: &'static str,
    pub central_meridian_degrees: f64,
    pub selected_operation: String,
    pub operation_definition: String,
    pub operation_accuracy_metres: f64,
    pub coordinate_contract: &'static crate::registry::CoordinateContract,
    pub area_of_use: Option<crate::registry::AreaOfUse>,
    pub stage_area_of_use: Vec<Option<crate::registry::AreaOfUse>>,
    pub implementation_limits: serde_json::Value,
    pub stage_implementation_limits: Vec<serde_json::Value>,
    pub numerical_tolerance_metres: f64,
    pub resources: Vec<String>,
    pub network_enabled: bool,
    pub proj_version: String,
    pub proj_database_version: String,
    pub semantic_registry_digest: &'static str,
    pub semantic_fingerprint: String,
    pub host_backend: &'static str,
    pub host_thread_limit: usize,
    pub cuda_artifact: &'static str,
    pub cuda_artifacts: Vec<&'static str>,
    pub cuda_source_digest: &'static str,
    pub scratch_bytes: usize,
    pub workspace_scratch: serde_json::Value,
}

heap_fields!(Explain => source_crs, target_crs, method_profile, stage_graph,
    selected_operation_stages, absorbed_normalization_stages, selected_operation,
    operation_definition, area_of_use, stage_area_of_use, implementation_limits,
    stage_implementation_limits, resources, proj_version, proj_database_version,
    semantic_fingerprint, cuda_artifacts, workspace_scratch);

struct HostExecutors {
    exact: ProjTransform,
    source_inverse: Option<ProjTransform>,
}

impl HeapStorage for HostExecutors {
    fn heap_bytes(&self) -> Result<usize> {
        Ok(3 * std::mem::size_of::<usize>())
    }
}

// SAFETY: each worker owns all operation/context references after preparation
// drops its CRS values. A worker is used by one thread at a time, under the
// plan's mutex or as one disjoint partition of a parallel transform.
unsafe impl Send for HostExecutors {}

impl HostExecutors {
    fn clone_for_worker(&self, budget: &Preparation) -> Result<Self> {
        let exact = self.exact.clone_for_worker(budget)?;
        let source_inverse = self
            .source_inverse
            .as_ref()
            .map(|inverse| inverse.clone_in_context_of(&exact, budget))
            .transpose()?;
        Ok(Self {
            exact,
            source_inverse,
        })
    }
}

/// The plan's PROJ executors: the one created with the plan, followed by
/// clones created on first use by a multithreaded transform and kept for
/// later calls.
struct HostWorkers {
    executors: Vec<HostExecutors>,
}

heap_fields!(HostWorkers => executors);

impl HostWorkers {
    fn take(&mut self, count: usize) -> Result<&mut [HostExecutors]> {
        let additional = count.saturating_sub(self.executors.len());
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
                .try_reserve_exact(count - self.executors.len())
                .map_err(|_| crate::proj::crs::preparation::exhausted())?;
            self.executors.append(&mut copies);
        }
        Ok(&mut self.executors[..count])
    }
}

/// The rows of one host transform, or a contiguous part of them.
struct HostRows<'a> {
    x: Buffer<'a>,
    y: Buffer<'a>,
    out_x: BufferMut<'a>,
    out_y: BufferMut<'a>,
    validity: Option<Validity<'a>>,
    status: &'a mut [RowStatus],
    failures: Option<&'a mut [u8]>,
}

impl host_threads::RowParts for HostRows<'_> {
    fn rows(&self) -> usize {
        self.status.len()
    }

    fn split_at(self, mid: usize) -> Result<(Self, Self)> {
        let (x, x_tail) = self.x.split_at(mid);
        let (y, y_tail) = self.y.split_at(mid);
        let (out_x, out_x_tail) = self.out_x.split_at(mid);
        let (out_y, out_y_tail) = self.out_y.split_at(mid);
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
                x,
                y,
                out_x,
                out_y,
                validity,
                status,
                failures,
            },
            Self {
                x: x_tail,
                y: y_tail,
                out_x: out_x_tail,
                out_y: out_y_tail,
                validity: validity_tail,
                status: status_tail,
                failures: failures_tail,
            },
        ))
    }
}

pub struct Plan {
    pub(crate) preparation: PreparationInfo,
    source_epsg: u32,
    target_epsg: u32,
    method: Method,
    zone: u8,
    south: bool,
    direction: Direction,
    #[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
    cuda: std::sync::OnceLock<CudaStageSequence>,
    profiles: Vec<ProjectionProfile>,
    domains: Vec<HostDomain>,
    explain: Explain,
    host_thread_limit: usize,
    host: Mutex<HostWorkers>,
}

impl HeapStorage for Plan {
    fn heap_bytes(&self) -> Result<usize> {
        let host = self.host.lock().map_err(|_| Error::Busy)?;
        self.profiles
            .heap_bytes()?
            .checked_add(self.domains.heap_bytes()?)
            .and_then(|n| n.checked_add(self.explain.heap_bytes().ok()?))
            .and_then(|n| n.checked_add(host.heap_bytes().ok()?))
            .ok_or_else(crate::proj::crs::preparation::exhausted)
    }
}

impl Plan {
    pub fn from_epsg(
        source_epsg: u32,
        target_epsg: u32,
        options: Option<PreparationOptions>,
    ) -> Result<Self> {
        let preparation = Preparation::options(options)?;
        let mut plan = preparation.scoped(|| {
            Self::from_identities(
                CrsIdentity::from_epsg(source_epsg, &preparation)?,
                CrsIdentity::from_epsg(target_epsg, &preparation)?,
            )
        })?;
        plan.preparation = preparation.info(options.unwrap_or_default().retained_input_bytes, 0);
        Ok(plan)
    }

    pub fn from_crs(
        source_crs: &str,
        target_crs: &str,
        options: Option<PreparationOptions>,
    ) -> Result<Self> {
        let preparation = Preparation::options(options)?;
        Self::from_crs_in(source_crs, target_crs, &preparation)
    }

    pub(crate) fn from_crs_in(
        source_crs: &str,
        target_crs: &str,
        preparation: &Preparation,
    ) -> Result<Self> {
        let retained = preparation.facts().retained_bytes;
        let mut plan = preparation.scoped(|| {
            Self::from_identities(
                CrsIdentity::parse(source_crs, preparation)?,
                CrsIdentity::parse(target_crs, preparation)?,
            )
        })?;
        let borrowed = source_crs
            .len()
            .checked_add(target_crs.len())
            .ok_or_else(crate::proj::crs::preparation::exhausted)?;
        plan.preparation = preparation.info(retained, borrowed);
        Ok(plan)
    }

    /// Requested-storage facts of this plan's creation. Opaque PROJ memory
    /// is unknown; these facts promise neither physical nor process isolation.
    pub fn memory_info(&self) -> PreparationInfo {
        self.preparation
    }

    pub(crate) fn from_identities(
        source_identity: CrsIdentity,
        target_identity: CrsIdentity,
    ) -> Result<Self> {
        let budget = source_identity.preparation();
        CrsIdentity::admit_pair(&source_identity, &target_identity)?;
        let source_epsg = source_identity.epsg.unwrap_or(0);
        let target_epsg = target_identity.epsg.unwrap_or(0);
        let source = budget.string(&source_identity.canonical)?;
        let target = budget.string(&target_identity.canonical)?;
        let host_thread_limit = host_threads::thread_limit()?;
        let exact = ProjTransform::from_crs(
            source_identity.horizontal()?,
            target_identity.horizontal()?,
            budget,
        )?;
        if !exact.applies_one_operation() {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "PROJ chooses an operation for each point of {source} to {target}, and a \
                 projection plan executes one operation for every row"
                ),
            ));
        }
        let (selected_operation, operation_definition, accuracy) = exact.operation_info(budget)?;
        if selected_operation
            .as_bytes()
            .windows(b"ballpark".len())
            .any(|word| word.eq_ignore_ascii_case(b"ballpark"))
        {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                "selected PROJ operation is ballpark and allow_ballpark=false: {selected_operation}"
            ),
            ));
        }
        let selected_operation_stages =
            parse_selected_operation_stages(&operation_definition, budget)?;
        let mut absorbed_normalization_stages = budget.vector(
            selected_operation_stages
                .iter()
                .filter(|stage| matches!(stage.projection.as_str(), "unitconvert" | "noop"))
                .count(),
        )?;
        for stage in selected_operation_stages
            .iter()
            .filter(|stage| matches!(stage.projection.as_str(), "unitconvert" | "noop"))
        {
            absorbed_normalization_stages.push(budget.cloned(stage)?);
        }
        let profiles = lower_operation(
            &source_identity,
            &target_identity,
            &selected_operation_stages,
            exact.default_transverse_mercator_algorithm()?,
        )?;
        let mut domains = budget.vector(profiles.len())?;
        for profile in &profiles {
            domains.push(HostDomain::new(profile)?);
        }
        if profiles.len() == 2 && profiles[0].base_geographic_crs != profiles[1].base_geographic_crs
        {
            return Err(budget.error(Error::Unsupported, format_args!(
                "native composition requires one exact base geographic CRS; source uses {:?} and target uses {:?}",
                profiles[0].base_geographic_crs, profiles[1].base_geographic_crs
            )));
        }
        let direction = if profiles.len() == 2 {
            Direction::Composition
        } else {
            profiles[0].direction
        };
        let primary = profiles.last().expect("one or two lowered stages");
        let source_inverse = if profiles.len() == 2 {
            let source = source_identity.horizontal()?;
            let base =
                source.prepared_related_definition(&profiles[0].base_geographic_crs, budget)?;
            Some(ProjTransform::from_crs(source, &base, budget)?)
        } else {
            None
        };
        let proj_version = budget.string(ProjTransform::proj_version())?;
        let db_version = exact.database_version(budget)?;
        let profile_id = if profiles.len() == 1 {
            budget.string(&primary.profile_id)?
        } else {
            budget.format(format_args!(
                "{}+{}",
                profiles[0].profile_id, profiles[1].profile_id
            ))?
        };
        let mut stage_graph = budget.vector(profiles.len() + 2)?;
        stage_graph.push(Stage {
            kind: "axis-unit-normalization",
            method_profile: None,
            base_geographic_crs: None,
            transverse_mercator: None,
        });
        for profile in &profiles {
            stage_graph.push(Stage {
                kind: if profile.direction == Direction::Forward {
                    "forward-projection"
                } else {
                    "inverse-projection"
                },
                method_profile: Some(budget.string(&profile.profile_id)?),
                base_geographic_crs: Some(budget.string(&profile.base_geographic_crs)?),
                transverse_mercator: profile.transverse_mercator,
            });
        }
        stage_graph.push(Stage {
            kind: "output-unit-axis-normalization",
            method_profile: None,
            base_geographic_crs: None,
            transverse_mercator: None,
        });
        let mut stage_implementation_limits = budget.vector(profiles.len())?;
        for profile in &profiles {
            let catalog = registry_profile(&profile.profile_id).ok_or_else(|| {
                budget.error(
                    Error::Unsupported,
                    format_args!(
                        "profile {} has no implementation-limit provenance",
                        profile.profile_id
                    ),
                )
            })?;
            stage_implementation_limits.push(match &catalog.implementation_limits {
                Some(limits) => budget.object([
                    (
                        "reference_equivalence",
                        budget.value(&(limits.reference_equivalence))?,
                    ),
                    ("parameters", budget.value(&(profile.domain))?),
                ])?,
                None => serde_json::Value::Null,
            });
        }
        let mut stage_area_of_use = budget.vector(profiles.len())?;
        for profile in &profiles {
            let area = registry_profile(&profile.profile_id).and_then(|p| p.area_of_use.as_ref());
            stage_area_of_use.push(area.map(|area| budget.cloned(area)).transpose()?);
        }
        let domain = budget.cloned(&stage_implementation_limits[0])?;
        let cuda_artifacts = budget.collect(profiles.iter().map(ProjectionProfile::artifact_id))?;
        let cuda_artifact = if profiles.len() == 1 {
            primary.artifact_id()
        } else {
            "cuda-c-composed-fp64-v1"
        };
        let target_is_projected = primary.direction == Direction::Forward;
        let target_coordinate_kind = if target_is_projected {
            "projected-linear"
        } else {
            "geographic-angular"
        };
        let target_x_unit_to_metre =
            target_is_projected.then_some(primary.projected_unit_to_metre[0]);
        let target_y_unit_to_metre =
            target_is_projected.then_some(primary.projected_unit_to_metre[1]);
        let identity = budget.object([
            ("schema", budget.value(&("cugeo.proj.plan.v3"))?),
            ("source", budget.value(&(source))?),
            ("target", budget.value(&(target))?),
            ("direction", budget.value(&(direction))?),
            ("always_xy", budget.value(&(true))?),
            ("dimensions", budget.value(&(2))?),
            (
                "target_coordinate_kind",
                budget.value(&(target_coordinate_kind))?,
            ),
            ("target_axis_order", budget.value(&("x-y"))?),
            (
                "target_x_unit_to_metre",
                budget.value(&(target_x_unit_to_metre))?,
            ),
            (
                "target_y_unit_to_metre",
                budget.value(&(target_y_unit_to_metre))?,
            ),
            ("method_profile", budget.value(&(profile_id))?),
            ("stage_graph", budget.value(&(stage_graph))?),
            ("zone", budget.value(&(primary.zone))?),
            ("south", budget.value(&(primary.south))?),
            ("operation", budget.value(&(operation_definition))?),
            ("proj", budget.value(&(proj_version))?),
            ("proj_database", budget.value(&(db_version))?),
            ("registry", budget.value(&(registry_digest()))?),
            ("domain", budget.value(&(domain))?),
            (
                "stage_implementation_limits",
                budget.value(&(stage_implementation_limits))?,
            ),
            ("cuda_artifacts", budget.value(&(cuda_artifacts))?),
        ])?;
        let fingerprint = budget.format(format_args!(
            "{:x}",
            Sha256::digest(budget.json_bytes(&identity)?)
        ))?;
        budget.discard(identity)?;
        let (executors, host_thread_limit) = budget.workers(
            HostExecutors {
                exact,
                source_inverse,
            },
            host_thread_limit,
            HostExecutors::clone_for_worker,
        )?;
        let central_meridian_degrees =
            selected_central_meridian(&selected_operation_stages, primary);
        let explain = Explain {
            schema: "cugeo.proj.explain.v3",
            package_version: VERSION,
            source_crs: source,
            target_crs: target,
            direction,
            always_xy: true,
            dimensions: 2,
            target_coordinate_kind,
            target_axis_order: "x-y",
            target_x_unit_to_metre,
            target_y_unit_to_metre,
            method_profile: profile_id,
            stage_graph,
            selected_operation_stages,
            absorbed_normalization_stages,
            zone: primary.zone,
            hemisphere: if primary.method != Method::Utm || primary.zone == 0 {
                "global"
            } else if primary.south {
                "south"
            } else {
                "north"
            },
            central_meridian_degrees,
            selected_operation,
            operation_definition,
            operation_accuracy_metres: accuracy,
            coordinate_contract: &crate::registry().coordinate_contract,
            area_of_use: budget.cloned(&stage_area_of_use[0])?,
            stage_area_of_use,
            implementation_limits: domain,
            stage_implementation_limits,
            numerical_tolerance_metres: crate::registry()
                .coordinate_contract
                .maximum_horizontal_error_metres,
            resources: vec![],
            network_enabled: false,
            proj_version,
            proj_database_version: db_version,
            semantic_registry_digest: registry_digest(),
            semantic_fingerprint: fingerprint,
            host_backend: "proj",
            host_thread_limit,
            cuda_artifact,
            cuda_artifacts,
            cuda_source_digest: env!("CUGEO_PROJ_CUDA_SOURCE_SHA256"),
            scratch_bytes: 0,
            workspace_scratch: if profiles.len() == 2 {
                budget.object([
                    ("allocation_time", budget.value(&("workspace-creation"))?),
                    (
                        "formula_bytes",
                        budget.value(
                            &("4 * ceil(17 * maximum_rows / 4) + 4 * ceil(maximum_rows / 32)"),
                        )?,
                    ),
                    ("enqueue_allocation", budget.value(&(false))?),
                ])?
            } else {
                budget.object([
                    ("allocation_time", budget.value(&("none"))?),
                    ("formula_bytes", budget.value(&("0"))?),
                    ("enqueue_allocation", budget.value(&(false))?),
                ])?
            },
        };
        drop(source_identity);
        drop(target_identity);
        Ok(Self {
            preparation: PreparationInfo::default(),
            source_epsg,
            target_epsg,
            method: primary.method,
            zone: primary.zone,
            south: primary.south,
            direction,
            #[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
            cuda: std::sync::OnceLock::new(),
            profiles,
            domains,
            explain,
            host_thread_limit,
            host: Mutex::new(HostWorkers { executors }),
        })
    }

    pub fn source_epsg(&self) -> u32 {
        self.source_epsg
    }
    pub fn target_epsg(&self) -> u32 {
        self.target_epsg
    }
    pub fn method(&self) -> Method {
        self.method
    }
    pub fn zone(&self) -> u8 {
        self.zone
    }
    pub fn south(&self) -> bool {
        self.south
    }
    pub fn direction(&self) -> Direction {
        self.direction
    }
    #[cfg(any(test, feature = "cuda", feature = "experimental-plan-export"))]
    fn resolve_cuda_stages(&self) -> Result<&[CudaPlanWire]> {
        if let Some(stages) = self.cuda.get() {
            return Ok(stages.as_slice());
        }
        let first = self.profiles[0].resolve_cuda()?;
        let stages = if self.profiles.len() == 1 {
            CudaStageSequence::one(first)
        } else {
            CudaStageSequence::two(first, self.profiles[1].resolve_cuda()?)
        };
        Ok(self.cuda.get_or_init(|| stages).as_slice())
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn cuda_stages(&self) -> Result<&[CudaPlanWire]> {
        self.resolve_cuda_stages()
    }

    /// Returns the private CUDA plan wire for an isolated backend experiment.
    ///
    /// This method is not part of the stable cugeo-proj API. It is compiled only
    /// when the caller explicitly enables `experimental-plan-export`. Resolves
    /// fixed UTM runtime arithmetic here and returns its typed capability or
    /// transient PROJ error; host plan creation does not require that fact.
    #[cfg(feature = "experimental-plan-export")]
    pub fn experimental_cuda_stages(&self) -> Result<&[CudaPlanWire]> {
        self.resolve_cuda_stages()
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn validate_cuda_proj_version(&self) -> Result<()> {
        require_profile_cuda_proj_versions(&self.profiles, &self.explain.proj_version)
    }
    pub fn cuda_stage_count(&self) -> usize {
        self.profiles.len()
    }
    pub(crate) fn host_working_bytes(&self, rows: usize) -> Result<usize> {
        use crate::proj::crs::preparation::{add, product};
        let workers = host_threads::maximum_workers(rows, self.host_thread_limit);
        let host = self.host.lock().map_err(|_| Error::Busy)?;
        let additional = workers.saturating_sub(host.executors.len());
        let copies = product(
            additional,
            add(
                std::mem::size_of::<HostExecutors>(),
                host.executors[0].clone_bytes()?,
            )?,
        )?;
        let replacement = if workers > host.executors.capacity() {
            product(workers, std::mem::size_of::<HostExecutors>())?
        } else {
            0
        };
        let parts = if workers > 1 {
            product(workers, std::mem::size_of::<HostRows<'_>>())?
        } else {
            0
        };
        add(add(copies, replacement)?, parts)
    }

    pub fn explain(&self) -> &Explain {
        &self.explain
    }
    pub fn explain_json(&self) -> String {
        serde_json::to_string_pretty(&self.explain).expect("serialize explain")
    }

    pub fn transform_slices(
        &self,
        x: &[f64],
        y: &[f64],
        input_validity: Option<&[bool]>,
    ) -> Result<HostTransformResult> {
        if x.len() != y.len() || input_validity.is_some_and(|v| v.len() != x.len()) {
            return Err(Error::InvalidArgument("input lengths must match".into()));
        }
        let count = x.len();
        let mut validity_bytes = vec![0u8; count.div_ceil(8)];
        if let Some(v) = input_validity {
            for (i, present) in v.iter().copied().enumerate() {
                if present {
                    validity_bytes[i / 8] |= 1 << (i % 8);
                }
            }
        }
        let input_bitmap = if input_validity.is_some() {
            Some(Validity::new(&validity_bytes, 0, count)?)
        } else {
            None
        };
        let mut output_validity_bytes = vec![0u8; count.div_ceil(8)];
        let output_bitmap = Some(ValidityMut::new(&mut output_validity_bytes, 0, count)?);
        let mut out_x = vec![f64::NAN; count];
        let mut out_y = vec![f64::NAN; count];
        let mut status = vec![RowStatus::Ok; count];
        self.transform_host(
            Buffer::contiguous(x),
            Buffer::contiguous(y),
            BufferMut::contiguous(&mut out_x),
            BufferMut::contiguous(&mut out_y),
            input_bitmap,
            output_bitmap,
            &mut status,
            None,
        )?;
        let output_validity = (0..count)
            .map(|i| output_validity_bytes[i / 8] & (1 << (i % 8)) != 0)
            .collect();
        Ok((out_x, out_y, status, output_validity))
    }

    /// Transform host rows through PROJ. `failures`, when present, receives
    /// each row's `cugeo_proj_row_failure` byte ([`RowFailure::code`]): 0 for
    /// successful and null rows. A two-dimensional plan has no grid stage, so
    /// no row reports a grid cause.
    #[allow(clippy::too_many_arguments)]
    pub fn transform_host(
        &self,
        x: Buffer<'_>,
        y: Buffer<'_>,
        out_x: BufferMut<'_>,
        out_y: BufferMut<'_>,
        validity: Option<Validity<'_>>,
        mut out_validity: Option<ValidityMut<'_>>,
        status: &mut [RowStatus],
        failures: Option<&mut [u8]>,
    ) -> Result<()> {
        let count = x.len();
        if y.len() != count
            || out_x.len() != count
            || out_y.len() != count
            || status.len() != count
            || failures
                .as_ref()
                .is_some_and(|causes| causes.len() != count)
        {
            return Err(Error::InvalidArgument(
                "all coordinate, status, and failure counts must match".into(),
            ));
        }
        let mut host = self
            .host
            .lock()
            .map_err(|_| Error::Proj("host executor lock poisoned".into()))?;
        let reservation = host_threads::reserve_helpers(count, self.host_thread_limit);
        let workers = host.take(1 + reservation.helpers())?;
        let rows = HostRows {
            x,
            y,
            out_x,
            out_y,
            validity,
            status: &mut *status,
            failures,
        };
        host_threads::run_parts(workers, rows, |executors, rows| {
            self.transform_rows(executors, rows)
        })?;
        if let Some(bits) = out_validity.as_mut() {
            for (i, row) in status.iter().enumerate() {
                bits.set(i, *row != RowStatus::NullInput);
            }
        }
        Ok(())
    }

    fn transform_rows(&self, host: &mut HostExecutors, rows: HostRows<'_>) {
        let HostRows {
            x,
            y,
            mut out_x,
            mut out_y,
            validity,
            status,
            mut failures,
        } = rows;
        for (i, status_value) in status.iter_mut().enumerate() {
            if validity.as_ref().is_some_and(|v| !v.get(i)) {
                unsafe {
                    out_x.set(i, f64::NAN);
                    out_y.set(i, f64::NAN);
                }
                *status_value = RowStatus::NullInput;
                if let Some(causes) = failures.as_deref_mut() {
                    causes[i] = 0;
                }
                continue;
            }
            let (a, b) = unsafe { (x.get(i), y.get(i)) };
            let mut failure = if !a.is_finite() || !b.is_finite() {
                Some(RowFailure::InvalidInput)
            } else {
                self.domains[0].input_rejection(self.direction, a, b)
            };
            if failure.is_none() && self.profiles.len() == 2 {
                let intermediate = host
                    .source_inverse
                    .as_mut()
                    .expect("composed plan has source inverse")
                    .transform_row(a, b);
                failure = match intermediate {
                    Ok(value) => {
                        let (lon, lat) = self.domains[0].snap_geographic(value);
                        let (target_lon, target_lat) =
                            self.domains[1].snap_derived_geographic((lon, lat));
                        if self.domains[0].geographic_contains(lon, lat)
                            && self.domains[1].geographic_contains(target_lon, target_lat)
                        {
                            None
                        } else {
                            Some(RowFailure::OutsideImplementationLimits)
                        }
                    }
                    Err(cause) => Some(cause),
                };
            }
            let transformed = match failure {
                None => host.exact.transform_row(a, b),
                Some(cause) => Err(cause),
            }
            .map(|value| {
                if self.direction == Direction::Inverse {
                    self.domains[0].snap_geographic(value)
                } else {
                    value
                }
            });
            let output = match transformed {
                Ok((ox, oy))
                    if self.direction == Direction::Inverse
                        && !self.domains[0].geographic_contains(ox, oy) =>
                {
                    failure = Some(RowFailure::OutsideImplementationLimits);
                    (f64::NAN, f64::NAN)
                }
                Ok(value) => value,
                Err(cause) => {
                    failure = Some(cause);
                    (f64::NAN, f64::NAN)
                }
            };
            unsafe {
                out_x.set(i, output.0);
                out_y.set(i, output.1);
            }
            *status_value = failure.map_or(RowStatus::Ok, RowFailure::status);
            if let Some(causes) = failures.as_deref_mut() {
                causes[i] = failure.map_or(0, RowFailure::code);
            }
        }
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn require_profile_cuda_proj_versions(
    profiles: &[ProjectionProfile],
    actual_version: &str,
) -> Result<()> {
    let actual = parse_proj_version(actual_version).ok_or_else(|| {
        Error::Proj(format!(
            "cannot verify PROJ runtime version {actual_version:?} against profile requirements"
        ))
    })?;
    for profile in profiles {
        let Some(required_text) = registry_profile(&profile.profile_id)
            .and_then(|contract| contract.minimum_cuda_proj_version.as_deref())
        else {
            continue;
        };
        let required = parse_proj_version(required_text).expect("validated registry PROJ version");
        if actual < required {
            return Err(Error::ProjVersionRequired(format!(
                "profile {} requires PROJ {} or newer for exact operation semantics; runtime is {}",
                profile.profile_id, required_text, actual_version
            )));
        }
    }
    Ok(())
}

#[cfg(any(test, feature = "cuda"))]
fn parse_proj_version(version: &str) -> Option<(u32, u32, u32)> {
    let mut parts = version.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch_component = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let patch = patch_component
        .split(|character: char| !character.is_ascii_digit())
        .next()?;
    Some((major, minor, patch.parse().ok()?))
}

fn parse_selected_operation_stages(
    definition: &str,
    budget: &Preparation,
) -> Result<Vec<SelectedOperationStage>> {
    let mut stages = Vec::new();
    let pieces = definition
        .split(" step ")
        .skip(usize::from(definition.contains(" step ")));
    for (index, piece) in pieces.into_iter().enumerate() {
        let projection = piece
            .split_whitespace()
            .find_map(|token| token.strip_prefix("proj="))
            .unwrap_or("");
        if matches!(
            projection,
            "hgridshift" | "vgridshift" | "helmert" | "deformation"
        ) {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                "selected PROJ operation contains unsupported datum/grid stage proj={projection}"
            ),
            ));
        }
        if matches!(
            projection,
            "utm"
                | "tmerc"
                | "webmerc"
                | "merc"
                | "eqc"
                | "lcc"
                | "aea"
                | "cea"
                | "laea"
                | "stere"
                | "ortho"
                | "gnom"
                | "aeqd"
                | "sinu"
                | "eqearth"
                | "moll"
                | "eck4"
                | "eck6"
                | "robin"
                | "natearth"
                | "omerc"
                | "somerc"
                | "krovak"
                | "geos"
                | "sterea"
                | "wintri"
                | "unitconvert"
                | "axisswap"
                | "noop"
        ) {
            budget.push(
                &mut stages,
                SelectedOperationStage {
                    index,
                    inverse: piece.split_whitespace().any(|token| token == "inv"),
                    projection: budget.string(projection)?,
                    definition: budget.string(piece.trim())?,
                },
            )?;
        } else if !projection.is_empty() && projection != "pipeline" {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ operation contains unsupported stage proj={projection}"
                ),
            ));
        }
    }
    Ok(stages)
}

fn selected_central_meridian(
    stages: &[SelectedOperationStage],
    primary: &ProjectionProfile,
) -> f64 {
    if primary.method == Method::Utm && primary.zone != 0 {
        return central_meridian_degrees(primary.zone);
    }
    stages
        .iter()
        .rev()
        .find_map(|stage| {
            stage.definition.split_whitespace().find_map(|token| {
                token
                    .strip_prefix("lon_0=")
                    .or_else(|| token.strip_prefix("lonc="))
                    .and_then(|value| value.parse::<f64>().ok())
            })
        })
        .unwrap_or(0.0)
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_proj_version_tests {
    use super::*;

    fn profile(id: &str, method: Method) -> ProjectionProfile {
        ProjectionProfile {
            profile_id: id.into(),
            base_geographic_crs: "EPSG:4326".into(),
            method,
            direction: Direction::Forward,
            zone: 0,
            south: false,
            projected_unit_to_metre: [1.0, 1.0],
            domain: serde_json::json!({}),
            cuda: Some(CudaPlanWire::new(method, Direction::Forward as u32)),
            transverse_mercator: None,
        }
    }

    #[test]
    fn cuda_profile_version_gate_rejects_old_proj_and_accepts_required_version() {
        let eqc = profile(
            "epsg-4087-world-equidistant-cylindrical",
            Method::EquidistantCylindrical,
        );
        let error = require_profile_cuda_proj_versions(&[eqc.clone()], "9.7.1").unwrap_err();
        assert!(matches!(error, Error::ProjVersionRequired(_)), "{error:?}");
        assert!(error.to_string().contains("9.8.0"));
        require_profile_cuda_proj_versions(&[eqc.clone()], "9.8.0").unwrap();
        let error = require_profile_cuda_proj_versions(&[eqc], "release-9.8.1").unwrap_err();
        assert!(matches!(error, Error::Proj(_)), "{error:?}");
    }

    #[test]
    fn cuda_profile_version_parser_accepts_runtime_suffixes() {
        assert_eq!(parse_proj_version("9.8.1-dev"), Some((9, 8, 1)));
        assert_eq!(parse_proj_version("9.8"), None);
        assert_eq!(parse_proj_version("9.8.1.2"), None);
        assert_eq!(parse_proj_version("release-9.8.1"), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exhausted_preparation_refuses_before_owned_growth() {
        for source in [
            "EPSG:4326",
            "OGC:CRS84",
            "+proj=longlat +datum=WGS84 +type=crs",
        ] {
            let (result, allocations) = crate::test_allocations::allocations(|| {
                Plan::from_crs(
                    source,
                    "EPSG:3857",
                    Some(PreparationOptions {
                        memory_budget_bytes: Some(0),
                        retained_input_bytes: 0,
                    }),
                )
            });
            assert!(matches!(result, Err(Error::ResourceLimit(_))));
            assert_eq!(
                allocations, 0,
                "a zero requested-storage cap admits no owned allocation"
            );
        }
    }

    const BIT_OFFSET: usize = 3;

    struct HostOutput {
        coordinates: Vec<u64>,
        status: Vec<RowStatus>,
        failures: Vec<u8>,
        validity: Vec<u8>,
    }

    fn corpus(plan: &Plan, rows: usize) -> (Vec<f64>, Vec<f64>, Vec<u8>) {
        let (lon, lat) = (0.5..5.5, 0.5..80.0);
        let mut x = Vec::with_capacity(rows);
        let mut y = Vec::with_capacity(rows);
        for row in 0..rows {
            let t = row as f64 / rows as f64;
            let (a, b) = (
                lon.start + (lon.end - lon.start) * t,
                lat.start + (lat.end - lat.start) * ((row * 7919) % rows) as f64 / rows as f64,
            );
            let (a, b) = match row % 97 {
                0 => (f64::NAN, b),
                1 => (1e300, 91.0),
                _ => (a, b),
            };
            x.push(a);
            y.push(b);
        }
        if plan.direction == Direction::Inverse || plan.profiles.len() == 2 {
            let forward = Plan::from_epsg(4326, plan.source_epsg, None).unwrap();
            let (px, py, _, _) = forward.transform_slices(&x, &y, None).unwrap();
            for row in 0..rows {
                if row % 97 == 1 {
                    continue;
                }
                x[row] = px[row];
                y[row] = py[row];
            }
        }
        let mut validity = vec![0u8; (rows + BIT_OFFSET).div_ceil(8)];
        for row in 0..rows {
            if row % 101 != 5 {
                let bit = row + BIT_OFFSET;
                validity[bit / 8] |= 1 << (bit % 8);
            }
        }
        (x, y, validity)
    }

    fn run(plan: &Plan, x: &[f64], y: &[f64], validity: &[u8], in_place: bool) -> HostOutput {
        let rows = x.len();
        let mut interleaved = vec![f64::NAN; 2 * rows];
        let mut status = vec![RowStatus::Ok; rows];
        let mut failures = vec![0xA5_u8; rows];
        let mut output_validity = vec![0xA5u8; (rows + BIT_OFFSET).div_ceil(8)];
        let input_validity = Some(Validity::new(validity, BIT_OFFSET, rows).unwrap());
        let output_bits = Some(ValidityMut::new(&mut output_validity, BIT_OFFSET, rows).unwrap());
        if in_place {
            for row in 0..rows {
                interleaved[2 * row] = x[row];
                interleaved[2 * row + 1] = y[row];
            }
        }
        let bytes = 2 * rows * size_of::<f64>();
        let data = interleaved.as_mut_ptr().cast::<u8>();
        unsafe {
            let (input_x, input_y) = if in_place {
                (
                    Buffer::from_raw(data, bytes, 0, 16, rows).unwrap(),
                    Buffer::from_raw(data, bytes, 8, 16, rows).unwrap(),
                )
            } else {
                (Buffer::contiguous(x), Buffer::contiguous(y))
            };
            plan.transform_host(
                input_x,
                input_y,
                BufferMut::from_raw(data, bytes, 0, 16, rows).unwrap(),
                BufferMut::from_raw(data, bytes, 8, 16, rows).unwrap(),
                input_validity,
                output_bits,
                &mut status,
                Some(&mut failures),
            )
            .unwrap();
        }
        HostOutput {
            coordinates: interleaved.iter().map(|value| value.to_bits()).collect(),
            status,
            failures,
            validity: output_validity,
        }
    }

    #[test]
    fn multithreaded_host_rows_match_one_thread_bit_for_bit() {
        let _budget = host_threads::WHOLE_BUDGET.lock().unwrap();
        let rows = 5 * host_threads::MINIMUM_ROWS_PER_THREAD + 7;
        for (source, target) in [(4326, 32631), (32631, 4326), (32631, 3857)] {
            let mut plan = Plan::from_epsg(source, target, None).unwrap();
            let (x, y, validity) = corpus(&plan, rows);
            plan.host_thread_limit = 1;
            let serial = run(&plan, &x, &y, &validity, false);
            assert_eq!(plan.host.lock().unwrap().executors.len(), 1);
            plan.host_thread_limit = 4;
            for in_place in [false, true] {
                let threaded = run(&plan, &x, &y, &validity, in_place);
                let label = format!("{source}->{target} in_place={in_place}");
                assert_eq!(threaded.status, serial.status, "{label}");
                assert_eq!(threaded.failures, serial.failures, "{label}");
                assert_eq!(threaded.coordinates, serial.coordinates, "{label}");
                assert_eq!(threaded.validity, serial.validity, "{label}");
            }
            assert_eq!(plan.host.lock().unwrap().executors.len(), 4);
            for (row, (status, failure)) in serial.status.iter().zip(&serial.failures).enumerate() {
                let expected = match failure {
                    0 => [RowStatus::Ok, RowStatus::NullInput].contains(status),
                    1 => *status == RowStatus::InvalidInput,
                    2 => *status == RowStatus::OutOfDomain,
                    5 => *status == RowStatus::NumericalFailure,
                    _ => false,
                };
                assert!(
                    expected,
                    "{source}->{target} row {row}: {status:?} {failure:?}"
                );
            }
            for status in [
                RowStatus::Ok,
                RowStatus::NullInput,
                RowStatus::InvalidInput,
                RowStatus::OutOfDomain,
            ] {
                assert!(
                    serial.status.contains(&status),
                    "{source}->{target} {status:?}"
                );
            }
        }
    }
}
