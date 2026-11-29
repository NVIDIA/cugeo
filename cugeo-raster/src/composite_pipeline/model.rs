// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Static capabilities of the convenience adapter, not restrictions on the
/// reusable composite, geometry, or raster-source primitives beneath it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositePipelineCapabilities {
    pub orchestration_role: &'static str,
    pub source_backend: &'static str,
    pub exact_native_roi_reads: bool,
    pub already_aligned_host: bool,
    pub affine_host: bool,
    pub reprojection_host: bool,
    pub orthorectification_host: bool,
    pub aligned_candidate_scalar_sources: bool,
    pub affine_candidate_scalar_sources: bool,
    pub reprojected_candidate_scalar_sources: bool,
    pub orthorectified_candidate_scalar_sources: bool,
    pub aligned_device_file_executor: bool,
    pub aligned_device_file_executor_reason: &'static str,
    pub affine_device_file_executor_reason: &'static str,
    pub reprojected_device_file_executor_reason: &'static str,
    pub orthorectified_device_file_executor_reason: &'static str,
    pub spill: bool,
    pub runtime_fallback: bool,
    pub gpu: bool,
    pub gds: bool,
}

impl CompositePipelineCapabilities {
    pub const fn native_host() -> Self {
        Self {
            orchestration_role: "acceptance-driver-convenience",
            source_backend: "native-tiff-uncompressed",
            exact_native_roi_reads: true,
            already_aligned_host: true,
            affine_host: true,
            reprojection_host: true,
            orthorectification_host: cfg!(feature = "orthorect"),
            aligned_candidate_scalar_sources: true,
            affine_candidate_scalar_sources: true,
            reprojected_candidate_scalar_sources: true,
            orthorectified_candidate_scalar_sources: cfg!(feature = "orthorect"),
            aligned_device_file_executor: false,
            aligned_device_file_executor_reason: if cfg!(all(feature = "cuda", feature = "nvtiff"))
            {
                "nvTIFF has no scratch capacity query and cugeo-raster has not qualified a hard-capped custom allocator"
            } else {
                "requires cuda+nvtiff; bounded nvTIFF scratch admission is also unqualified"
            },
            affine_device_file_executor_reason:
                "no qualified decode-to-affine CUDA pipeline adapter",
            reprojected_device_file_executor_reason:
                "no qualified decode-to-cugeo-proj CUDA pipeline adapter",
            orthorectified_device_file_executor_reason:
                "no qualified bounded nvTIFF-to-W1 CUDA pipeline adapter",
            spill: false,
            runtime_fallback: false,
            gpu: false,
            gds: false,
        }
    }
}

/// Tile selection and hard active-payload budget policy for a sealed host
/// pipeline. Registry/schedule metadata and receipt vectors are control-plane
/// allocations outside this budget; reducer/candidate/source buffers, source
/// cache capacity, TIFF transient storage, and caller destinations are inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositePipelineOptions {
    pub memory_budget_bytes: usize,
    pub preferred_tile: TileShape,
    pub minimum_tile: TileShape,
    /// Explicit allowance for allocator bookkeeping and other non-payload
    /// control data. It is included in every scheduled tile.
    pub allocator_slack_bytes: usize,
}

impl CompositePipelineOptions {
    pub fn new(
        memory_budget_bytes: usize,
        preferred_tile: TileShape,
        minimum_tile: TileShape,
    ) -> Result<Self> {
        if memory_budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "composite pipeline memory budget must be nonzero".into(),
            ));
        }
        Ok(Self {
            memory_budget_bytes,
            preferred_tile,
            minimum_tile,
            allocator_slack_bytes: 64 * 1024,
        })
    }

    pub const fn with_allocator_slack_bytes(mut self, bytes: usize) -> Self {
        self.allocator_slack_bytes = bytes;
        self
    }
}

/// Mutable scene-registration phase. Sealing consumes this value, so a scene
/// sequence used by an execution cannot subsequently change.
#[derive(Debug)]
pub struct CompositePipelineBuilder {
    plan: CompositePlan,
    options: CompositePipelineOptions,
    registry: SceneRegistryBuilder,
    #[cfg(feature = "orthorect")]
    orthorect_terrain: HashMap<SceneId, OrthorectifyTerrainSource>,
}

impl CompositePipelineBuilder {
    pub fn new(plan: CompositePlan, options: CompositePipelineOptions) -> Result<Self> {
        let schema = CandidateRasterSchema {
            imagery_dtype: plan.candidate().dtype,
            imagery_bands: plan.candidate().bands,
            has_validity: false,
            has_status: true,
            qa_dtype: None,
            quality_dtype: None,
            index_dtype: None,
        };
        Self::new_with_schema(plan, schema, options)
    }

    /// Construct with an explicit registered-source schema. Every validity,
    /// QA, quality, and index input must be supplied by the scene as a typed,
    /// retained scalar source; mapped fields also declare interpolation.
    pub fn new_with_schema(
        plan: CompositePlan,
        schema: CandidateRasterSchema,
        options: CompositePipelineOptions,
    ) -> Result<Self> {
        schema.validate()?;
        if (schema.imagery_dtype, schema.imagery_bands)
            != (plan.candidate().dtype, plan.candidate().bands)
        {
            return Err(Error::InvalidArgument(
                "pipeline registered imagery schema does not match the composite candidate schema"
                    .into(),
            ));
        }
        validate_reducer_inputs(&plan, schema)?;
        let registry =
            SceneRegistryBuilder::new(schema, plan.output().width, plan.output().height)?;
        Ok(Self {
            plan,
            options,
            registry,
            #[cfg(feature = "orthorect")]
            orthorect_terrain: HashMap::new(),
        })
    }

    pub fn add_scene(&mut self, scene: SceneRegistration) -> Result<()> {
        #[cfg(feature = "orthorect")]
        if scene.geometry.kind() == GeometryKind::Orthorectify {
            return Err(Error::InvalidArgument(
                "orthorectified scenes require add_orthorectified_scene with a retained terrain source"
                    .into(),
            ));
        }
        validate_scene_source(&scene)?;
        validate_scene_provenance(&scene)?;
        self.registry.add(scene)
    }

    /// Register the concrete DEM file needed by a W1 orthorectification
    /// geometry. Imagery remains the scene's normal retained source.
    #[cfg(feature = "orthorect")]
    pub fn add_orthorectified_scene(
        &mut self,
        scene: SceneRegistration,
        terrain: Arc<crate::RasterSource>,
        terrain_image_index: usize,
    ) -> Result<()> {
        let ortho = scene.geometry.as_orthorectify().ok_or_else(|| {
            Error::InvalidArgument(
                "add_orthorectified_scene requires orthorectification geometry".into(),
            )
        })?;
        validate_scene_source(&scene)?;
        validate_scene_provenance(&scene)?;
        validate_orthorect_imagery(&scene, ortho)?;
        validate_orthorect_terrain(ortho, &terrain, terrain_image_index)?;
        let scene_id = scene.id;
        self.registry.add(scene)?;
        self.orthorect_terrain.insert(
            scene_id,
            OrthorectifyTerrainSource {
                source: terrain,
                image_index: terrain_image_index,
            },
        );
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.registry.len()
    }

    pub fn is_empty(&self) -> bool {
        self.registry.is_empty()
    }

    pub fn seal(self) -> Result<CompositePipeline> {
        let registry = self.registry.seal()?;
        let source_cache_capacity_bytes = unique_source_cache_capacity(
            &registry,
            #[cfg(feature = "orthorect")]
            &self.orthorect_terrain,
        )?;
        let output = TileShape::new(self.plan.output().width, self.plan.output().height)
            .map_err(Error::from)?;
        let scheduler = ByteBoundedScheduler::new(
            output,
            self.options.preferred_tile,
            self.options.minimum_tile,
            self.options.memory_budget_bytes,
        )
        .map_err(Error::from)?;
        let schedule = scheduler
            .plan(|region| {
                pipeline_allocations(
                    &self.plan,
                    &registry,
                    region,
                    source_cache_capacity_bytes,
                    self.options.allocator_slack_bytes,
                    #[cfg(feature = "orthorect")]
                    &self.orthorect_terrain,
                )
                .map_err(schedule_error)
            })
            .map_err(Error::from)?;
        Ok(CompositePipeline {
            plan: self.plan,
            options: self.options,
            registry,
            schedule,
            source_cache_capacity_bytes,
            #[cfg(feature = "orthorect")]
            orthorect_terrain: self.orthorect_terrain,
        })
    }
}

/// Immutable file-backed pipeline. All executions use the registry's sealed
/// ordinal order and one of the pre-admitted scheduled tiles.
#[derive(Clone, Debug)]
pub struct CompositePipeline {
    plan: CompositePlan,
    options: CompositePipelineOptions,
    registry: SceneRegistry,
    schedule: ByteBoundedSchedule,
    source_cache_capacity_bytes: usize,
    #[cfg(feature = "orthorect")]
    orthorect_terrain: HashMap<SceneId, OrthorectifyTerrainSource>,
}

#[cfg(feature = "orthorect")]
#[derive(Clone)]
struct OrthorectifyTerrainSource {
    source: Arc<crate::RasterSource>,
    image_index: usize,
}

#[cfg(feature = "orthorect")]
impl std::fmt::Debug for OrthorectifyTerrainSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OrthorectifyTerrainSource")
            .field("path", &self.source.path())
            .field("image_index", &self.image_index)
            .finish()
    }
}

impl CompositePipeline {
    pub const fn plan(&self) -> &CompositePlan {
        &self.plan
    }

    pub const fn options(&self) -> &CompositePipelineOptions {
        &self.options
    }

    pub const fn registry(&self) -> &SceneRegistry {
        &self.registry
    }

    pub const fn schedule(&self) -> &ByteBoundedSchedule {
        &self.schedule
    }

    pub const fn capabilities(&self) -> CompositePipelineCapabilities {
        CompositePipelineCapabilities::native_host()
    }

    pub fn explain_json(&self) -> String {
        #[cfg(feature = "orthorect")]
        let orthorect_adapter = "host-w1-native-tiff-exact-roi";
        #[cfg(not(feature = "orthorect"))]
        let orthorect_adapter = "feature-disabled";
        format!(
            concat!(
                "{{\"schema_version\":1,\"state\":\"sealed\",",
                "\"orchestration_role\":\"acceptance-driver-convenience\",",
                "\"execution\":\"host-output-tile-streaming\",",
                "\"scene_cube\":false,\"spill\":false,\"fallback\":false,",
                "\"gpu\":false,\"gds\":false,\"storage\":\"native-file\",",
                "\"container\":\"native-tiff\",",
                "\"decode\":\"native-tiff-uncompressed\",",
                "\"scene_count\":{},\"passes\":{},",
                "\"tile_size\":[{},{}],\"tile_count\":{},",
                "\"memory_budget_scope\":\"active-payload\",",
                "\"memory_budget_bytes\":{},\"peak_live_bytes\":{},",
                "\"source_cache_capacity_bytes\":{},",
                "\"aligned_candidate_scalar_sources\":true,",
                "\"affine_candidate_scalar_sources\":true,",
                "\"reprojected_candidate_scalar_sources\":{},",
                "\"orthorectified_candidate_scalar_sources\":{},",
                "\"aligned_device_file_executor\":false,",
                "\"aligned_device_file_executor_reason\":\"{}\",",
                "\"affine_device_file_executor_reason\":\"{}\",",
                "\"reprojected_device_file_executor_reason\":\"{}\",",
                "\"orthorectified_device_file_executor_reason\":\"{}\",",
                "\"orthorect_adapter\":\"{}\"}}"
            ),
            self.registry.len(),
            self.plan.reducer().pass_count(),
            self.schedule.selected.width,
            self.schedule.selected.height,
            self.schedule.tiles.len(),
            self.options.memory_budget_bytes,
            self.schedule.peak_live_bytes,
            self.source_cache_capacity_bytes,
            true,
            cfg!(feature = "orthorect"),
            self.capabilities().aligned_device_file_executor_reason,
            self.capabilities().affine_device_file_executor_reason,
            self.capabilities().reprojected_device_file_executor_reason,
            self.capabilities()
                .orthorectified_device_file_executor_reason,
            orthorect_adapter,
        )
    }

    pub fn execute_host_tile(
        &self,
        tile: CompositeTile,
        output: &mut CompositeOutputMut<'_>,
        cancellation: Option<&PipelineCancellationToken>,
    ) -> Result<PipelineHostOutcome> {
        let scheduled = self
            .schedule
            .tiles
            .iter()
            .find(|scheduled| composite_tile(scheduled.region) == tile)
            .ok_or_else(|| {
                Error::InvalidArgument(
                    "host execution tile is not an exact tile in the sealed schedule".into(),
                )
            })?;
        let mut buffers = self.create_host_buffers()?;
        self.execute_scheduled_host(scheduled, output, cancellation, &mut buffers)
    }

    pub fn execute_host_tile_at(
        &self,
        tile_index: usize,
        output: &mut CompositeOutputMut<'_>,
        cancellation: Option<&PipelineCancellationToken>,
    ) -> Result<PipelineHostOutcome> {
        let scheduled = self.schedule.tiles.get(tile_index).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "composite pipeline tile index {tile_index} is out of range"
            ))
        })?;
        let mut buffers = self.create_host_buffers()?;
        self.execute_scheduled_host(scheduled, output, cancellation, &mut buffers)
    }

    /// Allocate a caller-retained arena large enough for every statically
    /// admitted tile. Reusing this value avoids rebuilding reducer and
    /// candidate allocations between tile executions.
    pub fn create_host_buffers(&self) -> Result<CompositePipelineHostBuffers> {
        let mut capacities = ExecutionCapacities::default();
        for tile in &self.schedule.tiles {
            capacities.max_assign(execution_capacities(&tile.bytes)?);
        }
        CompositePipelineHostBuffers::new(self.plan.candidate().dtype, capacities)
    }

    pub fn execute_host_tile_at_with_buffers(
        &self,
        tile_index: usize,
        output: &mut CompositeOutputMut<'_>,
        buffers: &mut CompositePipelineHostBuffers,
        cancellation: Option<&PipelineCancellationToken>,
    ) -> Result<PipelineHostOutcome> {
        let scheduled = self.schedule.tiles.get(tile_index).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "composite pipeline tile index {tile_index} is out of range"
            ))
        })?;
        self.execute_scheduled_host(scheduled, output, cancellation, buffers)
    }

    fn execute_scheduled_host(
        &self,
        scheduled: &ScheduledTile,
        output: &mut CompositeOutputMut<'_>,
        cancellation: Option<&PipelineCancellationToken>,
        host_buffers: &mut CompositePipelineHostBuffers,
    ) -> Result<PipelineHostOutcome> {
        let tile = composite_tile(scheduled.region);
        validate_output(&self.plan, tile, output)?;
        let tile_bounds = pixel_bounds(scheduled.region)?;
        let scenes = self.registry.scenes_overlapping(tile_bounds)?;
        let capacities = execution_capacities(&scheduled.bytes)?;
        host_buffers.require(self.plan.candidate().dtype, capacities)?;
        let prior_executions = host_buffers.executions;
        host_buffers.executions = host_buffers.executions.saturating_add(1);
        let workspace_bytes = self.plan.state_layout(tile)?.bytes;
        let (buffers, workspace) = (&mut host_buffers.candidate, &mut host_buffers.workspace);
        let mut session = self
            .plan
            .begin_host_in(tile, &mut workspace.as_mut_bytes()[..workspace_bytes])?;
        let mut receipt = PipelineReceipt::new(
            tile,
            scheduled.bytes.clone(),
            self.options.memory_budget_bytes,
            self.registry.len(),
            scenes.len(),
            self.plan.reducer().pass_count(),
            candidate_order_hash(&scenes),
            capacities,
        );
        receipt.memory.arena_reused = prior_executions != 0;
        receipt.memory.arena_prior_executions = prior_executions;

        if cancellation.is_some_and(PipelineCancellationToken::is_cancelled) {
            receipt.cancellation_checks += 1;
            let composite = session.cancel()?;
            receipt.composite = Some(composite);
            receipt.state = PipelineExecutionState::Cancelled;
            return Ok(PipelineHostOutcome::Cancelled(receipt));
        }

        for pass in 0..self.plan.reducer().pass_count() {
            for scene in &scenes {
                receipt.cancellation_checks += 1;
                if cancellation.is_some_and(PipelineCancellationToken::is_cancelled) {
                    let composite = session.cancel()?;
                    receipt.composite = Some(composite);
                    receipt.state = PipelineExecutionState::Cancelled;
                    return Ok(PipelineHostOutcome::Cancelled(receipt));
                }

                let planning_start = Instant::now();
                let scene_plan = plan_scene(scene, tile_bounds)?;
                receipt
                    .stages
                    .planning
                    .record(planning_start.elapsed(), 0, 0)?;
                receipt.geometry.record(scene.geometry().kind());
                prepare_scene_candidate(
                    scene,
                    &scene_plan,
                    tile_bounds,
                    buffers,
                    &mut receipt,
                    #[cfg(feature = "orthorect")]
                    &self.orthorect_terrain,
                    #[cfg(feature = "orthorect")]
                    self.options.minimum_tile,
                )?;

                receipt.cancellation_checks += 1;
                if cancellation.is_some_and(PipelineCancellationToken::is_cancelled) {
                    let composite = session.cancel()?;
                    receipt.composite = Some(composite);
                    receipt.state = PipelineExecutionState::Cancelled;
                    return Ok(PipelineHostOutcome::Cancelled(receipt));
                }

                let provenance = Provenance::new(
                    scene.id().get(),
                    scene
                        .acquisition_time()
                        .expect("pipeline provenance was validated")
                        .unix_nanoseconds(),
                    scene.ordinal().get(),
                );
                let candidate_sources = scene.source().candidate_sources();
                let tile_pixels = tile.pixel_count()?;
                let tile_samples = tile_pixels
                    .checked_mul(self.plan.candidate().bands)
                    .ok_or_else(|| {
                        Error::ResourceLimit("candidate tile samples overflow".into())
                    })?;
                let mut candidate =
                    CompositeCandidate::new(&buffers.values[..tile_samples], provenance)
                        .with_status(&buffers.candidate_status[..tile_pixels]);
                if candidate_sources.validity.is_some() {
                    candidate = candidate
                        .with_validity(&buffers.candidate_validity[..tile_pixels.div_ceil(8)]);
                }
                if candidate_sources.qa.is_some() {
                    candidate = candidate.with_qa_class(&buffers.candidate_qa[..tile_pixels]);
                }
                if candidate_sources.quality.is_some() {
                    candidate = candidate.with_score(&buffers.candidate_quality[..tile_pixels]);
                }
                if candidate_sources.index.is_some() {
                    candidate = candidate
                        .with_key(&buffers.candidate_index[..tile_pixels])
                        .with_metric(&buffers.candidate_index[..tile_pixels]);
                }
                let accumulate_start = Instant::now();
                session.accumulate(&candidate)?;
                receipt.stages.accumulate.record(
                    accumulate_start.elapsed(),
                    tile_samples * size_of::<f64>(),
                    0,
                )?;
                receipt.backpressure.submission_boundaries = receipt
                    .backpressure
                    .submission_boundaries
                    .checked_add(1)
                    .ok_or_else(|| {
                        Error::ResourceLimit("submission-boundary count overflows".into())
                    })?;
                receipt.backpressure.maximum_in_flight_candidates = 1;
                if receipt.backpressure.submission_boundaries > 1 {
                    receipt.backpressure.recycled_candidate_buffers += 1;
                }
            }
            if pass + 1 < self.plan.reducer().pass_count() {
                let replay_start = Instant::now();
                session.next_pass()?;
                receipt
                    .stages
                    .replay_transition
                    .record(replay_start.elapsed(), 0, 0)?;
            }
        }

        let finalize_start = Instant::now();
        let composite = session.finalize(output)?;
        receipt.stages.finalize.record(
            finalize_start.elapsed(),
            0,
            output_bytes(&self.plan, tile)?,
        )?;
        receipt.composite = Some(composite);
        receipt.state = PipelineExecutionState::Completed;
        Ok(PipelineHostOutcome::Completed(receipt))
    }
}
