// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Friendly name for an immutable temporal-composition definition.
///
/// [`CompositePlan`] remains available at both its original root path and this
/// module path for source compatibility.
pub type TemporalComposite = CompositePlan;

/// The output grid and value schema of a composite.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridSchema {
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub dtype: DataType,
    /// Pixel-corner affine transform `[c, a, b, f, d, e]`.
    pub transform: [f64; 6],
    pub epsg: Option<u32>,
}

impl GridSchema {
    pub fn new(
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
        transform: [f64; 6],
        epsg: Option<u32>,
    ) -> Result<Self> {
        if width == 0 || height == 0 || bands == 0 {
            return Err(Error::InvalidArgument(
                "composite grid dimensions and bands must be nonzero".into(),
            ));
        }
        if transform.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument(
                "composite grid transform coefficients must be finite".into(),
            ));
        }
        if epsg == Some(0) {
            return Err(Error::InvalidArgument(
                "composite grid EPSG code must be nonzero when present".into(),
            ));
        }
        Ok(Self {
            width,
            height,
            bands,
            dtype,
            transform,
            epsg,
        })
    }

    pub fn pixel_count(&self) -> Result<usize> {
        self.width.checked_mul(self.height).ok_or_else(|| {
            Error::ResourceLimit("composite grid pixel count overflows size_t".into())
        })
    }
}

/// The value schema required of each already-aligned candidate tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterSchema {
    pub bands: usize,
    pub dtype: DataType,
}

impl RasterSchema {
    pub fn new(bands: usize, dtype: DataType) -> Result<Self> {
        if bands == 0 {
            return Err(Error::InvalidArgument(
                "candidate raster bands must be nonzero".into(),
            ));
        }
        Ok(Self { bands, dtype })
    }
}

/// One non-empty output tile, expressed in the plan's grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositeTile {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl CompositeTile {
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn pixel_count(&self) -> Result<usize> {
        self.width.checked_mul(self.height).ok_or_else(|| {
            Error::ResourceLimit("composite tile pixel count overflows size_t".into())
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneOrderPolicy {
    /// The submitted order is authoritative. Multipass replay still has to
    /// reproduce the identical provenance-token sequence.
    CallerOrder,
    /// Scene ordinals must increase strictly within every pass.
    StrictlyIncreasingOrdinal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuplicateScenePolicy {
    Allow,
    Reject,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpstreamFailurePolicy {
    /// Collapse all non-valid upstream statuses into one receipt counter.
    CollapseIntoInvalid,
    /// Preserve aggregate rejection counts by upstream failure reason.
    RetainInReceipt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositePolicy {
    pub scene_order: SceneOrderPolicy,
    pub duplicate_scenes: DuplicateScenePolicy,
    pub upstream_failures: UpstreamFailurePolicy,
    /// Optional hard ceiling for the queried reducer state of one tile.
    pub max_workspace_bytes: Option<usize>,
}

impl Default for CompositePolicy {
    fn default() -> Self {
        Self {
            scene_order: SceneOrderPolicy::StrictlyIncreasingOrdinal,
            duplicate_scenes: DuplicateScenePolicy::Reject,
            upstream_failures: UpstreamFailurePolicy::RetainInReceipt,
            max_workspace_bytes: None,
        }
    }
}

/// Optional caller outputs. Core imagery, validity, status, and count are
/// always produced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OutputProducts {
    pub scene_id: bool,
    pub timestamp: bool,
    pub scene_ordinal: bool,
    pub selected_key: bool,
    pub uncertainty: bool,
}

/// Exact caller-workspace layout for a composite tile.
#[derive(Clone, Debug)]
pub struct CompositeStateLayout {
    pub tile: CompositeTile,
    pub pixel_count: usize,
    pub alignment: usize,
    pub bytes: usize,
    pub reducer_core_bytes: usize,
    pub reducer_bytes: usize,
    pub retained_upstream_status_offset: Option<usize>,
    pub retained_upstream_status_bytes: usize,
    pub effective_validity_offset: usize,
    pub effective_validity_bytes: usize,
    pub reducer: ReducerStateLayout,
}

impl CompositeStateLayout {
    pub fn explain_json(&self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":1,\"storage\":\"caller-owned-host\",",
                "\"tile\":[{},{},{},{}],\"pixel_count\":{},",
                "\"alignment\":{},\"bytes\":{},\"reducer_core_bytes\":{},\"reducer_bytes\":{},",
                "\"retained_upstream_status\":{{\"offset\":{},\"bytes\":{}}},",
                "\"effective_validity\":{{\"offset\":{},\"bytes\":{}}},",
                "\"workspace_hidden_bytes\":0}}"
            ),
            self.tile.x,
            self.tile.y,
            self.tile.width,
            self.tile.height,
            self.pixel_count,
            self.alignment,
            self.bytes,
            self.reducer_core_bytes,
            self.reducer_bytes,
            self.retained_upstream_status_offset
                .map_or_else(|| "null".into(), |offset| offset.to_string()),
            self.retained_upstream_status_bytes,
            self.effective_validity_offset,
            self.effective_validity_bytes,
        )
    }
}

#[derive(Clone, Debug)]
pub struct CompositePlan {
    output: GridSchema,
    candidate: RasterSchema,
    reducer: Reducer,
    policy: CompositePolicy,
    products: OutputProducts,
}

impl CompositePlan {
    pub fn new(
        output: GridSchema,
        candidate: RasterSchema,
        reducer: Reducer,
        policy: CompositePolicy,
        products: OutputProducts,
    ) -> Result<Self> {
        if output.bands != candidate.bands || output.dtype != candidate.dtype {
            return Err(Error::InvalidArgument(
                "composite output and candidate value schemas must match".into(),
            ));
        }
        if reducer.bands() != candidate.bands || reducer.dtype() != candidate.dtype {
            return Err(Error::InvalidArgument(
                "reducer bands and dtype must match the candidate schema".into(),
            ));
        }
        if policy.max_workspace_bytes == Some(0) {
            return Err(Error::InvalidArgument(
                "composite workspace limit must be nonzero when present".into(),
            ));
        }
        if policy.scene_order != SceneOrderPolicy::StrictlyIncreasingOrdinal {
            return Err(Error::Unsupported(
                "the current host reducer requires strictly increasing scene ordinals".into(),
            ));
        }
        if policy.duplicate_scenes != DuplicateScenePolicy::Reject {
            return Err(Error::Unsupported(
                "the current host reducer requires unique stable scene IDs".into(),
            ));
        }
        if (products.scene_id || products.timestamp || products.scene_ordinal)
            && !reducer.supports_provenance()
        {
            return Err(Error::Unsupported(
                "the reducer does not produce selected-scene provenance".into(),
            ));
        }
        if products.selected_key && !reducer.supports_selected_key() {
            return Err(Error::Unsupported(
                "the reducer does not produce a selected key".into(),
            ));
        }
        if products.uncertainty && !reducer.supports_uncertainty() {
            return Err(Error::Unsupported(
                "the reducer does not produce uncertainty".into(),
            ));
        }
        Ok(Self {
            output,
            candidate,
            reducer,
            policy,
            products,
        })
    }

    pub const fn output(&self) -> &GridSchema {
        &self.output
    }

    pub const fn candidate(&self) -> &RasterSchema {
        &self.candidate
    }

    pub const fn policy(&self) -> &CompositePolicy {
        &self.policy
    }

    pub const fn products(&self) -> &OutputProducts {
        &self.products
    }

    pub const fn reducer(&self) -> &Reducer {
        &self.reducer
    }

    pub fn state_layout(&self, tile: CompositeTile) -> Result<CompositeStateLayout> {
        self.validate_tile(tile)?;
        let pixel_count = tile.pixel_count()?;
        let reducer_core = self.reducer.state_layout(pixel_count)?;
        let reducer_core_bytes = self.reducer.state_bytes(pixel_count)?;
        let retain_upstream_status =
            self.policy.upstream_failures == UpstreamFailurePolicy::RetainInReceipt;
        let reducer = if retain_upstream_status {
            self.reducer
                .state_layout_with_retained_upstream_status(pixel_count)?
        } else {
            reducer_core.clone()
        };
        let reducer_bytes = reducer.bytes;
        let retained_upstream_status =
            reducer.region(crate::reducer::StateRegionKind::RetainedUpstreamStatus);
        let retained_upstream_status_offset = retained_upstream_status.map(|region| region.offset);
        let retained_upstream_status_bytes =
            retained_upstream_status.map_or(0, |region| region.bytes);
        let effective_validity_bytes = pixel_count.div_ceil(8);
        let effective_validity_offset = reducer_bytes;
        let bytes = effective_validity_offset
            .checked_add(effective_validity_bytes)
            .ok_or_else(|| Error::ResourceLimit("composite state size overflows size_t".into()))?;
        let alignment = self.reducer.state_alignment();
        if reducer_core.pixel_count != pixel_count
            || reducer_core.bytes != reducer_core_bytes
            || reducer_core.alignment != alignment
            || reducer.pixel_count != pixel_count
            || reducer.alignment != alignment
            || retained_upstream_status_bytes
                != if retain_upstream_status {
                    pixel_count
                } else {
                    0
                }
            || retained_upstream_status_offset
                != retain_upstream_status.then_some(reducer_core_bytes)
        {
            return Err(Error::Internal(
                "reducer state layout and byte/alignment queries disagree".into(),
            ));
        }
        if self
            .policy
            .max_workspace_bytes
            .is_some_and(|limit| bytes > limit)
        {
            return Err(Error::ResourceLimit(format!(
                "composite tile {}x{} needs {bytes} host workspace bytes but policy limit is {}",
                tile.width,
                tile.height,
                self.policy.max_workspace_bytes.expect("checked present"),
            )));
        }
        Ok(CompositeStateLayout {
            tile,
            pixel_count,
            alignment,
            bytes,
            reducer_core_bytes,
            reducer_bytes,
            retained_upstream_status_offset,
            retained_upstream_status_bytes,
            effective_validity_offset,
            effective_validity_bytes,
            reducer,
        })
    }

    /// Begin a session backed by exactly the reducer state allocated internally.
    pub fn begin_host(&self, tile: CompositeTile) -> Result<CompositeHostSession<'static>> {
        let layout = self.state_layout(tile)?;
        let reducer_session = self.reducer.begin_host(layout.pixel_count)?;
        let retained_upstream_status = (layout.retained_upstream_status_bytes != 0)
            .then(|| CompositeScratch::Owned(vec![0; layout.retained_upstream_status_bytes]));
        let scratch = CompositeScratch::Owned(vec![0; layout.effective_validity_bytes]);
        Ok(CompositeHostSession::new(
            self.clone(),
            layout,
            reducer_session,
            retained_upstream_status,
            scratch,
            None,
        ))
    }

    /// Begin a session over caller-owned storage. Only the authoritative
    /// `layout.bytes` prefix is used; a larger extent is accepted and reported
    /// separately from the required size.
    pub fn begin_host_in<'a>(
        &self,
        tile: CompositeTile,
        workspace: &'a mut [u8],
    ) -> Result<CompositeHostSession<'a>> {
        let layout = self.state_layout(tile)?;
        if workspace.len() < layout.bytes {
            return Err(Error::Buffer(format!(
                "composite host workspace needs {} bytes but extent is {}",
                layout.bytes,
                workspace.len(),
            )));
        }
        if layout.bytes != 0 && (workspace.as_ptr() as usize) % layout.alignment != 0 {
            return Err(Error::Buffer(format!(
                "composite host workspace must be aligned to {} bytes",
                layout.alignment
            )));
        }
        let workspace_extent = workspace.len();
        let (reducer_workspace, tail) =
            workspace[..layout.bytes].split_at_mut(layout.reducer_core_bytes);
        let extension_bytes = layout.reducer_bytes - layout.reducer_core_bytes;
        let (reducer_extension, scratch_bytes) = tail.split_at_mut(extension_bytes);
        let retained_upstream_status = layout.retained_upstream_status_offset.map(|offset| {
            let relative = offset - layout.reducer_core_bytes;
            CompositeScratch::Borrowed(
                &mut reducer_extension[relative..relative + layout.retained_upstream_status_bytes],
            )
        });
        let scratch =
            CompositeScratch::Borrowed(&mut scratch_bytes[..layout.effective_validity_bytes]);
        let reducer_session = self
            .reducer
            .begin_host_in(layout.pixel_count, reducer_workspace)?;
        Ok(CompositeHostSession::new(
            self.clone(),
            layout,
            reducer_session,
            retained_upstream_status,
            scratch,
            Some(workspace_extent),
        ))
    }

    pub fn explain_json(&self) -> String {
        let order = match self.policy.scene_order {
            SceneOrderPolicy::CallerOrder => "caller",
            SceneOrderPolicy::StrictlyIncreasingOrdinal => "strict-ordinal",
        };
        let duplicates = match self.policy.duplicate_scenes {
            DuplicateScenePolicy::Allow => "allow",
            DuplicateScenePolicy::Reject => "reject",
        };
        let upstream = match self.policy.upstream_failures {
            UpstreamFailurePolicy::CollapseIntoInvalid => "collapse-into-invalid",
            UpstreamFailurePolicy::RetainInReceipt => "retain-in-receipt",
        };
        let workspace_limit = self
            .policy
            .max_workspace_bytes
            .map_or_else(|| "null".into(), |value| value.to_string());
        format!(
            concat!(
                "{{\"schema_version\":1,\"execution\":\"host-streaming\",",
                "\"scene_cube\":false,\"output_shape\":[{},{},{}],",
                "\"candidate_dtype\":\"{:?}\",\"passes\":{},",
                "\"scene_order\":\"{}\",\"duplicate_scenes\":\"{}\",",
                "\"upstream_failures\":\"{}\",\"workspace_limit_bytes\":{},",
                "\"pixel_contract\":1}}"
            ),
            self.output.height,
            self.output.width,
            self.output.bands,
            self.candidate.dtype,
            self.reducer.pass_count(),
            order,
            duplicates,
            upstream,
            workspace_limit,
        )
    }

    /// Additive plan-time dispatch contract. Concrete layouts and routes are
    /// deliberately deferred until validated runtime strides are available.
    pub fn dispatch_plan_json(&self) -> String {
        format!(
            concat!(
                "{{\"schema_version\":2,\"kind\":\"composite-plan\",",
                "\"candidate_dtype\":\"{:?}\",\"output_dtype\":\"{:?}\",",
                "\"bands\":{},\"passes\":{},",
                "\"route_source\":\"validated-runtime-strides\",",
                "\"source_layout\":null,\"destination_layout\":null,",
                "\"selected_route\":\"deferred\",",
                "\"host_backend\":true,\"cuda_backend_built\":{},",
                "\"recognized_layouts\":[\"single-band\",\"bip\",\"bsq\"],",
                "\"generic_fallback_layouts\":[\"bil\",\"general-strided\"],",
                "\"hidden_layout_conversion\":false,",
                "\"layout_conversion_bytes\":0,",
                "\"semantic_conversion_accounting\":\"separate-at-execution\"}}"
            ),
            self.candidate.dtype,
            self.output.dtype,
            self.candidate.bands,
            self.reducer.pass_count(),
            cfg!(feature = "cuda"),
        )
    }

    fn validate_tile(&self, tile: CompositeTile) -> Result<()> {
        if tile.width == 0 || tile.height == 0 {
            return Err(Error::InvalidArgument(
                "composite tile dimensions must be nonzero".into(),
            ));
        }
        let x1 = tile
            .x
            .checked_add(tile.width)
            .ok_or_else(|| Error::InvalidArgument("composite tile x extent overflows".into()))?;
        let y1 = tile
            .y
            .checked_add(tile.height)
            .ok_or_else(|| Error::InvalidArgument("composite tile y extent overflows".into()))?;
        if x1 > self.output.width || y1 > self.output.height {
            return Err(Error::InvalidArgument(
                "composite tile is outside the planned output grid".into(),
            ));
        }
        Ok(())
    }
}
