// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostSessionState {
    Accumulating,
    Finalized,
    Cancelled,
    Failed,
    Released,
}

/// A bounded-memory host session. Pixel-dependent state lives entirely in the
/// reducer workspace. `seen_scene_ids` and replay metadata are O(scene count),
/// never O(scene count * tile pixels).
pub struct CompositeHostSession<'a> {
    plan: CompositePlan,
    layout: CompositeStateLayout,
    reducer_session: Option<ReducerHostSession<'a>>,
    retained_upstream_status: Option<CompositeScratch<'a>>,
    effective_validity: CompositeScratch<'a>,
    lifecycle: HostSessionState,
    workspace_extent: usize,
    seen_scene_ids: HashSet<u64>,
    last_ordinal: Option<u64>,
    first_pass_candidates: Option<usize>,
    replay: Vec<CompositeReplayToken>,
    replay_cursor: usize,
    receipt: CompositeReceipt,
    dispatch_receipt: CompositeDispatchReceipt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompositeReplayToken {
    provenance: Provenance,
    content_hash: u64,
}

enum CompositeScratch<'a> {
    Owned(Vec<u8>),
    Borrowed(&'a mut [u8]),
}

impl CompositeScratch<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(bytes) => bytes,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(bytes) => bytes,
        }
    }
}

impl<'a> CompositeHostSession<'a> {
    fn new(
        plan: CompositePlan,
        layout: CompositeStateLayout,
        reducer_session: ReducerHostSession<'a>,
        mut retained_upstream_status: Option<CompositeScratch<'a>>,
        effective_validity: CompositeScratch<'a>,
        workspace_extent: Option<usize>,
    ) -> Self {
        if let Some(status) = retained_upstream_status.as_mut() {
            status.as_mut_slice().fill(CandidateStatus::Valid as u8);
        }
        let required_passes = plan.reducer.pass_count();
        let receipt = CompositeReceipt {
            tile: layout.tile,
            lifecycle: HostSessionState::Accumulating,
            required_passes,
            current_pass: 0,
            passes_completed: 0,
            candidate_submissions: 0,
            primary_candidates: 0,
            replay_candidates: 0,
            candidate_pixel_submissions: 0,
            accepted_candidate_pixels: 0,
            rejections: RejectionCounts::default(),
            output_valid_pixels: 0,
            output_no_observations: 0,
            output_numerical_failures: 0,
            workspace_required_bytes: layout.bytes,
            workspace_extent_bytes: workspace_extent.unwrap_or(layout.bytes),
        };
        let dispatch_receipt = CompositeDispatchReceipt::host(&plan, &layout, workspace_extent);
        Self {
            plan,
            layout,
            reducer_session: Some(reducer_session),
            retained_upstream_status,
            effective_validity,
            lifecycle: HostSessionState::Accumulating,
            workspace_extent: receipt.workspace_extent_bytes,
            seen_scene_ids: HashSet::new(),
            last_ordinal: None,
            first_pass_candidates: None,
            replay: Vec::new(),
            replay_cursor: 0,
            receipt,
            dispatch_receipt,
        }
    }

    pub const fn state(&self) -> HostSessionState {
        self.lifecycle
    }

    pub const fn tile(&self) -> CompositeTile {
        self.layout.tile
    }

    pub fn current_pass(&self) -> usize {
        self.reducer_session
            .as_ref()
            .map_or(self.receipt.current_pass, ReducerHostSession::current_pass)
    }

    pub fn receipt(&self) -> CompositeReceipt {
        let mut receipt = self.receipt.clone();
        receipt.lifecycle = self.lifecycle;
        receipt.current_pass = self.current_pass();
        receipt.workspace_extent_bytes = self.workspace_extent;
        receipt
    }

    /// Additive route/accounting receipt. The stable v1 lifecycle receipt is
    /// available through [`Self::receipt`] unchanged.
    pub fn dispatch_receipt(&self) -> CompositeDispatchReceipt {
        let mut receipt = self.dispatch_receipt.clone();
        if matches!(self.lifecycle, HostSessionState::Finalized) {
            receipt.completion_observed = true;
        }
        receipt
    }

    pub fn accumulate(&mut self, candidate: &CompositeCandidate<'_>) -> Result<()> {
        self.require_accumulating("accumulate")?;
        self.validate_candidate(candidate)?;
        self.validate_order(candidate.provenance)?;
        let content_hash = if self.plan.reducer.pass_count() > 1 {
            candidate_fingerprint(candidate, self.layout.pixel_count)
        } else {
            0
        };
        let replay_token = CompositeReplayToken {
            provenance: candidate.provenance,
            content_hash,
        };
        self.validate_replay(replay_token)?;

        let (uses_effective_validity, accepted, rejected) =
            self.prepare_effective_validity(candidate)?;
        let next_dispatch = self.dispatch_after_candidate(candidate, accepted)?;
        let next_receipt = self.receipt_after_accumulation(accepted, rejected)?;
        let mut reducer_candidate = match candidate.values {
            CompositeCandidateValues::F64(values) => {
                ReducerCandidate::new(values, candidate.provenance)
            }
            CompositeCandidateValues::Raster(values) => {
                ReducerCandidate::from_raster(values, candidate.provenance)
            }
        };
        if uses_effective_validity {
            reducer_candidate =
                reducer_candidate.with_validity(self.effective_validity.as_mut_slice());
        }
        if let Some(key) = candidate.key {
            reducer_candidate = reducer_candidate.with_key(key);
        }
        if let Some(qa_class) = candidate.qa_class {
            reducer_candidate = reducer_candidate.with_qa_class(qa_class);
        }
        if let Some(score) = candidate.score {
            reducer_candidate = reducer_candidate.with_score(score);
        }
        if let Some(metric) = candidate.metric {
            reducer_candidate = reducer_candidate.with_metric(metric);
        }

        let started = Instant::now();
        self.reducer_session
            .as_mut()
            .expect("accumulating sessions retain reducer state")
            .accumulate_prehashed(&reducer_candidate, content_hash)?;
        self.commit_order(candidate.provenance);
        self.commit_replay(replay_token);
        self.receipt = next_receipt;
        self.dispatch_receipt = next_dispatch;
        self.dispatch_receipt.completion_time_ns = self
            .dispatch_receipt
            .completion_time_ns
            .saturating_add(duration_ns(started.elapsed()));
        Ok(())
    }

    pub fn next_pass(&mut self) -> Result<()> {
        self.require_accumulating("advance pass")?;
        let current_pass = self.active_session()?.current_pass();
        let required_passes = self.receipt.required_passes;
        if current_pass + 1 >= required_passes {
            return Err(Error::InvalidArgument(
                "composite reducer has no next pass".into(),
            ));
        }
        let current_candidates = self.active_session()?.accumulated_candidates();
        if current_pass == 0 {
            self.first_pass_candidates = Some(current_candidates);
        } else if Some(current_candidates) != self.first_pass_candidates
            || self.replay_cursor != self.replay.len()
        {
            return Err(Error::InvalidArgument(format!(
                "composite replay pass {current_pass} is incomplete: saw {current_candidates} candidates, expected {}",
                self.first_pass_candidates.expect("set after first pass")
            )));
        }
        self.active_session_mut()?.next_pass()?;
        self.receipt.passes_completed = current_pass + 1;
        self.receipt.current_pass = current_pass + 1;
        self.seen_scene_ids.clear();
        self.last_ordinal = None;
        self.replay_cursor = 0;
        Ok(())
    }

    pub fn finalize(&mut self, output: &mut CompositeOutputMut<'_>) -> Result<CompositeReceipt> {
        self.require_accumulating("finalize")?;
        self.validate_output(output)?;
        self.validate_complete_replay()?;
        let element = std::mem::size_of::<f64>();
        let pixel_stride = self.plan.output.bands.checked_mul(element).ok_or_else(|| {
            Error::ResourceLimit("composite f64 pixel stride overflows size_t".into())
        })?;
        let row_stride = self
            .layout
            .tile
            .width
            .checked_mul(pixel_stride)
            .ok_or_else(|| {
                Error::ResourceLimit("composite f64 row stride overflows size_t".into())
            })?;
        let destination = layout_receipt_from_validated_strides(
            self.layout.tile.width,
            self.layout.tile.height,
            self.plan.output.bands,
            row_stride,
            pixel_stride,
            element,
            element,
            CompositeDispatchRoute::HostF64Generic,
        )?;

        let started = Instant::now();
        let reducer_session = self
            .reducer_session
            .take()
            .expect("accumulating sessions retain reducer state");
        let result = {
            let mut reducer_output = ReducerOutputMut {
                values: &mut *output.values,
                validity: &mut *output.validity,
                status: output.status.reducer_reborrow(),
                count: &mut *output.count,
                scene_id: output.scene_id.as_deref_mut(),
                timestamp: output.timestamp.as_deref_mut(),
                scene_ordinal: output.scene_ordinal.as_deref_mut(),
                selected_key: output.selected_key.as_deref_mut(),
                uncertainty: output.uncertainty.as_deref_mut(),
            };
            reducer_session.finalize_into(&mut reducer_output)
        };
        if let Err(error) = result {
            self.lifecycle = HostSessionState::Failed;
            self.receipt.lifecycle = self.lifecycle;
            return Err(error);
        }
        self.apply_retained_upstream_status(&mut output.status);
        self.complete_receipt(&output.status);
        self.dispatch_receipt.destination = Some(destination);
        self.dispatch_receipt.completion_time_ns = self
            .dispatch_receipt
            .completion_time_ns
            .saturating_add(duration_ns(started.elapsed()));
        self.dispatch_receipt.completion_observed = true;
        Ok(self.receipt())
    }

    /// Finalize directly into a caller-owned native output raster without an
    /// intermediate tile allocation or normalization buffer.
    pub fn finalize_into_raster(
        &mut self,
        output: &mut CompositeRasterOutputMut<'_>,
    ) -> Result<CompositeReceipt> {
        self.require_accumulating("finalize")?;
        self.validate_raster_output(output)?;
        self.validate_complete_replay()?;
        let destination = native_layout_receipt(
            &output.values.as_raster(),
            host_route_for_layout(output.values.layout()?),
        )?;
        // Compute every fallible receipt field before handing ownership of
        // the reducer state to finalize. A receipt overflow must not occur
        // after the caller-owned output has been mutated.
        let values = self
            .layout
            .pixel_count
            .checked_mul(self.plan.output.bands)
            .ok_or_else(|| {
                Error::ResourceLimit("composite output sample count overflows size_t".into())
            })?;
        let semantic_input_bytes = values
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|value| u64::try_from(value).ok())
            .ok_or_else(|| {
                Error::ResourceLimit("composite semantic conversion bytes overflow".into())
            })?;
        let semantic_output_bytes = u64::try_from(destination.logical_bytes).map_err(|_| {
            Error::ResourceLimit("composite semantic conversion bytes overflow".into())
        })?;

        let started = Instant::now();
        let reducer_session = self
            .reducer_session
            .take()
            .expect("accumulating sessions retain reducer state");
        let result = {
            let mut reducer_output = ReducerRasterOutputMut {
                values: output.values.reborrow(),
                validity: &mut *output.validity,
                status: output.status.reducer_reborrow(),
                count: &mut *output.count,
                scene_id: output.scene_id.as_deref_mut(),
                timestamp: output.timestamp.as_deref_mut(),
                scene_ordinal: output.scene_ordinal.as_deref_mut(),
                selected_key: output.selected_key.as_deref_mut(),
                uncertainty: output.uncertainty.as_mut().map(RasterMut::reborrow),
            };
            reducer_session.finalize_into_raster(&mut reducer_output)
        };
        if let Err(error) = result {
            self.lifecycle = HostSessionState::Failed;
            self.receipt.lifecycle = self.lifecycle;
            return Err(error);
        }
        self.apply_retained_upstream_status(&mut output.status);
        self.complete_receipt(&output.status);
        self.dispatch_receipt.destination = Some(destination);
        self.dispatch_receipt.accumulator_to_native_input_bytes = semantic_input_bytes;
        self.dispatch_receipt.accumulator_to_native_output_bytes = semantic_output_bytes;
        self.dispatch_receipt.completion_time_ns = self
            .dispatch_receipt
            .completion_time_ns
            .saturating_add(duration_ns(started.elapsed()));
        self.dispatch_receipt.completion_observed = true;
        Ok(self.receipt())
    }

    fn apply_retained_upstream_status(&self, output: &mut CompositeStatusOutputMut<'_>) {
        if let Some(retained) = self.retained_upstream_status.as_ref() {
            for (pixel, value) in retained.as_slice().iter().copied().enumerate() {
                if value != CandidateStatus::Valid as u8 {
                    let status = match value {
                        value if value == CompositePixelStatus::Masked as u8 => {
                            CompositePixelStatus::Masked
                        }
                        value if value == CompositePixelStatus::OutsideSource as u8 => {
                            CompositePixelStatus::OutsideSource
                        }
                        value if value == CompositePixelStatus::SourceNodata as u8 => {
                            CompositePixelStatus::SourceNodata
                        }
                        value if value == CompositePixelStatus::CoordinateFailure as u8 => {
                            CompositePixelStatus::CoordinateFailure
                        }
                        value if value == CompositePixelStatus::TerrainFailure as u8 => {
                            CompositePixelStatus::TerrainFailure
                        }
                        value if value == CompositePixelStatus::SensorFailure as u8 => {
                            CompositePixelStatus::SensorFailure
                        }
                        value if value == CompositePixelStatus::SourceFailure as u8 => {
                            CompositePixelStatus::SourceFailure
                        }
                        _ => continue,
                    };
                    output.replace_no_observations(pixel, status);
                }
            }
        }
    }

    fn complete_receipt(&mut self, status: &CompositeStatusOutputMut<'_>) {
        self.receipt.passes_completed = self.receipt.required_passes;
        self.receipt.current_pass = self.receipt.required_passes.saturating_sub(1);
        for pixel in 0..self.layout.pixel_count {
            match status.code(pixel) {
                value if value == ReducerStatus::Valid as u8 => {
                    self.receipt.output_valid_pixels += 1;
                }
                value if value == ReducerStatus::NumericalFailure as u8 => {
                    self.receipt.output_numerical_failures += 1;
                }
                _ => {
                    self.receipt.output_no_observations += 1;
                }
            }
        }
        self.lifecycle = HostSessionState::Finalized;
        self.receipt.lifecycle = self.lifecycle;
    }

    /// Cancel host work between candidate submissions. Host accumulation is
    /// synchronous, so there is no submitted work to drain.
    pub fn cancel(&mut self) -> Result<CompositeReceipt> {
        self.require_accumulating("cancel")?;
        self.reducer_session.take();
        self.lifecycle = HostSessionState::Cancelled;
        self.receipt.lifecycle = self.lifecycle;
        Ok(self.receipt())
    }

    /// Release reducer state. This operation is idempotent and never finalizes
    /// a cancelled or partially accumulated tile.
    pub fn release(mut self) -> CompositeReceipt {
        self.reducer_session.take();
        self.lifecycle = HostSessionState::Released;
        self.receipt.lifecycle = self.lifecycle;
        self.receipt()
    }

    fn active_session(&self) -> Result<&ReducerHostSession<'a>> {
        self.reducer_session
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("composite host session is not active".into()))
    }

    fn active_session_mut(&mut self) -> Result<&mut ReducerHostSession<'a>> {
        self.reducer_session
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("composite host session is not active".into()))
    }
}

impl Drop for CompositeHostSession<'_> {
    fn drop(&mut self) {
        self.reducer_session.take();
    }
}
