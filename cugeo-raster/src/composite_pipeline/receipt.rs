// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Debug, Default)]
pub struct PipelineCancellationToken(AtomicBool);

impl PipelineCancellationToken {
    pub const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineExecutionState {
    Running,
    Completed,
    Cancelled,
}

#[derive(Clone, Debug)]
pub enum PipelineHostOutcome {
    Completed(PipelineReceipt),
    Cancelled(PipelineReceipt),
}

impl PipelineHostOutcome {
    pub const fn receipt(&self) -> &PipelineReceipt {
        match self {
            Self::Completed(receipt) | Self::Cancelled(receipt) => receipt,
        }
    }

    pub const fn is_completed(&self) -> bool {
        matches!(self, Self::Completed(_))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineStageReceipt {
    pub calls: u64,
    pub elapsed: Duration,
    pub input_bytes: u64,
    pub output_bytes: u64,
}

impl PipelineStageReceipt {
    fn record(&mut self, elapsed: Duration, input: usize, output: usize) -> Result<()> {
        self.calls = self
            .calls
            .checked_add(1)
            .ok_or_else(|| Error::ResourceLimit("pipeline stage call count overflows".into()))?;
        self.elapsed = self.elapsed.saturating_add(elapsed);
        self.input_bytes = self
            .input_bytes
            .checked_add(u64::try_from(input).map_err(|_| {
                Error::ResourceLimit("pipeline stage input bytes exceed uint64".into())
            })?)
            .ok_or_else(|| Error::ResourceLimit("pipeline stage input bytes overflow".into()))?;
        self.output_bytes = self
            .output_bytes
            .checked_add(u64::try_from(output).map_err(|_| {
                Error::ResourceLimit("pipeline stage output bytes exceed uint64".into())
            })?)
            .ok_or_else(|| Error::ResourceLimit("pipeline stage output bytes overflow".into()))?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineStagesReceipt {
    pub planning: PipelineStageReceipt,
    pub storage_read: PipelineStageReceipt,
    pub geometry: PipelineStageReceipt,
    pub conversion: PipelineStageReceipt,
    pub accumulate: PipelineStageReceipt,
    pub replay_transition: PipelineStageReceipt,
    pub finalize: PipelineStageReceipt,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeometryBackendReceipt {
    pub already_aligned_candidates: u64,
    pub affine_host_candidates: u64,

    pub cugeo_proj_host_candidates: u64,
    #[cfg(feature = "orthorect")]
    pub orthorect_host_candidates: u64,
    #[cfg(feature = "orthorect")]
    pub orthorect_dynamic_capacity_probes: u64,
    #[cfg(feature = "orthorect")]
    pub orthorect_dynamic_splits: u64,
}

impl GeometryBackendReceipt {
    fn record(&mut self, kind: GeometryKind) {
        match kind {
            GeometryKind::AlreadyAligned => self.already_aligned_candidates += 1,
            GeometryKind::Affine => self.affine_host_candidates += 1,

            GeometryKind::Reproject => self.cugeo_proj_host_candidates += 1,
            #[cfg(feature = "orthorect")]
            GeometryKind::Orthorectify => self.orthorect_host_candidates += 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceWindowReceipt {
    pub planned: u64,
    pub empty: u64,
    pub total_pixels: u64,
    pub maximum_pixels: usize,
    pub selected_chunks: u64,
    pub selected_file_bytes: u64,
    pub decoded_bytes: u64,
}

impl SourceWindowReceipt {
    fn record(&mut self, window: Option<SourceWindow>) {
        self.planned += 1;
        if let Some(window) = window {
            let pixels = window.width.saturating_mul(window.height);
            self.total_pixels = self.total_pixels.saturating_add(pixels as u64);
            self.maximum_pixels = self.maximum_pixels.max(pixels);
        } else {
            self.empty += 1;
        }
    }

    fn record_tiff(&mut self, plan: TiffWindowPlan) {
        self.selected_chunks = self
            .selected_chunks
            .saturating_add(plan.selected_chunks as u64);
        self.selected_file_bytes = self.selected_file_bytes.saturating_add(plan.selected_bytes);
        self.decoded_bytes = self.decoded_bytes.saturating_add(plan.decoded_bytes as u64);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackpressureReceipt {
    /// Host accumulation is synchronous, so the producer cannot get more than
    /// one candidate ahead of the reducer.
    pub capacity_candidates: usize,
    pub maximum_in_flight_candidates: usize,
    pub submission_boundaries: u64,
    pub recycled_candidate_buffers: u64,
    pub explicit_waits: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CandidateFieldReceipt {
    pub imagery_reads: u64,
    pub validity_reads: u64,
    pub qa_reads: u64,
    pub quality_reads: u64,
    pub index_reads: u64,
    pub mapped_nearest_reads: u64,
    pub mapped_bilinear_reads: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineMemoryReceipt {
    pub budget_scope: &'static str,
    pub budget_bytes: usize,
    pub planned_peak_live_bytes: usize,
    pub planned_payload_bytes: usize,
    pub planned_padding_bytes: usize,
    pub reducer_state_bytes: usize,
    pub reusable_source_bytes: usize,
    pub reusable_source_validity_bytes: usize,
    pub reusable_auxiliary_source_bytes: usize,
    pub reusable_mapped_native_bytes: usize,
    pub reusable_candidate_f64_bytes: usize,
    pub reusable_candidate_status_bytes: usize,
    pub reusable_candidate_validity_bytes: usize,
    pub reusable_candidate_qa_bytes: usize,
    pub reusable_candidate_quality_bytes: usize,
    pub reusable_candidate_index_bytes: usize,
    pub reusable_geometry_status_bytes: usize,

    pub reusable_reprojection_geometry_bytes: usize,
    #[cfg(feature = "orthorect")]
    pub reusable_orthorect_geometry_bytes: usize,
    pub native_tiff_transient_bound_bytes: usize,
    pub caller_output_bytes: usize,
    pub source_cache_capacity_bytes: usize,
    pub scene_control_allowance_bytes: usize,
    pub allocator_slack_bytes: usize,
    pub arena_reused: bool,
    pub arena_prior_executions: u64,
}

#[derive(Clone, Debug)]
pub struct PipelineReceipt {
    pub tile: CompositeTile,
    pub state: PipelineExecutionState,
    pub sealed_scene_count: usize,
    pub overlapping_scene_count: usize,
    pub required_passes: usize,
    pub candidate_order_hash: u64,
    pub cancellation_checks: u64,
    pub stages: PipelineStagesReceipt,
    pub geometry: GeometryBackendReceipt,
    pub source_windows: SourceWindowReceipt,
    pub candidate_fields: CandidateFieldReceipt,
    pub backpressure: BackpressureReceipt,
    pub memory: PipelineMemoryReceipt,
    pub composite: Option<CompositeReceipt>,
    pub storage_backend: &'static str,
    pub container_backend: &'static str,
    pub decode_backend: &'static str,
    pub output_residency: &'static str,
    pub spill_used: bool,
    pub fallback_used: bool,
    pub gpu_used: bool,
    pub gds_used: bool,
}

impl PipelineReceipt {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tile: CompositeTile,
        breakdown: ByteBreakdown,
        budget: usize,
        sealed_scene_count: usize,
        overlapping_scene_count: usize,
        required_passes: usize,
        candidate_order_hash: u64,
        capacities: ExecutionCapacities,
    ) -> Self {
        Self {
            tile,
            state: PipelineExecutionState::Running,
            sealed_scene_count,
            overlapping_scene_count,
            required_passes,
            candidate_order_hash,
            cancellation_checks: 0,
            stages: PipelineStagesReceipt::default(),
            geometry: GeometryBackendReceipt::default(),
            source_windows: SourceWindowReceipt::default(),
            candidate_fields: CandidateFieldReceipt::default(),
            backpressure: BackpressureReceipt {
                capacity_candidates: 1,
                ..BackpressureReceipt::default()
            },
            memory: PipelineMemoryReceipt {
                budget_scope: "active-payload",
                budget_bytes: budget,
                planned_peak_live_bytes: breakdown.peak_live_bytes,
                planned_payload_bytes: breakdown.payload_bytes,
                planned_padding_bytes: breakdown.padding_bytes,
                reducer_state_bytes: capacities.reducer_state,
                reusable_source_bytes: capacities.source,
                reusable_source_validity_bytes: capacities.source_validity,
                reusable_auxiliary_source_bytes: capacities.auxiliary_source,
                reusable_mapped_native_bytes: capacities.mapped_native,
                reusable_candidate_f64_bytes: capacities.candidate_values,
                reusable_candidate_status_bytes: capacities.candidate_status,
                reusable_candidate_validity_bytes: capacities.candidate_validity,
                reusable_candidate_qa_bytes: capacities.candidate_qa,
                reusable_candidate_quality_bytes: capacities.candidate_quality,
                reusable_candidate_index_bytes: capacities.candidate_index,
                reusable_geometry_status_bytes: capacities.geometry_status,

                reusable_reprojection_geometry_bytes: capacities.reproject_geometry,
                #[cfg(feature = "orthorect")]
                reusable_orthorect_geometry_bytes: capacities.orthorect_geometry,
                native_tiff_transient_bound_bytes: capacities.tiff_transient,
                caller_output_bytes: capacities.output,
                source_cache_capacity_bytes: capacities.source_cache,
                scene_control_allowance_bytes: capacities.scene_control,
                allocator_slack_bytes: capacities.allocator_slack,
                arena_reused: false,
                arena_prior_executions: 0,
            },
            composite: None,
            storage_backend: "native-file",
            container_backend: "native-tiff",
            decode_backend: "native-tiff-uncompressed",
            output_residency: "host",
            spill_used: false,
            fallback_used: false,
            gpu_used: false,
            gds_used: false,
        }
    }
}
