// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Compute route selected from a validated raster's authoritative strides.
///
/// The host routes deliberately say `Generic`: they recognize common physical
/// layouts for observability, but retain the contract-complete generic reducer
/// accessors until a like-for-like benchmark justifies a distinct host loop.
/// `CudaSingleBandSpecialized` and `CudaBsqSpecialized` retain their published
/// numeric values for ABI compatibility but are not emitted: those layouts use
/// a generic accessor until matched evidence justifies a distinct kernel path.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeDispatchRoute {
    HostF64Generic = 1,
    HostSingleBandGeneric = 2,
    HostBipGeneric = 3,
    HostBsqGeneric = 4,
    HostGeneralGeneric = 5,
    /// Reserved compatibility value; current dispatch does not emit it.
    CudaSingleBandSpecialized = 6,
    CudaBipSpecialized = 7,
    /// Reserved compatibility value; current dispatch does not emit it.
    CudaBsqSpecialized = 8,
    CudaBipGeneric = 9,
    CudaBsqGeneric = 10,
    CudaGeneralGeneric = 11,
    CudaSingleBandGeneric = 12,
}

impl CompositeDispatchRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostF64Generic => "host-f64-generic",
            Self::HostSingleBandGeneric => "host-single-band-generic",
            Self::HostBipGeneric => "host-recognized-bip-generic",
            Self::HostBsqGeneric => "host-recognized-bsq-generic",
            Self::HostGeneralGeneric => "host-general-strided-generic",
            Self::CudaSingleBandSpecialized => "cuda-single-band-specialized",
            Self::CudaBipSpecialized => "cuda-recognized-bip-specialized",
            Self::CudaBsqSpecialized => "cuda-recognized-bsq-specialized",
            Self::CudaBipGeneric => "cuda-recognized-bip-generic",
            Self::CudaBsqGeneric => "cuda-recognized-bsq-generic",
            Self::CudaGeneralGeneric => "cuda-general-strided-generic",
            Self::CudaSingleBandGeneric => "cuda-single-band-generic",
        }
    }
}

/// Exact physical raster description retained by the additive composite
/// dispatch receipt. `layout` is derived after full stride validation; callers
/// cannot supply or override it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompositeRasterLayoutReceipt {
    pub layout: Layout,
    pub element_bytes: usize,
    pub row_stride_bytes: usize,
    pub pixel_stride_bytes: usize,
    pub band_stride_bytes: usize,
    pub logical_bytes: usize,
    pub addressed_bytes: usize,
    pub route: CompositeDispatchRoute,
}

/// Layout/transfer/resource/timing observability added alongside the stable
/// v1 [`CompositeReceipt`]. Composite compute never performs an implicit
/// physical-layout conversion, so `layout_conversion_bytes` remains zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositeDispatchReceipt {
    pub backend: &'static str,
    pub candidate_dtype: DataType,
    pub output_dtype: DataType,
    pub bands: usize,
    pub passes: usize,
    pub last_source: Option<CompositeRasterLayoutReceipt>,
    pub destination: Option<CompositeRasterLayoutReceipt>,
    pub f64_source_submissions: u64,
    pub single_band_submissions: u64,
    pub bip_submissions: u64,
    pub bsq_submissions: u64,
    pub bil_submissions: u64,
    pub general_submissions: u64,
    pub layout_conversion_bytes: u64,
    pub copy_bytes: u64,
    pub native_to_f64_input_bytes: u64,
    pub native_to_f64_output_bytes: u64,
    pub accumulator_to_native_input_bytes: u64,
    pub accumulator_to_native_output_bytes: u64,
    pub semantic_conversion_bytes_exact: bool,
    pub host_to_device_transfer_bytes: u64,
    pub device_to_host_transfer_bytes: u64,
    pub device_to_device_copy_bytes: u64,
    pub caller_state_bytes: usize,
    pub caller_state_extent_bytes: usize,
    pub caller_scratch_bytes: usize,
    pub caller_scratch_extent_bytes: usize,
    pub library_allocation_count: u64,
    pub library_allocated_bytes: usize,
    pub active_memory_high_water_bytes: usize,
    pub memory_accounting_scope: &'static str,
    pub library_allocation_count_exact: bool,
    pub library_allocated_bytes_exact: bool,
    pub active_memory_high_water_exact: bool,
    pub cuda_event_count: u64,
    pub enqueue_time_ns: u64,
    pub completion_time_ns: u64,
    pub completion_observed: bool,
}

impl CompositeDispatchReceipt {
    pub(crate) fn plan(plan: &CompositePlan) -> Self {
        Self {
            backend: "deferred",
            candidate_dtype: plan.candidate.dtype,
            output_dtype: plan.output.dtype,
            bands: plan.candidate.bands,
            passes: plan.reducer.pass_count(),
            last_source: None,
            destination: None,
            f64_source_submissions: 0,
            single_band_submissions: 0,
            bip_submissions: 0,
            bsq_submissions: 0,
            bil_submissions: 0,
            general_submissions: 0,
            layout_conversion_bytes: 0,
            copy_bytes: 0,
            native_to_f64_input_bytes: 0,
            native_to_f64_output_bytes: 0,
            accumulator_to_native_input_bytes: 0,
            accumulator_to_native_output_bytes: 0,
            semantic_conversion_bytes_exact: true,
            host_to_device_transfer_bytes: 0,
            device_to_host_transfer_bytes: 0,
            device_to_device_copy_bytes: 0,
            caller_state_bytes: 0,
            caller_state_extent_bytes: 0,
            caller_scratch_bytes: 0,
            caller_scratch_extent_bytes: 0,
            library_allocation_count: 0,
            library_allocated_bytes: 0,
            active_memory_high_water_bytes: 0,
            memory_accounting_scope: "none",
            library_allocation_count_exact: true,
            library_allocated_bytes_exact: true,
            active_memory_high_water_exact: true,
            cuda_event_count: 0,
            enqueue_time_ns: 0,
            completion_time_ns: 0,
            completion_observed: false,
        }
    }

    pub(crate) fn host(
        plan: &CompositePlan,
        layout: &CompositeStateLayout,
        workspace_extent: Option<usize>,
    ) -> Self {
        let owned = workspace_extent.is_none();
        let library_allocation_count = if owned {
            2 + u64::from(layout.retained_upstream_status_bytes != 0)
        } else {
            0
        };
        Self {
            backend: "host",
            candidate_dtype: plan.candidate.dtype,
            output_dtype: plan.output.dtype,
            bands: plan.candidate.bands,
            passes: plan.reducer.pass_count(),
            last_source: None,
            destination: None,
            f64_source_submissions: 0,
            single_band_submissions: 0,
            bip_submissions: 0,
            bsq_submissions: 0,
            bil_submissions: 0,
            general_submissions: 0,
            layout_conversion_bytes: 0,
            copy_bytes: 0,
            native_to_f64_input_bytes: 0,
            native_to_f64_output_bytes: 0,
            accumulator_to_native_input_bytes: 0,
            accumulator_to_native_output_bytes: 0,
            semantic_conversion_bytes_exact: true,
            host_to_device_transfer_bytes: 0,
            device_to_host_transfer_bytes: 0,
            device_to_device_copy_bytes: 0,
            caller_state_bytes: if owned { 0 } else { layout.bytes },
            caller_state_extent_bytes: workspace_extent.unwrap_or(0),
            caller_scratch_bytes: 0,
            caller_scratch_extent_bytes: 0,
            library_allocation_count,
            library_allocated_bytes: if owned { layout.bytes } else { 0 },
            active_memory_high_water_bytes: layout.bytes,
            memory_accounting_scope: "pixel-dependent-state",
            library_allocation_count_exact: true,
            library_allocated_bytes_exact: true,
            active_memory_high_water_exact: true,
            cuda_event_count: 0,
            enqueue_time_ns: 0,
            completion_time_ns: 0,
            completion_observed: false,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(
        plan: &CompositePlan,
        layout: &CompositeStateLayout,
        scratch_bytes: usize,
        state_extent_bytes: usize,
        scratch_extent_bytes: usize,
        enqueue_time_ns: u64,
    ) -> Result<Self> {
        let active_memory_high_water_bytes =
            layout.bytes.checked_add(scratch_bytes).ok_or_else(|| {
                Error::ResourceLimit("composite CUDA active memory bytes overflow size_t".into())
            })?;
        Ok(Self {
            backend: "cuda",
            candidate_dtype: plan.candidate.dtype,
            output_dtype: plan.output.dtype,
            bands: plan.candidate.bands,
            passes: plan.reducer.pass_count(),
            last_source: None,
            destination: None,
            f64_source_submissions: 0,
            single_band_submissions: 0,
            bip_submissions: 0,
            bsq_submissions: 0,
            bil_submissions: 0,
            general_submissions: 0,
            layout_conversion_bytes: 0,
            copy_bytes: 0,
            native_to_f64_input_bytes: 0,
            native_to_f64_output_bytes: 0,
            accumulator_to_native_input_bytes: 0,
            accumulator_to_native_output_bytes: 0,
            semantic_conversion_bytes_exact: true,
            host_to_device_transfer_bytes: 0,
            device_to_host_transfer_bytes: 0,
            device_to_device_copy_bytes: 0,
            caller_state_bytes: layout.bytes,
            caller_state_extent_bytes: state_extent_bytes,
            caller_scratch_bytes: scratch_bytes,
            caller_scratch_extent_bytes: scratch_extent_bytes,
            library_allocation_count: 0,
            library_allocated_bytes: 0,
            active_memory_high_water_bytes,
            memory_accounting_scope: "device-pixel-state-and-scratch",
            library_allocation_count_exact: true,
            library_allocated_bytes_exact: true,
            active_memory_high_water_exact: true,
            cuda_event_count: 0,
            enqueue_time_ns,
            completion_time_ns: 0,
            completion_observed: false,
        })
    }

    pub fn explain_json(&self) -> String {
        let source = self
            .last_source
            .map(layout_receipt_json)
            .unwrap_or_else(|| "null".into());
        let destination = self
            .destination
            .map(layout_receipt_json)
            .unwrap_or_else(|| "null".into());
        format!(
            concat!(
                "{{\"schema_version\":2,\"backend\":\"{}\",",
                "\"candidate_dtype\":\"{:?}\",\"output_dtype\":\"{:?}\",",
                "\"bands\":{},\"passes\":{},",
                "\"last_source\":{},\"destination\":{},",
                "\"source_submissions\":{{\"f64_pixel_major\":{},",
                "\"single_band\":{},\"bip\":{},\"bsq\":{},\"bil\":{},",
                "\"general\":{}}},\"layout_conversion_bytes\":{},",
                "\"copy_bytes\":{},",
                "\"semantic_conversion\":{{\"native_to_f64_input_bytes\":{},",
                "\"native_to_f64_output_bytes\":{},",
                "\"accumulator_to_native_input_bytes\":{},",
                "\"accumulator_to_native_output_bytes\":{},",
                "\"bytes_exact\":{}}},",
                "\"transfers\":{{\"host_to_device_bytes\":{},",
                "\"device_to_host_bytes\":{},\"device_to_device_bytes\":{}}},",
                "\"memory\":{{\"scope\":\"{}\",\"caller_state_bytes\":{},",
                "\"caller_state_extent_bytes\":{},\"caller_scratch_bytes\":{},",
                "\"caller_scratch_extent_bytes\":{},",
                "\"library_allocation_count\":{},\"library_allocated_bytes\":{},",
                "\"active_high_water_bytes\":{},",
                "\"library_allocation_count_exact\":{},",
                "\"library_allocated_bytes_exact\":{},",
                "\"active_high_water_exact\":{},",
                "\"allocator_overhead_measured\":false}},",
                "\"resources\":{{\"cuda_event_count\":{}}},",
                "\"timing\":{{\"enqueue_ns\":{},\"completion_ns\":{},",
                "\"enqueue_scope\":\"host-api-submit-wall\",",
                "\"completion_scope\":\"host-observation-wall\",",
                "\"completion_observed\":{}}}}}"
            ),
            self.backend,
            self.candidate_dtype,
            self.output_dtype,
            self.bands,
            self.passes,
            source,
            destination,
            self.f64_source_submissions,
            self.single_band_submissions,
            self.bip_submissions,
            self.bsq_submissions,
            self.bil_submissions,
            self.general_submissions,
            self.layout_conversion_bytes,
            self.copy_bytes,
            self.native_to_f64_input_bytes,
            self.native_to_f64_output_bytes,
            self.accumulator_to_native_input_bytes,
            self.accumulator_to_native_output_bytes,
            self.semantic_conversion_bytes_exact,
            self.host_to_device_transfer_bytes,
            self.device_to_host_transfer_bytes,
            self.device_to_device_copy_bytes,
            self.memory_accounting_scope,
            self.caller_state_bytes,
            self.caller_state_extent_bytes,
            self.caller_scratch_bytes,
            self.caller_scratch_extent_bytes,
            self.library_allocation_count,
            self.library_allocated_bytes,
            self.active_memory_high_water_bytes,
            self.library_allocation_count_exact,
            self.library_allocated_bytes_exact,
            self.active_memory_high_water_exact,
            self.cuda_event_count,
            self.enqueue_time_ns,
            self.completion_time_ns,
            self.completion_observed,
        )
    }
}

fn layout_receipt_json(value: CompositeRasterLayoutReceipt) -> String {
    format!(
        concat!(
            "{{\"layout\":\"{}\",\"row_stride_bytes\":{},",
            "\"element_bytes\":{},\"pixel_stride_bytes\":{},\"band_stride_bytes\":{},",
            "\"logical_bytes\":{},\"addressed_bytes\":{},\"route\":\"{}\"}}"
        ),
        value.layout,
        value.row_stride_bytes,
        value.element_bytes,
        value.pixel_stride_bytes,
        value.band_stride_bytes,
        value.logical_bytes,
        value.addressed_bytes,
        value.route.as_str(),
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositeReceipt {
    pub tile: CompositeTile,
    pub lifecycle: HostSessionState,
    pub required_passes: usize,
    pub current_pass: usize,
    pub passes_completed: usize,
    pub candidate_submissions: u64,
    pub primary_candidates: u64,
    pub replay_candidates: u64,
    pub candidate_pixel_submissions: u64,
    pub accepted_candidate_pixels: u64,
    pub rejections: RejectionCounts,
    pub output_valid_pixels: u64,
    pub output_no_observations: u64,
    pub output_numerical_failures: u64,
    pub workspace_required_bytes: usize,
    pub workspace_extent_bytes: usize,
}

fn host_route_for_layout(layout: Layout) -> CompositeDispatchRoute {
    match layout {
        Layout::SingleBandPacked => CompositeDispatchRoute::HostSingleBandGeneric,
        Layout::TightlyPackedBip | Layout::PitchedBip => CompositeDispatchRoute::HostBipGeneric,
        Layout::TightlyPackedBsq | Layout::PitchedBsq => CompositeDispatchRoute::HostBsqGeneric,
        Layout::TightlyPackedBil | Layout::PitchedBil | Layout::GeneralStrided => {
            CompositeDispatchRoute::HostGeneralGeneric
        }
    }
}

pub(crate) fn native_layout_receipt(
    raster: &Raster<'_>,
    route: CompositeDispatchRoute,
) -> Result<CompositeRasterLayoutReceipt> {
    layout_receipt_from_validated_strides(
        raster.width,
        raster.height,
        raster.bands,
        raster.row_stride,
        raster.pixel_stride,
        raster.band_stride,
        raster.dtype.size(),
        route,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn layout_receipt_from_validated_strides(
    width: usize,
    height: usize,
    bands: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
    element_bytes: usize,
    route: CompositeDispatchRoute,
) -> Result<CompositeRasterLayoutReceipt> {
    let layout = Layout::classify_validated_element_size(
        width,
        height,
        bands,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        element_bytes,
    )?;
    let logical_bytes = width
        .checked_mul(height)
        .and_then(|value| value.checked_mul(bands))
        .and_then(|value| value.checked_mul(element_bytes))
        .ok_or_else(|| {
            Error::ResourceLimit("composite logical byte count overflows size_t".into())
        })?;
    let addressed_bytes = (height - 1)
        .checked_mul(row_stride_bytes)
        .and_then(|value| value.checked_add((width - 1).checked_mul(pixel_stride_bytes)?))
        .and_then(|value| value.checked_add((bands - 1).checked_mul(band_stride_bytes)?))
        .and_then(|value| value.checked_add(element_bytes))
        .ok_or_else(|| {
            Error::ResourceLimit("composite addressed byte count overflows size_t".into())
        })?;
    Ok(CompositeRasterLayoutReceipt {
        layout,
        element_bytes,
        row_stride_bytes,
        pixel_stride_bytes,
        band_stride_bytes,
        logical_bytes,
        addressed_bytes,
        route,
    })
}
