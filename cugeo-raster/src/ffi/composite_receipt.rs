// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(crate) const COMPOSITE_COMPUTE_PHASE_PLAN: u32 = 1;
pub(crate) const COMPOSITE_COMPUTE_PHASE_SESSION: u32 = 2;
#[cfg(feature = "cuda")]
pub(crate) const COMPOSITE_COMPUTE_PHASE_EXECUTION: u32 = 3;

pub(super) fn composite_compute_receipt_value(
    receipt: &crate::CompositeDispatchReceipt,
    phase: u32,
) -> Result<CCompositeComputeReceiptV2> {
    let to_u64 = |value: usize, name: &str| {
        u64::try_from(value).map_err(|_| Error::ResourceLimit(format!("{name} exceeds uint64")))
    };
    let (
        source_layout,
        source_route,
        source_element,
        source_row,
        source_pixel,
        source_band,
        source_logical,
        source_addressed,
    ) = if let Some(source) = receipt.last_source {
        (
            c_layout_detail(source.layout),
            source.route as u32,
            to_u64(source.element_bytes, "composite source element bytes")?,
            to_u64(source.row_stride_bytes, "composite source row stride")?,
            to_u64(source.pixel_stride_bytes, "composite source pixel stride")?,
            to_u64(source.band_stride_bytes, "composite source band stride")?,
            to_u64(source.logical_bytes, "composite source logical bytes")?,
            to_u64(source.addressed_bytes, "composite source addressed bytes")?,
        )
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0)
    };
    let (
        destination_layout,
        destination_route,
        destination_element,
        destination_row,
        destination_pixel,
        destination_band,
        destination_logical,
        destination_addressed,
    ) = if let Some(destination) = receipt.destination {
        (
            c_layout_detail(destination.layout),
            destination.route as u32,
            to_u64(
                destination.element_bytes,
                "composite destination element bytes",
            )?,
            to_u64(
                destination.row_stride_bytes,
                "composite destination row stride",
            )?,
            to_u64(
                destination.pixel_stride_bytes,
                "composite destination pixel stride",
            )?,
            to_u64(
                destination.band_stride_bytes,
                "composite destination band stride",
            )?,
            to_u64(
                destination.logical_bytes,
                "composite destination logical bytes",
            )?,
            to_u64(
                destination.addressed_bytes,
                "composite destination addressed bytes",
            )?,
        )
    } else {
        (0, 0, 0, 0, 0, 0, 0, 0)
    };
    let backend = match receipt.backend {
        "deferred" => 0,
        "host" => 1,
        "cuda" => 2,
        _ => return Err(Error::Internal("unknown composite receipt backend".into())),
    };
    let memory_scope = match receipt.memory_accounting_scope {
        "none" => 0,
        "pixel-dependent-state" => 1,
        "device-pixel-state-and-scratch" => 2,
        "pixel-state-and-f64-c-abi-staging" => 3,
        _ => {
            return Err(Error::Internal(
                "unknown composite receipt memory scope".into(),
            ))
        }
    };
    Ok(CCompositeComputeReceiptV2 {
        abi_size: std::mem::size_of::<CCompositeComputeReceiptV2>() as u32,
        flags: 0,
        schema_version: 2,
        backend,
        phase,
        cuda_backend_built: u32::from(cfg!(feature = "cuda")),
        source_present: u32::from(receipt.last_source.is_some()),
        destination_present: u32::from(receipt.destination.is_some()),
        completion_observed: u32::from(receipt.completion_observed),
        semantic_conversion_bytes_exact: u32::from(receipt.semantic_conversion_bytes_exact),
        memory_scope,
        library_allocation_count_exact: u32::from(receipt.library_allocation_count_exact),
        library_allocated_bytes_exact: u32::from(receipt.library_allocated_bytes_exact),
        active_memory_high_water_exact: u32::from(receipt.active_memory_high_water_exact),
        source_layout,
        source_route,
        destination_layout,
        destination_route,
        candidate_dtype: receipt.candidate_dtype as u32,
        output_dtype: receipt.output_dtype as u32,
        bands: to_u64(receipt.bands, "composite bands")?,
        passes: to_u64(receipt.passes, "composite passes")?,
        source_element_bytes: source_element,
        source_row_stride_bytes: source_row,
        source_pixel_stride_bytes: source_pixel,
        source_band_stride_bytes: source_band,
        source_logical_bytes: source_logical,
        source_addressed_bytes: source_addressed,
        destination_element_bytes: destination_element,
        destination_row_stride_bytes: destination_row,
        destination_pixel_stride_bytes: destination_pixel,
        destination_band_stride_bytes: destination_band,
        destination_logical_bytes: destination_logical,
        destination_addressed_bytes: destination_addressed,
        f64_source_submissions: receipt.f64_source_submissions,
        single_band_submissions: receipt.single_band_submissions,
        bip_submissions: receipt.bip_submissions,
        bsq_submissions: receipt.bsq_submissions,
        bil_submissions: receipt.bil_submissions,
        general_submissions: receipt.general_submissions,
        layout_conversion_bytes: receipt.layout_conversion_bytes,
        copy_bytes: receipt.copy_bytes,
        native_to_f64_input_bytes: receipt.native_to_f64_input_bytes,
        native_to_f64_output_bytes: receipt.native_to_f64_output_bytes,
        accumulator_to_native_input_bytes: receipt.accumulator_to_native_input_bytes,
        accumulator_to_native_output_bytes: receipt.accumulator_to_native_output_bytes,
        host_to_device_transfer_bytes: receipt.host_to_device_transfer_bytes,
        device_to_host_transfer_bytes: receipt.device_to_host_transfer_bytes,
        device_to_device_copy_bytes: receipt.device_to_device_copy_bytes,
        caller_state_bytes: to_u64(receipt.caller_state_bytes, "composite caller state bytes")?,
        caller_state_extent_bytes: to_u64(
            receipt.caller_state_extent_bytes,
            "composite caller state extent",
        )?,
        caller_scratch_bytes: to_u64(
            receipt.caller_scratch_bytes,
            "composite caller scratch bytes",
        )?,
        caller_scratch_extent_bytes: to_u64(
            receipt.caller_scratch_extent_bytes,
            "composite caller scratch extent",
        )?,
        library_allocation_count: receipt.library_allocation_count,
        library_allocated_bytes: to_u64(
            receipt.library_allocated_bytes,
            "composite library allocated bytes",
        )?,
        active_memory_high_water_bytes: to_u64(
            receipt.active_memory_high_water_bytes,
            "composite active high water",
        )?,
        cuda_event_count: receipt.cuda_event_count,
        enqueue_time_ns: receipt.enqueue_time_ns,
        completion_time_ns: receipt.completion_time_ns,
        reserved: [0; 8],
    })
}

pub(crate) unsafe fn write_composite_compute_receipt_v2(
    output: *mut CCompositeComputeReceiptV2,
    receipt: &crate::CompositeDispatchReceipt,
    phase: u32,
) -> Result<()> {
    let current = output
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("composite compute receipt is null".into()))?;
    validate_v1_header(
        current.abi_size,
        std::mem::size_of::<CCompositeComputeReceiptV2>(),
        current.flags,
        "composite_compute_receipt_v2",
    )?;
    validate_zero_reserved(&current.reserved, "composite_compute_receipt_v2")?;
    let completed = composite_compute_receipt_value(receipt, phase)?;
    *output = completed;
    Ok(())
}
