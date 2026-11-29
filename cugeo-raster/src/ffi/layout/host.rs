// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(in crate::ffi) fn layout_copy_extent_span(raster: &CRaster, name: &str) -> Result<FfiByteSpan> {
    let start = raster.data as usize;
    if start == 0 {
        return Err(Error::Buffer(format!("{name} pointer is null")));
    }
    let end = start
        .checked_add(raster.extent_bytes)
        .ok_or_else(|| Error::Buffer(format!("{name} extent overflows address space")))?;
    Ok(FfiByteSpan { start, end })
}

pub(in crate::ffi) fn layout_copy_receipt_value(
    receipt: LayoutCopyReceipt,
) -> CLayoutCopyReceiptV1 {
    CLayoutCopyReceiptV1 {
        abi_size: std::mem::size_of::<CLayoutCopyReceiptV1>() as u32,
        flags: 0,
        source_layout: c_layout_detail(receipt.source_layout()),
        destination_layout: c_layout_detail(receipt.destination_layout()),
        source_residency: c_residency(receipt.source_residency()),
        destination_residency: c_residency(receipt.destination_residency()),
        backend: receipt.backend() as u32,
        path: receipt.path() as u32,
        logical_bytes: receipt.logical_bytes() as u64,
        output_bytes: receipt.output_bytes() as u64,
        conversion_bytes: receipt.conversion_bytes() as u64,
        copy_bytes: receipt.copy_bytes() as u64,
        allocation_count: receipt.allocation_count() as u64,
        allocated_bytes: receipt.allocated_bytes() as u64,
        host_to_device_transfer_bytes: 0,
        device_to_host_transfer_bytes: 0,
        device_to_device_copy_bytes: 0,
        execution_time_ns: receipt.execution_time_ns(),
        reserved: [0; 4],
    }
}

pub(in crate::ffi) fn compute_receipt_value(receipt: &ComputeReceipt) -> CComputeReceiptV1 {
    CComputeReceiptV1 {
        abi_size: std::mem::size_of::<CComputeReceiptV1>() as u32,
        flags: 0,
        source_layout: receipt.source_layout.map(c_layout_detail).unwrap_or(0),
        destination_layout: c_layout_detail(receipt.destination_layout),
        route: receipt.route as u32,
        backend: receipt.backend as u32,
        timing_boundary: if receipt.backend == ComputeBackend::HostGeneric {
            1
        } else {
            2
        },
        has_execution_time: u32::from(receipt.execution_time_ns.is_some()),
        logical_bytes: receipt.logical_bytes as u64,
        output_bytes: receipt.output_bytes as u64,
        copy_bytes: receipt.copy_bytes as u64,
        layout_conversion_bytes: receipt.layout_conversion_bytes as u64,
        allocation_count: receipt.allocation_count as u64,
        allocated_bytes: receipt.allocated_bytes as u64,
        host_to_device_transfer_bytes: receipt.host_to_device_transfer_bytes as u64,
        device_to_host_transfer_bytes: receipt.device_to_host_transfer_bytes as u64,
        device_to_device_transfer_bytes: receipt.device_to_device_transfer_bytes as u64,
        preparation_time_ns: receipt.preparation_time_ns,
        submission_time_ns: receipt.submission_time_ns.unwrap_or(0),
        execution_time_ns: receipt.execution_time_ns.unwrap_or(0),
        total_time_ns: receipt.total_time_ns,
        reserved: [0; 4],
    }
}

pub(in crate::ffi) unsafe fn validate_compute_receipt_output(
    receipt: *mut CComputeReceiptV1,
) -> Result<()> {
    let value = receipt
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("compute receipt is null".into()))?;
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CComputeReceiptV1>(),
        value.flags,
        "compute_receipt_v1",
    )?;
    validate_zero_reserved(&value.reserved, "compute_receipt_v1")
}

pub(in crate::ffi) fn add_ffi_allocation(receipt: &mut ComputeReceipt, bytes: usize) -> Result<()> {
    receipt.allocation_count = receipt
        .allocation_count
        .checked_add(1)
        .ok_or_else(|| Error::ResourceLimit("compute allocation count overflows size_t".into()))?;
    receipt.allocated_bytes = receipt
        .allocated_bytes
        .checked_add(bytes)
        .ok_or_else(|| Error::ResourceLimit("compute allocation bytes overflow size_t".into()))?;
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_layout_copy_host_v1(
    io: *const CLayoutCopyIoV1,
    receipt: *mut CLayoutCopyReceiptV1,
    error: *mut CError,
) -> u32 {
    // Avoid clearing an error record that aliases raster storage. Numeric
    // return status remains authoritative when an error cannot be written.
    let error_aliases_argument = contain_panic(|| {
        let Some(io) = io.as_ref() else {
            return false;
        };
        let Some(error_span) = ffi_byte_span(error, 1, "layout-copy error").ok().flatten() else {
            return false;
        };
        let raster_alias = [
            layout_copy_extent_span(&io.source, "layout-copy source"),
            layout_copy_extent_span(&io.destination, "layout-copy destination"),
        ]
        .into_iter()
        .flatten()
        .any(|span| span.overlaps(error_span));
        let control_alias = [
            ffi_byte_span(io, 1, "layout-copy IO"),
            ffi_byte_span(receipt, 1, "layout-copy receipt"),
        ]
        .into_iter()
        .flatten()
        .flatten()
        .any(|span| span.overlaps(error_span));
        raster_alias || control_alias
    })
    .unwrap_or(false);
    if error_aliases_argument {
        return Code::InvalidArgument as u32;
    }

    call(error, || {
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("layout-copy IO is null".into()))?;
        validate_v1_header(
            io.abi_size,
            std::mem::size_of::<CLayoutCopyIoV1>(),
            io.flags,
            "layout_copy_io_v1",
        )?;
        validate_zero_reserved(&io.reserved, "layout_copy_io_v1")?;
        let receipt_ref = receipt
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("layout-copy receipt is null".into()))?;
        validate_v1_header(
            receipt_ref.abi_size,
            std::mem::size_of::<CLayoutCopyReceiptV1>(),
            receipt_ref.flags,
            "layout_copy_receipt_v1",
        )?;
        validate_zero_reserved(&receipt_ref.reserved, "layout_copy_receipt_v1")?;

        let source_span = layout_copy_extent_span(&io.source, "layout-copy source")?;
        let destination_span = layout_copy_extent_span(&io.destination, "layout-copy destination")?;
        let io_span = ffi_byte_span(io, 1, "layout-copy IO")?.expect("one IO record");
        let receipt_span =
            ffi_byte_span(receipt, 1, "layout-copy receipt")?.expect("one receipt record");
        for (control, name) in [
            (io_span, "layout-copy IO"),
            (receipt_span, "layout-copy receipt"),
        ] {
            if control.overlaps(source_span) || control.overlaps(destination_span) {
                return Err(Error::Buffer(format!(
                    "{name} overlaps layout-copy raster storage"
                )));
            }
        }
        if io_span.overlaps(receipt_span) {
            return Err(Error::Buffer(
                "layout-copy IO and receipt records overlap".into(),
            ));
        }

        let source_residency = raster_residency(io.source_residency, "source")?;
        let destination_residency = raster_residency(io.destination_residency, "destination")?;
        let source = unsafe {
            layout_copy_raster_ref(&io.source, source_residency, "layout-copy source raster")?
        };
        let destination = unsafe {
            layout_copy_raster_mut(
                &io.destination,
                destination_residency,
                "layout-copy destination raster",
            )?
        };
        let completed = crate::copy_layout_host(source, destination)?;
        *receipt = layout_copy_receipt_value(completed);
        Ok(())
    })
}
