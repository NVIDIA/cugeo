// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[repr(C)]
pub struct CPointSampleIoV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub coordinates: *const c_void,
    pub coordinate_extent_bytes: usize,
    pub point_count: usize,
    pub row_stride_bytes: usize,
    pub axis_stride_bytes: usize,
    pub coordinate_element_bytes: u32,
    pub reserved0: u32,
    pub output: *mut c_void,
    pub output_extent_bytes: usize,
    pub stream: usize,
    pub reserved: [u64; 4],
}

#[repr(C)]
pub struct CPointSampleReceiptV1 {
    pub abi_size: u32,
    pub flags: u32,
    pub point_count: u64,
    pub point_batches: u64,
    pub decode_units: u64,
    pub decoded_bytes: u64,
    pub planning_device_to_host_bytes: u64,
    pub mapping_host_to_device_bytes: u64,
    pub scratch_bytes: u64,
    pub scratch_allocation_count: u64,
    pub reserved: [u64; 4],
}

pub struct CPointSampleExecution {
    #[cfg(feature = "cuda")]
    execution: crate::point_sampling::PointSampleExecution,
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_point_sample_enqueue_v1(
    tiff: *const NativeRasterSource,
    jpeg2000: *const Jpeg2000Source,
    io: *const CPointSampleIoV1,
    indexes: *const u32,
    index_count: usize,
    output: *mut *mut CPointSampleExecution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, io) || owner_slot_aliases_error(output, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "point sample output handle is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let io = io
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("point sample IO is null".into()))?;
        validate_v1_header(
            io.abi_size,
            std::mem::size_of::<CPointSampleIoV1>(),
            io.flags,
            "point_sample_io_v1",
        )?;
        validate_zero_reserved(&io.reserved, "point_sample_io_v1")?;
        if io.reserved0 != 0 || (tiff.is_null() == jpeg2000.is_null()) {
            return Err(Error::InvalidArgument(
                "point sample requires exactly one source and zero reserved fields".into(),
            ));
        }
        let coordinates = crate::point_sampling::PointCoordinates {
            pointer: io.coordinates,
            extent_bytes: io.coordinate_extent_bytes,
            count: io.point_count,
            row_stride_bytes: io.row_stride_bytes,
            axis_stride_bytes: io.axis_stride_bytes,
            element_bytes: io.coordinate_element_bytes,
        };
        coordinates.validate()?;
        ffi_byte_span(indexes, index_count, "point sample band indexes")?;
        let selection = if indexes.is_null() {
            None
        } else {
            Some(slice::from_raw_parts(indexes, index_count))
        };
        #[cfg(feature = "cuda")]
        {
            let execution = if let Some(dataset) = tiff.as_ref() {
                crate::point_sampling::sample_tiff(
                    Arc::clone(dataset),
                    coordinates,
                    selection,
                    io.output,
                    io.output_extent_bytes,
                    io.stream,
                )?
            } else {
                crate::point_sampling::sample_jpeg2000(
                    &*jpeg2000,
                    coordinates,
                    selection,
                    io.output,
                    io.output_extent_bytes,
                    io.stream,
                )?
            };
            *output = Box::into_raw(try_box(CPointSampleExecution { execution })?);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = selection;
            Err(Error::Unsupported(
                "missing capability: point sampling requires CUDA".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_point_sample_query_v1(
    execution: *mut CPointSampleExecution,
    complete: *mut u32,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, execution) || ffi_error_aliases(error, complete) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument(
                "point sample completion is null".into(),
            ));
        }
        *complete = 0;
        let execution = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("point sample execution is null".into()))?;
        #[cfg(feature = "cuda")]
        {
            *complete = execution.execution.query()?.into();
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            Err(Error::Unsupported(
                "missing capability: point sampling requires CUDA".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_point_sample_wait_v1(
    execution: *mut CPointSampleExecution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, execution) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let execution = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("point sample execution is null".into()))?;
        #[cfg(feature = "cuda")]
        {
            execution.execution.wait()
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            Err(Error::Unsupported(
                "missing capability: point sampling requires CUDA".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_point_sample_get_receipt_v1(
    execution: *const CPointSampleExecution,
    output: *mut CPointSampleReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, execution) || ffi_error_aliases(error, output) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        initialize_versioned_output(
            output,
            "point_sample_receipt_v1",
            |v: &CPointSampleReceiptV1| v.reserved.iter().all(|&v| v == 0),
        )?;
        let execution = execution
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("point sample execution is null".into()))?;
        #[cfg(feature = "cuda")]
        {
            let value = execution.execution.receipt();
            (*output).point_count = value.point_count as u64;
            (*output).point_batches = value.point_batches as u64;
            (*output).decode_units = value.decode_units as u64;
            (*output).decoded_bytes = value.decoded_bytes as u64;
            (*output).planning_device_to_host_bytes = value.planning_device_to_host_bytes as u64;
            (*output).mapping_host_to_device_bytes = value.mapping_host_to_device_bytes as u64;
            (*output).scratch_bytes = value.scratch_bytes as u64;
            (*output).scratch_allocation_count = value.scratch_allocation_count as u64;
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            Err(Error::Unsupported(
                "missing capability: point sampling requires CUDA".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_point_sample_close_v1(
    execution: *mut *mut CPointSampleExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(execution, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = execution
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("point sample execution slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        (**slot).execution.close()?;
        drop(Box::from_raw(*slot));
        *slot = ptr::null_mut();
        Ok(())
    })
}

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_point_sampling_abi.rs");
