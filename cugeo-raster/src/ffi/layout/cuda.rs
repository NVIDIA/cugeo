// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[cfg(feature = "cuda")]
pub(in crate::ffi) fn layout_cuda_receipt_value(
    receipt: crate::CudaLayoutCopyReceipt,
) -> CLayoutCudaReceiptV1 {
    CLayoutCudaReceiptV1 {
        abi_size: std::mem::size_of::<CLayoutCudaReceiptV1>() as u32,
        flags: 0,
        source_layout: c_layout_detail(receipt.source_layout()),
        destination_layout: c_layout_detail(receipt.destination_layout()),
        source_residency: C_RESIDENCY_CUDA_DEVICE,
        destination_residency: C_RESIDENCY_CUDA_DEVICE,
        backend: 2,
        path: receipt.path() as u32,
        device_complete: u32::from(receipt.device_complete()),
        memory_resource: receipt.memory_resource() as u32,
        logical_bytes: receipt.logical_bytes() as u64,
        output_bytes: receipt.output_bytes() as u64,
        copy_bytes: receipt.copy_bytes() as u64,
        layout_conversion_bytes: receipt.conversion_bytes() as u64,
        allocation_count: receipt.allocation_count() as u64,
        allocated_bytes: receipt.allocated_bytes() as u64,
        host_to_device_transfer_bytes: receipt.host_to_device_transfer_bytes() as u64,
        device_to_host_transfer_bytes: 0,
        device_to_device_copy_bytes: receipt.device_to_device_copy_bytes() as u64,
        enqueue_time_ns: receipt.enqueue_time_ns(),
        device_execution_time_ns: receipt.device_execution_time_ns().unwrap_or(0),
        reserved: [0; 4],
    }
}

pub(in crate::ffi) fn empty_layout_cuda_receipt() -> CLayoutCudaReceiptV1 {
    CLayoutCudaReceiptV1 {
        abi_size: std::mem::size_of::<CLayoutCudaReceiptV1>() as u32,
        flags: 0,
        source_layout: 0,
        destination_layout: 0,
        source_residency: 0,
        destination_residency: 0,
        backend: 0,
        path: 0,
        device_complete: 0,
        memory_resource: 0,
        logical_bytes: 0,
        output_bytes: 0,
        copy_bytes: 0,
        layout_conversion_bytes: 0,
        allocation_count: 0,
        allocated_bytes: 0,
        host_to_device_transfer_bytes: 0,
        device_to_host_transfer_bytes: 0,
        device_to_device_copy_bytes: 0,
        enqueue_time_ns: 0,
        device_execution_time_ns: 0,
        reserved: [0; 4],
    }
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_prepare_v1(
    options: *const CLayoutCudaOptionsV1,
    output: *mut *mut CudaLayoutCopyPrepared,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(options, output.cast_const())
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    let size = std::mem::size_of::<CLayoutCudaOptionsV1>();
    let abi_size = options.cast::<u32>().as_ref().copied();
    if abi_size == Some(size as u32) {
        let options = &*options;
        let map = options.band_indexes;
        let count = options.band_index_count;
        if ffi_byte_span(map, count, "CUDA layout band map").is_ok()
            && (raw_ranges_overlap(map, count, error, 1)
                || raw_ranges_overlap(map, count, output, 1))
        {
            return Code::InvalidArgument as u32;
        }
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA layout-copy prepared output is null".into(),
            ));
        }
        let abi_size = abi_size
            .ok_or_else(|| Error::InvalidArgument("CUDA layout-copy options are null".into()))?;
        validate_v1_header(abi_size, size, 0, "layout_cuda_options_v1")?;
        let options = *options;
        validate_flags(options.flags, 0, "layout_cuda_options_v1")?;
        if options.reserved0 != 0 {
            return Err(Error::InvalidArgument(
                "layout_cuda_options_v1.reserved0 must be zero".into(),
            ));
        }
        validate_zero_reserved(&options.reserved, "layout_cuda_options_v1")?;
        let indexes = if options.band_indexes.is_null() && options.band_index_count == 0 {
            None
        } else {
            if options.band_index_count == 0 {
                return Err(Error::InvalidArgument(
                    "CUDA layout band map is empty".into(),
                ));
            }
            ffi_byte_span(
                options.band_indexes,
                options.band_index_count,
                "CUDA layout band map",
            )?;
            Some(slice::from_raw_parts(
                options.band_indexes,
                options.band_index_count,
            ))
        };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = indexes;
            Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            let prepared = CudaLayoutCopyPrepared::new(
                options.cuda_context,
                options.width,
                options.height,
                options.source_bands,
                DataType::from_u32(options.dtype)?,
                indexes,
            )?;
            *output = Box::into_raw(try_box(prepared)?);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_prepared_destroy_v1(
    prepared: *mut *mut CudaLayoutCopyPrepared,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    return unavailable_owned_ffi_slot(
        prepared,
        error,
        "CUDA layout-copy prepared handle pointer is null",
        Error::CudaUnavailable("library was built without the cuda feature".into()),
    );
    #[cfg(feature = "cuda")]
    close_owned_ffi_slot(
        prepared,
        error,
        "CUDA layout-copy prepared handle pointer is null",
        release_boxed,
    )
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_enqueue_v1(
    prepared: *const CudaLayoutCopyPrepared,
    io: *const CLayoutCudaIoV1,
    stream: usize,
    output: *mut *mut CLayoutCudaExecution,
    error: *mut CError,
) -> u32 {
    let raster_aliases_control = contain_panic(|| {
        let Some(io) = io.as_ref() else {
            return false;
        };
        let rasters = [
            layout_copy_extent_span(&io.source, "CUDA layout-copy source"),
            layout_copy_extent_span(&io.destination, "CUDA layout-copy destination"),
        ];
        let controls = [
            ffi_byte_span(error, 1, "CUDA layout-copy error"),
            ffi_byte_span(prepared, 1, "CUDA layout-copy prepared"),
            ffi_byte_span(io, 1, "CUDA layout-copy IO"),
            ffi_byte_span(output, 1, "CUDA layout-copy output"),
        ]
        .into_iter()
        .flatten()
        .flatten()
        .collect::<Vec<_>>();
        rasters
            .into_iter()
            .flatten()
            .any(|raster| controls.iter().any(|control| raster.overlaps(*control)))
    })
    .unwrap_or(true);
    let error_aliases = ffi_error_aliases(error, prepared)
        || ffi_error_aliases(error, io)
        || ffi_error_aliases(error, output.cast_const());
    let control_aliases = ffi_control_alias(prepared, io)
        || ffi_control_alias(prepared, output.cast_const())
        || ffi_control_alias(io, output.cast_const());
    if error_aliases || control_aliases || raster_aliases_control {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA layout-copy execution output is null".into(),
            ));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, io, stream);
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let io_span = ffi_byte_span(io, 1, "CUDA layout-copy IO")?.expect("one IO");
            let prepared = prepared.as_ref().ok_or_else(|| {
                Error::InvalidArgument("CUDA layout-copy prepared handle is null".into())
            })?;
            let io = *io
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA layout-copy IO is null".into()))?;
            validate_v1_header(
                io.abi_size,
                std::mem::size_of::<CLayoutCudaIoV1>(),
                io.flags,
                "layout_cuda_io_v1",
            )?;
            validate_zero_reserved(&io.reserved, "layout_cuda_io_v1")?;
            validate_cuda_owner_descriptor(&io.source_owner, "source_owner")?;
            validate_cuda_owner_descriptor(&io.destination_owner, "destination_owner")?;

            let source_span = layout_copy_extent_span(&io.source, "CUDA layout-copy source")?;
            let destination_span =
                layout_copy_extent_span(&io.destination, "CUDA layout-copy destination")?;
            let prepared_span = ffi_byte_span(prepared, 1, "CUDA layout-copy prepared")?
                .expect("one prepared object");
            let output_span =
                ffi_byte_span(output, 1, "CUDA layout-copy output")?.expect("one output");
            if io_span.overlaps(output_span)
                || prepared_span.overlaps(io_span)
                || prepared_span.overlaps(output_span)
                || prepared_span.overlaps(source_span)
                || prepared_span.overlaps(destination_span)
                || io_span.overlaps(source_span)
                || io_span.overlaps(destination_span)
                || output_span.overlaps(source_span)
                || output_span.overlaps(destination_span)
            {
                return Err(Error::Buffer(
                    "CUDA layout-copy control records overlap raster storage or each other".into(),
                ));
            }
            let source: RasterView<'static> = unsafe {
                layout_copy_raster_ref(
                    &io.source,
                    Residency::CudaDevice,
                    "CUDA layout-copy source raster",
                )?
            };
            let destination: RasterViewMut<'static> = unsafe {
                layout_copy_raster_mut(
                    &io.destination,
                    Residency::CudaDevice,
                    "CUDA layout-copy destination raster",
                )?
            };
            // The owning context spans both foreign callbacks, enqueue, every
            // cleanup path, and the explicit restoration boundary.
            let guard = activate_context(prepared.context())?;
            let created = (|| {
                let source_owner =
                    unsafe { CudaForeignOwnerLease::retain(&io.source_owner, "source_owner")? };
                let destination_owner = unsafe {
                    CudaForeignOwnerLease::retain(&io.destination_owner, "destination_owner")?
                };
                let execution = prepared.begin_enqueue_current(source, destination, stream)?;
                try_box(CLayoutCudaExecution {
                    execution,
                    source_owner: Some(source_owner),
                    destination_owner: Some(destination_owner),
                })
            })();
            match (created, guard.restore()) {
                (Ok(boxed), Ok(())) => {
                    *output = Box::into_raw(boxed);
                    Ok(())
                }
                (Ok(mut boxed), Err(error)) => {
                    if boxed.execution.release_current().is_err() {
                        std::process::abort();
                    }
                    drop(boxed);
                    Err(error)
                }
                (Err(error), Ok(())) => Err(error),
                (Err(_), Err(error)) => Err(error),
            }
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_execution_query_v1(
    execution: *mut CLayoutCudaExecution,
    complete: *mut c_int,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(execution, complete.cast_const())
        || ffi_error_aliases(error, execution)
        || ffi_error_aliases(error, complete.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    if !complete.is_null() {
        *complete = 0;
    }
    call(error, || {
        let complete = complete
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("CUDA layout-copy complete is null".into()))?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (execution, complete);
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let Some(execution) = execution.as_mut() else {
                *complete = 1;
                return Ok(());
            };
            *complete = c_int::from(execution.execution.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_execution_wait_v1(
    execution: *mut CLayoutCudaExecution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, execution) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            if let Some(execution) = execution.as_mut() {
                execution.execution.wait()?;
            }
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_execution_receipt_v1(
    execution: *const CLayoutCudaExecution,
    receipt: *mut CLayoutCudaReceiptV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(execution, receipt.cast_const())
        || ffi_error_aliases(error, execution)
        || ffi_error_aliases(error, receipt.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let receipt_snapshot = *receipt
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("CUDA layout-copy receipt is null".into()))?;
        abi(
            receipt_snapshot.abi_size,
            std::mem::size_of::<CLayoutCudaReceiptV1>(),
            "layout_cuda_receipt_v1",
        )?;
        *receipt = empty_layout_cuda_receipt();
        validate_flags(receipt_snapshot.flags, 0, "layout_cuda_receipt_v1")?;
        validate_zero_reserved(&receipt_snapshot.reserved, "layout_cuda_receipt_v1")?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let execution = execution.as_ref().ok_or_else(|| {
                Error::InvalidArgument("CUDA layout-copy execution is null".into())
            })?;
            *receipt = layout_cuda_receipt_value(execution.execution.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_layout_cuda_execution_destroy_v1(
    execution: *mut *mut CLayoutCudaExecution,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    return unavailable_owned_ffi_slot(
        execution,
        error,
        "CUDA layout-copy execution handle pointer is null",
        Error::CudaUnavailable("library was built without the cuda feature".into()),
    );
    #[cfg(feature = "cuda")]
    {
        if owner_slot_aliases_error(execution, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            let execution = execution.as_mut().ok_or_else(|| {
                Error::InvalidArgument("CUDA layout-copy execution handle pointer is null".into())
            })?;
            if execution.is_null() {
                return Ok(());
            }
            let context = (**execution).execution.context();
            let guard = activate_context(context)?;
            let released = (**execution).execution.release_current();
            if released.is_ok() {
                (**execution).release_foreign_owners_current();
            }
            let restored = guard.restore();
            match (released, restored) {
                (_, Err(error)) => Err(error),
                (Err(error), Ok(())) => Err(error),
                (Ok(()), Ok(())) => {
                    // Keep the idempotently released wrapper address stable
                    // until caller-context restoration succeeds. A failed
                    // restoration can then be retried through this exact slot.
                    release_boxed(*execution);
                    *execution = ptr::null_mut();
                    Ok(())
                }
            }
        })
    }
}
