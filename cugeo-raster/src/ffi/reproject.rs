// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn reproject_budget(capacity: usize, retained: usize) -> Result<Option<(usize, usize)>> {
    if capacity == 0 {
        if retained != 0 {
            return Err(Error::InvalidArgument(
                "plan retained input requires a host cap".into(),
            ));
        }
        Ok(None)
    } else {
        Ok(Some((
            capacity,
            crate::io::host_memory::add(retained, std::mem::size_of::<Arc<ReprojectPlan>>())?,
        )))
    }
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_plan_create(
    options: *const CReprojectOptions,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    retained_host_bytes: *mut usize,
    output: *mut *mut Arc<ReprojectPlan>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if let Some(bytes) = retained_host_bytes.as_mut() {
            *bytes = 0;
        }
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output reproject plan pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        let host_budget = reproject_budget(memory_budget_bytes, retained_input_bytes)?;

        {
            let options = options
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("reproject options are null".into()))?;
            abi(
                options.abi_size,
                std::mem::size_of::<CReprojectOptions>(),
                "options",
            )?;
            abi(
                options.source_grid.abi_size,
                std::mem::size_of::<CGrid>(),
                "source_grid",
            )?;
            abi(
                options.destination_grid.abi_size,
                std::mem::size_of::<CGrid>(),
                "destination_grid",
            )?;
            if options.reserved != 0
                || options.source_grid.reserved != 0
                || options.destination_grid.reserved != 0
                || options.has_source_nodata > 1
            {
                return Err(Error::InvalidArgument(
                    "reserved fields must be zero and has_source_nodata must be zero or one".into(),
                ));
            }
            let plan = ReprojectPlan::new(
                GeoGrid::new(
                    options.source_grid.width,
                    options.source_grid.height,
                    options.source_grid.transform,
                )?,
                crate::crs::definition(options.source_crs)?,
                GeoGrid::new(
                    options.destination_grid.width,
                    options.destination_grid.height,
                    options.destination_grid.transform,
                )?,
                crate::crs::definition(options.destination_crs)?,
                options.bands,
                DataType::from_u32(options.dtype)?,
                WarpOptions {
                    nodata_policy: crate::warp::NodataPolicy::from_u32(options.nodata_policy)?,
                    invalid_output_policy: crate::warp::InvalidOutputPolicy::from_u32(
                        options.invalid_output_policy,
                    )?,
                    interpolation: Interpolation::from_u32(options.interpolation)?,
                    source_nodata: (options.has_source_nodata == 1)
                        .then_some(options.source_nodata),
                    output_fill: options.output_fill,
                },
                host_budget,
            )?;
            if let Some(bytes) = retained_host_bytes.as_mut() {
                *bytes = crate::io::host_memory::add(
                    plan.retained_host_bytes()?,
                    std::mem::size_of::<Arc<ReprojectPlan>>(),
                )?;
            }
            *output = Box::into_raw(Box::new(Arc::new(plan)));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reproject_plan_release(plan: *mut Arc<ReprojectPlan>) {
    release_boxed(plan);
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_plan_close_v1(
    plan: *mut *mut Arc<ReprojectPlan>,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(
        plan,
        error,
        "reproject plan handle pointer is null",
        cugeo_raster_reproject_plan_release,
    )
}

unsafe fn reproject_ref<'a>(plan: *const Arc<ReprojectPlan>) -> Result<&'a ReprojectPlan> {
    plan.as_ref()
        .map(Arc::as_ref)
        .ok_or_else(|| Error::InvalidArgument("reproject plan is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_plan_explain(
    plan: *const Arc<ReprojectPlan>,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        write_string(
            &reproject_ref(plan)?.explain_json(),
            buffer,
            capacity,
            required,
        )
    })
}
#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_host(
    plan: *const Arc<ReprojectPlan>,
    io: *const CWarpIo,
    error: *mut CError,
) -> u32 {
    call(error, || reproject_host_ffi(plan, io).map(|_| ()))
}

unsafe fn reproject_host_ffi(
    plan: *const Arc<ReprojectPlan>,
    io: *const CWarpIo,
) -> Result<ComputeReceipt> {
    let plan = reproject_ref(plan)?;
    let io = io
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("warp IO is null".into()))?;
    abi(io.abi_size, std::mem::size_of::<CWarpIo>(), "io")?;
    if io.reserved != 0 {
        return Err(Error::InvalidArgument("io.reserved must be zero".into()));
    }
    let source = raster_ref(&io.source)?;
    let destination = raster_mut(&io.destination)?;
    let source_start = io.source.data as usize;
    let source_end = source_start
        .checked_add(io.source.extent_bytes)
        .ok_or_else(|| Error::Buffer("source extent overflows address space".into()))?;
    let destination_start = io.destination.data as usize;
    let destination_end = destination_start
        .checked_add(io.destination.extent_bytes)
        .ok_or_else(|| Error::Buffer("destination extent overflows address space".into()))?;
    if source_start < destination_end && destination_start < source_end {
        return Err(Error::Buffer(
            "in-place or overlapping reproject rasters are not supported".into(),
        ));
    }
    let source_validity = optional_slice(
        io.source_validity,
        io.source_validity_bytes,
        "source validity",
    )?;
    let destination_validity = optional_slice_mut(
        io.destination_validity,
        io.destination_validity_bytes,
        "destination validity",
    )?;
    if io.status.is_null() {
        return Err(Error::Buffer("status pointer is null".into()));
    }
    let count = io
        .destination
        .width
        .checked_mul(io.destination.height)
        .ok_or_else(|| Error::Buffer("status size overflows size_t".into()))?;
    if io.status_bytes < count {
        return Err(Error::Buffer("status buffer is too small".into()));
    }
    let mut status = vec![PixelStatus::Valid; count];
    let mut receipt = plan.warp_host_with_receipt(
        source,
        destination,
        source_validity,
        destination_validity,
        &mut status,
        (io.destination_x, io.destination_y),
    )?;
    for (index, value) in status.into_iter().enumerate() {
        *io.status.add(index) = value as u8;
    }
    add_ffi_allocation(&mut receipt, count)?;
    Ok(receipt)
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_host_with_receipt_v1(
    plan: *const Arc<ReprojectPlan>,
    io: *const CWarpIo,
    receipt: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_compute_receipt_output(receipt)?;

        {
            let value = reproject_host_ffi(plan, io)?;
            *receipt = compute_receipt_value(&value);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_plan_cuda_scratch_bytes(
    plan: *const Arc<ReprojectPlan>,
    destination_width: usize,
    destination_height: usize,
    bytes: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if bytes.is_null() {
            return Err(Error::InvalidArgument(
                "scratch byte output pointer is null".into(),
            ));
        }
        *bytes = 0;

        {
            *bytes =
                reproject_ref(plan)?.cuda_scratch_bytes(destination_width, destination_height)?;
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_prepare_cuda(
    plan: *const Arc<ReprojectPlan>,
    cuda_context: usize,
    maximum_pixels: usize,
    output: *mut *mut Rc<ReprojectPrepared>,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output reproject prepared pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if cuda_context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        if maximum_pixels == 0 {
            return Err(Error::InvalidArgument(
                "CUDA reproject capacity must be nonzero".into(),
            ));
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = (plan, maximum_pixels);
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *output = Box::into_raw(Box::new(Rc::new(
                reproject_ref(plan)?.prepare_cuda(cuda_context, maximum_pixels)?,
            )));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reproject_prepared_release(
    prepared: *mut Rc<ReprojectPrepared>,
) {
    #[cfg(feature = "cuda")]
    release_boxed(prepared);
    #[cfg(not(feature = "cuda"))]
    let _ = prepared;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_prepared_close_v1(
    prepared: *mut *mut Rc<ReprojectPrepared>,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    return unavailable_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA reproject plan handle pointer is null",
        Error::CudaUnavailable("library was built without the cuda feature".into()),
    );
    #[cfg(feature = "cuda")]
    close_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA reproject plan handle pointer is null",
        cugeo_raster_reproject_prepared_release,
    )
}

#[cfg(feature = "cuda")]
unsafe fn reproject_prepared_ref<'a>(
    prepared: *const Rc<ReprojectPrepared>,
) -> Result<&'a Rc<ReprojectPrepared>> {
    prepared
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("prepared CUDA reproject plan is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_cuda_enqueue(
    prepared: *const Rc<ReprojectPrepared>,
    io: *const CWarpIo,
    scratch: *mut c_void,
    scratch_bytes: usize,
    stream: usize,
    output: *mut *mut ReprojectExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output reproject execution pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, io, scratch, scratch_bytes, stream);
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let prepared = reproject_prepared_ref(prepared)?;
            let io = io
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("warp IO is null".into()))?;
            abi(io.abi_size, std::mem::size_of::<CWarpIo>(), "io")?;
            abi(io.source.abi_size, std::mem::size_of::<CRaster>(), "source")?;
            abi(
                io.destination.abi_size,
                std::mem::size_of::<CRaster>(),
                "destination",
            )?;
            if io.reserved != 0 {
                return Err(Error::InvalidArgument("io.reserved must be zero".into()));
            }
            *output = Box::into_raw(Box::new(prepared.enqueue(
                io.source.data.cast_const(),
                io.source.extent_bytes,
                io.source.row_stride_bytes,
                io.source.pixel_stride_bytes,
                io.source.band_stride_bytes,
                io.destination.data,
                io.destination.extent_bytes,
                io.destination.width,
                io.destination.height,
                io.destination.row_stride_bytes,
                io.destination.pixel_stride_bytes,
                io.destination.band_stride_bytes,
                io.source_validity,
                io.source_validity_bytes,
                io.destination_validity,
                io.destination_validity_bytes,
                io.status,
                io.status_bytes,
                (io.destination_x, io.destination_y),
                scratch,
                scratch_bytes,
                stream,
            )?));
            Ok(())
        }
    })
}

#[cfg(feature = "cuda")]
unsafe fn reproject_execution_mut<'a>(
    execution: *mut ReprojectExecution,
) -> Result<&'a mut ReprojectExecution> {
    execution
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("CUDA reproject execution is null".into()))
}

#[cfg(feature = "cuda")]
unsafe fn reproject_execution_ref<'a>(
    execution: *const ReprojectExecution,
) -> Result<&'a ReprojectExecution> {
    execution
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("CUDA reproject execution is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_execution_query(
    execution: *mut ReprojectExecution,
    complete: *mut i32,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if complete.is_null() {
            return Err(Error::InvalidArgument("complete pointer is null".into()));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "library was built without CUDA reproject support".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *complete = i32::from(reproject_execution_mut(execution)?.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_execution_wait(
    execution: *mut ReprojectExecution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "library was built without CUDA reproject support".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        reproject_execution_mut(execution)?.wait()
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_execution_receipt_v1(
    execution: *const ReprojectExecution,
    receipt: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_compute_receipt_output(receipt)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "library was built without CUDA reproject support".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *receipt = compute_receipt_value(reproject_execution_ref(execution)?.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reproject_execution_memory(
    execution: *const ReprojectExecution,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    initialize_string_output(buffer, capacity, required);
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            Err(Error::CudaUnavailable(
                "library was built without CUDA reproject support".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        {
            write_string(
                &reproject_execution_ref(execution)?.memory_json(),
                buffer,
                capacity,
                required,
            )
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reproject_execution_release(
    execution: *mut ReprojectExecution,
) {
    #[cfg(feature = "cuda")]
    if !execution.is_null() {
        let value = &mut *execution;
        let Ok(guard) = activate_context(value.context()) else {
            std::process::abort();
        };
        if value.close_current().is_err() || guard.restore().is_err() {
            std::process::abort();
        }
        release_boxed(execution);
    }
    #[cfg(not(feature = "cuda"))]
    let _ = execution;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_reproject_execution_close_v1(
    execution: *mut *mut ReprojectExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(execution, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let execution = execution.as_mut().ok_or_else(|| {
            Error::InvalidArgument("CUDA reproject execution handle pointer is null".into())
        })?;
        if execution.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        return Err(Error::CudaUnavailable(
            "library was built without CUDA reproject support".into(),
        ));
        #[cfg(feature = "cuda")]
        {
            let value = &mut **execution;
            let guard = activate_context(value.context())?;
            let closed = value.close_current();
            let restored = guard.restore();
            match (closed, restored) {
                (_, Err(error)) => Err(error),
                (Err(error), Ok(())) => Err(error),
                (Ok(()), Ok(())) => {
                    release_boxed(*execution);
                    *execution = ptr::null_mut();
                    Ok(())
                }
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_reproject_prepared_explain(
    prepared: *const Rc<ReprojectPrepared>,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if !required.is_null() {
            *required = 0;
        }
        #[cfg(feature = "cuda")]
        {
            write_string(
                &reproject_prepared_ref(prepared)?.memory_json()?,
                buffer,
                capacity,
                required,
            )
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, buffer, capacity, required);
            Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ))
        }
    })
}
