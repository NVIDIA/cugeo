// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_prepare_cuda(
    plan: *const Arc<AffinePlan>,
    cuda_context: usize,
    output: *mut *mut Prepared,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output prepared pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        if cuda_context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = plan;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *output = Box::into_raw(Box::new(Prepared::new(
                Arc::clone(plan_ref(plan)?),
                cuda_context,
            )?));
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_prepared_release(prepared: *mut Prepared) {
    #[cfg(feature = "cuda")]
    release_boxed(prepared);
    #[cfg(not(feature = "cuda"))]
    let _ = prepared;
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_prepared_close_v1(
    prepared: *mut *mut Prepared,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    return unavailable_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA affine plan handle pointer is null",
        Error::CudaUnavailable("library was built without the cuda feature".into()),
    );
    #[cfg(feature = "cuda")]
    close_owned_ffi_slot(
        prepared,
        error,
        "prepared CUDA affine plan handle pointer is null",
        cugeo_raster_prepared_release,
    )
}

#[cfg(feature = "cuda")]
unsafe fn prepared_ref<'a>(prepared: *const Prepared) -> Result<&'a Prepared> {
    prepared
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("prepared CUDA plan is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_warp_cuda_enqueue(
    prepared: *const Prepared,
    io: *const CWarpIo,
    stream: usize,
    output: *mut *mut Execution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output execution pointer is null".into(),
            ));
        }
        *output = ptr::null_mut();
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (prepared, io, stream);
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let prepared = prepared_ref(prepared)?;
            let io = io
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("warp IO is null".into()))?;
            abi(io.abi_size, std::mem::size_of::<CWarpIo>(), "io")?;
            if io.reserved != 0 {
                return Err(Error::InvalidArgument("io.reserved must be zero".into()));
            }
            for (name, raster) in [("source", &io.source), ("destination", &io.destination)] {
                abi(raster.abi_size, std::mem::size_of::<CRaster>(), name)?;
                let dtype = DataType::from_u32(raster.dtype)?;
                if dtype != prepared.plan.dtype {
                    return Err(Error::InvalidArgument(format!(
                        "{name} dtype does not match the prepared plan"
                    )));
                }
            }
            if (io.source.width, io.source.height, io.source.bands)
                != (
                    prepared.plan.source_width,
                    prepared.plan.source_height,
                    prepared.plan.bands,
                )
                || io.destination.bands != prepared.plan.bands
            {
                return Err(Error::InvalidArgument(
                    "CUDA raster shape does not match the prepared plan".into(),
                ));
            }
            let source_pixels = io
                .source
                .width
                .checked_mul(io.source.height)
                .ok_or_else(|| Error::Buffer("source validity size overflows size_t".into()))?;
            let destination_pixels = io
                .destination
                .width
                .checked_mul(io.destination.height)
                .ok_or_else(|| Error::Buffer("destination status size overflows size_t".into()))?;
            if io.source_validity.is_null() {
                if io.source_validity_bytes != 0 {
                    return Err(Error::Buffer(
                        "source validity is null with nonzero extent".into(),
                    ));
                }
            } else if io.source_validity_bytes < source_pixels.div_ceil(8) {
                return Err(Error::Buffer("source validity bitmap is too small".into()));
            }
            if io.destination_validity.is_null() {
                if io.destination_validity_bytes != 0 {
                    return Err(Error::Buffer(
                        "destination validity is null with nonzero extent".into(),
                    ));
                }
            } else if io.destination_validity_bytes < destination_pixels.div_ceil(8) {
                return Err(Error::Buffer(
                    "destination validity bitmap is too small".into(),
                ));
            }
            if io.status.is_null() || io.status_bytes < destination_pixels {
                return Err(Error::Buffer(
                    "CUDA status buffer is null or too small".into(),
                ));
            }
            *output = Box::into_raw(Box::new(prepared.enqueue(
                io.source.data as *const c_void,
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
                io.destination_validity,
                io.status,
                (io.destination_x, io.destination_y),
                stream,
                None,
            )?));
            Ok(())
        }
    })
}

#[cfg(feature = "cuda")]
unsafe fn execution_mut<'a>(execution: *mut Execution) -> Result<&'a mut Execution> {
    execution
        .as_mut()
        .ok_or_else(|| Error::InvalidArgument("CUDA execution is null".into()))
}

#[cfg(feature = "cuda")]
unsafe fn execution_ref<'a>(execution: *const Execution) -> Result<&'a Execution> {
    execution
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("CUDA execution is null".into()))
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_execution_query(
    execution: *mut Execution,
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
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *complete = i32::from(execution_mut(execution)?.query()?);
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_execution_wait(
    execution: *mut Execution,
    error: *mut CError,
) -> u32 {
    call(error, || {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ))
        }
        #[cfg(feature = "cuda")]
        execution_mut(execution)?.wait()
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_execution_receipt_v1(
    execution: *const Execution,
    receipt: *mut CComputeReceiptV1,
    error: *mut CError,
) -> u32 {
    call(error, || {
        validate_compute_receipt_output(receipt)?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = execution;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *receipt = compute_receipt_value(execution_ref(execution)?.receipt());
            Ok(())
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_execution_release(execution: *mut Execution) {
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
pub unsafe extern "C" fn cugeo_raster_execution_close_v1(
    execution: *mut *mut Execution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(execution, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let execution = execution.as_mut().ok_or_else(|| {
            Error::InvalidArgument("CUDA execution handle pointer is null".into())
        })?;
        if execution.is_null() {
            return Ok(());
        }
        #[cfg(not(feature = "cuda"))]
        return Err(Error::CudaUnavailable(
            "library was built without the cuda feature".into(),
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
