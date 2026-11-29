// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::RpcUncertaintyOptions;

#[repr(C)]
pub(crate) struct CRpcUncertaintyOptions {
    pub(crate) abi_size: u32,
    pub(crate) reserved: u32,
    pub(crate) frame_anchor: [f64; 3],
    pub(crate) observation_epoch: f64,
    pub(crate) step_metres: f64,
}

unsafe fn options(value: *const CRpcUncertaintyOptions) -> Result<RpcUncertaintyOptions> {
    if value.is_null() || value as usize % std::mem::align_of::<CRpcUncertaintyOptions>() != 0 {
        return Err(Error::InvalidArgument(
            "RPC uncertainty options are null or unaligned".into(),
        ));
    }
    let value = &*value;
    abi(
        value.abi_size,
        std::mem::size_of::<CRpcUncertaintyOptions>(),
        "RPC uncertainty options",
    )?;
    if value.reserved != 0 {
        return Err(Error::InvalidArgument(
            "RPC uncertainty reserved must be zero".into(),
        ));
    }
    RpcUncertaintyOptions::new(
        value.frame_anchor,
        value.observation_epoch,
        value.step_metres,
    )
}

fn span(pointer: usize, count: usize, width: usize, alignment: usize) -> Result<()> {
    let bytes = count
        .checked_mul(width)
        .filter(|n| *n <= isize::MAX as usize)
        .ok_or_else(|| Error::Buffer("RPC uncertainty array extent overflows".into()))?;
    if count != 0
        && (pointer == 0 || pointer % alignment != 0 || pointer.checked_add(bytes).is_none())
    {
        return Err(Error::Buffer(
            "RPC uncertainty array is null, unaligned or overflows".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn buffers(
    count: usize,
    points: *const f64,
    noise: *const f64,
    known: *const u8,
    values: *mut f64,
    capacity: usize,
    statuses: *mut u32,
    status_capacity: usize,
) -> Result<()> {
    span(points as usize, count, 24, 8)?;
    span(noise as usize, count, 328, 8)?;
    span(known as usize, count, 1, 1)?;
    span(values as usize, count, 296, 8)?;
    span(statuses as usize, count, 12, 4)?;
    if capacity < count * 37 || status_capacity < count * 3 {
        return Err(Error::Buffer(
            "RPC uncertainty output capacity is insufficient".into(),
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn error_alias(
    error: *const CError,
    model: *const SensorModelHandle,
    options: *const CRpcUncertaintyOptions,
    count: usize,
    points: *const f64,
    noise: *const f64,
    known: *const u8,
    values: *mut f64,
    statuses: *mut u32,
) -> bool {
    ffi_error_aliases(error, model)
        || ffi_error_aliases(error, options)
        || raw_ranges_overlap(error, 1, points, count.saturating_mul(3))
        || raw_ranges_overlap(error, 1, noise, count.saturating_mul(41))
        || raw_ranges_overlap(error, 1, known, count)
        || raw_ranges_overlap(error, 1, values, count.saturating_mul(37))
        || raw_ranges_overlap(error, 1, statuses, count.saturating_mul(3))
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_uncertainty_host(
    model: *const SensorModelHandle,
    request: *const CRpcUncertaintyOptions,
    count: usize,
    points: *const f64,
    noise: *const f64,
    known: *const u8,
    values: *mut f64,
    capacity: usize,
    statuses: *mut u32,
    status_capacity: usize,
    error: *mut CError,
) -> u32 {
    if error_alias(
        error, model, request, count, points, noise, known, values, statuses,
    ) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        buffers(
            count,
            points,
            noise,
            known,
            values,
            capacity,
            statuses,
            status_capacity,
        )?;
        let sensor = super::warp_host::sensor_model_ref(model)?;
        let options = options(request)?;
        if count == 0 {
            return Ok(());
        }
        let result = sensor.uncertainty_host(
            &options,
            std::slice::from_raw_parts(points.cast::<[f64; 3]>(), count),
            std::slice::from_raw_parts(noise.cast::<[f64; 41]>(), count),
            std::slice::from_raw_parts(known, count),
        )?;
        for (i, row) in result.iter().enumerate() {
            ptr::copy_nonoverlapping(row.values.as_ptr(), values.add(i * 37), 37);
            ptr::copy_nonoverlapping(row.statuses().as_ptr(), statuses.add(i * 3), 3);
        }
        Ok(())
    })
}

#[cfg(feature = "cuda")]
type Execution = crate::RpcUncertaintyExecution;
#[cfg(not(feature = "cuda"))]
pub struct Execution;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_sensor_model_uncertainty_cuda(
    model: *const SensorModelHandle,
    request: *const CRpcUncertaintyOptions,
    count: usize,
    points: *const f64,
    noise: *const f64,
    known: *const u8,
    values: *mut f64,
    capacity: usize,
    statuses: *mut u32,
    status_capacity: usize,
    stream: usize,
    budget: usize,
    output: *mut *mut Execution,
    error: *mut CError,
) -> u32 {
    if error_alias(
        error, model, request, count, points, noise, known, values, statuses,
    ) || owner_slot_aliases_error(output, error)
        || raw_ranges_overlap(output, 1, request, 1)
    {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "RPC uncertainty execution output is null".into(),
            ));
        }
        buffers(
            count,
            points,
            noise,
            known,
            values,
            capacity,
            statuses,
            status_capacity,
        )?;
        let sensor = super::warp_host::sensor_model_ref(model)?;
        let options = options(request)?;
        #[cfg(feature = "cuda")]
        {
            *output = Box::into_raw(Box::new(sensor.enqueue_uncertainty_cuda(
                &options, count, points, noise, known, values, statuses, stream, budget,
            )?));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (sensor, options, stream, budget);
            Err(Error::CudaUnavailable(
                "missing capability: CUDA RPC uncertainty".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_uncertainty_execution_query(
    owner: *mut Execution,
    complete: *mut u32,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) || ffi_error_aliases(error, complete) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if owner.is_null() || complete.is_null() {
            return Err(Error::InvalidArgument(
                "RPC uncertainty query owner/output is null".into(),
            ));
        }
        *complete = 0;
        #[cfg(feature = "cuda")]
        {
            *complete = u32::from((*owner).query()?);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::CudaUnavailable(
                "missing capability: CUDA RPC uncertainty".into(),
            ))
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_uncertainty_execution_wait(
    owner: *mut Execution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if owner.is_null() {
            return Err(Error::InvalidArgument(
                "RPC uncertainty execution is null".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            (*owner).wait()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::CudaUnavailable(
                "missing capability: CUDA RPC uncertainty".into(),
            ))
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_uncertainty_execution_close(
    owner: *mut *mut Execution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = owner.as_mut().ok_or_else(|| {
            Error::InvalidArgument("RPC uncertainty execution slot is null".into())
        })?;
        if !slot.is_null() {
            #[cfg(feature = "cuda")]
            (**slot).close()?;
            release_boxed(*slot);
            *slot = ptr::null_mut();
        }
        Ok(())
    })
}

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_rpc_uncertainty.rs");
