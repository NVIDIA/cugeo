// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{RpcInversePolicy, RpcPointStatus, RpcTransformer};
type RpcOwner = Arc<RpcTransformer>;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_reproject_plan_create(
    owner: *const RpcOwner,
    width: usize,
    height: usize,
    bands: usize,
    dtype: u32,
    destination: *const CGrid,
    destination_crs: *const c_char,
    interpolation: u32,
    has_nodata: u32,
    nodata: f64,
    fill: f64,
    nodata_policy: u32,
    invalid_policy: u32,
    memory_budget_bytes: usize,
    retained_input_bytes: usize,
    retained_host_bytes: *mut usize,
    output: *mut *mut Arc<ReprojectPlan>,
    error: *mut CError,
) -> u32 {
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if let Some(bytes) = retained_host_bytes.as_mut() {
            *bytes = 0;
        }
        let output = output
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("RPC reproject output is null".into()))?;
        let host_budget =
            super::reproject::reproject_budget(memory_budget_bytes, retained_input_bytes)?;
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("RPC transformer is null".into()))?;
        let grid = destination
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("RPC destination grid is null".into()))?;
        abi(
            grid.abi_size,
            std::mem::size_of::<CGrid>(),
            "destination grid",
        )?;
        if grid.reserved != 0 || has_nodata > 1 {
            return Err(Error::InvalidArgument("RPC warp flags are invalid".into()));
        }
        let plan = ReprojectPlan::new_rpc(
            owner.clone(),
            (width, height),
            GeoGrid::new(grid.width, grid.height, grid.transform)?,
            crate::crs::definition(destination_crs)?,
            bands,
            DataType::from_u32(dtype)?,
            WarpOptions {
                interpolation: Interpolation::from_u32(interpolation)?,
                source_nodata: (has_nodata == 1).then_some(nodata),
                output_fill: fill,
                nodata_policy: crate::warp::NodataPolicy::from_u32(nodata_policy)?,
                invalid_output_policy: crate::warp::InvalidOutputPolicy::from_u32(invalid_policy)?,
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
    })
}

fn point_error_aliases(
    error: *const CError,
    count: usize,
    pointers: [*const f64; 5],
    status: *const u8,
) -> bool {
    count
        .checked_mul(8)
        .is_some_and(|n| n <= isize::MAX as usize)
        && (pointers
            .iter()
            .any(|p| raw_ranges_overlap(error, 1, *p, count))
            || raw_ranges_overlap(error, 1, status, count))
}

unsafe fn text_error_aliases(error: *const CError, text: *const c_char) -> bool {
    !error.is_null()
        && !text.is_null()
        && raw_ranges_overlap(
            error,
            1,
            text,
            CStr::from_ptr(text).to_bytes_with_nul().len(),
        )
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_suggested_output(
    owner: *const RpcOwner,
    width: usize,
    height: usize,
    target_crs: *const c_char,
    request: *const CGridOverride,
    output: *mut CGrid,
    error: *mut CError,
) -> u32 {
    call(error, || {
        let output = super::grid_utilities::grid_output(output)?;
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("RPC transformer is null".into()))?;
        *output = super::grid_utilities::grid_value(crate::raster_grid::suggested_rpc_output(
            owner,
            width,
            height,
            crate::crs::definition(target_crs)?,
            super::grid_utilities::grid_override(request)?,
        )?);
        Ok(())
    })
}

pub(super) unsafe fn image_correction(pointer: *const f64) -> Result<crate::RpcImageCorrection> {
    if pointer.is_null() {
        return Ok(crate::RpcImageCorrection::IDENTITY);
    }
    if pointer as usize % std::mem::align_of::<f64>() != 0 {
        return Err(Error::InvalidArgument("RPC correction is unaligned".into()));
    }
    crate::RpcImageCorrection::new(*pointer.cast::<[f64; 6]>())
}

unsafe fn mapping(pointer: *const c_char) -> Result<Vec<(String, String)>> {
    let text = crate::crs::definition(pointer)?;
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| Error::InvalidArgument(format!("RPC JSON: {e}")))?;
    let pairs = value.as_array().ok_or_else(|| {
        Error::InvalidArgument("RPC JSON must be an array of string pairs".into())
    })?;
    pairs
        .iter()
        .map(|pair| {
            let pair = pair
                .as_array()
                .filter(|p| p.len() == 2)
                .ok_or_else(|| Error::InvalidArgument("RPC JSON entry must be a pair".into()))?;
            let key = pair[0]
                .as_str()
                .ok_or_else(|| Error::InvalidArgument("RPC key must be a string".into()))?;
            let text = pair[1]
                .as_str()
                .ok_or_else(|| Error::InvalidArgument("RPC value must be a string".into()))?;
            Ok((key.to_owned(), text.to_owned()))
        })
        .collect()
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_transformer_create(
    metadata: *const c_char,
    options: *const c_char,
    policy: u32,
    preparation: u32,
    correction: *const f64,
    output: *mut *mut RpcOwner,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(output, error)
        || text_error_aliases(error, metadata)
        || text_error_aliases(error, options)
        || raw_ranges_overlap(error, 1, correction, 6)
        || raw_ranges_overlap(output, 1, correction, 6)
        || (!metadata.is_null()
            && raw_ranges_overlap(
                output,
                1,
                metadata,
                CStr::from_ptr(metadata).to_bytes_with_nul().len(),
            ))
        || (!options.is_null()
            && raw_ranges_overlap(
                output,
                1,
                options,
                CStr::from_ptr(options).to_bytes_with_nul().len(),
            ))
    {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "RPC transformer output is null".into(),
            ));
        }
        if policy > 1 {
            return Err(Error::InvalidArgument(
                "RPC inverse policy is unknown".into(),
            ));
        }
        let preparation = match preparation {
            0 => crate::RpcPreparation::Bounded,
            1 => crate::RpcPreparation::PointSnapshot,
            _ => return Err(Error::InvalidArgument("RPC preparation is unknown".into())),
        };
        let metadata = mapping(metadata)?;
        let options = mapping(options)?;
        fn pairs(items: &[(String, String)]) -> Vec<(&str, &str)> {
            items
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect()
        }
        let correction_value = image_correction(correction)?;
        let owner = if !correction.is_null() {
            RpcTransformer::from_gdal_corrected(
                &pairs(&metadata),
                &pairs(&options),
                correction_value,
                preparation,
            )?
        } else {
            RpcTransformer::from_gdal_policy(
                &pairs(&metadata),
                &pairs(&options),
                if policy == 0 {
                    RpcInversePolicy::Reference
                } else {
                    RpcInversePolicy::Grid
                },
                preparation,
            )?
        };
        *output = Box::into_raw(Box::new(Arc::new(owner)));
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_transformer_close(
    owner: *mut *mut RpcOwner,
    error: *mut CError,
) -> u32 {
    close_owned_ffi_slot(owner, error, "RPC transformer slot is null", release)
}
unsafe extern "C" fn release(owner: *mut RpcOwner) {
    release_boxed(owner);
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_transformer_host(
    owner: *const RpcOwner,
    direction: u32,
    policy: u32,
    count: usize,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    out_x: *mut f64,
    out_y: *mut f64,
    status: *mut u8,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, owner)
        || point_error_aliases(error, count, [x, y, z, out_x, out_y], status)
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("RPC transformer is null".into()))?;
        if direction > 1 || policy > 1 {
            return Err(Error::InvalidArgument(
                "RPC direction/policy is unknown".into(),
            ));
        }
        if direction == 1 {
            owner.validate_inverse()?;
        }
        let input = [x as usize, y as usize, z as usize];
        let output = [out_x as usize, out_y as usize];
        let bytes = count
            .checked_mul(8)
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| Error::Buffer("RPC point extent overflows".into()))?;
        if count > 0 {
            if input
                .iter()
                .chain(output.iter())
                .any(|p| *p == 0 || *p % 8 != 0)
                || status.is_null()
            {
                return Err(Error::Buffer("RPC point array is null or unaligned".into()));
            }
            for pointer in input.iter().chain(output.iter()) {
                pointer
                    .checked_add(bytes)
                    .ok_or_else(|| Error::Buffer("RPC coordinate address overflows".into()))?;
            }
            (status as usize)
                .checked_add(count)
                .ok_or_else(|| Error::Buffer("RPC status address overflows".into()))?;
        }
        let inverse_policy = if policy == 0 {
            RpcInversePolicy::Reference
        } else {
            RpcInversePolicy::Grid
        };
        let mut context = crate::rpc_transform::RpcHostContext::new(usize::MAX);
        struct Points {
            count: usize,
            input: [*const f64; 3],
            output: [*mut f64; 2],
            status: *mut u8,
        }
        impl crate::rpc_transform::HostPoints for Points {
            fn len(&self) -> usize {
                self.count
            }
            fn get(&self, i: usize) -> [f64; 3] {
                unsafe { self.input.map(|pointer| *pointer.add(i)) }
            }
            fn put(&mut self, i: usize, point: crate::RpcPointResult) -> Result<()> {
                let (x, y, status) = match point {
                    Ok((x, y)) => (x, y, RpcPointStatus::Success),
                    Err(status) => (f64::NAN, f64::NAN, status),
                };
                unsafe {
                    *self.output[0].add(i) = x;
                    *self.output[1].add(i) = y;
                    *self.status.add(i) = status as u8;
                }
                Ok(())
            }
        }
        owner.transform_host_points(
            &mut Points {
                count,
                input: [x, y, z],
                output: [out_x, out_y],
                status,
            },
            (direction == 1).then_some(inverse_policy),
            &mut context,
        )
    })
}

#[cfg(feature = "cuda")]
type RpcExecution = crate::RpcCudaExecution;
#[cfg(not(feature = "cuda"))]
pub struct RpcExecution;

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_transformer_cuda(
    owner: *const RpcOwner,
    direction: u32,
    count: usize,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    out_x: *mut f64,
    out_y: *mut f64,
    status: *mut u8,
    stream: usize,
    budget: usize,
    output: *mut *mut RpcExecution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases(error, owner)
        || owner_slot_aliases_error(output, error)
        || point_error_aliases(error, count, [x, y, z, out_x, out_y], status)
    {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() || owner.is_null() {
            return Err(Error::InvalidArgument(
                "RPC CUDA owner/output is null".into(),
            ));
        }
        if direction == 1 {
            return Err(Error::Unsupported(
                "missing capability: device RPC inverse; host inverse is explicit".into(),
            ));
        }
        if direction != 0 {
            return Err(Error::InvalidArgument("unknown RPC direction".into()));
        }
        #[cfg(feature = "cuda")]
        {
            let execution =
                (*owner).enqueue_cuda(count, x, y, z, out_x, out_y, status, stream, budget)?;
            *output = Box::into_raw(Box::new(execution));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (owner, count, x, y, z, out_x, out_y, status, stream, budget);
            Err(Error::CudaUnavailable(
                "missing capability: native CUDA RPC points".into(),
            ))
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_execution_query(
    owner: *mut RpcExecution,
    complete: *mut u32,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) || ffi_error_aliases(error, complete) {
        return Code::InvalidArgument as u32;
    }
    if !complete.is_null() {
        *complete = 0;
    }
    call(error, || {
        if owner.is_null() || complete.is_null() {
            return Err(Error::InvalidArgument(
                "RPC query owner/output is null".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            *complete = u32::from((*owner).query()?);
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::Unsupported(
                "missing capability: CUDA RPC completion".into(),
            ))
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_execution_wait(
    owner: *mut RpcExecution,
    error: *mut CError,
) -> u32 {
    if ffi_error_aliases_opaque(error, owner) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        if owner.is_null() {
            return Err(Error::InvalidArgument("RPC execution is null".into()));
        }
        #[cfg(feature = "cuda")]
        {
            (*owner).wait()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err(Error::Unsupported(
                "missing capability: CUDA RPC completion".into(),
            ))
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_rpc_execution_close(
    owner: *mut *mut RpcExecution,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("RPC execution slot is null".into()))?;
        if !slot.is_null() {
            #[cfg(feature = "cuda")]
            (**slot).close()?;
            release_execution(*slot);
            *slot = ptr::null_mut();
        }
        Ok(())
    })
}
unsafe extern "C" fn release_execution(owner: *mut RpcExecution) {
    release_boxed(owner);
}

#[no_mangle]
pub extern "C" fn cugeo_raster_rpc_point_status_name(status: u8) -> *const c_char {
    [
        RpcPointStatus::Success,
        RpcPointStatus::Numerical,
        RpcPointStatus::Nonconvergence,
        RpcPointStatus::Terrain,
        RpcPointStatus::Coordinate,
        RpcPointStatus::Footprint,
    ]
    .into_iter()
    .find(|s| *s as u8 == status)
    .map_or(c"unknown".as_ptr(), |s| s.name().as_ptr().cast())
}
