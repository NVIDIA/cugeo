// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(in crate::ffi) fn empty_cuda_bip_info() -> CCudaBipAllocationInfoV1 {
    CCudaBipAllocationInfoV1 {
        abi_size: std::mem::size_of::<CCudaBipAllocationInfoV1>() as u32,
        flags: 0,
        cuda_context: 0,
        device_ordinal: -1,
        reserved0: 0,
        width: 0,
        height: 0,
        bands: 0,
        dtype: 0,
        layout: 0,
        device_pointer: 0,
        row_pitch_bytes: 0,
        row_pitch_alignment_bytes: 0,
        minimum_extent_bytes: 0,
        requested_bytes: 0,
        capacity_bytes: 0,
        allocation_high_water_bytes: 0,
        allocation_count: 0,
        memory_resource: 0,
        control_budget_bytes: 0,
        reserved: [0; 4],
    }
}

#[cfg(feature = "cuda")]
pub(in crate::ffi) fn cuda_bip_info_value(
    allocation: &CudaBipAllocation,
) -> CCudaBipAllocationInfoV1 {
    let plan = allocation.plan();
    let layout = allocation.as_view().layout();
    CCudaBipAllocationInfoV1 {
        abi_size: std::mem::size_of::<CCudaBipAllocationInfoV1>() as u32,
        flags: u32::from(allocation.capacity_includes_control),
        cuda_context: plan.context(),
        device_ordinal: plan.device_ordinal(),
        reserved0: 0,
        width: plan.width(),
        height: plan.height(),
        bands: plan.bands(),
        dtype: plan.dtype() as u32,
        layout: c_layout_detail(layout),
        device_pointer: allocation.as_ptr() as usize,
        row_pitch_bytes: plan.row_pitch_bytes(),
        row_pitch_alignment_bytes: plan.row_pitch_alignment_bytes(),
        minimum_extent_bytes: plan.minimum_extent_bytes(),
        requested_bytes: plan.requested_bytes(),
        capacity_bytes: plan.capacity_bytes(),
        allocation_high_water_bytes: plan.allocation_high_water_bytes(),
        allocation_count: 1,
        memory_resource: plan.memory_resource() as u32,
        control_budget_bytes: control_budget_bytes(),
        reserved: [0; 4],
    }
}

#[cfg(feature = "cuda")]
fn control_budget_bytes() -> usize {
    std::mem::size_of::<CudaBipAllocation>()
        + 2 * std::mem::size_of::<usize>()
        + std::mem::align_of::<CudaBipAllocation>()
        - 1
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn cuda_bip_owner_retain(owner: *mut c_void) {
    if !owner.is_null() {
        unsafe { Arc::increment_strong_count(owner.cast::<CudaBipAllocation>()) };
    }
}

#[cfg(feature = "cuda")]
unsafe extern "C" fn cuda_bip_owner_release(owner: *mut c_void) {
    if !owner.is_null() {
        unsafe { Arc::decrement_strong_count(owner.cast::<CudaBipAllocation>()) };
    }
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_cuda_bip_allocation_create_v1(
    options: *const CCudaBipAllocationOptionsV1,
    output: *mut *mut CudaBipAllocation,
    info: *mut CCudaBipAllocationInfoV1,
    error: *mut CError,
) -> u32 {
    let controls_alias = ffi_control_alias(options, output.cast_const())
        || ffi_control_alias(options, info.cast_const())
        || ffi_control_alias(output.cast_const(), info.cast_const());
    let error_alias = ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output.cast_const())
        || ffi_error_aliases(error, info.cast_const());
    if controls_alias || error_alias {
        return Code::InvalidArgument as u32;
    }
    if !output.is_null() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "CUDA BIP allocation output is null".into(),
            ));
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (options, info);
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let options = *options.as_ref().ok_or_else(|| {
                Error::InvalidArgument("CUDA BIP allocation options are null".into())
            })?;
            let info_snapshot = *info
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA BIP allocation info is null".into()))?;
            abi(
                info_snapshot.abi_size,
                std::mem::size_of::<CCudaBipAllocationInfoV1>(),
                "cuda_bip_allocation_info_v1",
            )?;
            *info = empty_cuda_bip_info();
            validate_flags(info_snapshot.flags, 1, "cuda_bip_allocation_info_v1")?;
            if info_snapshot.reserved0 != 0 {
                return Err(Error::InvalidArgument(
                    "cuda_bip_allocation_info_v1.reserved0 must be zero".into(),
                ));
            }
            validate_zero_reserved(&info_snapshot.reserved, "cuda_bip_allocation_info_v1")?;
            abi(
                options.abi_size,
                std::mem::size_of::<CCudaBipAllocationOptionsV1>(),
                "cuda_bip_allocation_options_v1",
            )?;
            validate_flags(options.flags, 1, "cuda_bip_allocation_options_v1")?;
            if options.reserved0 != 0 {
                return Err(Error::InvalidArgument(
                    "cuda_bip_allocation_options_v1.reserved0 must be zero".into(),
                ));
            }
            validate_zero_reserved(&options.reserved, "cuda_bip_allocation_options_v1")?;
            let plan = CudaBipAllocationPlan::new(
                options.cuda_context,
                options.width,
                options.height,
                options.bands,
                DataType::from_u32(options.dtype)?,
                options.row_pitch_alignment_bytes,
                options.capacity_bytes,
            )?;
            if options.flags & 1 != 0
                && plan
                    .requested_bytes()
                    .checked_add(control_budget_bytes())
                    .is_none_or(|n| n > options.capacity_bytes)
            {
                return Err(Error::ResourceLimit(
                    "CUDA BIP output and owner control exceed capacity".into(),
                ));
            }
            let mut allocation = plan.allocate()?;
            allocation.capacity_includes_control = options.flags & 1 != 0;
            let allocation = Arc::new(allocation);
            *info = cuda_bip_info_value(&allocation);
            *output = Arc::into_raw(allocation).cast_mut();
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_cuda_bip_allocation_get_info_v1(
    allocation: *const CudaBipAllocation,
    info: *mut CCudaBipAllocationInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(allocation, info.cast_const())
        || ffi_error_aliases(error, allocation)
        || ffi_error_aliases(error, info.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let info_snapshot = *info
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("CUDA BIP allocation info is null".into()))?;
        abi(
            info_snapshot.abi_size,
            std::mem::size_of::<CCudaBipAllocationInfoV1>(),
            "cuda_bip_allocation_info_v1",
        )?;
        *info = empty_cuda_bip_info();
        validate_flags(info_snapshot.flags, 1, "cuda_bip_allocation_info_v1")?;
        if info_snapshot.reserved0 != 0 {
            return Err(Error::InvalidArgument(
                "cuda_bip_allocation_info_v1.reserved0 must be zero".into(),
            ));
        }
        validate_zero_reserved(&info_snapshot.reserved, "cuda_bip_allocation_info_v1")?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = allocation;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let allocation = allocation
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA BIP allocation is null".into()))?;
            *info = cuda_bip_info_value(allocation);
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_cuda_bip_allocation_get_raster_v1(
    allocation: *const CudaBipAllocation,
    raster: *mut CRaster,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(allocation, raster.cast_const())
        || ffi_error_aliases(error, allocation)
        || ffi_error_aliases(error, raster.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let raster_snapshot = *raster
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("CUDA BIP raster output is null".into()))?;
        abi(
            raster_snapshot.abi_size,
            std::mem::size_of::<CRaster>(),
            "CUDA BIP raster output",
        )?;
        *raster = CRaster {
            abi_size: std::mem::size_of::<CRaster>() as u32,
            dtype: 0,
            data: ptr::null_mut(),
            extent_bytes: 0,
            width: 0,
            height: 0,
            bands: 0,
            row_stride_bytes: 0,
            pixel_stride_bytes: 0,
            band_stride_bytes: 0,
        };
        #[cfg(not(feature = "cuda"))]
        {
            let _ = allocation;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let allocation = allocation
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("CUDA BIP allocation is null".into()))?;
            let plan = allocation.plan();
            *raster = CRaster {
                abi_size: std::mem::size_of::<CRaster>() as u32,
                dtype: plan.dtype() as u32,
                data: allocation.as_ptr().cast_mut().cast(),
                extent_bytes: plan.requested_bytes(),
                width: plan.width(),
                height: plan.height(),
                bands: plan.bands(),
                row_stride_bytes: plan.row_pitch_bytes(),
                pixel_stride_bytes: plan.bands() * plan.dtype().size(),
                band_stride_bytes: plan.dtype().size(),
            };
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_cuda_bip_allocation_get_owner_v1(
    allocation: *const CudaBipAllocation,
    owner: *mut CCudaOwnerV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(allocation, owner.cast_const())
        || ffi_error_aliases(error, allocation)
        || ffi_error_aliases(error, owner.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner_snapshot = *owner
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("CUDA BIP owner output is null".into()))?;
        abi(
            owner_snapshot.abi_size,
            std::mem::size_of::<CCudaOwnerV1>(),
            "cuda_owner_v1",
        )?;
        *owner = CCudaOwnerV1 {
            abi_size: std::mem::size_of::<CCudaOwnerV1>() as u32,
            flags: 0,
            owner: ptr::null_mut(),
            retain: None,
            release: None,
            reserved: [0; 4],
        };
        validate_flags(owner_snapshot.flags, 0, "cuda_owner_v1")?;
        validate_zero_reserved(&owner_snapshot.reserved, "cuda_owner_v1")?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = allocation;
            return Err(Error::CudaUnavailable(
                "library was built without the cuda feature".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        {
            if allocation.is_null() {
                return Err(Error::InvalidArgument("CUDA BIP allocation is null".into()));
            }
            *owner = CCudaOwnerV1 {
                abi_size: std::mem::size_of::<CCudaOwnerV1>() as u32,
                flags: 0,
                owner: allocation.cast_mut().cast(),
                retain: Some(cuda_bip_owner_retain),
                release: Some(cuda_bip_owner_release),
                reserved: [0; 4],
            };
            Ok(())
        }
    })
}

#[no_mangle]
#[allow(clippy::needless_return)]
pub unsafe extern "C" fn cugeo_raster_cuda_bip_allocation_destroy_v1(
    allocation: *mut *mut CudaBipAllocation,
    error: *mut CError,
) -> u32 {
    #[cfg(not(feature = "cuda"))]
    return unavailable_owned_ffi_slot(
        allocation,
        error,
        "CUDA BIP allocation handle pointer is null",
        Error::CudaUnavailable("library was built without the cuda feature".into()),
    );
    #[cfg(feature = "cuda")]
    {
        if owner_slot_aliases_error(allocation, error) {
            return Code::InvalidArgument as u32;
        }
        call(error, || {
            let allocation = allocation.as_mut().ok_or_else(|| {
                Error::InvalidArgument("CUDA BIP allocation handle pointer is null".into())
            })?;
            if !allocation.is_null() {
                let mut owner = Arc::from_raw(*allocation);
                if Arc::strong_count(&owner) != 1 {
                    let _ = Arc::into_raw(owner);
                    return Err(Error::InvalidArgument(
                        "CUDA BIP allocation still has retained owners".into(),
                    ));
                }
                let owned = Arc::get_mut(&mut owner).expect("unique allocation owner");
                if let Err(error) = owned.close() {
                    let _ = Arc::into_raw(owner);
                    return Err(error);
                }
                *allocation = ptr::null_mut();
                drop(owner);
            }
            Ok(())
        })
    }
}
