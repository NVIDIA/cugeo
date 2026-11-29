// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn options_from_c(
    options: &CMemoryResourceOptionsV1,
    expected_kind: MemoryResourceKind,
) -> Result<MemoryResourceOptions> {
    validate_v1_header(
        options.abi_size,
        std::mem::size_of::<CMemoryResourceOptionsV1>(),
        options.flags,
        "memory_resource_options_v1",
    )?;
    validate_zero_reserved(&options.reserved, "memory_resource_options_v1")?;
    if options.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "memory_resource_options_v1.reserved0 must be zero".into(),
        ));
    }
    let kind = match options.kind {
        1 => MemoryResourceKind::Preallocated,
        2 => MemoryResourceKind::CudaAsyncPool,
        3 => MemoryResourceKind::Callback,
        value => {
            return Err(Error::InvalidArgument(format!(
                "unknown memory resource kind {value}"
            )))
        }
    };
    if kind != expected_kind {
        return Err(Error::InvalidArgument(format!(
            "memory resource constructor requires kind {}",
            expected_kind as u32
        )));
    }
    // SAFETY: the C contract retains the declared context through teardown.
    unsafe {
        MemoryResourceOptions::new(
            kind,
            raster_residency(options.residency, "memory resource")?,
            options.cuda_context,
            options.device_ordinal,
            options.guaranteed_alignment_bytes,
            options.hard_capacity_bytes,
            options.record_capacity,
        )
    }
}

#[allow(dead_code)] // used only by feature-gated codec leaves
pub(in crate::ffi) unsafe fn clone_memory_resource(
    resource: *const CMemoryResource,
) -> Result<MemoryResource> {
    resource
        .as_ref()
        .map(|owner| owner.resource.clone())
        .ok_or_else(|| Error::InvalidArgument("memory resource is null".into()))
}

#[allow(dead_code)] // consumed by additive device-read FFI integration
pub(in crate::ffi) unsafe fn clone_memory_admission(
    admission: *const CMemoryAdmission,
) -> Result<MemoryAdmission> {
    admission
        .as_ref()
        .map(|owner| owner.owner.admission.clone())
        .ok_or_else(|| Error::InvalidArgument("memory admission is null".into()))
}

unsafe fn resource_ref<'a>(resource: *const CMemoryResource) -> Result<&'a CMemoryResource> {
    resource
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("memory resource is null".into()))
}

unsafe fn validate_resource_info(output: *mut CMemoryResourceInfoV1) -> Result<()> {
    let value = output
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("memory resource info is null".into()))?;
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CMemoryResourceInfoV1>(),
        value.flags,
        "memory_resource_info_v1",
    )?;
    if value.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "memory_resource_info_v1.reserved0 must be zero".into(),
        ));
    }
    validate_zero_reserved(&value.reserved, "memory_resource_info_v1")
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_create_cuda_async_pool_v1(
    options: *const CMemoryResourceOptionsV1,
    output: *mut *mut CMemoryResource,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(options, output.cast_const())
        || ffi_error_aliases(error, options)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output memory resource pointer is null".into(),
            ));
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory resource options are null".into()))?;
        let resource = MemoryResource::cuda_async_pool(options_from_c(
            options,
            MemoryResourceKind::CudaAsyncPool,
        )?)?;
        *output = Box::into_raw(try_box(CMemoryResource { resource })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_create_preallocated_v1(
    options: *const CMemoryResourceOptionsV1,
    memory: *const CPreallocatedMemoryV1,
    output: *mut *mut CMemoryResource,
    error: *mut CError,
) -> u32 {
    let controls_alias = ffi_control_alias(options, memory)
        || ffi_control_alias(options, output.cast_const())
        || ffi_control_alias(memory, output.cast_const());
    let error_alias = ffi_error_aliases(error, options)
        || ffi_error_aliases(error, memory)
        || ffi_error_aliases(error, output.cast_const());
    if controls_alias || error_alias {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output memory resource pointer is null".into(),
            ));
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory resource options are null".into()))?;
        let memory = memory
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("preallocated memory is null".into()))?;
        validate_v1_header(
            memory.abi_size,
            std::mem::size_of::<CPreallocatedMemoryV1>(),
            memory.flags,
            "preallocated_memory_v1",
        )?;
        validate_zero_reserved(&memory.reserved, "preallocated_memory_v1")?;
        let retain = memory.retain.ok_or_else(|| {
            Error::InvalidArgument("preallocated_memory_v1.retain is null".into())
        })?;
        let release = memory.release.ok_or_else(|| {
            Error::InvalidArgument("preallocated_memory_v1.release is null".into())
        })?;
        let resource = MemoryResource::preallocated(
            options_from_c(options, MemoryResourceKind::Preallocated)?,
            PreallocatedMemory {
                data: memory.data,
                extent_bytes: memory.extent_bytes,
                allocation_alignment: memory.allocation_alignment_bytes,
                owner: memory.owner,
                retain,
                release,
            },
        )?;
        *output = Box::into_raw(try_box(CMemoryResource { resource })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_create_callbacks_v1(
    options: *const CMemoryResourceOptionsV1,
    callbacks: *const CMemoryCallbacksV1,
    output: *mut *mut CMemoryResource,
    error: *mut CError,
) -> u32 {
    let controls_alias = ffi_control_alias(options, callbacks)
        || ffi_control_alias(options, output.cast_const())
        || ffi_control_alias(callbacks, output.cast_const());
    let error_alias = ffi_error_aliases(error, options)
        || ffi_error_aliases(error, callbacks)
        || ffi_error_aliases(error, output.cast_const());
    if controls_alias || error_alias {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output memory resource pointer is null".into(),
            ));
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory resource options are null".into()))?;
        let callbacks = callbacks
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory callbacks are null".into()))?;
        validate_v1_header(
            callbacks.abi_size,
            std::mem::size_of::<CMemoryCallbacksV1>(),
            callbacks.flags,
            "memory_callbacks_v1",
        )?;
        validate_zero_reserved(&callbacks.reserved, "memory_callbacks_v1")?;
        let resource = MemoryResource::callbacks(
            options_from_c(options, MemoryResourceKind::Callback)?,
            MemoryCallbacks {
                owner: callbacks.owner,
                retain: callbacks.retain.ok_or_else(|| {
                    Error::InvalidArgument("memory_callbacks_v1.retain is null".into())
                })?,
                release: callbacks.release.ok_or_else(|| {
                    Error::InvalidArgument("memory_callbacks_v1.release is null".into())
                })?,
                allocate: callbacks.allocate.ok_or_else(|| {
                    Error::InvalidArgument("memory_callbacks_v1.allocate is null".into())
                })?,
                free: callbacks.free.ok_or_else(|| {
                    Error::InvalidArgument("memory_callbacks_v1.free is null".into())
                })?,
            },
        )?;
        *output = Box::into_raw(try_box(CMemoryResource { resource })?);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_create_rmm_v1(
    options: *const CMemoryResourceOptionsV1,
    rmm: *const CRmmResourceOptionsV1,
    output: *mut *mut CMemoryResource,
    error: *mut CError,
) -> u32 {
    let controls_alias = ffi_control_alias(options, rmm)
        || ffi_control_alias(options, output.cast_const())
        || ffi_control_alias(rmm, output.cast_const());
    let error_alias = ffi_error_aliases(error, options)
        || ffi_error_aliases(error, rmm)
        || ffi_error_aliases(error, output.cast_const());
    if controls_alias || error_alias {
        return Code::InvalidArgument as u32;
    }
    if let Some(output) = output.as_mut() {
        *output = ptr::null_mut();
    }
    call(error, || {
        if output.is_null() {
            return Err(Error::InvalidArgument(
                "output memory resource pointer is null".into(),
            ));
        }
        let options = options
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("memory resource options are null".into()))?;
        let rmm = rmm
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("RMM resource options are null".into()))?;
        validate_v1_header(
            rmm.abi_size,
            std::mem::size_of::<CRmmResourceOptionsV1>(),
            rmm.flags,
            "rmm_resource_options_v1",
        )?;
        validate_zero_reserved(&rmm.reserved, "rmm_resource_options_v1")?;
        let options = options_from_c(options, MemoryResourceKind::Callback)?;
        let initial_pool_size_bytes = usize::try_from(rmm.initial_pool_size_bytes)
            .map_err(|_| Error::InvalidArgument("RMM initial pool size exceeds size_t".into()))?;
        #[cfg(feature = "rmm")]
        {
            let resource = MemoryResource::rmm(
                options,
                RmmResourceOptions {
                    initial_pool_size_bytes,
                },
            )?;
            *output = Box::into_raw(try_box(CMemoryResource { resource })?);
            Ok(())
        }
        #[cfg(not(feature = "rmm"))]
        {
            let _ = (options, initial_pool_size_bytes);
            Err(Error::Unsupported(
                "native RMM resources require the rmm feature".into(),
            ))
        }
    })
}

unsafe fn validate_rmm_info(output: *mut CRmmResourceInfoV1) -> Result<()> {
    let value = output
        .as_ref()
        .ok_or_else(|| Error::InvalidArgument("RMM resource info is null".into()))?;
    validate_v1_header(
        value.abi_size,
        std::mem::size_of::<CRmmResourceInfoV1>(),
        value.flags,
        "rmm_resource_info_v1",
    )?;
    if value.reserved0 != 0 {
        return Err(Error::InvalidArgument(
            "rmm_resource_info_v1.reserved0 must be zero".into(),
        ));
    }
    validate_zero_reserved(&value.reserved, "rmm_resource_info_v1")
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_get_rmm_info_v1(
    resource: *const CMemoryResource,
    output: *mut CRmmResourceInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(resource, output.cast_const())
        || ffi_error_aliases(error, resource)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        validate_rmm_info(output)?;
        let resource = resource_ref(resource)?;
        #[cfg(feature = "rmm")]
        {
            let info = resource.resource.rmm_info()?;
            let mut git_commit = [0; 41];
            let mut license = [0; 16];
            for (destination, source) in git_commit
                .iter_mut()
                .zip(info.git_commit.as_bytes().iter().copied())
            {
                *destination = source as std::ffi::c_char;
            }
            for (destination, source) in license
                .iter_mut()
                .zip(info.license.as_bytes().iter().copied())
            {
                *destination = source as std::ffi::c_char;
            }
            *output = CRmmResourceInfoV1 {
                abi_size: std::mem::size_of::<CRmmResourceInfoV1>() as u32,
                flags: 0,
                version_major: info.version_major,
                version_minor: info.version_minor,
                version_patch: info.version_patch,
                cccl_version: info.cccl_version,
                cuda_context: info.cuda_context,
                device_ordinal: info.device_ordinal,
                reserved0: 0,
                initial_pool_size_bytes: info.initial_pool_size_bytes,
                maximum_pool_size_bytes: info.maximum_pool_size_bytes,
                current_pool_size_bytes: info.current_pool_size_bytes,
                allocation_calls: info.allocation_calls,
                deallocation_calls: info.deallocation_calls,
                allocation_failures: info.allocation_failures,
                git_commit,
                license,
                reserved: [0; 4],
            };
            Ok(())
        }
        #[cfg(not(feature = "rmm"))]
        {
            let _ = resource;
            Err(Error::Unsupported(
                "native RMM resources require the rmm feature".into(),
            ))
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_get_info_v1(
    resource: *const CMemoryResource,
    output: *mut CMemoryResourceInfoV1,
    error: *mut CError,
) -> u32 {
    if ffi_control_alias(resource, output.cast_const())
        || ffi_error_aliases(error, resource)
        || ffi_error_aliases(error, output.cast_const())
    {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        validate_resource_info(output)?;
        *output = memory_resource_info_value(resource_ref(resource)?.resource.info()?);
        Ok(())
    })
}

pub(in crate::ffi) fn memory_resource_info_value(
    info: MemoryResourceInfo,
) -> CMemoryResourceInfoV1 {
    CMemoryResourceInfoV1 {
        abi_size: std::mem::size_of::<CMemoryResourceInfoV1>() as u32,
        flags: 0,
        kind: info.kind as u32,
        residency: c_residency(info.residency),
        cuda_context: info.cuda_context,
        device_ordinal: info.device_ordinal,
        closed: u32::from(info.closed),
        creator_pid: info.creator_pid,
        guaranteed_alignment_bytes: info.guaranteed_alignment_bytes,
        hard_capacity_bytes: info.hard_capacity_bytes,
        record_capacity: info.record_capacity,
        allocation_requests: info.allocation_requests,
        successful_allocations: info.successful_allocations,
        allocation_failures: info.allocation_failures,
        requested_bytes: info.requested_bytes,
        current_bytes: info.current_bytes,
        peak_bytes: info.peak_bytes,
        largest_request_bytes: info.largest_request_bytes,
        free_requests: info.free_requests,
        successful_frees: info.successful_frees,
        free_failures: info.free_failures,
        freed_bytes: info.freed_bytes,
        capacity_failures: info.capacity_failures,
        tracker_failures: info.tracker_failures,
        invalid_free_count: info.invalid_free_count,
        pending_free_count: info.pending_free_count,
        live_allocation_count: info.live_allocation_count,
        requested_byte_accounting_is_exact: 1,
        reserved0: 0,
        reserved: [0; 4],
    }
}

/// The C `*_known` flag and value of an optional resource snapshot; an
/// absent snapshot is all zeros.
#[allow(dead_code)] // used only by feature-gated codec leaves
pub(in crate::ffi) fn optional_memory_resource_info(
    info: Option<MemoryResourceInfo>,
) -> (u32, CMemoryResourceInfoV1) {
    match info {
        Some(info) => (1, memory_resource_info_value(info)),
        None => (0, unsafe { std::mem::zeroed() }),
    }
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_close_v1(
    resource: *mut *mut CMemoryResource,
    error: *mut CError,
) -> u32 {
    if owner_slot_aliases_error(resource, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let slot = resource
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("memory resource slot is null".into()))?;
        if slot.is_null() {
            return Ok(());
        }
        let mut owner = Box::from_raw(*slot);
        match owner.resource.close() {
            Ok(()) => {
                *slot = ptr::null_mut();
                Ok(())
            }
            Err(error) => {
                *slot = Box::into_raw(owner);
                Err(error)
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_memory_resource_release(resource: *mut CMemoryResource) {
    release_boxed(resource);
}
