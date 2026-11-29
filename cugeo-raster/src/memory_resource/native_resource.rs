// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::memory::Residency;
use crate::{Error, Result};
#[cfg(feature = "cuda")]
use std::ffi::c_int;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

use super::{MemoryResourceInfo, MemoryResourceKind, MemoryResourceOptions};

#[cfg(feature = "nvjpeg2k")]
#[repr(C)]
pub(crate) struct NativeBudget {
    pub(crate) owner: *mut c_void,
    pub(crate) reserve: unsafe extern "C" fn(*mut c_void, usize) -> c_int,
    pub(crate) release: unsafe extern "C" fn(*mut c_void, usize),
    pub(crate) retain_owner: unsafe extern "C" fn(*const c_void),
    pub(crate) release_owner: unsafe extern "C" fn(*const c_void),
}

#[cfg(feature = "nvjpeg2k")]
extern "C" {
    pub(super) fn cugeo_raster_memory_resource_admit_impl(
        resource: *mut c_void,
        budget: *const NativeBudget,
        controls: usize,
    ) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct NativeMemoryResourceStats {
    kind: u32,
    residency: u32,
    cuda_context: usize,
    device_ordinal: i32,
    closed: u32,
    creator_pid: u64,
    guaranteed_alignment_bytes: u64,
    hard_capacity_bytes: u64,
    record_capacity: u64,
    allocation_requests: u64,
    successful_allocations: u64,
    allocation_failures: u64,
    requested_bytes: u64,
    current_bytes: u64,
    peak_bytes: u64,
    largest_request_bytes: u64,
    free_requests: u64,
    successful_frees: u64,
    free_failures: u64,
    freed_bytes: u64,
    capacity_failures: u64,
    tracker_failures: u64,
    invalid_free_count: u64,
    pending_free_count: u64,
    live_allocation_count: u64,
}

impl TryFrom<NativeMemoryResourceStats> for MemoryResourceInfo {
    type Error = Error;

    fn try_from(value: NativeMemoryResourceStats) -> Result<Self> {
        let kind = match value.kind {
            1 => MemoryResourceKind::Preallocated,
            2 => MemoryResourceKind::CudaAsyncPool,
            3 => MemoryResourceKind::Callback,
            other => {
                return Err(Error::Internal(format!(
                    "native memory resource reported unknown kind {other}"
                )))
            }
        };
        let residency = match value.residency {
            2 => Residency::PinnedHost,
            3 => Residency::CudaDevice,
            other => {
                return Err(Error::Internal(format!(
                    "native memory resource reported unknown residency {other}"
                )))
            }
        };
        Ok(Self {
            kind,
            residency,
            cuda_context: value.cuda_context,
            device_ordinal: value.device_ordinal,
            creator_pid: value.creator_pid,
            guaranteed_alignment_bytes: value.guaranteed_alignment_bytes,
            hard_capacity_bytes: value.hard_capacity_bytes,
            record_capacity: value.record_capacity,
            allocation_requests: value.allocation_requests,
            successful_allocations: value.successful_allocations,
            allocation_failures: value.allocation_failures,
            requested_bytes: value.requested_bytes,
            current_bytes: value.current_bytes,
            peak_bytes: value.peak_bytes,
            largest_request_bytes: value.largest_request_bytes,
            free_requests: value.free_requests,
            successful_frees: value.successful_frees,
            free_failures: value.free_failures,
            freed_bytes: value.freed_bytes,
            capacity_failures: value.capacity_failures,
            tracker_failures: value.tracker_failures,
            invalid_free_count: value.invalid_free_count,
            pending_free_count: value.pending_free_count,
            live_allocation_count: value.live_allocation_count,
            closed: value.closed != 0,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NativeOptions {
    kind: u32,
    residency: u32,
    cuda_context: usize,
    device_ordinal: i32,
    reserved0: u32,
    guaranteed_alignment_bytes: usize,
    hard_capacity_bytes: usize,
    record_capacity: usize,
}

impl From<MemoryResourceOptions> for NativeOptions {
    fn from(value: MemoryResourceOptions) -> Self {
        Self {
            kind: value.kind as u32,
            residency: match value.residency {
                Residency::PinnedHost => 2,
                Residency::CudaDevice => 3,
                Residency::Host => 1,
            },
            cuda_context: value.cuda_context,
            device_ordinal: value.device_ordinal,
            reserved0: 0,
            guaranteed_alignment_bytes: value.guaranteed_alignment,
            hard_capacity_bytes: value.hard_capacity_bytes,
            record_capacity: value.record_capacity,
        }
    }
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NativeCallbacks {
    pub(super) owner: *mut c_void,
    pub(super) retain: unsafe extern "C" fn(*mut c_void),
    pub(super) release: unsafe extern "C" fn(*mut c_void),
    pub(super) allocate: unsafe extern "C" fn(
        *mut c_void,
        usize,
        i32,
        u32,
        usize,
        usize,
        usize,
        *mut *mut c_void,
    ) -> u32,
    pub(super) free:
        unsafe extern "C" fn(*mut c_void, usize, i32, u32, *mut c_void, usize, usize, usize) -> u32,
}

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NativePreallocated {
    pub(super) data: *mut c_void,
    pub(super) extent_bytes: usize,
    pub(super) allocation_alignment: usize,
    pub(super) owner: *mut c_void,
    pub(super) retain: unsafe extern "C" fn(*mut c_void),
    pub(super) release: unsafe extern "C" fn(*mut c_void),
}

#[cfg(feature = "rmm")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NativeRmmOptions {
    pub(super) cuda_context: usize,
    pub(super) device_ordinal: i32,
    pub(super) reserved0: u32,
    pub(super) initial_pool_size_bytes: usize,
    pub(super) maximum_pool_size_bytes: usize,
}

#[cfg(feature = "rmm")]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NativeRmmInfo {
    pub(super) version_major: u32,
    pub(super) version_minor: u32,
    pub(super) version_patch: u32,
    pub(super) cccl_version: u32,
    pub(super) cuda_context: usize,
    pub(super) device_ordinal: i32,
    reserved0: u32,
    pub(super) initial_pool_size_bytes: u64,
    pub(super) maximum_pool_size_bytes: u64,
    pub(super) current_pool_size_bytes: u64,
    pub(super) allocation_calls: u64,
    pub(super) deallocation_calls: u64,
    pub(super) allocation_failures: u64,
    pub(super) git_commit: [u8; 41],
    license: [u8; 16],
}

#[cfg(feature = "rmm")]
impl Default for NativeRmmInfo {
    fn default() -> Self {
        Self {
            version_major: 0,
            version_minor: 0,
            version_patch: 0,
            cccl_version: 0,
            cuda_context: 0,
            device_ordinal: 0,
            reserved0: 0,
            initial_pool_size_bytes: 0,
            maximum_pool_size_bytes: 0,
            current_pool_size_bytes: 0,
            allocation_calls: 0,
            deallocation_calls: 0,
            allocation_failures: 0,
            git_commit: [0; 41],
            license: [0; 16],
        }
    }
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
extern "C" {
    pub(super) fn cugeo_raster_memory_resource_check_process_impl(resource: *mut c_void) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_create_cuda_async_pool_impl(
        options: *const NativeOptions,
        output: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_create_preallocated_impl(
        options: *const NativeOptions,
        memory: *const NativePreallocated,
        output: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_create_callbacks_impl(
        options: *const NativeOptions,
        callbacks: *const NativeCallbacks,
        output: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_control_bytes_impl(
        record_capacity: usize,
        output: *mut usize,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_get_info_impl(
        resource: *mut c_void,
        output: *mut NativeMemoryResourceStats,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_close_impl(resource: *mut c_void) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_release_impl(resource: *mut c_void);
    pub(super) fn cugeo_raster_memory_resource_allocate_impl(
        resource: *mut c_void,
        bytes: usize,
        alignment: usize,
        stream: usize,
        output: *mut *mut c_void,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_free_impl(
        resource: *mut c_void,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
        stream: usize,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_retire_impl(
        resource: *mut c_void,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
        stream: usize,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_validate_active_span_impl(
        resource: *mut c_void,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_preallocated_extent_impl(
        resource: *mut c_void,
        output: *mut usize,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_host_waits_impl(
        resource: *mut c_void,
        output: *mut u64,
    ) -> c_int;
    pub(super) fn cugeo_raster_memory_resource_order_allocation_impl(
        resource: *mut c_void,
        pointer: *mut c_void,
        stream: usize,
    ) -> c_int;
}

#[cfg(feature = "rmm")]
extern "C" {
    pub(super) fn cugeo_raster_rmm_adapter_create_impl(
        options: *const NativeRmmOptions,
        output: *mut *mut c_void,
    ) -> u32;
    pub(super) fn cugeo_raster_rmm_adapter_retain_impl(owner: *mut c_void);
    pub(super) fn cugeo_raster_rmm_adapter_release_impl(owner: *mut c_void);
    pub(super) fn cugeo_raster_rmm_adapter_allocate_impl(
        owner: *mut c_void,
        context: usize,
        device: i32,
        residency: u32,
        bytes: usize,
        alignment: usize,
        stream: usize,
        output: *mut *mut c_void,
    ) -> u32;
    pub(super) fn cugeo_raster_rmm_adapter_free_impl(
        owner: *mut c_void,
        context: usize,
        device: i32,
        residency: u32,
        pointer: *mut c_void,
        bytes: usize,
        alignment: usize,
        stream: usize,
    ) -> u32;
    pub(super) fn cugeo_raster_rmm_adapter_info_impl(
        owner: *mut c_void,
        output: *mut NativeRmmInfo,
    ) -> u32;
}
