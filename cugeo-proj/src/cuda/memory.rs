// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Device memory resources and the allocations taken from them.
//!
//! Every device allocation the Rust core makes is a [`DeviceAllocation`] from
//! a [`DeviceResource`], which is either a caller resource
//! (`cugeo_proj_device_resource`) or the built-in `cudaMalloc` allocator. The
//! allocation functions themselves live in
//! `kernels/cuda/resources/device_memory.cu`, which the CUDA translation units
//! share.

use super::runtime::invoke;
use crate::Result;
use std::ffi::{c_char, c_int, c_void};

unsafe extern "C" {
    fn cugeo_proj_device_resource_control_bytes() -> usize;
    fn cugeo_proj_device_resource_create_impl(
        options: *const c_void,
        out: *mut *mut c_void,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_device_resource_retain(resource: *mut c_void) -> *mut c_void;
    fn cugeo_proj_device_resource_drop(resource: *mut c_void);
    fn cugeo_proj_device_resource_admit(
        resource: *const c_void,
        context: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_device_resource_identity(resource: *const c_void) -> u64;
    fn cugeo_proj_device_allocate(
        resource: *const c_void,
        bytes: usize,
        out: *mut *mut c_void,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_device_deallocate(resource: *const c_void, pointer: *mut c_void, bytes: usize);
    fn cugeo_proj_device_upload(
        resource: *const c_void,
        host: *const c_void,
        bytes: usize,
        out: *mut *mut c_void,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_proj_device_zero(
        resource: *const c_void,
        device: *mut c_void,
        bytes: usize,
        message: *mut c_char,
        capacity: usize,
    ) -> c_int;
}

/// Validate `options` (a `cugeo_proj_device_resource_options`) and create a
/// resource holding one reference. Calls no callback.
pub(crate) unsafe fn create_resource(
    options: *const c_void,
    budget: &crate::proj::crs::preparation::Preparation,
) -> Result<*mut c_void> {
    budget.retain(cugeo_proj_device_resource_control_bytes())?;
    let mut resource = std::ptr::null_mut();
    invoke(|message, capacity| unsafe {
        cugeo_proj_device_resource_create_impl(options, &mut resource, message, capacity)
    })?;
    Ok(resource)
}

/// Drop one reference to a `cugeo_proj_device_resource`. NULL is ignored.
pub(crate) unsafe fn release_resource(resource: *mut c_void) {
    cugeo_proj_device_resource_drop(resource)
}

/// One reference to a device resource, or the built-in allocator.
pub(crate) struct DeviceResource(*mut c_void);

// The reference count is atomic, and resource callbacks are thread-safe by
// the public contract.
unsafe impl Send for DeviceResource {}
unsafe impl Sync for DeviceResource {}

impl DeviceResource {
    pub(crate) fn builtin() -> Self {
        Self(std::ptr::null_mut())
    }

    /// Take a reference to the caller's `resource`; NULL is the built-in
    /// allocator.
    pub(crate) unsafe fn retain(resource: *mut c_void) -> Self {
        Self(cugeo_proj_device_resource_retain(resource))
    }

    /// Unique for the life of the process; 0 for the built-in allocator.
    pub(crate) fn identity(&self) -> u64 {
        unsafe { cugeo_proj_device_resource_identity(self.0) }
    }

    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.0
    }

    /// Fail unless the resource belongs to `context` and its stream is not
    /// capturing. The built-in allocator is always admitted.
    pub(crate) fn admit(&self, context: usize) -> Result<()> {
        invoke(|message, capacity| unsafe {
            cugeo_proj_device_resource_admit(self.0, context, message, capacity)
        })
    }

    /// `bytes` of device memory; zero bytes yields a null allocation.
    pub(crate) fn allocate(&self, bytes: usize) -> Result<DeviceAllocation> {
        let mut pointer = std::ptr::null_mut();
        invoke(|message, capacity| unsafe {
            cugeo_proj_device_allocate(self.0, bytes, &mut pointer, message, capacity)
        })?;
        Ok(DeviceAllocation {
            pointer,
            bytes,
            resource: self.clone(),
        })
    }

    /// A device copy of `host`, complete when this returns.
    pub(crate) fn upload(&self, host: &[u8]) -> Result<DeviceAllocation> {
        let mut pointer = std::ptr::null_mut();
        invoke(|message, capacity| unsafe {
            cugeo_proj_device_upload(
                self.0,
                host.as_ptr().cast(),
                host.len(),
                &mut pointer,
                message,
                capacity,
            )
        })?;
        Ok(DeviceAllocation {
            pointer,
            bytes: host.len(),
            resource: self.clone(),
        })
    }
}

impl Clone for DeviceResource {
    fn clone(&self) -> Self {
        unsafe { Self::retain(self.0) }
    }
}

impl Drop for DeviceResource {
    fn drop(&mut self) {
        unsafe { cugeo_proj_device_resource_drop(self.0) }
    }
}

/// Device memory returned to its resource on drop. The owner drops it only
/// after the work that reads it completed.
pub(crate) struct DeviceAllocation {
    pointer: *mut c_void,
    bytes: usize,
    resource: DeviceResource,
}

unsafe impl Send for DeviceAllocation {}
unsafe impl Sync for DeviceAllocation {}

impl DeviceAllocation {
    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.pointer
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Zero `bytes` from `offset`, complete when this returns.
    pub(crate) fn zero(&self, offset: usize, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let device = self.pointer.cast::<u8>().wrapping_add(offset).cast();
        invoke(|message, capacity| unsafe {
            cugeo_proj_device_zero(self.resource.0, device, bytes, message, capacity)
        })
    }
}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        unsafe { cugeo_proj_device_deallocate(self.resource.0, self.pointer, self.bytes) }
    }
}
