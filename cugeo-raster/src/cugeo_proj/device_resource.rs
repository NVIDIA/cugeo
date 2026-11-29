// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::proj_abi::{self, DeviceResourceOptions};
use crate::{Error, MemoryResource, Result};
use std::ffi::c_void;
use std::ptr;

pub(crate) struct ProjDeviceResource(*mut c_void);

unsafe extern "C" fn allocate(
    owner: *mut c_void,
    bytes: usize,
    alignment: usize,
    stream: usize,
    output: *mut *mut c_void,
) -> u32 {
    *output = ptr::null_mut();
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (*owner.cast::<MemoryResource>()).allocate(bytes, alignment, stream)
    })) {
        Ok(Ok(pointer)) => {
            *output = pointer;
            0
        }
        Ok(Err(Error::ResourceLimit(_))) => 12,
        _ => 7,
    }
}

unsafe extern "C" fn deallocate(
    owner: *mut c_void,
    pointer: *mut c_void,
    bytes: usize,
    alignment: usize,
    stream: usize,
) {
    if !matches!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (*owner.cast::<MemoryResource>()).free(pointer, bytes, alignment, stream)
        })),
        Ok(Ok(()))
    ) {
        std::process::abort();
    }
}

unsafe extern "C" fn release(owner: *mut c_void) {
    drop(Box::from_raw(owner.cast::<MemoryResource>()));
}

impl ProjDeviceResource {
    pub(crate) fn new(
        resource: &MemoryResource,
        context: usize,
        stream: usize,
        capacity: usize,
        facts: &mut proj_abi::ProjPreparationInfo,
        operation: &str,
    ) -> Result<Self> {
        let owner = Box::into_raw(Box::new(resource.clone()));
        let options = DeviceResourceOptions {
            abi_size: std::mem::size_of::<DeviceResourceOptions>() as u32,
            reserved: 0,
            owner: owner.cast(),
            allocate,
            deallocate,
            release,
            cuda_context: context,
            stream,
        };
        let mut pointer = ptr::null_mut();
        let mut error = proj_abi::error_record();
        let code = unsafe {
            proj_abi::cugeo_proj_device_resource_create(
                &options,
                capacity,
                0,
                facts,
                &mut pointer,
                &mut error,
            )
        };
        if code != 0 {
            unsafe {
                drop(Box::from_raw(owner));
            }
            proj_abi::check(code, &error, operation)?;
        }
        if pointer.is_null() {
            std::process::abort();
        }
        Ok(Self(pointer))
    }

    pub(crate) fn pointer(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for ProjDeviceResource {
    fn drop(&mut self) {
        unsafe {
            proj_abi::cugeo_proj_device_resource_release(self.0);
        }
    }
}
