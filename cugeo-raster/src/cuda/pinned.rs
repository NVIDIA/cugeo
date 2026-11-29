// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{activate_context, check_raw, StreamBinding};
use crate::memory::Residency;
use crate::{MemoryResource, MemoryResourceKind, MemoryResourceOptions, Result};
use std::ffi::c_void;

extern "C" {
    fn cudaHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: u32) -> i32;
    fn cudaFreeHost(pointer: *mut c_void) -> i32;
}

/// Page-locked backing borrowed only until the owning operation drains. The
/// captured context must remain live through drop; drop restores the caller's
/// context. Admission of payload and control bytes belongs to the operation.
pub(crate) struct PinnedBacking {
    pointer: *mut c_void,
    context: usize,
}

impl PinnedBacking {
    pub(crate) fn new(context: usize, bytes: usize) -> Result<Self> {
        let guard = activate_context(context)?;
        let mut owner = Self {
            pointer: std::ptr::null_mut(),
            context,
        };
        if bytes != 0 {
            check_raw(
                unsafe { cudaHostAlloc(&mut owner.pointer, bytes, 0) },
                "allocate pinned backing",
            )?;
        }
        guard.restore()?;
        Ok(owner)
    }

    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.pointer
    }
}

impl Drop for PinnedBacking {
    fn drop(&mut self) {
        if self.pointer.is_null() {
            return;
        }
        let Ok(guard) = activate_context(self.context) else {
            std::process::abort();
        };
        if unsafe { cudaFreeHost(self.pointer) } != 0 || guard.restore().is_err() {
            std::process::abort();
        }
    }
}

/// Execution-scoped mapped host allocation. The operation completes every
/// device use before drop. Readiness and retirement wait only on the owned
/// nonblocking administrative stream; the borrowed context outlives this owner.
pub(crate) struct PinnedPoolBacking {
    pointer: *mut c_void,
    bytes: usize,
    resource: MemoryResource,
    binding: StreamBinding,
}

impl PinnedPoolBacking {
    pub(crate) fn new(context: usize, device: i32, bytes: usize) -> Result<Self> {
        let guard = activate_context(context)?;
        // Only raw allocation/retirement uses the bridge. No submission joins
        // the default stream or the operation's possibly held producer stream.
        let binding = StreamBinding::new(context, 0)?;
        let options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::CudaAsyncPool,
                Residency::PinnedHost,
                context,
                device,
                256,
                bytes,
                1,
            )?
        };
        let resource = MemoryResource::cuda_async_pool(options)?;
        let pointer = resource.allocate(bytes, 256, binding.raw())?;
        let owner = Self {
            pointer,
            bytes,
            resource,
            binding,
        };
        guard.restore()?;
        Ok(owner)
    }

    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.pointer
    }
}

impl Drop for PinnedPoolBacking {
    fn drop(&mut self) {
        let Ok(guard) = activate_context(self.binding.context) else {
            std::process::abort();
        };
        if unsafe {
            self.resource
                .retire(self.pointer, self.bytes, 256, self.binding.raw())
        }
        .and_then(|()| self.resource.close())
        .is_err()
            || guard.restore().is_err()
        {
            std::process::abort();
        }
    }
}
