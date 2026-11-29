// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned CUDA completion event with retryable close and fail-stop drop.

use super::context::{activate_context, require_context};
use super::runtime::check;
use crate::Error;
use crate::Result;
use std::ffi::{c_int, c_void};
use std::ptr;

extern "C" {
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> c_int;
    fn cugeo_raster_cuda_event_query(event: *mut c_void, complete: *mut c_int) -> c_int;
    fn cugeo_raster_cuda_event_wait(event: *mut c_void) -> c_int;
    fn cugeo_raster_cuda_event_close(event: *mut c_void) -> c_int;
}

const CUDA_EVENT_DISABLE_TIMING: u32 = 2;

pub(crate) struct CudaEvent {
    pointer: *mut c_void,
    context: usize,
    host_waits: usize,
    owned: bool,
}

impl CudaEvent {
    /// Create an unrecorded completion event in the current stored context.
    pub(crate) fn create(context: usize, operation: &str) -> Result<Self> {
        require_context(context)?;
        let mut pointer = ptr::null_mut();
        let status = unsafe { cudaEventCreateWithFlags(&mut pointer, CUDA_EVENT_DISABLE_TIMING) };
        if status != 0 {
            if !pointer.is_null() && unsafe { cudaEventDestroy(pointer) } != 0 {
                std::process::abort();
            }
            check(status, operation)?;
        }
        if pointer.is_null() {
            return Err(Error::Internal(format!(
                "{operation} returned a null CUDA event"
            )));
        }
        Ok(Self {
            pointer,
            context,
            host_waits: 0,
            owned: true,
        })
    }

    pub(crate) fn new(pointer: *mut c_void, context: usize) -> Self {
        super::require_submission_postcondition_or_abort(!pointer.is_null());
        Self {
            pointer,
            context,
            host_waits: 0,
            owned: true,
        }
    }

    pub(crate) fn borrowed(pointer: *mut c_void, context: usize) -> Self {
        Self {
            pointer,
            context,
            host_waits: 0,
            owned: false,
        }
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.pointer
    }

    pub(crate) const fn host_waits(&self) -> usize {
        self.host_waits
    }

    pub(crate) const fn context(&self) -> usize {
        self.context
    }

    pub(crate) const fn is_closed(&self) -> bool {
        self.pointer.is_null()
    }

    pub(crate) fn record(&mut self, stream: usize, operation: &str) -> Result<()> {
        require_context(self.context)?;
        check(
            unsafe { cudaEventRecord(self.pointer, stream as *mut c_void) },
            operation,
        )
    }

    pub(crate) fn wait_on_stream(&self, stream: usize, operation: &str) -> Result<()> {
        super::require_stream(self.context, stream)?;
        self.order_on(stream, operation)
    }

    pub(crate) fn order_on(&self, stream: usize, operation: &str) -> Result<()> {
        require_context(self.context)?;
        check(
            unsafe { cudaStreamWaitEvent(stream as *mut c_void, self.pointer, 0) },
            operation,
        )
    }

    pub(crate) fn query(&self, operation: &str) -> Result<bool> {
        require_context(self.context)?;
        let mut complete = 0;
        check(
            unsafe { cugeo_raster_cuda_event_query(self.pointer, &mut complete) },
            operation,
        )?;
        Ok(complete != 0)
    }

    pub(crate) fn wait(&mut self, operation: &str) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        require_context(self.context)?;
        self.host_waits += 1;
        check(
            unsafe { cugeo_raster_cuda_event_wait(self.pointer) },
            operation,
        )
    }

    pub(crate) fn wait_readonly(&self, operation: &str) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        require_context(self.context)?;
        check(
            unsafe { cugeo_raster_cuda_event_wait(self.pointer) },
            operation,
        )
    }

    /// Destroy only after a successful nonblocking completion observation.
    /// Pending events remain owned; a failed destroy retains the pointer for retry.
    pub(crate) fn try_close_completed_current(
        &mut self,
        query_operation: &str,
        close_operation: &str,
    ) -> Result<bool> {
        if self.pointer.is_null() {
            return Ok(true);
        }
        if !self.query(query_operation)? {
            return Ok(false);
        }
        if self.owned {
            check(unsafe { cudaEventDestroy(self.pointer) }, close_operation)?;
        }
        self.pointer = ptr::null_mut();
        Ok(true)
    }

    /// Drain and destroy the event while its stored context is current. The
    /// pointer is cleared only after destruction succeeds so close is retryable.
    pub(crate) fn close_current(
        &mut self,
        wait_operation: &str,
        close_operation: &str,
    ) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        self.wait(wait_operation)?;
        self.host_waits += 1;
        if self.owned {
            check(
                unsafe { cugeo_raster_cuda_event_close(self.pointer) },
                close_operation,
            )?;
        }
        self.pointer = ptr::null_mut();
        Ok(())
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if self.pointer.is_null() {
            return;
        }
        let Ok(guard) = activate_context(self.context) else {
            std::process::abort();
        };
        if self
            .close_current("wait for CUDA operation", "destroy CUDA completion event")
            .is_err()
            || guard.restore().is_err()
        {
            std::process::abort();
        }
    }
}
