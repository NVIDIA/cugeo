// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable execution identity for owners that submit or drain across host threads.

use super::{activate_context, check, require_stream, synchronize};
use crate::Result;
use std::ffi::{c_int, c_void};
use std::ptr;

extern "C" {
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
}

pub(crate) struct StreamBinding {
    pub(crate) context: usize,
    pub(crate) selected: usize,
    pub(crate) execution: usize,
    bridges: Option<[super::CudaEvent; 2]>,
}

impl StreamBinding {
    #[cfg(test)]
    pub(crate) fn without_driver(stream: usize) -> Self {
        Self {
            context: 0,
            selected: stream,
            execution: stream,
            bridges: None,
        }
    }

    pub(crate) fn new(context: usize, selected: usize) -> Result<Self> {
        require_stream(context, selected)?;
        let execution = if selected <= 2 {
            let mut stream = ptr::null_mut();
            let status = unsafe { cudaStreamCreateWithFlags(&mut stream, 1) };
            if status != 0 {
                if !stream.is_null() && unsafe { cudaStreamDestroy(stream) } != 0 {
                    std::process::abort();
                }
                super::check_raw(status, "create default-stream bridge")?;
            }
            super::require_submission_postcondition_or_abort(!stream.is_null());
            stream as usize
        } else {
            selected
        };
        Ok(Self {
            context,
            selected,
            execution,
            bridges: None,
        })
    }

    /// Reserve bridges for a caller that serializes submissions and cannot
    /// allocate events in enqueue. Other callers retain per-submission events.
    pub(crate) fn reserve_bridges(&mut self) -> Result<()> {
        self.bridges = if self.selected != self.execution {
            Some([
                super::CudaEvent::create(self.context, "prepare incoming stream bridge")?,
                super::CudaEvent::create(self.context, "prepare outgoing stream bridge")?,
            ])
        } else {
            None
        };
        Ok(())
    }

    pub(crate) fn selected(&self) -> usize {
        self.selected
    }
    pub(crate) fn raw(&self) -> usize {
        self.execution
    }

    /// Capture this submitting thread's dependencies and publish back before
    /// return. Cleanup uses `raw`, never another thread's PTDS token.
    pub(crate) fn submission(&self) -> Result<StreamSubmission<'_>> {
        require_stream(self.context, self.selected)?;
        order(
            self.selected,
            self.execution,
            self.bridges.as_ref().map(|b| b[0].raw()),
        )?;
        Ok(StreamSubmission {
            binding: self,
            armed: true,
        })
    }
}

impl Drop for StreamBinding {
    fn drop(&mut self) {
        if self.selected != self.execution {
            let Ok(guard) = activate_context(self.context) else {
                std::process::abort()
            };
            if unsafe { cudaStreamDestroy(self.execution as *mut c_void) } != 0
                || guard.restore().is_err()
            {
                std::process::abort();
            }
        }
    }
}

pub(crate) struct StreamSubmission<'a> {
    binding: &'a StreamBinding,
    armed: bool,
}

impl StreamSubmission<'_> {
    /// The caller retains the submitted chain on failure and drains it during
    /// explicit close. This completes publication without synchronizing here.
    pub(crate) fn finish_retained(mut self) -> Result<()> {
        let result = order(
            self.binding.execution,
            self.binding.selected,
            self.binding.bridges.as_ref().map(|b| b[1].raw()),
        );
        self.armed = false;
        result
    }
    pub(crate) fn finish(mut self) -> Result<()> {
        order(
            self.binding.execution,
            self.binding.selected,
            self.binding.bridges.as_ref().map(|b| b[1].raw()),
        )?;
        self.armed = false;
        Ok(())
    }
}

impl Drop for StreamSubmission<'_> {
    fn drop(&mut self) {
        if self.armed && unsafe { synchronize(self.binding.execution as *mut c_void) } != 0 {
            std::process::abort();
        }
    }
}

fn order(producer: usize, consumer: usize, event: Option<*mut c_void>) -> Result<()> {
    if producer == consumer {
        return Ok(());
    }
    let owned = event.is_none();
    let event = if let Some(event) = event {
        event
    } else {
        let mut event = ptr::null_mut();
        let status = unsafe { cudaEventCreateWithFlags(&mut event, 2) };
        if status != 0 {
            if !event.is_null() && unsafe { cudaEventDestroy(event) } != 0 {
                std::process::abort();
            }
            check(status, "create stream bridge event")?;
        }
        event
    };
    super::require_submission_postcondition_or_abort(!event.is_null());
    let result = check(
        unsafe { cudaEventRecord(event, producer as *mut c_void) },
        "record stream bridge dependency",
    )
    .and_then(|()| {
        check(
            unsafe { cudaStreamWaitEvent(consumer as *mut c_void, event, 0) },
            "join stream bridge dependency",
        )
    });
    if owned && unsafe { cudaEventDestroy(event) } != 0 {
        std::process::abort();
    }
    result
}
