// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};
use std::ffi::{c_char, c_int, c_void};

unsafe extern "C" {
    fn cugeo_proj_cuda_event_create(
        out: *mut *mut c_void,
        message: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_event_destroy(event: *mut c_void);
    fn cugeo_proj_cuda_event_query(
        event: *mut c_void,
        complete: *mut c_int,
        message: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_event_wait(event: *mut c_void, message: *mut c_char, cap: usize) -> c_int;
    fn cugeo_proj_cuda_event_record(
        event: *mut c_void,
        stream: usize,
        message: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_stream_query(
        stream: usize,
        complete: *mut c_int,
        message: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_proj_cuda_stream_wait(stream: usize, message: *mut c_char, cap: usize) -> c_int;
}

pub(crate) fn invoke(f: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<()> {
    let mut message = [0 as c_char; 512];
    let result = f(message.as_mut_ptr(), message.len());
    classify(result, &message)
}

/// The error of a native helper's `cugeo_proj_native_status` (see
/// kernels/cuda/common/native_status.cuh), carrying its NUL-terminated
/// message.
pub(crate) fn classify(result: c_int, message: &[c_char]) -> Result<()> {
    if result == 0 {
        return Ok(());
    }
    let length = message
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(message.len());
    let bytes: Vec<u8> = message[..length]
        .iter()
        .map(|&c| u8::from_ne_bytes(c.to_ne_bytes()))
        .collect();
    let detail = String::from_utf8_lossy(&bytes).into_owned();
    Err(match result {
        2 => Error::CudaUnavailable(detail),
        3 => Error::OutOfMemory(detail),
        4 => Error::Capture(detail),
        5 => Error::InvalidArgument(detail),
        _ => Error::Cuda(detail),
    })
}

pub(crate) fn event_create() -> Result<*mut c_void> {
    let mut event = std::ptr::null_mut();
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_event_create(&mut event, message, capacity)
    })?;
    Ok(event)
}

pub(crate) fn event_destroy(event: *mut c_void) {
    unsafe { cugeo_proj_cuda_event_destroy(event) }
}

pub(crate) fn event_query(event: *mut c_void) -> Result<bool> {
    let mut complete = 0;
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_event_query(event, &mut complete, message, capacity)
    })?;
    Ok(complete != 0)
}

pub(crate) fn event_wait(event: *mut c_void) -> Result<()> {
    invoke(|message, capacity| unsafe { cugeo_proj_cuda_event_wait(event, message, capacity) })
}

pub(crate) fn event_record(event: *mut c_void, stream: usize) -> Result<()> {
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_event_record(event, stream, message, capacity)
    })
}

pub(crate) fn stream_query(stream: usize) -> Result<bool> {
    let mut complete = 0;
    invoke(|message, capacity| unsafe {
        cugeo_proj_cuda_stream_query(stream, &mut complete, message, capacity)
    })?;
    Ok(complete != 0)
}

pub(crate) fn stream_wait(stream: usize) -> Result<()> {
    invoke(|message, capacity| unsafe { cugeo_proj_cuda_stream_wait(stream, message, capacity) })
}

#[cfg(test)]
mod classify_tests {
    use super::*;

    fn message(text: &str) -> Vec<c_char> {
        text.bytes().map(|byte| byte as c_char).chain([0]).collect()
    }

    #[test]
    fn only_the_exhaustion_status_classifies_as_out_of_memory() {
        let text = message("out of memory");
        assert_eq!(classify(0, &text), Ok(()));
        assert_eq!(
            classify(3, &text),
            Err(Error::OutOfMemory("out of memory".into()))
        );
        for status in [1, 6, 7, 700, 701, -1] {
            assert_eq!(
                classify(status, &text),
                Err(Error::Cuda("out of memory".into())),
                "native status {status} with an exhaustion message"
            );
        }
        assert!(matches!(classify(2, &text), Err(Error::CudaUnavailable(_))));
        assert!(matches!(classify(4, &text), Err(Error::Capture(_))));
        assert!(matches!(classify(5, &text), Err(Error::InvalidArgument(_))));
    }
}
