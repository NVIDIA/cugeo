// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CUDA runtime status translation and stream synchronization shared by CUDA
//! operations.

use crate::{Error, Result};
use std::ffi::{c_char, c_int, c_void, CStr};

extern "C" {
    fn cugeo_raster_cuda_error_string(code: c_int) -> *const c_char;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
}

/// Block the calling host thread until all work queued on `stream` completes
/// and return the raw CUDA runtime status.
///
/// # Safety
///
/// `stream` is a CUDA default-stream sentinel or a live stream of the current
/// context.
pub(crate) unsafe fn synchronize(stream: *mut c_void) -> c_int {
    unsafe { cudaStreamSynchronize(stream) }
}

/// `Ok` for CUDA runtime status 0, otherwise `Error::Cuda("{operation}: {message}")`
/// where `message` is the runtime's text for `code`, or `CUDA runtime code {code}`
/// when it has none.
pub(crate) fn check(code: c_int, operation: &str) -> Result<()> {
    check_described(code, operation, "CUDA runtime code")
}

/// [`check`] whose text for a code the runtime cannot name is `{unnamed} {code}`.
pub(crate) fn check_described(code: c_int, operation: &str, unnamed: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe {
        let pointer = cugeo_raster_cuda_error_string(code);
        if pointer.is_null() {
            format!("{unnamed} {code}")
        } else {
            CStr::from_ptr(pointer).to_string_lossy().into_owned()
        }
    };
    Err(Error::Cuda(format!("{operation}: {message}")))
}

pub(crate) fn check_raw(code: c_int, operation: &str) -> Result<()> {
    if code == 2 {
        return Err(Error::ResourceLimit(format!(
            "{operation}: CUDA runtime memory allocation failed"
        )));
    }
    check(code, operation)
}

extern "C" {
    #[cfg(feature = "orthorect")]
    fn cudaMemsetAsync(
        destination: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cudaMemcpyAsync(
        destination: *mut std::ffi::c_void,
        source: *const std::ffi::c_void,
        bytes: usize,
        kind: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
    fn cudaMemcpy2DAsync(
        destination: *mut c_void,
        destination_pitch: usize,
        source: *const c_void,
        source_pitch: usize,
        width: usize,
        height: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

#[cfg(feature = "orthorect")]
pub(crate) fn memset_async(
    destination: *mut c_void,
    value: c_int,
    bytes: usize,
    stream: usize,
    operation: &str,
) -> Result<()> {
    check(
        unsafe { cudaMemsetAsync(destination, value, bytes, stream as *mut c_void) },
        operation,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn cuda_copy_2d_async(
    destination: *mut c_void,
    destination_pitch: usize,
    source: *const c_void,
    source_pitch: usize,
    width: usize,
    height: usize,
    kind: c_int,
    stream: usize,
    operation: &str,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    check_described(
        unsafe {
            cudaMemcpy2DAsync(
                destination,
                destination_pitch,
                source,
                source_pitch,
                width,
                height,
                kind,
                stream as *mut c_void,
            )
        },
        operation,
        "CUDA status",
    )
}

pub(crate) fn cuda_copy_async(
    destination: *mut std::ffi::c_void,
    source: *const std::ffi::c_void,
    bytes: usize,
    kind: i32,
    stream: usize,
    operation: &str,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check_described(
        unsafe {
            cudaMemcpyAsync(
                destination,
                source,
                bytes,
                kind,
                stream as *mut std::ffi::c_void,
            )
        },
        operation,
        "CUDA status",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_status_numeral_does_not_claim_raw_allocation_exhaustion() {
        assert!(matches!(check(2, "opaque adapter"), Err(Error::Cuda(_))));
        assert!(matches!(
            check_raw(2, "CUDA allocation"),
            Err(Error::ResourceLimit(_))
        ));
    }
}
