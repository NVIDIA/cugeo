// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CUDA driver-context activation, validation, and restoration.

use crate::{Error, Result};
use std::ffi::{c_int, c_void};
use std::ptr;

extern "C" {
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
    fn cuPointerGetAttributes(
        count: u32,
        attributes: *mut u32,
        data: *mut *mut c_void,
        pointer: u64,
    ) -> c_int;
    fn cuPointerGetAttribute(data: *mut c_void, attribute: u32, pointer: u64) -> c_int;
    fn cuCtxGetDevice(device: *mut c_int) -> c_int;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int;
    fn cuMemGetAddressRange_v2(base: *mut u64, size: *mut usize, pointer: u64) -> c_int;
    fn cuStreamGetCtx(stream: *mut c_void, context: *mut *mut c_void) -> c_int;
}

pub(crate) unsafe fn current_context_raw(context: *mut *mut c_void) -> c_int {
    unsafe { cuCtxGetCurrent(context) }
}

/// The CUDA driver context current on the calling thread, as an opaque handle.
///
/// A driver failure or no current context is `Error::CudaUnavailable`.
pub(crate) fn current_context() -> Result<usize> {
    let mut context = ptr::null_mut();
    let result = unsafe { current_context_raw(&mut context) };
    if result != 0 {
        return Err(Error::CudaUnavailable(format!(
            "cuCtxGetCurrent failed with driver code {result}"
        )));
    }
    if context.is_null() {
        return Err(Error::CudaUnavailable(
            "no CUDA context is current on this thread".into(),
        ));
    }
    Ok(context as usize)
}

#[cfg(test)]
pub(crate) unsafe fn set_current_context_for_test(context: *mut c_void) -> c_int {
    unsafe { cuCtxSetCurrent(context) }
}

/// Temporarily make one stored CUDA context current. Normal code must call
/// [`ContextGuard::restore`]; drop is reserved for unwind/fail-closed cleanup.
pub(crate) struct ContextGuard {
    previous: *mut c_void,
    changed: bool,
}

impl Drop for ContextGuard {
    fn drop(&mut self) {
        if self.changed {
            if unsafe { set_current_context(self.previous, true) } != 0 {
                // Continuing an unwind or destructor under the wrong context
                // can release context-affine resources or borrowed buffers.
                std::process::abort();
            }
            self.changed = false;
        }
    }
}

impl ContextGuard {
    /// Explicitly restore the caller's context on a normal return path.
    pub(crate) fn restore(mut self) -> Result<()> {
        if !self.changed {
            return Ok(());
        }
        let result = unsafe { set_current_context(self.previous, true) };
        self.changed = false;
        if result != 0 {
            // Returning would expose the owner context as the caller's current
            // context. Other user code and destructors could then act on the
            // wrong context before this owner is retried, so restoration is a
            // fail-stop boundary even on an explicit close path.
            std::process::abort();
        }
        Ok(())
    }
}

pub(crate) fn with_context<T>(expected: usize, function: impl FnOnce() -> Result<T>) -> Result<T> {
    let guard = activate_context(expected)?;
    let result = function();
    let restored = guard.restore();
    match (result, restored) {
        (_, Err(error)) => Err(error),
        (result, Ok(())) => result,
    }
}

#[cfg(test)]
pub(crate) static FAIL_NEXT_CONTEXT_RESTORE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

unsafe fn set_current_context(context: *mut c_void, restoring: bool) -> c_int {
    #[cfg(test)]
    if restoring && FAIL_NEXT_CONTEXT_RESTORE.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return 999;
    }
    #[cfg(not(test))]
    let _ = restoring;
    unsafe { cuCtxSetCurrent(context) }
}

pub(crate) fn activate_context(expected: usize) -> Result<ContextGuard> {
    if expected == 0 {
        return Err(Error::InvalidArgument("CUDA context is null".into()));
    }
    let mut previous = ptr::null_mut();
    let result = unsafe { current_context_raw(&mut previous) };
    if result != 0 {
        return Err(Error::CudaUnavailable(format!(
            "cuCtxGetCurrent failed with driver code {result}"
        )));
    }
    let changed = previous as usize != expected;
    if changed {
        let result = unsafe { set_current_context(expected as *mut c_void, false) };
        if result != 0 {
            return Err(Error::CudaUnavailable(format!(
                "cuCtxSetCurrent failed with driver code {result}"
            )));
        }
    }
    Ok(ContextGuard { previous, changed })
}

pub(crate) fn require_context(expected: usize) -> Result<()> {
    if current_context()? != expected {
        return Err(Error::CudaUnavailable(
            "the prepared CUDA context is not current on this thread".into(),
        ));
    }
    Ok(())
}

/// Validate an execution stream against the calling thread's current context.
/// Default tokens 0/1 use the legacy stream and 2 uses this thread's default.
#[cfg(any(test, feature = "extension-sentinel2"))]
pub(crate) fn require_current_stream(stream: usize) -> Result<()> {
    require_stream(current_context()?, stream)
}

/// Enforce a native success postcondition after an operation may have
/// submitted asynchronous work. A missing owner or completion observation
/// cannot be converted into an ordinary error because no value could retain
/// the caller's external buffers beyond that return.
pub(crate) fn require_submission_postcondition_or_abort(condition: bool) {
    if !condition {
        std::process::abort();
    }
}

pub(crate) fn require_device_buffer(context: usize, pointer: usize, bytes: usize) -> Result<()> {
    require_device_memory(context, pointer, bytes, DeviceMemoryContract::Buffer)
}

pub(crate) fn require_device_span(context: usize, pointer: usize, bytes: usize) -> Result<()> {
    require_device_memory(context, pointer, bytes, DeviceMemoryContract::Span)
}

#[derive(Clone, Copy)]
enum DeviceMemoryContract {
    Buffer,
    Span,
}

fn require_device_memory(
    context: usize,
    pointer: usize,
    bytes: usize,
    contract: DeviceMemoryContract,
) -> Result<()> {
    require_context(context)?;
    if pointer == 0 || bytes == 0 {
        return Err(Error::Buffer("CUDA buffer is empty".into()));
    }
    let end = pointer.checked_add(bytes).ok_or_else(invalid_buffer_span)?;
    let actual = device_pointer_context(context, pointer, contract)?;
    let mut base = 0u64;
    let mut size = 0usize;
    let code = unsafe { cuMemGetAddressRange_v2(&mut base, &mut size, pointer as u64) };
    if code != 0 {
        if !matches!(code, 1 | 500 | 801) {
            super::check(code, "query CUDA allocation extent")?;
        }
        let pool = allocation_pool(pointer)?;
        if pool.is_null() {
            return Err(Error::Unsupported(
                "missing capability: CUDA mapped allocation extent could not be established".into(),
            ));
        }
        let (code, allocation_base, allocation_size, mapped) = allocation_range(pointer);
        base = allocation_base;
        size = allocation_size;
        allocation_query(code, "query CUDA pool allocation extent")?;
        if mapped == 0 || base == 0 || size == 0 {
            return Err(Error::InvalidArgument(
                "CUDA pool allocation is not mapped".into(),
            ));
        }
    }
    let mapped_end = (base as usize)
        .checked_add(size)
        .ok_or_else(invalid_buffer_span)?;
    if pointer < base as usize || mapped_end <= pointer {
        return Err(invalid_buffer_span());
    }
    if end <= mapped_end {
        return Ok(());
    }
    if !actual.is_null() || !allocation_pool(pointer)?.is_null() {
        return Err(invalid_buffer_span());
    }
    require_mapped_span(context, pointer, end, mapped_end, contract)
}

pub(crate) struct DeviceAllocationFacts {
    pub(crate) base: usize,
    pub(crate) bytes: usize,
    pub(crate) device: i32,
    pub(crate) available_bytes: usize,
}

pub(crate) fn current_device() -> Result<i32> {
    current_context()?;
    let mut device = -1;
    super::check(
        unsafe { cuCtxGetDevice(&mut device) },
        "query current CUDA device",
    )?;
    Ok(device)
}

pub(crate) fn device_allocation_facts(
    context: usize,
    pointer: usize,
) -> Result<DeviceAllocationFacts> {
    require_device_buffer(context, pointer, 1)?;
    let actual = device_pointer_context(context, pointer, DeviceMemoryContract::Buffer)?;
    let (base, bytes) = if actual.is_null() && allocation_pool(pointer)?.is_null() {
        let (base, end) = mapped_reservation(pointer)?;
        require_device_buffer(context, base, end - base)?;
        (base, end - base)
    } else {
        let mut base = 0;
        let mut bytes = 0;
        let code = unsafe { cuMemGetAddressRange_v2(&mut base, &mut bytes, pointer as u64) };
        if code == 0 {
            (base as usize, bytes)
        } else {
            if !matches!(code, 1 | 500 | 801) {
                super::check(code, "query CUDA allocation extent")?;
            }
            let (code, base, bytes, mapped) = allocation_range(pointer);
            allocation_query(code, "query CUDA pool allocation extent")?;
            if mapped == 0 || base == 0 || bytes == 0 {
                return Err(invalid_buffer_span());
            }
            require_device_buffer(context, base as usize, bytes)?;
            (base as usize, bytes)
        }
    };
    let device = current_device()?;
    let available_bytes = available_memory(context)?;
    Ok(DeviceAllocationFacts {
        base,
        bytes,
        device,
        available_bytes,
    })
}

fn device_pointer_context(
    context: usize,
    pointer: usize,
    contract: DeviceMemoryContract,
) -> Result<*mut c_void> {
    let mut actual = ptr::null_mut::<c_void>();
    let mut memory_type = 0u32;
    let mut device_pointer = 0u64;
    let mut ordinal = -1;
    let mut attributes = [1, 2, 3, 9];
    let mut values = [
        (&mut actual as *mut *mut c_void).cast(),
        (&mut memory_type as *mut u32).cast(),
        (&mut device_pointer as *mut u64).cast(),
        (&mut ordinal as *mut c_int).cast(),
    ];
    allocation_query(
        unsafe {
            cuPointerGetAttributes(
                attributes.len() as u32,
                attributes.as_mut_ptr(),
                values.as_mut_ptr(),
                pointer as u64,
            )
        },
        "query CUDA buffer properties",
    )?;
    if memory_type != 2 {
        let detail = "CUDA buffer is not device memory".into();
        return Err(match contract {
            DeviceMemoryContract::Buffer => Error::InvalidArgument(detail),
            DeviceMemoryContract::Span => Error::Buffer(detail),
        });
    }
    if !actual.is_null() && actual as usize != context {
        let detail = "CUDA buffer belongs to another context".into();
        return Err(match contract {
            DeviceMemoryContract::Buffer => Error::InvalidArgument(detail),
            DeviceMemoryContract::Span => Error::CudaUnavailable(detail),
        });
    }
    if actual.is_null() {
        let mut device = -1;
        super::check(
            unsafe { cuCtxGetDevice(&mut device) },
            "query current CUDA device",
        )?;
        if ordinal != device || device_pointer != pointer as u64 {
            return Err(Error::InvalidArgument(
                "CUDA buffer is not accessible device memory in the bound context".into(),
            ));
        }
        let mut access = 0u64;
        allocation_query(
            unsafe { cuPointerGetAttribute((&mut access as *mut u64).cast(), 16, pointer as u64) },
            "query CUDA buffer access",
        )?;
        if access & 1 == 0 {
            return Err(Error::InvalidArgument(
                "CUDA buffer is not accessible from the bound device".into(),
            ));
        }
    }
    Ok(actual)
}

fn allocation_pool(pointer: usize) -> Result<*mut c_void> {
    let mut pool = ptr::null_mut::<c_void>();
    allocation_query(
        unsafe {
            cuPointerGetAttribute((&mut pool as *mut *mut c_void).cast(), 17, pointer as u64)
        },
        "query CUDA allocation pool",
    )?;
    Ok(pool)
}

fn allocation_range(pointer: usize) -> (c_int, u64, usize, u32) {
    let mut start = 0u64;
    let mut bytes = 0usize;
    let mut mapped = 0u32;
    let mut attributes = [11, 12, 13];
    let mut values = [
        (&mut start as *mut u64).cast(),
        (&mut bytes as *mut usize).cast(),
        (&mut mapped as *mut u32).cast(),
    ];
    let code = unsafe {
        cuPointerGetAttributes(
            attributes.len() as u32,
            attributes.as_mut_ptr(),
            values.as_mut_ptr(),
            pointer as u64,
        )
    };
    (code, start, bytes, mapped)
}

fn mapped_reservation(pointer: usize) -> Result<(usize, usize)> {
    let (code, start, bytes, mapped) = allocation_range(pointer);
    allocation_query(code, "query CUDA mapped reservation")?;
    if mapped == 0 {
        return Err(invalid_buffer_span());
    }
    let end = (start as usize)
        .checked_add(bytes)
        .ok_or_else(invalid_buffer_span)?;
    if start == 0 || pointer < start as usize || pointer >= end {
        return Err(invalid_buffer_span());
    }
    Ok((start as usize, end))
}

fn require_mapped_span(
    context: usize,
    pointer: usize,
    end: usize,
    mut cursor: usize,
    contract: DeviceMemoryContract,
) -> Result<()> {
    let reservation = mapped_reservation(pointer)?;
    if end > reservation.1 || cursor > reservation.1 {
        return Err(invalid_buffer_span());
    }
    while cursor < end {
        if mapped_reservation(cursor)? != reservation {
            return Err(invalid_buffer_span());
        }
        let actual =
            device_pointer_context(context, cursor, contract).map_err(|error| match error {
                Error::InvalidArgument(_) => invalid_buffer_span(),
                error => error,
            })?;
        if !actual.is_null() || !allocation_pool(cursor)?.is_null() {
            return Err(invalid_buffer_span());
        }
        let mut base = 0u64;
        let mut size = 0usize;
        let code = unsafe { cuMemGetAddressRange_v2(&mut base, &mut size, cursor as u64) };
        if matches!(code, 1 | 500) {
            return Err(invalid_buffer_span());
        }
        allocation_query(code, "query CUDA mapped allocation extent")?;
        let next = (base as usize)
            .checked_add(size)
            .ok_or_else(invalid_buffer_span)?;
        if base as usize > cursor || next <= cursor || next > reservation.1 {
            return Err(invalid_buffer_span());
        }
        cursor = next;
    }
    Ok(())
}

fn invalid_buffer_span() -> Error {
    Error::Buffer("CUDA buffer exceeds its accessible allocation".into())
}

fn allocation_query(code: c_int, operation: &str) -> Result<()> {
    if matches!(code, 1 | 500 | 801) {
        return Err(Error::Unsupported(format!(
            "missing capability: {operation} is unavailable for the allocation"
        )));
    }
    super::check(code, operation)
}

pub(crate) fn require_stream(context: usize, stream: usize) -> Result<()> {
    require_context(context)?;
    if stream <= 2 {
        return Ok(());
    }
    let mut actual = ptr::null_mut();
    let code = unsafe { cuStreamGetCtx(stream as *mut c_void, &mut actual) };
    if code != 0 || actual as usize != context {
        return Err(Error::InvalidArgument(
            "CUDA stream belongs to another context".into(),
        ));
    }
    Ok(())
}

pub(crate) fn available_memory(context: usize) -> Result<usize> {
    require_context(context)?;
    let mut available = 0;
    let mut total = 0;
    super::check(
        unsafe { cuMemGetInfo_v2(&mut available, &mut total) },
        "query CUDA available memory",
    )?;
    Ok(available)
}
