// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result, ABI_VERSION};
use std::any::Any;
use std::ffi::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

#[repr(C)]
pub struct CError {
    pub(super) abi_size: u32,
    pub(super) code: u32,
    pub(super) message: [c_char; 512],
}

#[repr(C)]
pub struct CPreparationInfo {
    pub abi_size: u32,
    pub admitted: u32,
    pub retained_bytes: usize,
    pub peak_bytes: usize,
    pub metadata_axis_count: usize,
    pub borrowed_input_bytes: usize,
    pub external_retained_bytes: usize,
}

pub(super) unsafe fn preparation_output(
    value: *mut CPreparationInfo,
    budget: &Preparation,
    axes: usize,
    admitted: bool,
) {
    if !value.is_null() {
        (*value).admitted = u32::from(admitted);
        (*value).retained_bytes = if admitted {
            budget.facts().retained_bytes
        } else {
            usize::MAX
        };
        (*value).peak_bytes = budget.facts().peak_bytes;
        (*value).metadata_axis_count = axes;
        (*value).external_retained_bytes = if admitted {
            budget
                .info(0, 0)
                .external_retained_bytes
                .unwrap_or(usize::MAX)
        } else {
            usize::MAX
        };
    }
}

pub(super) unsafe fn preparation(
    capacity: usize,
    retained: usize,
    facts: *mut CPreparationInfo,
) -> Result<Preparation> {
    if !facts.is_null() {
        abi(
            (*facts).abi_size,
            std::mem::size_of::<CPreparationInfo>(),
            "preparation info",
        )?;
        (*facts).admitted = 0;
        (*facts).retained_bytes = usize::MAX;
        (*facts).peak_bytes = retained;
        (*facts).metadata_axis_count = usize::MAX;
        (*facts).borrowed_input_bytes = usize::MAX;
        (*facts).external_retained_bytes = usize::MAX;
    }
    Preparation::new((capacity != 0).then_some(capacity), retained)
}

pub(super) unsafe fn prepared<T>(
    capacity: usize,
    retained: usize,
    facts: *mut CPreparationInfo,
    operation: impl FnOnce(&Preparation) -> Result<(T, usize)>,
) -> Result<(T, crate::PreparationInfo)> {
    let budget = preparation(capacity, retained, facts)?;
    let result = (|| {
        // Native helpers copy at most 512 bytes, then UTF-8 replacement can
        // overlap that copy with three output bytes per invalid input byte.
        let _diagnostic =
            budget.diagnostic_workspace(4 * 512 + 2 * std::mem::size_of::<String>())?;
        operation(&budget)
    })();
    preparation_output(facts, &budget, usize::MAX, result.is_ok() && capacity != 0);
    result.map(|(value, borrowed)| {
        if !facts.is_null() {
            (*facts).borrowed_input_bytes = borrowed;
        }
        (value, budget.info(retained, borrowed))
    })
}

#[repr(u32)]
pub(super) enum Code {
    Success = 0,
    Invalid = 1,
    Unsupported = 2,
    Proj = 3,
    Buffer = 4,
    Busy = 5,
    CudaUnavailable = 6,
    Cuda = 7,
    Capture = 8,
    InvalidCrs = 9,
    MissingResource = 10,
    ProjVersionRequired = 11,
    OutOfMemory = 12,
    ResourceLimit = 13,
    Internal = 255,
}

fn code(error: &Error) -> Code {
    match error {
        Error::InvalidArgument(_) => Code::Invalid,
        Error::InvalidCrs(_) => Code::InvalidCrs,
        Error::Unsupported(_) => Code::Unsupported,
        Error::MissingResource(_) => Code::MissingResource,
        Error::ProjVersionRequired(_) => Code::ProjVersionRequired,
        Error::Proj(_) => Code::Proj,
        Error::Buffer(_) => Code::Buffer,
        Error::Busy => Code::Busy,
        Error::CudaUnavailable(_) => Code::CudaUnavailable,
        Error::Cuda(_) => Code::Cuda,
        Error::Capture(_) => Code::Capture,
        Error::OutOfMemory(_) => Code::OutOfMemory,
        Error::ResourceLimit(_) => Code::ResourceLimit,
        Error::Io(_) => Code::Internal,
    }
}

pub(super) unsafe fn error_descriptor_is_valid(out: *mut CError) -> bool {
    out.is_null() || (*out).abi_size as usize == std::mem::size_of::<CError>()
}

unsafe fn clear_error(out: *mut CError) {
    if !out.is_null() && error_descriptor_is_valid(out) {
        (*out).code = 0;
        (*out).message = [0; 512];
    }
}

pub(super) unsafe fn write_error(out: *mut CError, value: &Error) -> u32 {
    if !error_descriptor_is_valid(out) {
        return Code::Invalid as u32;
    }
    let error_code = code(value) as u32;
    if !out.is_null() {
        (*out).code = error_code;
        (*out).message = [0; 512];
        struct Output<'a> {
            bytes: &'a mut [c_char],
            length: usize,
        }
        impl std::fmt::Write for Output<'_> {
            fn write_str(&mut self, text: &str) -> std::fmt::Result {
                let length = text.len().min(self.bytes.len() - self.length);
                for (destination, source) in self.bytes[self.length..self.length + length]
                    .iter_mut()
                    .zip(text.bytes())
                {
                    *destination = source as c_char;
                }
                self.length += length;
                Ok(())
            }
        }
        let mut output = Output {
            bytes: &mut (&mut (*out).message)[..511],
            length: 0,
        };
        let _ = std::fmt::write(&mut output, format_args!("{value}"));
    }
    error_code
}

pub(super) unsafe fn selection_error_code(out: *mut CError, value: &Error) -> u32 {
    if !error_descriptor_is_valid(out) {
        return Code::Invalid as u32;
    }
    clear_error(out);
    write_error(out, value)
}

/// Runs `function` and returns its value, or `None` when it panics. The panic
/// payload is dropped inside a second guard; if its destructor panics, the
/// payload of that second panic is leaked undropped, so no unwind leaves this
/// function. Every `catch_unwind` at the C boundary goes through this guard.
pub(super) fn contain_panic<T>(function: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(function))
        .map_err(dispose_panic_payload)
        .ok()
}

fn dispose_panic_payload(payload: Box<dyn Any + Send>) {
    if let Err(nested) = catch_unwind(AssertUnwindSafe(move || drop(payload))) {
        std::mem::forget(nested);
    }
}

pub(super) fn call(
    error: *mut CError,
    operation: impl FnOnce() -> Result<()> + std::panic::UnwindSafe,
) -> u32 {
    unsafe {
        if !error_descriptor_is_valid(error) {
            return Code::Invalid as u32;
        }
        clear_error(error);
    }
    match contain_panic(operation) {
        Some(Ok(())) => Code::Success as u32,
        Some(Err(value)) => unsafe { write_error(error, &value) },
        None => unsafe { write_error(error, &Error::Io("panic contained at C boundary".into())) },
    }
}

pub(super) fn abi(actual: u32, expected: usize, name: &str) -> Result<()> {
    if actual as usize != expected {
        return Err(Error::InvalidArgument(format!(
            "{name}.abi_size is {actual}, expected {expected}"
        )));
    }
    Ok(())
}

pub(super) unsafe fn write_string(
    value: &str,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    if !string_buffer(value.len(), buffer, capacity, required)? {
        return Ok(());
    }
    ptr::copy_nonoverlapping(value.as_ptr(), buffer.cast(), value.len());
    *buffer.add(value.len()) = 0;
    Ok(())
}

unsafe fn string_buffer(
    length: usize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<bool> {
    if required.is_null() {
        return Err(Error::InvalidArgument(
            "required-size pointer is null".into(),
        ));
    }
    let bytes = length
        .checked_add(1)
        .ok_or_else(crate::proj::crs::preparation::exhausted)?;
    *required = bytes;
    if buffer.is_null() {
        if capacity == 0 {
            return Ok(false);
        }
        return Err(Error::InvalidArgument(
            "string buffer is null with nonzero capacity".into(),
        ));
    }
    if capacity < bytes {
        return Err(Error::Buffer(format!(
            "string buffer needs {} bytes",
            bytes
        )));
    }
    Ok(true)
}

pub(super) unsafe fn write_json(
    value: &impl serde::Serialize,
    pretty: bool,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    let length = crate::proj::crs::json_length(value, pretty)?;
    if !string_buffer(length, buffer, capacity, required)? {
        return Ok(());
    }
    let mut target = std::slice::from_raw_parts_mut(buffer.cast::<u8>(), length);
    if pretty {
        serde_json::to_writer_pretty(&mut target, value)
    } else {
        serde_json::to_writer(&mut target, value)
    }
    .map_err(|error| Error::Io(error.to_string()))?;
    *buffer.add(length) = 0;
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn cuda_only(error: *mut CError) -> u32 {
    unsafe {
        if !error_descriptor_is_valid(error) {
            return Code::Invalid as u32;
        }
        write_error(
            error,
            &Error::CudaUnavailable("library was built without the cuda feature".into()),
        )
    }
}

macro_rules! cuda_passthrough {
    ($public:ident, $implementation:ident, $error:ident, ($($name:ident: $ty:ty),* $(,)?)) => {
        #[no_mangle]
        pub unsafe extern "C" fn $public($($name: $ty),*) -> u32 {
            #[cfg(feature = "cuda")]
            return $implementation($($name),*);
            #[cfg(not(feature = "cuda"))]
            {
                let _ = ($($name),*);
                $crate::ffi::common::cuda_only($error)
            }
        }
    };
}

pub(super) use cuda_passthrough;

#[no_mangle]
pub extern "C" fn cugeo_proj_abi_version() -> u32 {
    ABI_VERSION
}

#[no_mangle]
pub extern "C" fn cugeo_proj_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn cugeo_proj_built_with_cuda() -> u32 {
    u32::from(cfg!(feature = "cuda"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    #[repr(C)]
    #[derive(Clone, Debug, Eq, PartialEq)]
    struct ShortError {
        abi_size: u32,
        code: u32,
        guard: [u8; 16],
    }

    #[test]
    fn device_exhaustion_has_its_own_public_code() {
        assert_eq!(code(&Error::OutOfMemory("x".into())) as u32, 12);
        assert_eq!(code(&Error::Cuda("out of memory".into())) as u32, 7);
        assert_eq!(code(&Error::Buffer("x".into())) as u32, 4);
    }

    #[test]
    fn call_rejects_a_short_error_descriptor_before_operation_or_write() {
        let mut error = ShortError {
            abi_size: std::mem::size_of::<ShortError>() as u32,
            code: 0xdead_beef,
            guard: [0xa5; 16],
        };
        let before = error.clone();
        let invoked = AtomicBool::new(false);

        let result = call((&mut error as *mut ShortError).cast(), || {
            invoked.store(true, Ordering::Relaxed);
            Ok(())
        });

        assert_eq!(result, Code::Invalid as u32);
        assert!(!invoked.load(Ordering::Relaxed));
        assert_eq!(error, before);
    }

    #[test]
    fn direct_error_writer_rejects_a_short_error_descriptor_without_write() {
        let mut error = ShortError {
            abi_size: std::mem::size_of::<ShortError>() as u32,
            code: 0xdead_beef,
            guard: [0xa5; 16],
        };
        let before = error.clone();

        let result = unsafe {
            write_error(
                (&mut error as *mut ShortError).cast(),
                &Error::CudaUnavailable("unavailable".into()),
            )
        };

        assert_eq!(result, Code::Invalid as u32);
        assert_eq!(error, before);
    }

    #[test]
    fn null_error_does_not_block_operation() {
        let invoked = AtomicBool::new(false);

        let result = call(std::ptr::null_mut(), || {
            invoked.store(true, Ordering::Relaxed);
            Err(Error::Unsupported("unsupported".into()))
        });

        assert_eq!(result, Code::Unsupported as u32);
        assert!(invoked.load(Ordering::Relaxed));
    }

    struct PanicOnDrop;

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("panic payload destructor");
        }
    }

    struct PanicWithPanicOnDropPayload;

    impl Drop for PanicWithPanicOnDropPayload {
        fn drop(&mut self) {
            std::panic::panic_any(PanicOnDrop);
        }
    }

    struct CountDrop(Arc<AtomicUsize>);

    impl Drop for CountDrop {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn panic_payload_is_dropped_once() {
        let drops = Arc::new(AtomicUsize::new(0));
        let payload = CountDrop(Arc::clone(&drops));

        let result = contain_panic(move || std::panic::panic_any(payload));

        assert_eq!(result, None::<()>);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn nested_panic_payload_whose_destructor_panics_is_contained() {
        assert_eq!(
            contain_panic(|| std::panic::panic_any(PanicWithPanicOnDropPayload)),
            None::<()>
        );
    }

    #[test]
    fn panic_payload_whose_destructor_panics_returns_internal() {
        let mut error = CError {
            abi_size: std::mem::size_of::<CError>() as u32,
            code: 0,
            message: [0; 512],
        };

        let result = call(&mut error, || std::panic::panic_any(PanicOnDrop));

        assert_eq!(result, Code::Internal as u32);
        assert_eq!(error.code, Code::Internal as u32);
        assert_eq!(
            contain_panic(|| std::panic::panic_any(PanicOnDrop)),
            None::<()>
        );
    }
}
