// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared mechanics for the versioned C boundary.

use crate::{Error, Result};
use std::any::Any;
use std::ffi::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

pub(super) const ERROR_CAPACITY: usize = 512;

#[repr(C)]
pub struct CError {
    pub(super) abi_size: u32,
    pub(super) code: u32,
    pub(super) message: [c_char; ERROR_CAPACITY],
}

#[repr(u32)]
pub(super) enum Code {
    Success = 0,
    InvalidArgument = 1,
    Unsupported = 2,
    Buffer = 3,
    Io = 4,
    CudaUnavailable = 5,
    Cuda = 6,
    WouldBlock = 7,
    ResourceLimit = 8,
    Internal = 255,
}

pub(super) fn error_code(error: &Error) -> Code {
    match error {
        Error::WouldBlock => Code::WouldBlock,
        Error::InvalidArgument(_) => Code::InvalidArgument,
        Error::Unsupported(_) | Error::Jpeg2000Rejected { .. } => Code::Unsupported,
        Error::Buffer(_) => Code::Buffer,
        Error::ResourceLimit(_) => Code::ResourceLimit,
        Error::Io(_) => Code::Io,
        Error::CudaUnavailable(_) => Code::CudaUnavailable,
        Error::Cuda(_) => Code::Cuda,
        Error::Internal(_) => Code::Internal,
    }
}

unsafe fn clear_error(output: *mut CError) {
    if let Some(output) = output.as_mut() {
        output.code = 0;
        output.message = [0; ERROR_CAPACITY];
    }
}

struct FixedErrorMessage<'a> {
    destination: &'a mut [c_char],
    written: usize,
}

impl std::fmt::Write for FixedErrorMessage<'_> {
    fn write_str(&mut self, value: &str) -> std::fmt::Result {
        let remaining = self.destination.len().saturating_sub(self.written);
        let mut count = remaining.min(value.len());
        while !value.is_char_boundary(count) {
            count -= 1;
        }
        for (output, input) in self.destination[self.written..self.written + count]
            .iter_mut()
            .zip(&value.as_bytes()[..count])
        {
            *output = *input as c_char;
        }
        self.written += count;
        Ok(())
    }
}

pub(super) unsafe fn write_error(output: *mut CError, error: &Error) -> u32 {
    let code = error_code(error) as u32;
    if let Some(output) = output.as_mut() {
        output.code = code;
        output.message = [0; ERROR_CAPACITY];
        use std::fmt::Write as _;
        let mut message = FixedErrorMessage {
            destination: &mut output.message[..ERROR_CAPACITY - 1],
            written: 0,
        };
        let _ = write!(message, "{error}");
    }
    code
}

pub(super) unsafe fn write_error_message(output: *mut CError, code: Code, message: &str) -> u32 {
    let numeric_code = code as u32;
    if let Some(output) = output.as_mut() {
        output.code = numeric_code;
        output.message = [0; ERROR_CAPACITY];
        let bytes = message.as_bytes();
        let length = bytes.len().min(ERROR_CAPACITY - 1);
        for (destination, source) in output.message[..length].iter_mut().zip(&bytes[..length]) {
            *destination = *source as c_char;
        }
    }
    numeric_code
}

/// Runs `function` and returns its value, or `None` when it panics. The panic
/// payload is dropped inside a second guard; if its destructor panics, the
/// payload of that second panic is leaked undropped, so no unwind leaves this
/// function. Every `catch_unwind` at the C boundary goes through this guard.
pub(crate) fn contain_panic<T>(function: impl FnOnce() -> T) -> Option<T> {
    catch_unwind(AssertUnwindSafe(function))
        .map_err(dispose_panic_payload)
        .ok()
}

fn dispose_panic_payload(payload: Box<dyn Any + Send>) {
    if let Err(nested) = catch_unwind(AssertUnwindSafe(move || drop(payload))) {
        std::mem::forget(nested);
    }
}

pub(super) fn call(error: *mut CError, function: impl FnOnce() -> Result<()>) -> u32 {
    unsafe { clear_error(error) };
    match contain_panic(function) {
        Some(Ok(())) => Code::Success as u32,
        Some(Err(value)) => unsafe { write_error(error, &value) },
        None => unsafe {
            write_error_message(
                error,
                Code::Internal,
                "internal error: panic contained at the C boundary",
            )
        },
    }
}

/// Half-open address range `[start, end)` of a caller-supplied C object.
#[derive(Clone, Copy)]
pub(super) struct FfiByteSpan {
    pub(super) start: usize,
    pub(super) end: usize,
}

impl FfiByteSpan {
    /// Spans `bytes` bytes from `start`; `Error::Buffer` naming `name` when the
    /// range does not fit in the address space.
    pub(super) fn new(start: usize, bytes: usize, name: &str) -> Result<Self> {
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| Error::Buffer(format!("{name} address range overflows size_t")))?;
        Ok(Self { start, end })
    }

    /// Spans `bytes` bytes at `pointer`; `Error::Buffer` naming `name` for a
    /// null pointer, a size above `isize::MAX`, or a range that does not fit in
    /// the address space.
    pub(super) fn from_raw(pointer: *const c_void, bytes: usize, name: &str) -> Result<Self> {
        if pointer.is_null() {
            return Err(Error::Buffer(format!("{name} pointer is null")));
        }
        if bytes > isize::MAX as usize {
            return Err(Error::Buffer(format!(
                "{name} byte extent exceeds the maximum C object size"
            )));
        }
        Self::new(pointer as usize, bytes, name)
    }

    pub(super) const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// True when `left_count` `T`s at `left` and `right_count` `U`s at `right`
/// share a byte. A null pointer or zero count shares none; a range whose size
/// or end does not fit in `usize` counts as overlapping.
pub(super) fn raw_ranges_overlap<T, U>(
    left: *const T,
    left_count: usize,
    right: *const U,
    right_count: usize,
) -> bool {
    if left.is_null() || right.is_null() || left_count == 0 || right_count == 0 {
        return false;
    }
    let Some(left_bytes) = left_count.checked_mul(std::mem::size_of::<T>()) else {
        return true;
    };
    let Some(right_bytes) = right_count.checked_mul(std::mem::size_of::<U>()) else {
        return true;
    };
    let left_start = left as usize;
    let right_start = right as usize;
    let Some(left_end) = left_start.checked_add(left_bytes) else {
        return true;
    };
    let Some(right_end) = right_start.checked_add(right_bytes) else {
        return true;
    };
    left_start < right_end && right_start < left_end
}

/// True when one `T` at `left` and one `U` at `right` share a byte.
pub(super) fn ffi_control_alias<T, U>(left: *const T, right: *const U) -> bool {
    raw_ranges_overlap(left, 1, right, 1)
}

pub(super) fn ffi_error_aliases<T>(error: *const CError, value: *const T) -> bool {
    ffi_control_alias(error, value)
}

// Feature-disabled opaque placeholders are zero-sized Rust types. Treat an
// opaque handle address as at least one byte so the callable stubs reject the
// same hostile control aliases as feature-enabled builds.
pub(super) fn ffi_opaque_alias<T, U>(object: *const T, control: *const U) -> bool {
    ffi_control_alias(object, control) || ffi_control_alias(object.cast::<u8>(), control)
}

pub(super) fn ffi_error_aliases_opaque<T>(error: *const CError, object: *const T) -> bool {
    ffi_error_aliases(error, object) || ffi_error_aliases(error, object.cast::<u8>())
}

/// The span of `count` `T`s at `pointer`, or `None` for a zero count.
///
/// Errors: `InvalidArgument` for a null pointer with a nonzero count;
/// `Buffer` for a misaligned pointer, a byte extent that overflows `size_t` or
/// exceeds `isize::MAX`, or a range that does not fit in the address space.
pub(super) fn ffi_byte_span<T>(
    pointer: *const T,
    count: usize,
    name: &str,
) -> Result<Option<FfiByteSpan>> {
    if count == 0 {
        return Ok(None);
    }
    if pointer.is_null() {
        return Err(Error::InvalidArgument(format!(
            "{name} is null with nonzero count"
        )));
    }
    if (pointer as usize) % std::mem::align_of::<T>() != 0 {
        return Err(Error::Buffer(format!("{name} pointer is misaligned")));
    }
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| Error::Buffer(format!("{name} byte extent overflows size_t")))?;
    FfiByteSpan::from_raw(pointer.cast(), bytes, name).map(Some)
}

/// True when `error` overlaps the owner slot or, for a non-null slot, the
/// object the slot holds. An exported close returns `Code::InvalidArgument`
/// without writing `error` in that case.
///
/// # Safety
/// A non-null `owner` must be readable.
pub(super) unsafe fn owner_slot_aliases_error<T>(owner: *mut *mut T, error: *const CError) -> bool {
    if ffi_error_aliases(error, owner.cast_const()) {
        return true;
    }
    let object = if owner.is_null() {
        ptr::null()
    } else {
        (*owner).cast_const()
    };
    ffi_error_aliases(error, object)
}

/// Drops the `Box<T>` that `Box::into_raw` produced at `value`; null is a no-op.
///
/// # Safety
/// A non-null `value` came from `Box::into_raw` and is not used afterwards.
pub(super) unsafe extern "C" fn release_boxed<T>(value: *mut T) {
    if !value.is_null() {
        drop(Box::from_raw(value));
    }
}

/// Closes the object an owner slot holds with `release` and nulls the slot.
/// A null object is a successful no-op; a null slot fails with
/// `InvalidArgument(null_slot)`; an `error` that aliases the slot or object
/// returns `Code::InvalidArgument` without writing `error`.
pub(super) unsafe fn close_owned_ffi_slot<T>(
    owner: *mut *mut T,
    error: *mut CError,
    null_slot: &'static str,
    release: unsafe extern "C" fn(*mut T),
) -> u32 {
    close_owned_ffi_slot_validated(owner, error, null_slot, release, |_| Ok(()))
}

/// Validates the live owner before releasing it. A validation failure preserves
/// the slot and never invokes its release operation.
pub(super) unsafe fn close_owned_ffi_slot_validated<T>(
    owner: *mut *mut T,
    error: *mut CError,
    null_slot: &'static str,
    release: unsafe extern "C" fn(*mut T),
    validate: impl FnOnce(&T) -> Result<()>,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument(null_slot.into()))?;
        if !owner.is_null() {
            validate(&**owner)?;
            release(*owner);
            *owner = ptr::null_mut();
        }
        Ok(())
    })
}

/// The close of a build without the object's feature: as
/// `close_owned_ffi_slot`, but a non-null object fails with `unavailable` and
/// stays in the slot.
#[allow(dead_code)]
pub(super) unsafe fn unavailable_owned_ffi_slot<T>(
    owner: *mut *mut T,
    error: *mut CError,
    null_slot: &'static str,
    unavailable: Error,
) -> u32 {
    if owner_slot_aliases_error(owner, error) {
        return Code::InvalidArgument as u32;
    }
    call(error, || {
        let owner = owner
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument(null_slot.into()))?;
        if owner.is_null() {
            Ok(())
        } else {
            Err(unavailable)
        }
    })
}

pub(super) fn abi(actual: u32, expected: usize, name: &str) -> Result<()> {
    if actual as usize == expected {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "{name}.abi_size is {actual}, expected {expected}"
        )))
    }
}

pub(super) fn validate_v1_header(
    actual_size: u32,
    expected_size: usize,
    flags: u32,
    name: &str,
) -> Result<()> {
    abi(actual_size, expected_size, name)?;
    validate_flags(flags, 0, name)
}

pub(super) fn validate_zero_reserved(values: &[u64], name: &str) -> Result<()> {
    if values.iter().all(|value| *value == 0) {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "{name} reserved fields must be zero"
        )))
    }
}

pub(super) fn validate_flags(flags: u32, known: u32, name: &str) -> Result<()> {
    if flags & !known == 0 {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "{name} flags contain unknown bits: 0x{flags:08x}"
        )))
    }
}

pub(super) unsafe fn initialize_versioned_output<T, F>(
    output: *mut T,
    name: &str,
    reserved_zero: F,
) -> Result<()>
where
    F: FnOnce(&T) -> bool,
{
    if output.is_null() {
        return Err(Error::InvalidArgument(format!("{name} output is null")));
    }
    let actual = ptr::read(output.cast::<u32>());
    abi(actual, std::mem::size_of::<T>(), name)?;
    let flags = ptr::read(output.cast::<u32>().add(1));
    let reserved_zero = reserved_zero(&*output);
    ptr::write_bytes(output, 0, 1);
    ptr::write(output.cast::<u32>(), std::mem::size_of::<T>() as u32);
    if flags != 0 {
        return Err(Error::InvalidArgument(format!("{name}.flags must be zero")));
    }
    if !reserved_zero {
        return Err(Error::InvalidArgument(format!(
            "{name}.reserved fields must be zero"
        )));
    }
    Ok(())
}

pub(super) unsafe fn initialize_string_output(
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) {
    if let Some(required) = required.as_mut() {
        *required = 0;
    }
    if capacity != 0 {
        if let Some(first) = buffer.as_mut() {
            *first = 0;
        }
    }
}

pub(super) unsafe fn write_json(
    value: &impl serde::Serialize,
    buffer: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::OutOfMemory))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    if required.is_null() || (buffer.is_null() && capacity != 0) {
        return Err(Error::InvalidArgument("invalid JSON output buffer".into()));
    }
    let mut count = Count(0);
    serde_json::to_writer(&mut count, value).map_err(|e| Error::Internal(e.to_string()))?;
    *required = count
        .0
        .checked_add(1)
        .ok_or_else(|| Error::ResourceLimit("JSON output size overflows".into()))?;
    if buffer.is_null() {
        return Ok(());
    }
    if capacity < *required {
        return Err(Error::Buffer(format!(
            "string buffer needs {} bytes",
            *required
        )));
    }
    let bytes = std::slice::from_raw_parts_mut(buffer.cast::<u8>(), count.0);
    serde_json::to_writer(bytes, value).map_err(|e| Error::Internal(e.to_string()))?;
    *buffer.add(count.0) = 0;
    Ok(())
}

pub(super) unsafe fn initialize_required_handle_pair<T, U>(
    output: *mut *mut T,
    availability: *mut *mut U,
) -> Result<()> {
    if let Some(output) = output.as_mut() {
        *output = std::ptr::null_mut();
    }
    if let Some(availability) = availability.as_mut() {
        *availability = std::ptr::null_mut();
    }
    if output.is_null() || availability.is_null() {
        return Err(Error::InvalidArgument(
            "submission output and availability are required".into(),
        ));
    }
    Ok(())
}

#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
pub(super) unsafe fn sampling_io(
    io: &CDecodeSamplingIo,
    scratch: crate::DecodeSamplingScratch,
    shape: [usize; 3],
    dtype: DataType,
) -> Result<DecodeSamplingIo> {
    abi(
        io.abi_size,
        std::mem::size_of::<CDecodeSamplingIo>(),
        "decode_sampling_io",
    )?;
    if io.flags != 0 || io.reserved.iter().any(|item| *item != 0) {
        return Err(Error::InvalidArgument(
            "decode/sampling IO reserved fields must be zero".into(),
        ));
    }
    for (name, raster) in [
        ("decode/sampling decode scratch", &io.decode_scratch),
        ("decode/sampling destination", &io.destination),
    ] {
        abi(raster.abi_size, std::mem::size_of::<CRaster>(), name)?;
    }
    if (
        io.decode_scratch.width,
        io.decode_scratch.height,
        io.decode_scratch.bands,
        io.decode_scratch.dtype,
    ) != (
        scratch.width,
        scratch.height,
        scratch.bands,
        scratch.dtype as u32,
    ) {
        return Err(Error::InvalidArgument(
            "decode/sampling decode scratch schema does not match preparation".into(),
        ));
    }
    let [height, width, bands] = shape;
    if (
        io.destination.width,
        io.destination.height,
        io.destination.bands,
        io.destination.dtype,
    ) != (width, height, bands, dtype as u32)
    {
        return Err(Error::InvalidArgument(
            "decode/sampling destination schema does not match preparation".into(),
        ));
    }
    Ok(DecodeSamplingIo {
        sampled_scratch: io.sampled_scratch,
        sampled_scratch_extent: io.sampled_scratch_bytes,
        decode_scratch: io.decode_scratch.data,
        decode_scratch_extent: io.decode_scratch.extent_bytes,
        decode_scratch_row_stride: io.decode_scratch.row_stride_bytes,
        decode_scratch_pixel_stride: io.decode_scratch.pixel_stride_bytes,
        decode_scratch_band_stride: io.decode_scratch.band_stride_bytes,
        destination: io.destination.data,
        destination_extent: io.destination.extent_bytes,
        destination_row_stride: io.destination.row_stride_bytes,
        destination_pixel_stride: io.destination.pixel_stride_bytes,
        destination_band_stride: io.destination.band_stride_bytes,
        status: io.status,
        status_extent: io.status_bytes,
        destination_validity: io.destination_validity,
        destination_validity_extent: io.destination_validity_bytes,
    })
}

#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
use super::{CDecodeSamplingIo, CRaster, DataType, DecodeSamplingIo};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn pending_capacity_and_allocation_exhaustion_keep_distinct_statuses() {
        for (failure, expected) in [
            (Error::WouldBlock, Code::WouldBlock as u32),
            (
                Error::ResourceLimit("allocation".into()),
                Code::ResourceLimit as u32,
            ),
        ] {
            let mut error = CError {
                abi_size: std::mem::size_of::<CError>() as u32,
                code: 0,
                message: [0; ERROR_CAPACITY],
            };
            assert_eq!(call(&mut error, || Err(failure)), expected);
            assert_eq!(error.code, expected);
        }
    }

    #[test]
    fn spans_whose_end_overflows_are_buffer_errors_and_overlap_everything() {
        let start = usize::MAX - 3;
        match FfiByteSpan::new(start, 4, "probe") {
            Err(Error::Buffer(message)) => {
                assert_eq!(message, "probe address range overflows size_t")
            }
            _ => panic!("an end past usize::MAX must be a buffer error"),
        }
        let edge = FfiByteSpan::new(start, 3, "probe").unwrap();
        assert_eq!(edge.end, usize::MAX);
        assert!(edge.overlaps(FfiByteSpan::new(usize::MAX - 1, 1, "probe").unwrap()));
        assert!(!edge.overlaps(FfiByteSpan::new(0, start, "probe").unwrap()));

        let byte = 0u8;
        let near_end = start as *const u32;
        assert!(raw_ranges_overlap(near_end, 1, &byte, 1));
        assert!(raw_ranges_overlap(&byte, 1, &byte, usize::MAX));
        assert!(!raw_ranges_overlap(&byte, 0, &byte, 1));
        assert!(!raw_ranges_overlap(ptr::null::<u8>(), 1, &byte, 1));
        assert!(ffi_control_alias(&byte, &byte));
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
            message: [0; ERROR_CAPACITY],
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

#[cfg(test)]
include!("../../tests/abi/generated/src_ffi_common.rs");
