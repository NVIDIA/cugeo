// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrow C stream interfaces over one batch or a pulled sequence of device
//! batches, a reader of a producer's stream, and deep schema copies.
//!
//! Batch producers own their buffers and release callbacks.

use super::owned::{release_array, release_device_array, release_schema};
use super::{ArrowArray, ArrowDeviceArray, ArrowError, ArrowErrorCode, ArrowSchema};
use crate::contain_panic;
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    ptr,
};

/// Canonical Arrow C stream interface layout.
#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowArrayStream {
    fn default() -> Self {
        Self {
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

/// Canonical Arrow C device stream interface layout.
#[repr(C)]
pub struct ArrowDeviceArrayStream {
    pub device_type: i32,
    pub get_schema:
        Option<unsafe extern "C" fn(*mut ArrowDeviceArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next:
        Option<unsafe extern "C" fn(*mut ArrowDeviceArrayStream, *mut ArrowDeviceArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowDeviceArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowDeviceArrayStream)>,
    pub private_data: *mut c_void,
}

impl Default for ArrowDeviceArrayStream {
    fn default() -> Self {
        Self {
            device_type: 0,
            get_schema: None,
            get_next: None,
            get_last_error: None,
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

/// `EINVAL`, the errno a stream callback returns for a released stream or a
/// schema it cannot copy.
const EINVAL: c_int = 22;

/// `EIO`, the errno a stream callback returns when it panicked, and a
/// [`device_batch_stream`] for a batch its source failed to produce.
const EIO: c_int = 5;

/// The errno of `body`, a stream callback named `callback`, or `EIO` when it
/// panics, after `record` has stored the panic's text as the stream's last
/// error. A panic in `record` is contained too.
fn guard_errno(
    callback: &str,
    body: impl FnOnce() -> c_int,
    record: impl FnOnce(CString),
) -> c_int {
    contain_panic(body).unwrap_or_else(|cause| {
        let text = format!("the Arrow stream's {callback} panicked: {cause}").replace('\0', " ");
        let _ = contain_panic(|| record(CString::new(text).unwrap_or_default()));
        EIO
    })
}

/// The text `body`, a `get_last_error` callback, returns, or null when it
/// panics.
fn guard_text(body: impl FnOnce() -> *const c_char) -> *const c_char {
    contain_panic(body).unwrap_or(ptr::null())
}

/// An owned deep copy of a schema, released on drop. It is never written
/// after construction, so it may be read from any thread.
pub struct SchemaCopy(ArrowSchema);

// SAFETY: the copy owns every allocation it points to and is immutable.
unsafe impl Send for SchemaCopy {}
// SAFETY: as above.
unsafe impl Sync for SchemaCopy {}

impl SchemaCopy {
    /// A deep copy of the live schema `schema`.
    ///
    /// # Safety
    ///
    /// As [`copy_schema`].
    ///
    /// # Errors
    /// Propagates [`copy_schema`] errors.
    pub unsafe fn of(schema: &ArrowSchema) -> Result<Self, ArrowError> {
        // SAFETY: forwarded from this function's contract.
        unsafe { copy_schema(schema) }.map(Self)
    }

    pub fn schema(&self) -> &ArrowSchema {
        &self.0
    }

    /// Copy selected struct children in positional order, preserving metadata.
    pub(crate) fn select(&self, ordinals: &[usize]) -> Result<Self, ArrowError> {
        let count = usize::try_from(self.0.n_children)
            .map_err(|_| ArrowError::new(ArrowErrorCode::InvalidSchema))?;
        let mut children = Vec::with_capacity(ordinals.len());
        for &ordinal in ordinals {
            if ordinal >= count {
                return Err(ArrowError::new(ArrowErrorCode::InvalidSchema));
            }
            // SAFETY: this owned schema has count live children.
            children.push(unsafe { *self.0.children.add(ordinal) });
        }
        let schema = ArrowSchema {
            format: self.0.format,
            name: self.0.name,
            metadata: self.0.metadata,
            flags: self.0.flags,
            n_children: children.len() as i64,
            children: children.as_mut_ptr(),
            dictionary: self.0.dictionary,
            release: self.0.release,
            ..ArrowSchema::default()
        };
        // SAFETY: every borrowed node and metadata buffer stays live through the copy.
        unsafe { Self::of(&schema) }
    }

    /// Another independently released deep copy.
    ///
    /// # Errors
    /// Propagates [`copy_schema`] errors.
    pub fn copy(&self) -> Result<ArrowSchema, ArrowError> {
        // SAFETY: the owned copy is live until drop.
        unsafe { copy_schema(&self.0) }
    }
}

impl Drop for SchemaCopy {
    fn drop(&mut self) {
        // SAFETY: the copy is the one live schema this value owns.
        unsafe { release_schema(&mut self.0) };
    }
}

/// The strings, metadata and children one copied schema node owns.
struct CopiedSchema {
    _format: CString,
    _name: Option<CString>,
    _metadata: Option<Box<[u8]>>,
    children: Vec<ArrowSchema>,
    _child_pointers: Box<[*mut ArrowSchema]>,
    dictionary: Option<Box<ArrowSchema>>,
}

unsafe extern "C" fn release_copied_schema(schema: *mut ArrowSchema) {
    let _ = contain_panic(|| {
        if schema.is_null() {
            return;
        }
        // SAFETY: Arrow calls the callback with a live node this module built;
        // its private data came from one `Box::into_raw` in `copy_node`.
        let private = unsafe {
            (*schema).release = None;
            let private = (*schema).private_data.cast::<CopiedSchema>();
            (*schema).private_data = ptr::null_mut();
            private
        };
        if private.is_null() {
            return;
        }
        // SAFETY: as above.
        let mut private = unsafe { Box::from_raw(private) };
        for child in private
            .children
            .iter_mut()
            .chain(private.dictionary.as_deref_mut())
        {
            // SAFETY: a child the consumer did not move out is still live and
            // owned by this node.
            unsafe { release_schema(child) };
        }
    });
}

/// The bytes of an Arrow metadata block: an int32 pair count, then each key
/// and value as an int32 length and its bytes, in native byte order.
///
/// # Safety
///
/// `metadata` points to a well-formed metadata block.
unsafe fn metadata_bytes(metadata: *const c_char) -> Result<Box<[u8]>, ArrowError> {
    let invalid = || ArrowError::new(ArrowErrorCode::InvalidSchema);
    let read_i32 = |offset: usize| -> Result<usize, ArrowError> {
        let mut word = [0u8; 4];
        // SAFETY: the block is well formed, so every length word it names is
        // readable.
        unsafe {
            ptr::copy_nonoverlapping(metadata.cast::<u8>().add(offset), word.as_mut_ptr(), 4)
        };
        usize::try_from(i32::from_ne_bytes(word)).map_err(|_| invalid())
    };
    let pairs = read_i32(0)?;
    let mut length = 4usize;
    for _ in 0..pairs {
        for _ in 0..2 {
            let bytes = read_i32(length)?;
            length = length
                .checked_add(4)
                .and_then(|value| value.checked_add(bytes))
                .ok_or_else(invalid)?;
        }
    }
    // SAFETY: the block spans exactly `length` readable bytes, measured above.
    Ok(unsafe { std::slice::from_raw_parts(metadata.cast::<u8>(), length) }.into())
}

/// A deep copy of the complete live schema, released independently of `schema`.
///
/// # Safety
///
/// `schema` is a live, well-formed Arrow schema.
///
/// # Errors
/// Returns `Released` for a released schema or missing format, or
/// `InvalidSchema` for invalid child counts or metadata extents.
pub unsafe fn copy_schema(schema: &ArrowSchema) -> Result<ArrowSchema, ArrowError> {
    // SAFETY: forwarded from this function's contract.
    unsafe { copy_node(schema) }
}

unsafe fn copy_node(schema: &ArrowSchema) -> Result<ArrowSchema, ArrowError> {
    if schema.release.is_none() || schema.format.is_null() {
        return Err(ArrowError::new(ArrowErrorCode::Released));
    }
    // SAFETY: a live schema's format, name and metadata are valid as the
    // Arrow C data interface defines them.
    let format = unsafe { CStr::from_ptr(schema.format) }.to_owned();
    let name = (!schema.name.is_null()).then(|| unsafe { CStr::from_ptr(schema.name) }.to_owned());
    let metadata = if schema.metadata.is_null() {
        None
    } else {
        // SAFETY: as above.
        Some(unsafe { metadata_bytes(schema.metadata) }?)
    };
    let child_count = usize::try_from(schema.n_children)
        .map_err(|_| ArrowError::new(ArrowErrorCode::InvalidSchema))?;
    let mut children = Vec::with_capacity(child_count);
    for slot in 0..child_count {
        // SAFETY: a live schema has `n_children` live child pointers.
        let child = unsafe { &**schema.children.add(slot) };
        // SAFETY: as above; a failure releases the children copied so far
        // when `children` drops below.
        match unsafe { copy_node(child) } {
            Ok(copy) => children.push(copy),
            Err(error) => {
                for copied in &mut children {
                    // SAFETY: each copy is live and owned here.
                    unsafe { release_schema(copied) };
                }
                return Err(error.at(slot));
            }
        }
    }
    let dictionary = if schema.dictionary.is_null() {
        None
    } else {
        // SAFETY: a live schema's dictionary is a live schema.
        match unsafe { copy_node(&*schema.dictionary) } {
            Ok(copy) => Some(Box::new(copy)),
            Err(error) => {
                for copied in &mut children {
                    // SAFETY: each copy is live and owned here.
                    unsafe { release_schema(copied) };
                }
                return Err(error);
            }
        }
    };
    let mut child_pointers = children
        .iter_mut()
        .map(ptr::from_mut)
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let node = ArrowSchema {
        format: format.as_ptr(),
        name: name.as_ref().map_or(ptr::null(), |name| name.as_ptr()),
        metadata: metadata
            .as_ref()
            .map_or(ptr::null(), |metadata| metadata.as_ptr().cast()),
        flags: schema.flags,
        n_children: schema.n_children,
        children: if child_pointers.is_empty() {
            ptr::null_mut()
        } else {
            child_pointers.as_mut_ptr()
        },
        dictionary: ptr::null_mut(),
        release: Some(release_copied_schema),
        private_data: ptr::null_mut(),
    };
    let mut private = Box::new(CopiedSchema {
        _format: format,
        _name: name,
        _metadata: metadata,
        children,
        _child_pointers: child_pointers,
        dictionary,
    });
    let dictionary = private
        .dictionary
        .as_mut()
        .map_or(ptr::null_mut(), |dictionary| {
            ptr::from_mut(dictionary.as_mut())
        });
    Ok(ArrowSchema {
        dictionary,
        private_data: Box::into_raw(private).cast(),
        ..node
    })
}

/// A stream's schema, its one batch until `get_next` moves it out, and the
/// text of its last error.
struct OneBatch<A> {
    schema: ArrowSchema,
    batch: Option<A>,
    last_error: Option<CString>,
}

impl<A> OneBatch<A> {
    fn schema_into(&mut self, out: *mut ArrowSchema) -> c_int {
        // SAFETY: `schema` is live until the stream is released.
        match unsafe { copy_schema(&self.schema) } {
            Ok(copy) => {
                // SAFETY: the consumer passes writable storage for one schema.
                unsafe { out.write(copy) };
                0
            }
            Err(error) => {
                self.last_error = CString::new(error.to_string()).ok();
                EINVAL
            }
        }
    }

    fn error_text(&self) -> *const c_char {
        self.last_error
            .as_ref()
            .map_or(ptr::null(), |error| error.as_ptr())
    }
}

/// An Arrow C stream that yields `batch`, a struct array of `schema`, once
/// and then ends. The stream owns both: releasing it releases `schema` and
/// the batch when `get_next` has not moved it out.
pub fn one_batch_stream(schema: ArrowSchema, batch: ArrowArray) -> ArrowArrayStream {
    let private = Box::new(OneBatch {
        schema,
        batch: Some(batch),
        last_error: None,
    });
    ArrowArrayStream {
        get_schema: Some(host_get_schema),
        get_next: Some(host_get_next),
        get_last_error: Some(host_get_last_error),
        release: Some(host_release),
        private_data: Box::into_raw(private).cast(),
    }
}

/// The private data of a live stream this module built, or None for a
/// released one.
///
/// # Safety
///
/// `private_data` is null or came from `Box::into_raw` of a `OneBatch<A>`
/// that is not borrowed elsewhere.
unsafe fn one_batch<'a, A>(private_data: *mut c_void) -> Option<&'a mut OneBatch<A>> {
    // SAFETY: forwarded from this function's contract.
    unsafe { private_data.cast::<OneBatch<A>>().as_mut() }
}

/// `call` on the live state at `private_data`, a callback named `callback`
/// of a stream this module built: `EINVAL` for a released stream, and `EIO`
/// with the panic's text as the last error when `call` panics.
///
/// # Safety
///
/// As [`one_batch`], for the whole call.
unsafe fn one_batch_call<A>(
    private_data: *mut c_void,
    callback: &str,
    call: impl FnOnce(&mut OneBatch<A>) -> c_int,
) -> c_int {
    guard_errno(
        callback,
        // SAFETY: forwarded from this function's contract.
        || match unsafe { one_batch::<A>(private_data) } {
            Some(state) => call(state),
            None => EINVAL,
        },
        |text| {
            // SAFETY: as above; the panicked call's borrow has ended.
            if let Some(state) = unsafe { one_batch::<A>(private_data) } {
                state.last_error = Some(text);
            }
        },
    )
}

/// The next batch of a one-batch stream: its batch once, then a released
/// array, which marks the end of the stream.
///
/// # Safety
///
/// `out` is writable storage for one array.
unsafe fn one_batch_next<A: Default>(state: &mut OneBatch<A>, out: *mut A) -> c_int {
    let next = state.batch.take().unwrap_or_default();
    // SAFETY: forwarded from this function's contract.
    unsafe { out.write(next) };
    0
}

unsafe extern "C" fn host_get_schema(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    // SAFETY: Arrow calls this with a stream `one_batch_stream` built.
    unsafe {
        one_batch_call::<ArrowArray>((*stream).private_data, "get_schema", |state| {
            state.schema_into(out)
        })
    }
}

unsafe extern "C" fn host_get_next(stream: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
    // SAFETY: as in `host_get_schema`; the consumer passes writable storage
    // for one array.
    unsafe {
        one_batch_call((*stream).private_data, "get_next", |state| {
            one_batch_next(state, out)
        })
    }
}

unsafe extern "C" fn host_get_last_error(stream: *mut ArrowArrayStream) -> *const c_char {
    guard_text(|| {
        // SAFETY: as in `host_get_schema`.
        unsafe { one_batch::<ArrowArray>((*stream).private_data) }
            .map_or(ptr::null(), |state| state.error_text())
    })
}

unsafe extern "C" fn host_release(stream: *mut ArrowArrayStream) {
    let _ = contain_panic(|| {
        // SAFETY: Arrow releases a live stream once; its private data came
        // from `Box::into_raw` in `one_batch_stream`.
        let private = unsafe {
            let private = (*stream).private_data.cast::<OneBatch<ArrowArray>>();
            (*stream).private_data = ptr::null_mut();
            (*stream).release = None;
            private
        };
        if private.is_null() {
            return;
        }
        // SAFETY: as above.
        let mut state = unsafe { Box::from_raw(private) };
        // SAFETY: the stream owns its schema and any batch not yet moved out.
        unsafe {
            release_schema(&mut state.schema);
            if let Some(batch) = state.batch.as_mut() {
                release_array(batch);
            }
        }
    });
}

/// [`one_batch_stream`] for a device batch on `device_type`.
pub fn one_device_batch_stream(
    device_type: i32,
    schema: ArrowSchema,
    batch: ArrowDeviceArray,
) -> ArrowDeviceArrayStream {
    let private = Box::new(OneBatch {
        schema,
        batch: Some(batch),
        last_error: None,
    });
    ArrowDeviceArrayStream {
        device_type,
        get_schema: Some(device_get_schema),
        get_next: Some(device_get_next),
        get_last_error: Some(device_get_last_error),
        release: Some(device_release),
        private_data: Box::into_raw(private).cast(),
    }
}

unsafe extern "C" fn device_get_schema(
    stream: *mut ArrowDeviceArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    // SAFETY: Arrow calls this with a stream `one_device_batch_stream` built.
    unsafe {
        one_batch_call::<ArrowDeviceArray>((*stream).private_data, "get_schema", |state| {
            state.schema_into(out)
        })
    }
}

unsafe extern "C" fn device_get_next(
    stream: *mut ArrowDeviceArrayStream,
    out: *mut ArrowDeviceArray,
) -> c_int {
    // SAFETY: as in `device_get_schema` and `host_get_next`.
    unsafe {
        one_batch_call((*stream).private_data, "get_next", |state| {
            one_batch_next(state, out)
        })
    }
}

unsafe extern "C" fn device_get_last_error(stream: *mut ArrowDeviceArrayStream) -> *const c_char {
    guard_text(|| {
        // SAFETY: as in `device_get_schema`.
        unsafe { one_batch::<ArrowDeviceArray>((*stream).private_data) }
            .map_or(ptr::null(), |state| state.error_text())
    })
}

unsafe extern "C" fn device_release(stream: *mut ArrowDeviceArrayStream) {
    let _ = contain_panic(|| {
        // SAFETY: as in `host_release`.
        let private = unsafe {
            let private = (*stream).private_data.cast::<OneBatch<ArrowDeviceArray>>();
            (*stream).private_data = ptr::null_mut();
            (*stream).release = None;
            private
        };
        if private.is_null() {
            return;
        }
        // SAFETY: as above.
        let mut state = unsafe { Box::from_raw(private) };
        // SAFETY: as in `host_release`.
        unsafe {
            release_schema(&mut state.schema);
            if let Some(batch) = state.batch.as_mut() {
                release_device_array(batch);
            }
        }
    });
}

/// The producer of a [`device_batch_stream`]'s batches.
pub trait DeviceBatchSource: Send {
    /// The next batch, a struct array of the stream's schema, or `None` at
    /// the end. An error ends the stream: the source is not called again. A
    /// panic, here or in the source's drop, is an error.
    ///
    /// # Errors
    /// Returns the source failure text when a batch cannot be produced.
    fn next_batch(&mut self) -> Result<Option<ArrowDeviceArray>, String>;
}

struct SourceStream {
    schema: ArrowSchema,
    source: Option<Box<dyn DeviceBatchSource>>,
    last_error: Option<CString>,
    /// The source's first error, which every later `get_next` returns.
    failure: Option<CString>,
}

/// An Arrow C device stream on `device_type` whose `get_next` pulls the next
/// batch of `source` on the calling thread; a failed pull returns `EIO`, with
/// the source's message (or the panic's text) from `get_last_error`, and
/// ends the stream: the stream drops the source, and every later `get_next`
/// returns `EIO` with the same message. The stream owns `schema` and
/// `source`; releasing it releases the schema and drops the source if it is
/// still held.
pub fn device_batch_stream(
    device_type: i32,
    schema: ArrowSchema,
    source: Box<dyn DeviceBatchSource>,
) -> ArrowDeviceArrayStream {
    let private = Box::new(SourceStream {
        schema,
        source: Some(source),
        last_error: None,
        failure: None,
    });
    ArrowDeviceArrayStream {
        device_type,
        get_schema: Some(source_get_schema),
        get_next: Some(source_get_next),
        get_last_error: Some(source_get_last_error),
        release: Some(source_release),
        private_data: Box::into_raw(private).cast(),
    }
}

/// The private data of a live stream [`device_batch_stream`] built, or None
/// for a released one.
///
/// # Safety
///
/// `private_data` is null or came from `Box::into_raw` of a `SourceStream`
/// that is not borrowed elsewhere.
unsafe fn source_stream<'a>(private_data: *mut c_void) -> Option<&'a mut SourceStream> {
    // SAFETY: forwarded from this function's contract.
    unsafe { private_data.cast::<SourceStream>().as_mut() }
}

impl SourceStream {
    /// Ends the stream with `failure`: every later `get_next` returns `EIO`
    /// with it. Drops the source last, so a panic in its drop leaves the
    /// failure recorded.
    fn fail(&mut self, failure: CString) {
        self.last_error = Some(failure.clone());
        self.failure = Some(failure);
        self.source = None;
    }
}

/// `call` on the live state at `private_data`, a callback named `callback`
/// of a stream [`device_batch_stream`] built: `EINVAL` for a released
/// stream, and `EIO` when `call` panics, which ends the stream with the
/// panic's text.
///
/// # Safety
///
/// As [`source_stream`], for the whole call.
unsafe fn source_call(
    private_data: *mut c_void,
    callback: &str,
    call: impl FnOnce(&mut SourceStream) -> c_int,
) -> c_int {
    guard_errno(
        callback,
        // SAFETY: forwarded from this function's contract.
        || match unsafe { source_stream(private_data) } {
            Some(state) => call(state),
            None => EINVAL,
        },
        |text| {
            // SAFETY: as above; the panicked call's borrow has ended.
            if let Some(state) = unsafe { source_stream(private_data) } {
                state.fail(text);
            }
        },
    )
}

unsafe extern "C" fn source_get_schema(
    stream: *mut ArrowDeviceArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    let copy = |state: &mut SourceStream| {
        // SAFETY: `schema` is live until the stream is released.
        match unsafe { copy_schema(&state.schema) } {
            Ok(copy) => {
                // SAFETY: the consumer passes writable storage for one schema.
                unsafe { out.write(copy) };
                0
            }
            Err(error) => {
                state.last_error = CString::new(error.to_string()).ok();
                EINVAL
            }
        }
    };
    // SAFETY: Arrow calls this with a stream `device_batch_stream` built.
    unsafe { source_call((*stream).private_data, "get_schema", copy) }
}

unsafe extern "C" fn source_get_next(
    stream: *mut ArrowDeviceArrayStream,
    out: *mut ArrowDeviceArray,
) -> c_int {
    let pull = |state: &mut SourceStream| {
        if let Some(failure) = &state.failure {
            state.last_error = Some(failure.clone());
            return EIO;
        }
        let pulled = match state.source.as_mut() {
            Some(source) => source.next_batch(),
            None => Ok(None),
        };
        match pulled {
            Ok(batch) => {
                if batch.is_none() {
                    state.source = None;
                }
                // SAFETY: the consumer passes writable storage for one array;
                // a released array marks the end of the stream.
                unsafe { out.write(batch.unwrap_or_default()) };
                0
            }
            Err(message) => {
                state.fail(CString::new(message.replace('\0', " ")).unwrap_or_default());
                EIO
            }
        }
    };
    // SAFETY: as in `source_get_schema`.
    unsafe { source_call((*stream).private_data, "get_next", pull) }
}

unsafe extern "C" fn source_get_last_error(stream: *mut ArrowDeviceArrayStream) -> *const c_char {
    guard_text(|| {
        // SAFETY: as in `source_get_schema`.
        unsafe { source_stream((*stream).private_data) }.map_or(ptr::null(), |state| {
            state
                .last_error
                .as_ref()
                .map_or(ptr::null(), |error| error.as_ptr())
        })
    })
}

unsafe extern "C" fn source_release(stream: *mut ArrowDeviceArrayStream) {
    let _ = contain_panic(|| {
        // SAFETY: Arrow releases a live stream once; its private data came
        // from `Box::into_raw` in `device_batch_stream`.
        let private = unsafe {
            let private = (*stream).private_data.cast::<SourceStream>();
            (*stream).private_data = ptr::null_mut();
            (*stream).release = None;
            private
        };
        if private.is_null() {
            return;
        }
        // SAFETY: as above.
        let mut state = unsafe { Box::from_raw(private) };
        // SAFETY: the stream owns its schema.
        unsafe { release_schema(&mut state.schema) };
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn release_leaf(schema: *mut ArrowSchema) {
        // SAFETY: test schemas are live until released once.
        unsafe { (*schema).release = None };
    }

    #[test]
    fn a_copied_schema_keeps_format_name_metadata_and_children() {
        let mut metadata = Vec::new();
        metadata.extend_from_slice(&1i32.to_ne_bytes());
        for text in [&b"k"[..], &b"value"[..]] {
            metadata.extend_from_slice(&(text.len() as i32).to_ne_bytes());
            metadata.extend_from_slice(text);
        }
        let mut child = ArrowSchema {
            format: c"Z".as_ptr(),
            name: c"g".as_ptr(),
            metadata: metadata.as_ptr().cast(),
            flags: 2,
            release: Some(release_leaf),
            ..ArrowSchema::default()
        };
        let mut children = [ptr::from_mut(&mut child)];
        let root = ArrowSchema {
            format: c"+s".as_ptr(),
            name: c"".as_ptr(),
            n_children: 1,
            children: children.as_mut_ptr(),
            release: Some(release_leaf),
            ..ArrowSchema::default()
        };
        // SAFETY: `root` is live and well formed.
        let mut copy = unsafe { copy_schema(&root) }.unwrap();
        // SAFETY: the copy is live; its child pointers are its own.
        unsafe {
            let copied = &**copy.children;
            assert_eq!(CStr::from_ptr(copy.format), c"+s");
            assert_eq!(CStr::from_ptr(copied.format), c"Z");
            assert_eq!(CStr::from_ptr(copied.name), c"g");
            assert_eq!(copied.flags, 2);
            assert_eq!(
                std::slice::from_raw_parts(copied.metadata.cast::<u8>(), metadata.len()),
                &metadata[..]
            );
            assert_ne!(copied.metadata.cast::<u8>(), metadata.as_ptr());
            release_schema(&mut copy);
        }
        assert!(copy.release.is_none());
    }

    /// A host stream of `batches` batches of one row each whose get_next
    /// fails with EIO at pull `fail_at`, counting its pulls and releases.
    struct TestStream {
        batches: usize,
        fail_at: Option<usize>,
        pulls: usize,
        stream_releases: usize,
    }

    unsafe extern "C" fn test_get_schema(
        stream: *mut ArrowArrayStream,
        out: *mut ArrowSchema,
    ) -> c_int {
        let _ = stream;
        // SAFETY: the reader passes a writable schema.
        unsafe {
            *out = ArrowSchema {
                format: c"+s".as_ptr(),
                name: c"".as_ptr(),
                release: Some(release_leaf),
                ..ArrowSchema::default()
            };
        }
        0
    }

    unsafe extern "C" fn release_array_leaf(array: *mut ArrowArray) {
        // SAFETY: the test array is live until released once.
        unsafe { (*array).release = None };
    }

    unsafe extern "C" fn test_get_next(
        stream: *mut ArrowArrayStream,
        out: *mut ArrowArray,
    ) -> c_int {
        // SAFETY: private_data is the live TestStream; the output is writable.
        unsafe {
            let state = &mut *(*stream).private_data.cast::<TestStream>();
            let pull = state.pulls;
            state.pulls += 1;
            if state.fail_at == Some(pull) {
                return EIO;
            }
            *out = if pull < state.batches {
                ArrowArray {
                    length: 1,
                    release: Some(release_array_leaf),
                    ..ArrowArray::default()
                }
            } else {
                ArrowArray::default()
            };
        }
        0
    }

    unsafe extern "C" fn test_last_error(_: *mut ArrowArrayStream) -> *const c_char {
        c"the test batch failed".as_ptr()
    }

    unsafe extern "C" fn test_release(stream: *mut ArrowArrayStream) {
        // SAFETY: private_data is the live TestStream.
        unsafe {
            (*(*stream).private_data.cast::<TestStream>()).stream_releases += 1;
            (*stream).release = None;
        }
    }

    fn test_stream(state: &mut TestStream) -> ArrowArrayStream {
        ArrowArrayStream {
            get_schema: Some(test_get_schema),
            get_next: Some(test_get_next),
            get_last_error: Some(test_last_error),
            release: Some(test_release),
            private_data: ptr::from_mut(state).cast(),
        }
    }

    #[test]
    fn a_reader_hands_out_each_batch_then_ends_and_releases_its_stream_once() {
        let mut state = TestStream {
            batches: 2,
            fail_at: None,
            pulls: 0,
            stream_releases: 0,
        };
        // SAFETY: the stream is live and its state outlives the reader.
        let mut reader = unsafe { ArrowStreamReader::of_array_stream(test_stream(&mut state)) };
        let mut schema = reader.schema().unwrap();
        // SAFETY: the schema is owned here.
        unsafe { release_schema(&mut schema) };
        for _ in 0..2 {
            let mut batch = reader.pull().unwrap().expect("a batch");
            assert_eq!(batch.array.length, 1);
            assert_eq!(batch.device_type, crate::data::arrow::ARROW_DEVICE_CPU);
            // SAFETY: the batch is owned here.
            unsafe { release_device_array(&mut batch) };
        }
        assert!(reader.pull().unwrap().is_none());
        // The ended stream is not pulled again.
        assert!(reader.pull().unwrap().is_none());
        drop(reader);
        assert_eq!(state.pulls, 3);
        assert_eq!(state.stream_releases, 1);
    }

    #[test]
    fn a_failing_pull_reports_the_producer_errno_and_message() {
        let mut state = TestStream {
            batches: 2,
            fail_at: Some(1),
            pulls: 0,
            stream_releases: 0,
        };
        // SAFETY: as above.
        let mut reader = unsafe { ArrowStreamReader::of_array_stream(test_stream(&mut state)) };
        let mut batch = reader.pull().unwrap().expect("the first batch");
        // SAFETY: the batch is owned here.
        unsafe { release_device_array(&mut batch) };
        assert_eq!(
            reader.pull().err(),
            Some(ArrowStreamError {
                errno: EIO,
                message: Some("the test batch failed".to_owned()),
            })
        );
        drop(reader);
        assert_eq!(state.stream_releases, 1);
    }

    #[test]
    fn a_one_batch_stream_yields_its_batch_once() {
        let schema = ArrowSchema {
            format: c"+s".as_ptr(),
            name: c"".as_ptr(),
            release: Some(release_leaf),
            ..ArrowSchema::default()
        };
        unsafe extern "C" fn release_array_leaf(array: *mut ArrowArray) {
            // SAFETY: the test array is live until released once.
            unsafe { (*array).release = None };
        }
        let batch = ArrowArray {
            length: 3,
            release: Some(release_array_leaf),
            ..ArrowArray::default()
        };
        let mut stream = one_batch_stream(schema, batch);
        let mut out = ArrowArray::default();
        let mut schema_out = ArrowSchema::default();
        // SAFETY: the stream is live; outputs are writable.
        unsafe {
            assert_eq!(
                (stream.get_schema.unwrap())(&mut stream, &mut schema_out),
                0
            );
            assert_eq!(CStr::from_ptr(schema_out.format), c"+s");
            release_schema(&mut schema_out);
            assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), 0);
            assert_eq!(out.length, 3);
            release_array(&mut out);
            assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), 0);
            assert!(out.release.is_none());
            (stream.release.unwrap())(&mut stream);
        }
        assert!(stream.release.is_none());
    }

    #[test]
    fn a_device_batch_stream_pulls_each_batch_and_keeps_its_source_error() {
        unsafe extern "C" fn release_array_leaf(array: *mut ArrowArray) {
            // SAFETY: the test array is live until released once.
            unsafe { (*array).release = None };
        }
        struct Counted {
            pulls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            batches: i64,
            fail: bool,
        }
        impl DeviceBatchSource for Counted {
            fn next_batch(&mut self) -> Result<Option<ArrowDeviceArray>, String> {
                let pull = self.pulls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as i64;
                // A failing source fails once, then would go on to the next
                // batch if it were pulled again.
                if pull < self.batches || (self.fail && pull > self.batches) {
                    let mut batch = ArrowDeviceArray::default();
                    batch.array.length = pull + 1;
                    batch.array.release = Some(release_array_leaf);
                    return Ok(Some(batch));
                }
                if self.fail {
                    return Err("batch\0failed".to_owned());
                }
                Ok(None)
            }
        }
        let schema = || ArrowSchema {
            format: c"+s".as_ptr(),
            name: c"".as_ptr(),
            release: Some(release_leaf),
            ..ArrowSchema::default()
        };
        let pulls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut stream = device_batch_stream(
            2,
            schema(),
            Box::new(Counted {
                pulls: pulls.clone(),
                batches: 2,
                fail: false,
            }),
        );
        assert_eq!(stream.device_type, 2);
        let mut out = ArrowDeviceArray::default();
        // SAFETY: the stream is live; outputs are writable.
        unsafe {
            for length in [1, 2] {
                assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), 0);
                assert_eq!(out.array.length, length);
                release_device_array(&mut out);
            }
            for _ in 0..2 {
                assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), 0);
                assert!(out.array.release.is_none());
            }
            assert!((stream.get_last_error.unwrap())(&mut stream).is_null());
            (stream.release.unwrap())(&mut stream);
        }
        assert_eq!(pulls.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert!(stream.release.is_none());

        let pulls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut failing = device_batch_stream(
            2,
            schema(),
            Box::new(Counted {
                pulls: pulls.clone(),
                batches: 0,
                fail: true,
            }),
        );
        // SAFETY: as above.
        unsafe {
            for _ in 0..3 {
                assert_eq!((failing.get_next.unwrap())(&mut failing, &mut out), EIO);
                assert_eq!(
                    CStr::from_ptr((failing.get_last_error.unwrap())(&mut failing)),
                    c"batch failed"
                );
            }
            (failing.release.unwrap())(&mut failing);
        }
        assert_eq!(pulls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// A struct schema whose child count overflows an allocation's size, so
    /// copying it panics before any child is read.
    fn overflowing_schema() -> ArrowSchema {
        ArrowSchema {
            format: c"+s".as_ptr(),
            name: c"".as_ptr(),
            n_children: i64::MAX,
            release: Some(release_leaf),
            ..ArrowSchema::default()
        }
    }

    /// The live `get_last_error` text of a stream callback.
    fn last_error(text: *const c_char) -> String {
        assert!(!text.is_null(), "a failed callback leaves its text");
        // SAFETY: a non-null last error is a live C string.
        unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_owned()
    }

    /// The Arrow C stream contract: a callback reports a failure as an errno
    /// with its text from `get_last_error`, never by unwinding into the
    /// consumer.
    #[test]
    fn a_panicking_get_schema_returns_eio_and_its_text() {
        let batch = ArrowArray {
            length: 3,
            release: Some(release_array_leaf),
            ..ArrowArray::default()
        };
        let mut host = one_batch_stream(overflowing_schema(), batch);
        let mut schema = ArrowSchema::default();
        let mut out = ArrowArray::default();
        // SAFETY: the stream is live; outputs are writable.
        unsafe {
            assert_eq!((host.get_schema.unwrap())(&mut host, &mut schema), EIO);
            assert!(schema.release.is_none());
            last_error((host.get_last_error.unwrap())(&mut host));
            assert_eq!((host.get_next.unwrap())(&mut host, &mut out), 0);
            assert_eq!(out.length, 3, "the stream still yields its batch");
            release_array(&mut out);
            (host.release.unwrap())(&mut host);
        }
        assert!(host.release.is_none());

        let mut device =
            one_device_batch_stream(2, overflowing_schema(), ArrowDeviceArray::default());
        // SAFETY: as above.
        unsafe {
            assert_eq!((device.get_schema.unwrap())(&mut device, &mut schema), EIO);
            last_error((device.get_last_error.unwrap())(&mut device));
            (device.release.unwrap())(&mut device);
        }

        struct Unpulled(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl DeviceBatchSource for Unpulled {
            fn next_batch(&mut self) -> Result<Option<ArrowDeviceArray>, String> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(None)
            }
        }
        let pulls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut sourced =
            device_batch_stream(2, overflowing_schema(), Box::new(Unpulled(pulls.clone())));
        let mut batch = ArrowDeviceArray::default();
        // SAFETY: as above.
        unsafe {
            assert_eq!(
                (sourced.get_schema.unwrap())(&mut sourced, &mut schema),
                EIO
            );
            let text = last_error((sourced.get_last_error.unwrap())(&mut sourced));
            // device_batch_stream: a failure ends the stream with its text.
            assert_eq!((sourced.get_next.unwrap())(&mut sourced, &mut batch), EIO);
            assert_eq!(
                last_error((sourced.get_last_error.unwrap())(&mut sourced)),
                text
            );
            (sourced.release.unwrap())(&mut sourced);
        }
        assert_eq!(pulls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// `DeviceBatchSource::next_batch`: a panic in the pull or in the
    /// source's drop is an error, which ends the stream with `EIO`.
    #[test]
    fn a_panicking_batch_source_ends_its_stream_with_eio() {
        struct Panicking {
            in_pull: bool,
            pulls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            dropped: std::sync::Arc<std::sync::atomic::AtomicBool>,
        }
        impl DeviceBatchSource for Panicking {
            fn next_batch(&mut self) -> Result<Option<ArrowDeviceArray>, String> {
                self.pulls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if self.in_pull {
                    panic!("the test source's pull panicked");
                }
                Ok(None)
            }
        }
        impl Drop for Panicking {
            fn drop(&mut self) {
                self.dropped
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                if !self.in_pull {
                    panic!("the test source's drop panicked");
                }
            }
        }
        let schema = || ArrowSchema {
            format: c"+s".as_ptr(),
            name: c"".as_ptr(),
            release: Some(release_leaf),
            ..ArrowSchema::default()
        };
        for (in_pull, cause) in [
            (true, "the test source's pull panicked"),
            (false, "the test source's drop panicked"),
        ] {
            let pulls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let dropped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mut stream = device_batch_stream(
                2,
                schema(),
                Box::new(Panicking {
                    in_pull,
                    pulls: pulls.clone(),
                    dropped: dropped.clone(),
                }),
            );
            let mut out = ArrowDeviceArray::default();
            // SAFETY: the stream is live; outputs are writable.
            unsafe {
                assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), EIO);
                let text = last_error((stream.get_last_error.unwrap())(&mut stream));
                assert!(text.contains(cause), "{text}");
                assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
                assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), EIO);
                assert_eq!(
                    last_error((stream.get_last_error.unwrap())(&mut stream)),
                    text
                );
                assert!(out.array.release.is_none());
                (stream.release.unwrap())(&mut stream);
            }
            assert_eq!(pulls.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert!(stream.release.is_none());
        }
    }

    #[test]
    fn a_batch_source_panic_whose_payload_drop_panics_ends_its_stream_with_eio() {
        struct Panicking;
        impl DeviceBatchSource for Panicking {
            fn next_batch(&mut self) -> Result<Option<ArrowDeviceArray>, String> {
                std::panic::panic_any(crate::error::PanicsWhenDropped)
            }
        }
        let mut stream = device_batch_stream(
            2,
            ArrowSchema {
                format: c"+s".as_ptr(),
                name: c"".as_ptr(),
                release: Some(release_leaf),
                ..ArrowSchema::default()
            },
            Box::new(Panicking),
        );
        let mut out = ArrowDeviceArray::default();
        // SAFETY: the stream is live; outputs are writable.
        unsafe {
            assert_eq!((stream.get_next.unwrap())(&mut stream, &mut out), EIO);
            let text = last_error((stream.get_last_error.unwrap())(&mut stream));
            assert!(text.contains("non-text panic payload"), "{text}");
            assert!(out.array.release.is_none());
            (stream.release.unwrap())(&mut stream);
        }
        assert!(stream.release.is_none());
    }
}

/// A producer stream callback's failure: it returned `errno`, and `message`
/// is its `get_last_error` text, when it gave one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowStreamError {
    pub errno: c_int,
    pub message: Option<String>,
}

impl std::fmt::Display for ArrowStreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the Arrow stream failed with errno {}", self.errno)?;
        if let Some(message) = &self.message {
            write!(f, ": {message}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ArrowStreamError {}

enum ProducerStream {
    Host(ArrowArrayStream),
    Device(ArrowDeviceArrayStream),
}

/// A producer's stream read one batch at a time: each record it hands out is
/// the caller's, and the stream is released exactly once, when the reader is
/// dropped.
pub struct ArrowStreamReader {
    stream: ProducerStream,
    ended: bool,
}

// SAFETY: the reader owns its stream, which only moves with it; the Arrow C
// stream interface lets a consumer call a stream from any one thread at a
// time, and `&mut self` serializes every call.
unsafe impl Send for ArrowStreamReader {}

impl ArrowStreamReader {
    /// A reader of the host stream `stream`, whose batches are read as CPU
    /// device arrays.
    ///
    /// # Safety
    ///
    /// `stream` is a live stream moved out of its producer.
    pub unsafe fn of_array_stream(stream: ArrowArrayStream) -> Self {
        Self {
            stream: ProducerStream::Host(stream),
            ended: false,
        }
    }

    /// A reader of the device stream `stream`, whose batches keep their
    /// device type, device and sync event.
    ///
    /// # Safety
    ///
    /// As [`Self::of_array_stream`].
    pub unsafe fn of_device_stream(stream: ArrowDeviceArrayStream) -> Self {
        Self {
            stream: ProducerStream::Device(stream),
            ended: false,
        }
    }

    /// The stream's schema, owned by the caller.
    ///
    /// # Errors
    /// Returns the producer callback status and available error text on failure;
    /// a missing callback reports `EINVAL`.
    pub fn schema(&mut self) -> Result<ArrowSchema, ArrowStreamError> {
        let mut schema = ArrowSchema::default();
        // SAFETY: the stream is live until the reader is dropped; the output
        // is writable.
        let status = unsafe {
            match &mut self.stream {
                ProducerStream::Host(stream) => match stream.get_schema {
                    Some(get_schema) => get_schema(stream, &mut schema),
                    None => EINVAL,
                },
                ProducerStream::Device(stream) => match stream.get_schema {
                    Some(get_schema) => get_schema(stream, &mut schema),
                    None => EINVAL,
                },
            }
        };
        if status != 0 {
            return Err(self.failure(status));
        }
        Ok(schema)
    }

    /// The next batch, owned by the caller, or `None` once the stream has
    /// ended, again on every later call without pulling.
    ///
    /// # Errors
    /// Returns the producer callback status and available error text on failure;
    /// a missing callback reports `EINVAL`.
    pub fn pull(&mut self) -> Result<Option<ArrowDeviceArray>, ArrowStreamError> {
        if self.ended {
            return Ok(None);
        }
        let mut batch = ArrowDeviceArray::default();
        // SAFETY: as in `schema`.
        let status = unsafe {
            match &mut self.stream {
                ProducerStream::Host(stream) => match stream.get_next {
                    Some(get_next) => get_next(stream, &mut batch.array),
                    None => EINVAL,
                },
                ProducerStream::Device(stream) => match stream.get_next {
                    Some(get_next) => get_next(stream, &mut batch),
                    None => EINVAL,
                },
            }
        };
        if status != 0 {
            return Err(self.failure(status));
        }
        if batch.array.release.is_none() {
            self.ended = true;
            return Ok(None);
        }
        Ok(Some(batch))
    }

    fn failure(&mut self, errno: c_int) -> ArrowStreamError {
        // SAFETY: as in `schema`.
        let text = unsafe {
            match &mut self.stream {
                ProducerStream::Host(stream) => stream
                    .get_last_error
                    .map_or(ptr::null(), |get_last_error| get_last_error(stream)),
                ProducerStream::Device(stream) => stream
                    .get_last_error
                    .map_or(ptr::null(), |get_last_error| get_last_error(stream)),
            }
        };
        ArrowStreamError {
            errno,
            message: (!text.is_null())
                // SAFETY: a non-null last error is a NUL-terminated string
                // valid until the next call on the stream.
                .then(|| {
                    unsafe { CStr::from_ptr(text) }
                        .to_string_lossy()
                        .into_owned()
                }),
        }
    }
}

impl Drop for ArrowStreamReader {
    fn drop(&mut self) {
        // SAFETY: the reader owns the stream and releases it once.
        unsafe {
            match &mut self.stream {
                ProducerStream::Host(stream) => {
                    if let Some(release) = stream.release {
                        release(stream);
                    }
                }
                ProducerStream::Device(stream) => {
                    if let Some(release) = stream.release {
                        release(stream);
                    }
                }
            }
        }
    }
}
