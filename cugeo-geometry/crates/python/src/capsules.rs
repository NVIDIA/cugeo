// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrow PyCapsules: each owns one boxed Arrow C structure under the name
//! the Arrow PyCapsule interface specifies, and its destructor releases the
//! structure when the consumer did not move it out.

use cugeo_geometry_execution::data::arrow::{
    release_array, release_device_array, release_schema, ArrowArray, ArrowArrayStream,
    ArrowDeviceArray, ArrowDeviceArrayStream, ArrowSchema,
};
use pyo3::{ffi, prelude::*};
use std::ffi::CStr;

pub(crate) const SCHEMA: &CStr = c"arrow_schema";
pub(crate) const ARRAY: &CStr = c"arrow_array";
pub(crate) const DEVICE_ARRAY: &CStr = c"arrow_device_array";
pub(crate) const ARRAY_STREAM: &CStr = c"arrow_array_stream";
pub(crate) const DEVICE_ARRAY_STREAM: &CStr = c"arrow_device_array_stream";

/// A structure a capsule owns and releases unless it was moved out.
pub(crate) trait CapsuleRoot: Sized {
    const NAME: &'static CStr;
    /// Release a live root; a no-op on a released one.
    fn release(&mut self);
    /// Whether the root is live (not released).
    fn is_live(&self) -> bool;
}

impl CapsuleRoot for ArrowSchema {
    const NAME: &'static CStr = SCHEMA;
    fn release(&mut self) {
        // SAFETY: the capsule owns this root; a moved-out root is marked
        // released and the call is a no-op.
        unsafe { release_schema(self) };
    }
    fn is_live(&self) -> bool {
        self.release.is_some()
    }
}

impl CapsuleRoot for ArrowArray {
    const NAME: &'static CStr = ARRAY;
    fn release(&mut self) {
        // SAFETY: as for `ArrowSchema`.
        unsafe { release_array(self) };
    }
    fn is_live(&self) -> bool {
        self.release.is_some()
    }
}

impl CapsuleRoot for ArrowDeviceArray {
    const NAME: &'static CStr = DEVICE_ARRAY;
    fn release(&mut self) {
        // SAFETY: as for `ArrowSchema`.
        unsafe { release_device_array(self) };
    }
    fn is_live(&self) -> bool {
        self.array.release.is_some()
    }
}

impl CapsuleRoot for ArrowArrayStream {
    const NAME: &'static CStr = ARRAY_STREAM;
    fn release(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: the capsule owns this live stream.
            unsafe { release(self) };
        }
    }
    fn is_live(&self) -> bool {
        self.release.is_some()
    }
}

impl CapsuleRoot for ArrowDeviceArrayStream {
    const NAME: &'static CStr = DEVICE_ARRAY_STREAM;
    fn release(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: the capsule owns this live stream.
            unsafe { release(self) };
        }
    }
    fn is_live(&self) -> bool {
        self.release.is_some()
    }
}

/// Release a root the consumer left in its capsule. A device root's release
/// waits for its synchronization event and may free a native result, so it
/// runs with the GIL released when the interpreter allows it.
unsafe extern "C" fn destroy<T: CapsuleRoot>(capsule: *mut ffi::PyObject) {
    // SAFETY: CPython calls the destructor with the capsule this module made
    // under `T::NAME`, holding the GIL.
    let pointer = unsafe { ffi::PyCapsule_GetPointer(capsule, T::NAME.as_ptr()) };
    if pointer.is_null() {
        // SAFETY: the GIL is held; the failed lookup set an exception.
        unsafe { ffi::PyErr_Clear() };
        return;
    }
    struct Unattached<T>(Box<T>);
    // SAFETY: the root is owned by this destructor alone, and an Arrow root's
    // release may run on any thread of the process.
    unsafe impl<T> Send for Unattached<T> {}
    // SAFETY: the pointer came from `Box::into_raw` in `new_capsule`.
    let mut root = Unattached(unsafe { Box::from_raw(pointer.cast::<T>()) });
    let unattached = &mut root;
    let release = move || {
        let root = unattached;
        root.0.release();
    };
    if Python::try_attach(|py| py.detach(release)).is_none() {
        root.0.release();
    }
}

/// A capsule named `T::NAME` that owns `root`.
pub(crate) fn new_capsule<T: CapsuleRoot>(py: Python<'_>, root: T) -> PyResult<Bound<'_, PyAny>> {
    let pointer = Box::into_raw(Box::new(root));
    // SAFETY: the name is static and the destructor matches the pointer.
    let capsule =
        unsafe { ffi::PyCapsule_New(pointer.cast(), T::NAME.as_ptr(), Some(destroy::<T>)) };
    if capsule.is_null() {
        // SAFETY: the capsule was not created, so this is the only owner.
        let mut root = unsafe { Box::from_raw(pointer) };
        root.release();
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `PyCapsule_New` returned a new reference.
    Ok(unsafe { Bound::from_owned_ptr(py, capsule) })
}

/// Move the root out of `capsule`, a capsule named `T::NAME` from any
/// producer, leaving a released root behind so the producer's destructor
/// does nothing. The caller owns the returned root and its release. A
/// capsule of another name, or one already moved out of, is a ValueError.
pub(crate) fn take_capsule<T: CapsuleRoot + Default>(capsule: &Bound<'_, PyAny>) -> PyResult<T> {
    let py = capsule.py();
    // SAFETY: the GIL is held and `capsule` is a live object.
    let pointer = unsafe { ffi::PyCapsule_GetPointer(capsule.as_ptr(), T::NAME.as_ptr()) };
    if pointer.is_null() {
        return Err(PyErr::take(py).unwrap_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "expected a {} capsule",
                T::NAME.to_string_lossy()
            ))
        }));
    }
    let pointer = pointer.cast::<T>();
    // SAFETY: a capsule of this name holds a `T` per the Arrow PyCapsule
    // interface; the consumer moves it out and marks the original released.
    let root = unsafe { std::ptr::replace(pointer, T::default()) };
    if !root.is_live() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "the {} capsule was already consumed",
            T::NAME.to_string_lossy()
        )));
    }
    Ok(root)
}

/// Retain Python producer/conversion owners and release the moved original
/// array with the GIL, on whichever thread releases the registration.
pub(crate) fn retain_python_producer(
    mut device: ArrowDeviceArray,
    owner: Py<PyAny>,
) -> ArrowDeviceArray {
    struct Owner {
        original: ArrowArray,
        _python: Py<PyAny>,
    }
    unsafe extern "C" fn release(array: *mut ArrowArray) {
        // SAFETY: this callback owns the wrapper's private Owner exactly once.
        let array = unsafe { &mut *array };
        if array.release.take().is_none() {
            return;
        }
        let pointer = std::mem::replace(&mut array.private_data, std::ptr::null_mut());
        let _ = Python::try_attach(|_| {
            // SAFETY: retain_python_producer allocated this Owner; the public
            // producer callback alone interprets its original private_data.
            let mut owner = unsafe { Box::from_raw(pointer.cast::<Owner>()) };
            unsafe { release_array(&mut owner.original) };
            drop(owner);
        });
    }
    let original = std::mem::take(&mut device.array);
    device.array = ArrowArray {
        length: original.length,
        null_count: original.null_count,
        offset: original.offset,
        n_buffers: original.n_buffers,
        n_children: original.n_children,
        buffers: original.buffers,
        children: original.children,
        dictionary: original.dictionary,
        release: Some(release),
        private_data: Box::into_raw(Box::new(Owner {
            original,
            _python: owner,
        }))
        .cast(),
    };
    device
}
