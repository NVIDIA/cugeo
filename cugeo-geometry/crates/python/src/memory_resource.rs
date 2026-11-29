// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A session allocator is a `cugeo_device_allocator` capsule or a Python
//! resource. The capsule stays alive until the native context releases the
//! allocator after the session, results and exports are released and its
//! last allocation is freed.
//! Python callbacks attach to the interpreter; a null allocation or exception
//! refuses allocation. `available_bytes` may return None or raise to report
//! no availability. A deallocated block leaves the session even on error.
//! KeyboardInterrupt is reported when native session or result work next
//! finishes, including work in progress;
//! other exceptions except MemoryError are unraisable. During interpreter
//! finalization allocations are refused and frees are skipped.

use cugeo_geometry_execution::native_grouped_request::{
    CallerDeviceAllocator, DeviceMemoryResource,
};
use pyo3::{
    exceptions::{PyKeyboardInterrupt, PyMemoryError, PyTypeError, PyValueError},
    prelude::*,
    types::PyCapsule,
};
use std::{
    ffi::{c_int, c_void, CStr},
    mem::{size_of, ManuallyDrop},
    ptr::NonNull,
    sync::{Arc, Mutex, PoisonError},
};

/// The name of a capsule holding a [`CapsuleAllocator`].
const CAPSULE_NAME: &CStr = c"cugeo_device_allocator";

/// The first KeyboardInterrupt a session's memory resource raised and no
/// call has raised yet. Shared by the session and its results; every session
/// or result call that runs native work takes it when it finishes and raises
/// it in place of its own outcome. Empty for a session without a resource.
#[derive(Clone, Default)]
pub(crate) struct Interrupted(Arc<Mutex<Option<PyErr>>>);

impl Interrupted {
    fn hold(&self, error: PyErr) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert(error);
    }

    /// The held interrupt, which no later call sees.
    pub(crate) fn take(&self) -> Option<PyErr> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

struct PyDeviceResource {
    resource: Py<PyAny>,
    reports_available: bool,
    interrupted: Interrupted,
}

impl PyDeviceResource {
    fn call<R>(&self, run: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<R>) -> Option<R> {
        Python::try_attach(|py| {
            let resource = self.resource.bind(py);
            run(resource)
                .map_err(|error| {
                    if error.is_instance_of::<PyKeyboardInterrupt>(py) {
                        self.interrupted.hold(error);
                    } else if !error.is_instance_of::<PyMemoryError>(py) {
                        error.write_unraisable(py, Some(resource));
                    }
                })
                .ok()
        })
        .flatten()
    }
}

impl DeviceMemoryResource for PyDeviceResource {
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>> {
        let pointer = self.call(|resource| {
            resource
                .call_method1("allocate", (bytes, alignment, stream))?
                .extract::<usize>()
        })?;
        NonNull::new(pointer as *mut c_void)
    }

    fn deallocate(&self, pointer: NonNull<c_void>, bytes: u64, alignment: u64, stream: usize) {
        self.call(|resource| {
            resource
                .call_method1(
                    "deallocate",
                    (pointer.as_ptr() as usize, bytes, alignment, stream),
                )
                .map(drop)
        });
    }

    fn available_bytes(&self) -> Option<u64> {
        if !self.reports_available {
            return None;
        }
        self.call(|resource| {
            resource
                .call_method0("available_bytes")?
                .extract::<Option<u64>>()
        })
        .flatten()
    }
}

/// The C struct a `cugeo_device_allocator` capsule points to:
///
/// ```c
/// typedef struct {
///     size_t struct_size; /* sizeof this struct, or more */
///     void *state;
///     void *(*allocate)(void *state, size_t bytes, size_t alignment,
///                       void *stream);
///     void (*deallocate)(void *state, void *pointer, size_t bytes,
///                        size_t alignment, void *stream);
///     int (*available)(void *state, size_t *bytes); /* optional */
/// } cugeo_device_allocator;
/// ```
///
/// `allocate` returns `bytes` (nonzero) of device memory on the session's
/// device, aligned to `alignment` (a power of two), usable in stream order
/// on `stream` (a `CUstream`; null is the legacy default stream), or null to
/// refuse. `deallocate` frees a block `allocate` returned, with the same
/// `bytes` and `alignment`, in stream order on `stream`; from the call on the
/// block is not the session's. `available`, when not null, sets
/// `*bytes` to what `allocate` can still lend from memory it holds unlent and
/// returns 0; another return reports nothing. The callbacks are called from
/// any thread, concurrently, without the GIL, and must not call into cuGeo.
#[repr(C)]
struct CapsuleAllocator {
    struct_size: usize,
    state: *mut c_void,
    allocate: Option<AllocateFn>,
    deallocate: Option<DeallocateFn>,
    available: Option<AvailableFn>,
}

type AllocateFn = unsafe extern "C" fn(*mut c_void, usize, usize, *mut c_void) -> *mut c_void;
type DeallocateFn = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize, *mut c_void);
type AvailableFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;

/// A capsule's callbacks and state, and the reference that keeps them alive.
struct CapsuleResource {
    state: *mut c_void,
    allocate: AllocateFn,
    deallocate: DeallocateFn,
    available: Option<AvailableFn>,
    capsule: ManuallyDrop<Py<PyCapsule>>,
}

// SAFETY: the capsule's contract makes its callbacks and state usable from
// any thread, concurrently.
unsafe impl Send for CapsuleResource {}
// SAFETY: as above.
unsafe impl Sync for CapsuleResource {}

impl DeviceMemoryResource for CapsuleResource {
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>> {
        let bytes = usize::try_from(bytes).ok()?;
        let alignment = usize::try_from(alignment).ok()?;
        // SAFETY: the capsule's contract; its state lives while this holds the
        // capsule.
        let pointer = NonNull::new(unsafe {
            (self.allocate)(self.state, bytes, alignment, stream as *mut c_void)
        })?;
        if pointer.as_ptr() as usize % alignment != 0 {
            // SAFETY: as above, returning the block allocate lent.
            unsafe {
                (self.deallocate)(
                    self.state,
                    pointer.as_ptr(),
                    bytes,
                    alignment,
                    stream as *mut c_void,
                )
            };
            return None;
        }
        Some(pointer)
    }

    fn deallocate(&self, pointer: NonNull<c_void>, bytes: u64, alignment: u64, stream: usize) {
        // SAFETY: as in `allocate`; bytes and alignment are those of a block
        // allocate lent, so they fit usize.
        unsafe {
            (self.deallocate)(
                self.state,
                pointer.as_ptr(),
                bytes as usize,
                alignment as usize,
                stream as *mut c_void,
            )
        };
    }

    fn available_bytes(&self) -> Option<u64> {
        let available = self.available?;
        let mut bytes = 0usize;
        // SAFETY: as in `allocate`; the output is local storage.
        let status = unsafe { available(self.state, &mut bytes) };
        (status == 0).then_some(bytes as u64)
    }
}

impl Drop for CapsuleResource {
    fn drop(&mut self) {
        // The capsule's destructor frees the state, so it runs here, after the
        // native context's last use of it, and not at some later attach. Once
        // the interpreter is finalizing the reference is left behind.
        Python::try_attach(|_| {
            // SAFETY: dropped once, here.
            unsafe { ManuallyDrop::drop(&mut self.capsule) }
        });
    }
}

/// The allocator of a `cugeo_device_allocator` capsule. A TypeError for a
/// capsule of another name; a ValueError when its struct is smaller than
/// [`CapsuleAllocator`] or lacks `allocate` or `deallocate`.
fn capsule_device_allocator(capsule: &Bound<'_, PyCapsule>) -> PyResult<CallerDeviceAllocator> {
    // SAFETY: the name, when set, is a NUL-terminated string the capsule owns.
    let name = capsule.name()?.map(|name| unsafe { name.as_cstr() });
    if name != Some(CAPSULE_NAME) {
        return Err(PyTypeError::new_err(format!(
            "memory_resource capsule is named {}, not cugeo_device_allocator",
            name.map_or_else(|| "None".to_owned(), |name| format!("{name:?}"))
        )));
    }
    let pointer = capsule.pointer_checked(Some(CAPSULE_NAME))?;
    // SAFETY: a cugeo_device_allocator capsule points to a struct that opens
    // with its size; the whole struct is read only when it is that large.
    let struct_size = unsafe { pointer.cast::<usize>().read() };
    if struct_size < size_of::<CapsuleAllocator>() {
        return Err(PyValueError::new_err(format!(
            "cugeo_device_allocator struct_size is {struct_size}, below {}",
            size_of::<CapsuleAllocator>()
        )));
    }
    // SAFETY: as above.
    let allocator = unsafe { pointer.cast::<CapsuleAllocator>().read() };
    let (Some(allocate), Some(deallocate)) = (allocator.allocate, allocator.deallocate) else {
        return Err(PyValueError::new_err(
            "cugeo_device_allocator needs allocate and deallocate callbacks",
        ));
    };
    Ok(CallerDeviceAllocator::new(Arc::new(CapsuleResource {
        state: allocator.state,
        allocate,
        deallocate,
        available: allocator.available,
        capsule: ManuallyDrop::new(capsule.clone().unbind()),
    })))
}

/// `resource` as a caller device allocator, and where it holds a
/// KeyboardInterrupt it raised. A `cugeo_device_allocator` capsule is read as
/// [`capsule_device_allocator`] reads it and raises nothing to hold. Any other
/// object is a TypeError unless it has callable `allocate` and `deallocate`
/// attributes; a callable `available_bytes` attribute is used when present.
pub(crate) fn caller_device_allocator(
    resource: &Bound<'_, PyAny>,
) -> PyResult<(CallerDeviceAllocator, Interrupted)> {
    if let Ok(capsule) = resource.cast::<PyCapsule>() {
        return Ok((capsule_device_allocator(capsule)?, Interrupted::default()));
    }
    let callable = |name| {
        resource
            .getattr(name)
            .is_ok_and(|method| method.is_callable())
    };
    for name in ["allocate", "deallocate"] {
        if !callable(name) {
            return Err(PyTypeError::new_err(format!(
                "a device memory resource needs a callable {name}"
            )));
        }
    }
    let interrupted = Interrupted::default();
    let allocator = CallerDeviceAllocator::new(Arc::new(PyDeviceResource {
        resource: resource.clone().unbind(),
        reports_available: callable("available_bytes"),
        interrupted: interrupted.clone(),
    }));
    Ok((allocator, interrupted))
}
