// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A caller's device memory resource as the `CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE`
//! `cugeo_geometry_cudf_allocator` every context of a runtime allocates from
//! (`cugeo_geometry_cudf_context_desc.device_allocator`), and the reference each context
//! holds on the resource until the backend's release. With the
//! `test-device-allocator` feature, also a test allocator loaded from a
//! library (the cugeo-geometry-cudf backend's `tests/host_allocator_library.cpp`).
//!
//! The caller owns the resource memory; the native context accounts and
//! limits allocations through it.

use crate::contain_panic;
use crate::data::c_abi::{
    CugeoGeometryCudfAllocator, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
    CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE, CUGEO_GEOMETRY_CUDF_SUCCESS,
};
use std::{
    ffi::c_void,
    fmt,
    ptr::{self, NonNull},
    sync::Arc,
};

/// A stream-ordered device memory resource a caller supplies for a session.
///
/// Every device byte the session's native context allocates (inputs, query
/// and scratch memory, results and their device exports, the spatial SDK's
/// geometry and scratch, and the libcudf temporaries the backend routes)
/// comes from it, charged to the context's accounting and limit. A context
/// holds a reference to the resource until its last allocation through it
/// is freed and the context, its results and exports are released, so the
/// resource outlives them; a panic in dropping the resource there is
/// contained. Methods may be called from any thread, concurrently, and must
/// not call back into cuGeo.
pub trait DeviceMemoryResource: Send + Sync {
    /// `bytes` (nonzero) of device memory on the session's device, aligned
    /// to `alignment`, usable in stream order on `stream` (a `CUstream`; 0 is
    /// CUDA's legacy default stream). `None` refuses the allocation: the
    /// query spills, retries smaller or fails as out of device memory, as
    /// when the device itself is exhausted. A panic counts as a refusal.
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>>;

    /// Frees an allocation from `allocate` with the same `bytes` and
    /// `alignment`, in stream order on `stream`. The session releases its
    /// charge and ownership at the call even if the callback panics. The
    /// session contains the panic.
    fn deallocate(&self, pointer: NonNull<c_void>, bytes: u64, alignment: u64, stream: usize);

    /// Bytes `allocate` can still lend from device memory the resource holds
    /// and has not lent, such as a pool's free reserve. The session adds them
    /// to the device's free bytes wherever it sizes work (envelopes, spill
    /// decisions, the spatial SDK's room); `None` (the default) adds nothing,
    /// so a resource that holds most of the device leaves the session little
    /// room. An overstatement is safe: work that finds less than promised is
    /// refused by `allocate` and spills or retries. A panic counts as `None`.
    fn available_bytes(&self) -> Option<u64> {
        None
    }
}

/// The device allocator the contexts of a runtime allocate from.
#[derive(Clone)]
pub struct CallerDeviceAllocator(Source);

#[derive(Clone)]
enum Source {
    Resource(Arc<dyn DeviceMemoryResource>),
    /// A loaded library's allocator, valid for the life of the process.
    #[cfg(feature = "test-device-allocator")]
    Raw(usize),
}

impl fmt::Debug for CallerDeviceAllocator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Source::Resource(resource) => formatter
                .debug_tuple("CallerDeviceAllocator")
                .field(&format_args!("{:p}", Arc::as_ptr(resource)))
                .finish(),
            #[cfg(feature = "test-device-allocator")]
            Source::Raw(allocator) => formatter
                .debug_tuple("CallerDeviceAllocator")
                .field(&format_args!("{allocator:#x}"))
                .finish(),
        }
    }
}

type Shared = Arc<dyn DeviceMemoryResource>;

unsafe extern "C" fn allocate(
    user_data: *mut c_void,
    bytes: u64,
    alignment: u64,
    stream: usize,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() {
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    if bytes == 0 {
        // SAFETY: the backend passes writable output storage.
        unsafe { *out = ptr::null_mut() };
        return CUGEO_GEOMETRY_CUDF_SUCCESS;
    }
    // SAFETY: user_data is the boxed resource `ContextAllocator` made, live
    // until `release`.
    let resource = unsafe { &*(user_data as *const Shared) };
    match contain_panic(|| resource.allocate(bytes, alignment, stream)) {
        Ok(Some(pointer)) => {
            // SAFETY: as above.
            unsafe { *out = pointer.as_ptr() };
            CUGEO_GEOMETRY_CUDF_SUCCESS
        }
        Ok(None) | Err(_) => CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
    }
}

unsafe extern "C" fn deallocate(
    user_data: *mut c_void,
    pointer: *mut c_void,
    bytes: u64,
    alignment: u64,
    stream: usize,
) {
    let Some(pointer) = NonNull::new(pointer) else {
        return;
    };
    // SAFETY: as in `allocate`.
    let resource = unsafe { &*(user_data as *const Shared) };
    let _ = contain_panic(|| resource.deallocate(pointer, bytes, alignment, stream));
}

unsafe extern "C" fn available(user_data: *mut c_void, bytes: *mut u64) -> i32 {
    if bytes.is_null() {
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    // SAFETY: as in `allocate`.
    let resource = unsafe { &*(user_data as *const Shared) };
    match contain_panic(|| resource.available_bytes()) {
        Ok(Some(free)) => {
            // SAFETY: the backend passes writable output storage.
            unsafe { *bytes = free };
            CUGEO_GEOMETRY_CUDF_SUCCESS
        }
        Ok(None) | Err(_) => CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
    }
}

unsafe extern "C" fn release(user_data: *mut c_void) {
    // SAFETY: the backend calls release once, after the last use of
    // user_data, which `ContextAllocator::created` handed over.
    let resource = unsafe { Box::from_raw(user_data as *mut Shared) };
    let _ = contain_panic(|| drop(resource));
}

impl CallerDeviceAllocator {
    /// Allocates every context's device memory from `resource`.
    pub fn new(resource: Arc<dyn DeviceMemoryResource>) -> Self {
        Self(Source::Resource(resource))
    }

    /// Loads `path` and asks it for its allocator on `device`.
    ///
    /// # Safety
    ///
    /// `path` must export `cugeo_geometry_cudf_test_host_allocator` with the signature of
    /// `tests/host_allocator_library.cpp` in the cugeo-geometry-cudf backend, and
    /// its allocator must satisfy `cugeo_geometry_cudf_allocator`'s contract.
    #[cfg(feature = "test-device-allocator")]
    ///
    /// # Errors
    /// Returns loader/symbol error text or an allocator-unavailable error when
    /// the entry returns nonzero or a null allocator.
    pub unsafe fn load(path: &std::path::Path, device: i32) -> Result<Self, String> {
        use libc::{RTLD_NODELETE, RTLD_NOW};
        use libloading::os::unix::Library;
        type Entry = unsafe extern "C" fn(i32, *mut *const CugeoGeometryCudfAllocator) -> i32;
        let library = unsafe { Library::open(Some(path), RTLD_NOW | RTLD_NODELETE) }
            .map_err(|error| format!("load {}: {error}", path.display()))?;
        let entry = unsafe { library.get::<Entry>(b"cugeo_geometry_cudf_test_host_allocator\0") }
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let mut allocator = ptr::null();
        // SAFETY: the caller vouches for the entry point; the output is
        // exclusive local storage.
        let status = unsafe { entry(device, &mut allocator) };
        if status != 0 || allocator.is_null() {
            return Err(format!(
                "{}: allocator unavailable ({status})",
                path.display()
            ));
        }
        Ok(Self(Source::Raw(allocator as usize)))
    }

    /// What the resource reports it can still lend (see
    /// [`DeviceMemoryResource::available_bytes`]); 0 when it reports nothing.
    pub fn available_bytes(&self) -> u64 {
        match &self.0 {
            Source::Resource(resource) => contain_panic(|| resource.available_bytes())
                .ok()
                .flatten()
                .unwrap_or(0),
            #[cfg(feature = "test-device-allocator")]
            Source::Raw(allocator) => {
                // SAFETY: the loaded allocator stays valid for the process.
                let allocator = unsafe { &*(*allocator as *const CugeoGeometryCudfAllocator) };
                let Some(callback) = allocator.available else {
                    return 0;
                };
                let mut bytes = 0;
                // SAFETY: the allocator's contract; the output is local.
                let status = unsafe { callback(allocator.user_data, &mut bytes) };
                if status == CUGEO_GEOMETRY_CUDF_SUCCESS {
                    bytes
                } else {
                    0
                }
            }
        }
    }

    /// The descriptor for one `cugeo_geometry_cudf_context_create`.
    pub(super) fn for_context(&self) -> ContextAllocator {
        match &self.0 {
            Source::Resource(resource) => {
                let user_data = Box::into_raw(Box::new(Arc::clone(resource))) as *mut c_void;
                ContextAllocator {
                    descriptor: CugeoGeometryCudfAllocator {
                        kind: CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE,
                        user_data,
                        allocate: Some(allocate),
                        deallocate: Some(deallocate),
                        release: Some(release),
                        available: Some(available),
                        ..CugeoGeometryCudfAllocator::new()
                    },
                    owned: true,
                }
            }
            #[cfg(feature = "test-device-allocator")]
            Source::Raw(allocator) => ContextAllocator {
                // SAFETY: the loaded allocator stays valid for the process.
                descriptor: unsafe { *(*allocator as *const CugeoGeometryCudfAllocator) },
                owned: false,
            },
        }
    }
}

/// A `cugeo_geometry_cudf_allocator` for one context creation. Until [`Self::created`],
/// dropping it frees the context's reference to the resource, as the backend
/// never calls release for a failed creation; after, the backend's release
/// frees it.
pub(super) struct ContextAllocator {
    descriptor: CugeoGeometryCudfAllocator,
    owned: bool,
}

impl ContextAllocator {
    pub(super) fn descriptor(&self) -> *const CugeoGeometryCudfAllocator {
        &self.descriptor
    }

    /// The context was created: its release frees the reference.
    pub(super) fn created(mut self) {
        self.owned = false;
    }
}

impl Drop for ContextAllocator {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: the context was never created, so nothing else holds
            // user_data.
            unsafe { release(self.descriptor.user_data) };
        }
    }
}
