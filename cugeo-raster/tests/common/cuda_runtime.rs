// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CUDA runtime and driver bindings and owners of device memory, streams and
//! primary contexts for integration tests. A failed call outside `Drop` panics
//! with the operation it names; the destructors ignore the status of their
//! context restore and release, stream destroy and free.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_STREAM_NON_BLOCKING: c_uint = 1;

#[link(name = "cudart")]
extern "C" {
    pub fn cudaSetDevice(device: c_int) -> c_int;
    pub fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn cudaFree(pointer: *mut c_void) -> c_int;
    pub fn cudaMemcpy(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: c_int,
    ) -> c_int;
    pub fn cudaMemcpyAsync(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub fn cudaMemset(destination: *mut c_void, value: c_int, bytes: usize) -> c_int;
    pub fn cudaMemsetAsync(
        destination: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: c_uint) -> c_int;
    pub fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
    pub fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    pub fn cudaGetErrorString(code: c_int) -> *const c_char;
}

#[link(name = "cuda")]
extern "C" {
    pub fn cuInit(flags: c_uint) -> c_int;
    pub fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
    pub fn cuDevicePrimaryCtxRetain(context: *mut *mut c_void, device: c_int) -> c_int;
    pub fn cuDevicePrimaryCtxRelease(device: c_int) -> c_int;
    pub fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    pub fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
}

pub fn check_runtime(code: c_int, operation: &str) {
    if code == 0 {
        return;
    }
    let detail = unsafe {
        let pointer = cudaGetErrorString(code);
        if pointer.is_null() {
            format!("CUDA runtime code {code}")
        } else {
            CStr::from_ptr(pointer).to_string_lossy().into_owned()
        }
    };
    panic!("{operation}: {detail}");
}

pub fn check_driver(code: c_int, operation: &str) {
    assert_eq!(code, 0, "{operation} failed with CUDA driver code {code}");
}

/// The calling thread's current CUDA context, which must exist.
pub fn current_context() -> usize {
    let mut context = ptr::null_mut();
    check_driver(
        unsafe { cuCtxGetCurrent(&mut context) },
        "query current CUDA context",
    );
    assert!(!context.is_null());
    context as usize
}

/// A retained device primary context, current on the thread that retained
/// it; dropping it makes it current again and releases it.
pub struct PrimaryContext {
    device: c_int,
    handle: *mut c_void,
}

impl PrimaryContext {
    pub fn retain(ordinal: c_int) -> Self {
        check_driver(unsafe { cuInit(0) }, "initialize CUDA driver");
        let mut device = 0;
        check_driver(
            unsafe { cuDeviceGet(&mut device, ordinal) },
            "resolve CUDA device",
        );
        let mut handle = ptr::null_mut();
        check_driver(
            unsafe { cuDevicePrimaryCtxRetain(&mut handle, device) },
            "retain CUDA primary context",
        );
        assert!(!handle.is_null());
        check_driver(
            unsafe { cuCtxSetCurrent(handle) },
            "make CUDA primary context current",
        );
        Self { device, handle }
    }

    pub fn raw(&self) -> usize {
        self.handle as usize
    }

    pub fn make_current(&self) {
        check_driver(
            unsafe { cuCtxSetCurrent(self.handle) },
            "restore CUDA primary context",
        );
    }
}

impl Drop for PrimaryContext {
    fn drop(&mut self) {
        let _ = unsafe { cuCtxSetCurrent(self.handle) };
        let _ = unsafe { cuDevicePrimaryCtxRelease(self.device) };
    }
}

/// A non-blocking CUDA stream, destroyed on drop.
pub struct Stream(*mut c_void);

impl Stream {
    pub fn non_blocking() -> Self {
        let mut stream = ptr::null_mut();
        check_runtime(
            unsafe { cudaStreamCreateWithFlags(&mut stream, CUDA_STREAM_NON_BLOCKING) },
            "create non-default CUDA stream",
        );
        assert!(!stream.is_null());
        Self(stream)
    }

    pub fn raw(&self) -> usize {
        self.0 as usize
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.0
    }

    pub fn synchronize(&self) {
        check_runtime(
            unsafe { cudaStreamSynchronize(self.0) },
            "synchronize non-default CUDA stream",
        );
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = unsafe { cudaStreamDestroy(self.0) };
        }
    }
}

/// A `cudaMalloc` allocation of `bytes > 0` bytes, freed on drop. The copies
/// are synchronous `cudaMemcpy` and `cudaMemset` calls, which run on the legacy
/// default stream.
pub struct DeviceBuffer {
    pub pointer: *mut c_void,
    pub bytes: usize,
}

impl DeviceBuffer {
    pub fn new(bytes: usize) -> Self {
        assert!(bytes > 0);
        let mut pointer = ptr::null_mut();
        check_runtime(
            unsafe { cudaMalloc(&mut pointer, bytes) },
            "allocate CUDA memory",
        );
        assert!(!pointer.is_null());
        Self { pointer, bytes }
    }

    pub fn zeroed(bytes: usize) -> Self {
        let buffer = Self::new(bytes);
        buffer.zero();
        buffer
    }

    pub fn from_slice<T>(values: &[T]) -> Self {
        let buffer = Self::new(std::mem::size_of_val(values));
        buffer.copy_from(values);
        buffer
    }

    pub fn copy_from<T>(&self, values: &[T]) {
        let bytes = std::mem::size_of_val(values);
        assert!(bytes <= self.bytes);
        check_runtime(
            unsafe {
                cudaMemcpy(
                    self.pointer,
                    values.as_ptr().cast(),
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "copy host data to CUDA memory",
        );
    }

    pub fn copy_to<T>(&self, values: &mut [T]) {
        self.copy_to_offset(0, values);
    }

    pub fn copy_to_offset<T>(&self, offset: usize, values: &mut [T]) {
        let bytes = std::mem::size_of_val(values);
        assert!(offset
            .checked_add(bytes)
            .is_some_and(|end| end <= self.bytes));
        check_runtime(
            unsafe {
                cudaMemcpy(
                    values.as_mut_ptr().cast(),
                    self.at(offset),
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "copy CUDA memory to host",
        );
    }

    /// Every byte of the allocation.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0_u8; self.bytes];
        self.copy_to(&mut bytes);
        bytes
    }

    pub fn zero(&self) {
        check_runtime(
            unsafe { cudaMemset(self.pointer, 0, self.bytes) },
            "zero CUDA memory",
        );
    }

    pub fn at(&self, offset: usize) -> *mut c_void {
        assert!(offset <= self.bytes);
        (self.pointer as usize + offset) as *mut c_void
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.pointer.is_null() {
            let _ = unsafe { cudaFree(self.pointer) };
        }
    }
}
