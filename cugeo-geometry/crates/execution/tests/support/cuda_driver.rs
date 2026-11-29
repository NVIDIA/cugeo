// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The CUDA driver calls the parity tests make on the contexts, streams and
//! allocations cugeo-geometry-cudf reports or imports, through `libcuda.so.1`.

use super::*;

#[cfg(feature = "cudf-request")]
pub type CuInit = unsafe extern "C" fn(u32) -> i32;
pub type CuCtxPushCurrent = unsafe extern "C" fn(usize) -> i32;
pub type CuCtxPopCurrent = unsafe extern "C" fn(*mut usize) -> i32;
pub type CuCtxGetCurrent = unsafe extern "C" fn(*mut usize) -> i32;
pub type CuDeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
pub type CuDeviceGetCount = unsafe extern "C" fn(*mut i32) -> i32;
pub type CuCtxCreate = unsafe extern "C" fn(*mut usize, u32, i32) -> i32;
pub type CuCtxDestroy = unsafe extern "C" fn(usize) -> i32;
pub type CuStreamCreate = unsafe extern "C" fn(*mut usize, u32) -> i32;
pub type CuStreamDestroy = unsafe extern "C" fn(usize) -> i32;
pub type CuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> i32;
pub type CuMemFree = unsafe extern "C" fn(u64) -> i32;
pub type CuMemcpyHtoDAsync = unsafe extern "C" fn(u64, *const c_void, usize, usize) -> i32;
pub type CuMemcpyDtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, usize) -> i32;
pub type CuMemsetD8Async = unsafe extern "C" fn(u64, u8, usize, usize) -> i32;
pub type CuStreamSynchronize = unsafe extern "C" fn(usize) -> i32;

pub struct CudaDriver {
    pub library: Library,
}

impl CudaDriver {
    pub fn load() -> Self {
        // SAFETY: libcuda is the process CUDA driver selected by the native
        // backend. The library remains loaded for every resolved call below.
        let library = unsafe { Library::new("libcuda.so.1") }
            .expect("live execution requires the CUDA driver library");
        Self { library }
    }

    pub fn push(&self, context: usize) {
        // SAFETY: `context` is the live exact context reported by cugeo-geometry-cudf.
        let status = unsafe {
            self.library
                .get::<CuCtxPushCurrent>(b"cuCtxPushCurrent_v2\0")
                .expect("CUDA driver is missing cuCtxPushCurrent_v2")(context)
        };
        assert_eq!(status, 0, "cuCtxPushCurrent_v2 failed with {status}");
    }

    pub fn pop(&self, expected: usize) {
        let mut popped = 0;
        // SAFETY: paired with `push` on this thread; output storage is live.
        let status = unsafe {
            self.library
                .get::<CuCtxPopCurrent>(b"cuCtxPopCurrent_v2\0")
                .expect("CUDA driver is missing cuCtxPopCurrent_v2")(&mut popped)
        };
        assert_eq!(status, 0, "cuCtxPopCurrent_v2 failed with {status}");
        assert_eq!(popped, expected, "CUDA driver popped a different context");
    }

    pub fn current(&self) -> usize {
        let mut context = 0;
        // SAFETY: output storage is live and the query does not mutate the
        // current thread's CUDA context stack.
        let status = unsafe {
            self.library
                .get::<CuCtxGetCurrent>(b"cuCtxGetCurrent\0")
                .expect("CUDA driver is missing cuCtxGetCurrent")(&mut context)
        };
        assert_eq!(status, 0, "cuCtxGetCurrent failed with {status}");
        context
    }

    pub fn with_current<T>(&self, context: usize, call: impl FnOnce() -> T) -> T {
        self.push(context);
        assert_eq!(
            self.current(),
            context,
            "foreign CUDA context was not current"
        );
        let output = call();
        assert_eq!(
            self.current(),
            context,
            "cugeo-geometry-cudf did not restore the caller CUDA context"
        );
        self.pop(context);
        output
    }

    pub fn device_count(&self) -> i32 {
        let mut count = 0;
        // SAFETY: output storage is live and the driver has already been
        // initialized by public native context creation.
        let status = unsafe {
            self.library
                .get::<CuDeviceGetCount>(b"cuDeviceGetCount\0")
                .expect("CUDA driver is missing cuDeviceGetCount")(&mut count)
        };
        assert_eq!(status, 0, "cuDeviceGetCount failed with {status}");
        assert!(
            count > 0,
            "live execution requires at least one CUDA device"
        );
        count
    }

    pub fn create_stream(&self, context: usize) -> usize {
        const CU_STREAM_NON_BLOCKING: u32 = 1;
        self.push(context);
        let mut stream = 0;
        // SAFETY: the exact context is current, output storage is live, and the
        // nonblocking flag is a CUDA Driver API constant.
        let status = unsafe {
            self.library
                .get::<CuStreamCreate>(b"cuStreamCreate\0")
                .expect("CUDA driver is missing cuStreamCreate")(
                &mut stream,
                CU_STREAM_NON_BLOCKING,
            )
        };
        self.pop(context);
        assert_eq!(status, 0, "cuStreamCreate failed with {status}");
        assert_ne!(stream, 0);
        stream
    }

    #[cfg(feature = "cudf-request")]
    pub fn init(&self) {
        // SAFETY: cuInit takes no pointers and may be called any number of times.
        let status = unsafe {
            self.library
                .get::<CuInit>(b"cuInit\0")
                .expect("CUDA driver is missing cuInit")(0)
        };
        assert_eq!(status, 0, "cuInit failed with {status}");
    }

    pub fn create_secondary_context(&self, device_ordinal: i32) -> usize {
        let mut device = 0;
        // SAFETY: output storage is live and the ordinal came from the public
        // context info returned by the same CUDA driver-backed process.
        let status = unsafe {
            self.library
                .get::<CuDeviceGet>(b"cuDeviceGet\0")
                .expect("CUDA driver is missing cuDeviceGet")(
                &mut device, device_ordinal
            )
        };
        assert_eq!(status, 0, "cuDeviceGet failed with {status}");
        let mut context = 0;
        // SAFETY: `device` is live and output storage is valid. The new
        // secondary context is used only to construct a foreign-stream probe.
        let status = unsafe {
            self.library
                .get::<CuCtxCreate>(b"cuCtxCreate_v2\0")
                .expect("CUDA driver is missing cuCtxCreate_v2")(&mut context, 0, device)
        };
        assert_eq!(status, 0, "cuCtxCreate_v2 failed with {status}");
        assert_ne!(context, 0);
        self.pop(context);
        context
    }

    pub fn destroy_context(&self, context: usize) {
        // SAFETY: the context is not current, all of its streams have already
        // been destroyed, and this is its first and only destruction.
        let status = unsafe {
            self.library
                .get::<CuCtxDestroy>(b"cuCtxDestroy_v2\0")
                .expect("CUDA driver is missing cuCtxDestroy_v2")(context)
        };
        assert_eq!(status, 0, "cuCtxDestroy_v2 failed with {status}");
    }

    pub fn copy_to_host_async(
        &self,
        context: usize,
        stream: usize,
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
    ) {
        self.push(context);
        // SAFETY: the live result lease retains `source`; `destination` remains
        // live until lease release synchronizes `stream` below.
        let status = unsafe {
            self.library
                .get::<CuMemcpyDtoHAsync>(b"cuMemcpyDtoHAsync_v2\0")
                .expect("CUDA driver is missing cuMemcpyDtoHAsync_v2")(
                destination,
                source as usize as u64,
                bytes,
                stream,
            )
        };
        self.pop(context);
        assert_eq!(status, 0, "cuMemcpyDtoHAsync_v2 failed with {status}");
    }

    pub fn allocate(&self, context: usize, bytes: usize) -> u64 {
        self.push(context);
        let mut allocation = 0;
        // SAFETY: the exact context is current and output storage is live.
        let status = unsafe {
            self.library
                .get::<CuMemAlloc>(b"cuMemAlloc_v2\0")
                .expect("CUDA driver is missing cuMemAlloc_v2")(&mut allocation, bytes)
        };
        self.pop(context);
        assert_eq!(status, 0, "cuMemAlloc_v2 failed with {status}");
        assert_ne!(allocation, 0);
        allocation
    }

    pub fn copy_to_device_async(
        &self,
        context: usize,
        stream: usize,
        destination: u64,
        source: *const c_void,
        bytes: usize,
    ) {
        self.push(context);
        // SAFETY: the source remains live until the imported table has consumed
        // the producer stream, and the device allocation is at least `bytes`.
        let status = unsafe {
            self.library
                .get::<CuMemcpyHtoDAsync>(b"cuMemcpyHtoDAsync_v2\0")
                .expect("CUDA driver is missing cuMemcpyHtoDAsync_v2")(
                destination,
                source,
                bytes,
                stream,
            )
        };
        self.pop(context);
        assert_eq!(status, 0, "cuMemcpyHtoDAsync_v2 failed with {status}");
    }

    pub fn free(&self, context: usize, allocation: u64) {
        self.push(context);
        // SAFETY: every consumer dependency has retired and this test frees
        // each live allocation exactly once in its owning context.
        let status = unsafe {
            self.library
                .get::<CuMemFree>(b"cuMemFree_v2\0")
                .expect("CUDA driver is missing cuMemFree_v2")(allocation)
        };
        self.pop(context);
        assert_eq!(status, 0, "cuMemFree_v2 failed with {status}");
    }

    /// Writes `value` to the `bytes` at `destination` on `stream`, complete
    /// when this returns.
    pub fn fill(&self, context: usize, stream: usize, destination: u64, value: u8, bytes: usize) {
        self.push(context);
        // SAFETY: the caller owns the live allocation of at least `bytes` and
        // no native work still reads it; the exact context is current.
        let status = unsafe {
            let status = self
                .library
                .get::<CuMemsetD8Async>(b"cuMemsetD8Async\0")
                .expect("CUDA driver is missing cuMemsetD8Async")(
                destination,
                value,
                bytes,
                stream,
            );
            if status == 0 {
                self.library
                    .get::<CuStreamSynchronize>(b"cuStreamSynchronize\0")
                    .expect("CUDA driver is missing cuStreamSynchronize")(stream)
            } else {
                status
            }
        };
        self.pop(context);
        assert_eq!(
            status, 0,
            "cuMemsetD8Async or cuStreamSynchronize failed with {status}"
        );
    }

    pub fn destroy_stream(&self, context: usize, stream: usize) {
        self.push(context);
        // SAFETY: lease release has synchronized the live stream, and the exact
        // owner context is current for destruction.
        let status = unsafe {
            self.library
                .get::<CuStreamDestroy>(b"cuStreamDestroy_v2\0")
                .expect("CUDA driver is missing cuStreamDestroy_v2")(stream)
        };
        self.pop(context);
        assert_eq!(status, 0, "cuStreamDestroy_v2 failed with {status}");
    }
}
