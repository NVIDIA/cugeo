// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only CUDA driver ownership. No CUDA crate or toolkit link dependency.
use cugeo_geometry_cuda::{raw, Context, Job};
use libloading::Library;
use std::{
    cell::RefCell,
    ffi::c_void,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
type Set = unsafe extern "C" fn(raw::Handle) -> i32;
type Get = unsafe extern "C" fn(*mut raw::Handle) -> i32;
type Alloc = unsafe extern "C" fn(*mut u64, usize) -> i32;
type Free = unsafe extern "C" fn(u64) -> i32;
type Upload = unsafe extern "C" fn(u64, *const c_void, usize, raw::Handle) -> i32;
type Download = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type Copy = unsafe extern "C" fn(u64, u64, usize, raw::Handle) -> i32;
type Fill = unsafe extern "C" fn(u64, u8, usize, raw::Handle) -> i32;
type StreamCreate = unsafe extern "C" fn(*mut raw::Handle, u32) -> i32;
type HostFn = unsafe extern "C" fn(*mut c_void);
type LaunchHostFunc = unsafe extern "C" fn(raw::Handle, HostFn, *mut c_void) -> i32;
pub struct Cuda {
    set: Set,
    get: Get,
    alloc: Alloc,
    free: Free,
    upload: Upload,
    download: Download,
    copy: Copy,
    fill: Fill,
    stream_create: StreamCreate,
    stream_destroy: Set,
    stream_sync: Set,
    launch_host_func: LaunchHostFunc,
    _library: Library,
}
fn check(status: i32) {
    assert_eq!(status, 0, "CUDA driver failure");
}
impl Cuda {
    pub fn load() -> Rc<Self> {
        unsafe {
            let library = Library::new("libcuda.so.1").unwrap();
            Rc::new(Self {
                set: *library.get(b"cuCtxSetCurrent\0").unwrap(),
                get: *library.get(b"cuCtxGetCurrent\0").unwrap(),
                alloc: *library.get(b"cuMemAlloc_v2\0").unwrap(),
                free: *library.get(b"cuMemFree_v2\0").unwrap(),
                upload: *library.get(b"cuMemcpyHtoDAsync_v2\0").unwrap(),
                download: *library.get(b"cuMemcpyDtoH_v2\0").unwrap(),
                copy: *library.get(b"cuMemcpyDtoDAsync_v2\0").unwrap(),
                fill: *library.get(b"cuMemsetD8Async\0").unwrap(),
                stream_create: *library.get(b"cuStreamCreate\0").unwrap(),
                stream_destroy: *library.get(b"cuStreamDestroy_v2\0").unwrap(),
                stream_sync: *library.get(b"cuStreamSynchronize\0").unwrap(),
                launch_host_func: *library.get(b"cuLaunchHostFunc\0").unwrap(),
                _library: library,
            })
        }
    }
    fn enter(&self, context: raw::Handle) -> Current<'_> {
        let mut previous = std::ptr::null_mut();
        unsafe {
            check((self.get)(&mut previous));
            check((self.set)(context));
        }
        Current {
            cuda: self,
            previous,
        }
    }
}
struct Current<'a> {
    cuda: &'a Cuda,
    previous: raw::Handle,
}
impl Drop for Current<'_> {
    fn drop(&mut self) {
        unsafe {
            check((self.cuda.set)(self.previous));
        }
    }
}
pub struct Buffers {
    pub stream: raw::Handle,
    pub context: raw::Handle,
    #[allow(dead_code)] // Read only by the device-borrow tests.
    pub ordinal: i32,
    cuda: Rc<Cuda>,
    allocations: Vec<u64>,
    gates: RefCell<Vec<Arc<Gate>>>,
    _sdk_context: Context,
}
/// A host function holding a producer stream: work enqueued on the stream
/// after it, and SDK work ordered after the stream, waits until `open`.
#[derive(Default)]
pub struct Gate {
    entered: AtomicBool,
    opened: AtomicBool,
}
impl Gate {
    pub fn entered(&self) -> bool {
        self.entered.load(Ordering::Acquire)
    }
    pub fn open(&self) {
        self.opened.store(true, Ordering::Release);
    }
}
/// Owns a job held behind a gate and opens the gate before the job drops, on
/// every path including unwinding: dropping a held job joins its worker,
/// which cannot finish while the gate is closed.
pub struct HeldJob {
    job: Option<Job>,
    gate: Arc<Gate>,
}
impl HeldJob {
    pub fn new(job: Job, gate: Arc<Gate>) -> Self {
        Self {
            job: Some(job),
            gate,
        }
    }
    pub fn job(&self) -> &Job {
        self.job.as_ref().unwrap()
    }
}
impl Drop for HeldJob {
    fn drop(&mut self) {
        self.gate.open();
        drop(self.job.take());
    }
}
unsafe extern "C" fn hold_stream(data: *mut c_void) {
    // SAFETY: `Buffers` keeps the gate alive until its stream is synchronized.
    let gate = unsafe { &*(data as *const Gate) };
    gate.entered.store(true, Ordering::Release);
    while !gate.opened.load(Ordering::Acquire) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
impl Buffers {
    pub fn new(context: &Context) -> Self {
        let cuda = Cuda::load();
        let identity = context.cuda_identity().unwrap();
        let mut stream = std::ptr::null_mut();
        {
            let _current = cuda.enter(identity.context);
            unsafe {
                check((cuda.stream_create)(&mut stream, 1));
            }
        }
        Self {
            stream,
            context: identity.context,
            ordinal: identity.device_ordinal,
            cuda,
            allocations: vec![],
            gates: RefCell::new(vec![]),
            _sdk_context: context.clone(),
        }
    }
    /// Allocates and fills device storage, complete on return.
    ///
    /// The copy is queued on this producer stream and the stream is then
    /// synchronized. A plain `cuMemcpyHtoD` is not enough: it runs on the
    /// legacy stream, which a non-blocking producer stream does not wait
    /// for, and for pageable sources it may return before its DMA lands, so
    /// later producer-stream work (or SDK work ordered on this stream)
    /// could observe the old bytes.
    pub fn upload<T>(&mut self, values: &[T]) -> u64 {
        let _current = self.cuda.enter(self.context);
        let mut pointer = 0;
        let bytes = std::mem::size_of_val(values);
        unsafe {
            check((self.cuda.alloc)(&mut pointer, bytes.max(1)));
            if bytes > 0 {
                check((self.cuda.upload)(
                    pointer,
                    values.as_ptr().cast(),
                    bytes,
                    self.stream,
                ));
                check((self.cuda.stream_sync)(self.stream));
            }
        }
        self.allocations.push(pointer);
        pointer
    }
    /// Enqueue a host function that holds this stream until the returned
    /// gate opens. Wrap a job submitted behind it in [`HeldJob`].
    pub fn hold(&self) -> Arc<Gate> {
        let gate = Arc::new(Gate::default());
        self.gates.borrow_mut().push(gate.clone());
        let _current = self.cuda.enter(self.context);
        unsafe {
            check((self.cuda.launch_host_func)(
                self.stream,
                hold_stream,
                Arc::as_ptr(&gate) as *mut c_void,
            ));
        }
        gate
    }
    pub fn fill_async(&self, pointer: u64, value: u8, bytes: usize) {
        let _current = self.cuda.enter(self.context);
        unsafe {
            check((self.cuda.fill)(pointer, value, bytes, self.stream));
        }
    }
    pub fn copy_async(&self, destination: u64, source: *const c_void, bytes: usize) {
        let _current = self.cuda.enter(self.context);
        unsafe {
            check((self.cuda.copy)(
                destination,
                source as u64,
                bytes,
                self.stream,
            ));
        }
    }
    pub fn synchronize(&self) {
        let _current = self.cuda.enter(self.context);
        unsafe {
            check((self.cuda.stream_sync)(self.stream));
        }
    }
    /// Synchronous legacy-stream read. It deliberately does not wait for
    /// this producer stream, so callers that read producer-stream results
    /// must first establish completion (for example, lease release).
    pub fn download(&self, pointer: u64, bytes: usize) -> Vec<u8> {
        let _current = self.cuda.enter(self.context);
        let mut output = vec![0; bytes];
        unsafe {
            check((self.cuda.download)(
                output.as_mut_ptr().cast(),
                pointer,
                bytes,
            ));
        }
        output
    }
}
impl Drop for Buffers {
    fn drop(&mut self) {
        for gate in self.gates.borrow().iter() {
            gate.open();
        }
        let _current = self.cuda.enter(self.context);
        unsafe {
            check((self.cuda.stream_sync)(self.stream));
            for &pointer in &self.allocations {
                check((self.cuda.free)(pointer));
            }
            check((self.cuda.stream_destroy)(self.stream));
        }
    }
}
