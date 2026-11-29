// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A public context allocator whose release callback witnesses native context
//! lifetime independently of input-table ownership. Blocks are allocated and
//! freed on the supplied CUDA stream; the caller keeps this boxed state and
//! driver library live until the native release callback has run.

use cugeo_geometry_execution::data::c_abi::{
    CugeoGeometryCudfAllocator, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
    CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE, CUGEO_GEOMETRY_CUDF_SUCCESS,
};
use libloading::Library;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex,
    },
};

type Allocate = unsafe extern "C" fn(*mut u64, usize, usize) -> i32;
type Free = unsafe extern "C" fn(u64, usize) -> i32;
type Current = unsafe extern "C" fn(*mut usize) -> i32;
type StreamContext = unsafe extern "C" fn(usize, *mut usize) -> i32;

#[derive(Default)]
struct Blocks {
    live: BTreeMap<u64, u64>,
    bytes: u64,
    allocations: u64,
    deallocations: u64,
}

pub struct ContextAllocator {
    _driver: Library,
    allocate: Allocate,
    free: Free,
    current: Current,
    stream_context: StreamContext,
    blocks: Mutex<Blocks>,
    releases: AtomicUsize,
    failed: AtomicBool,
}

impl ContextAllocator {
    pub fn new() -> Box<Self> {
        // SAFETY: the process CUDA driver remains loaded with this owner.
        let driver = unsafe { Library::new("libcuda.so.1") }.expect("CUDA driver");
        // SAFETY: each symbol's declared type is its CUDA Driver API signature.
        let (allocate, free, current, stream_context) = unsafe {
            (
                *driver
                    .get::<Allocate>(b"cuMemAllocAsync\0")
                    .expect("cuMemAllocAsync"),
                *driver
                    .get::<Free>(b"cuMemFreeAsync\0")
                    .expect("cuMemFreeAsync"),
                *driver
                    .get::<Current>(b"cuCtxGetCurrent\0")
                    .expect("cuCtxGetCurrent"),
                *driver
                    .get::<StreamContext>(b"cuStreamGetCtx\0")
                    .expect("cuStreamGetCtx"),
            )
        };
        Box::new(Self {
            _driver: driver,
            allocate,
            free,
            current,
            stream_context,
            blocks: Mutex::default(),
            releases: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        })
    }

    pub fn descriptor(&self) -> CugeoGeometryCudfAllocator {
        CugeoGeometryCudfAllocator {
            kind: CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE,
            user_data: ptr::from_ref(self).cast_mut().cast(),
            allocate: Some(allocate),
            deallocate: Some(deallocate),
            release: Some(release),
            ..CugeoGeometryCudfAllocator::new()
        }
    }

    pub fn releases(&self) -> usize {
        self.releases.load(Ordering::Acquire)
    }

    pub fn live(&self) -> (u64, usize) {
        let blocks = self.blocks.lock().expect("allocator accounting");
        (blocks.bytes, blocks.live.len())
    }

    pub fn assert_balanced(&self) {
        assert!(
            !self.failed.load(Ordering::Acquire),
            "allocator callback failed"
        );
        let blocks = self.blocks.lock().expect("allocator accounting");
        assert!(blocks.allocations > 0, "context never used its allocator");
        assert_eq!(blocks.bytes, 0);
        assert!(blocks.live.is_empty());
        assert_eq!(blocks.allocations, blocks.deallocations);
        assert_eq!(self.releases(), 1);
    }

    fn stream_is_current(&self, stream: usize) -> bool {
        let mut current = 0;
        // SAFETY: both output words are live; the backend supplies its stream.
        if unsafe { (self.current)(&mut current) } != 0 || current == 0 {
            return false;
        }
        if stream == 0 {
            return true;
        }
        let mut owner = 0;
        // SAFETY: the stream remains live through this callback.
        unsafe { (self.stream_context)(stream, &mut owner) == 0 && owner == current }
    }
}

unsafe extern "C" fn allocate(
    state: *mut c_void,
    bytes: u64,
    alignment: u64,
    stream: usize,
    out: *mut *mut c_void,
) -> i32 {
    if state.is_null() || out.is_null() {
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    // SAFETY: the test retains the boxed state and writable output until release.
    let owner = unsafe { &*state.cast::<ContextAllocator>() };
    unsafe { *out = ptr::null_mut() };
    if bytes == 0 {
        return CUGEO_GEOMETRY_CUDF_SUCCESS;
    }
    let Ok(size) = usize::try_from(bytes) else {
        owner.failed.store(true, Ordering::Release);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    };
    if !alignment.is_power_of_two() || alignment > 256 || !owner.stream_is_current(stream) {
        owner.failed.store(true, Ordering::Release);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    let Ok(mut blocks) = owner.blocks.lock() else {
        owner.failed.store(true, Ordering::Release);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    };
    let Some(total) = blocks.bytes.checked_add(bytes) else {
        owner.failed.store(true, Ordering::Release);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    };
    let Some(allocations) = blocks.allocations.checked_add(1) else {
        owner.failed.store(true, Ordering::Release);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    };
    let mut pointer = 0;
    // SAFETY: the validated stream belongs to the current context; output is live.
    if unsafe { (owner.allocate)(&mut pointer, size, stream) } != 0 || pointer == 0 {
        owner.failed.store(true, Ordering::Release);
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    if pointer % alignment != 0 || blocks.live.contains_key(&pointer) {
        owner.failed.store(true, Ordering::Release);
        // SAFETY: this newly obtained block is retired on its allocation stream.
        unsafe { (owner.free)(pointer, stream) };
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    blocks.live.insert(pointer, bytes);
    blocks.bytes = total;
    blocks.allocations = allocations;
    // SAFETY: output is writable, and the block remains live until deallocate.
    unsafe { *out = pointer as usize as *mut c_void };
    CUGEO_GEOMETRY_CUDF_SUCCESS
}

unsafe extern "C" fn deallocate(
    state: *mut c_void,
    pointer: *mut c_void,
    bytes: u64,
    _alignment: u64,
    stream: usize,
) {
    if state.is_null() || pointer.is_null() {
        return;
    }
    // SAFETY: the test retains the boxed state until release.
    let owner = unsafe { &*state.cast::<ContextAllocator>() };
    let Ok(mut blocks) = owner.blocks.lock() else {
        owner.failed.store(true, Ordering::Release);
        return;
    };
    let address = pointer as usize as u64;
    if blocks.live.get(&address) != Some(&bytes) || !owner.stream_is_current(stream) {
        owner.failed.store(true, Ordering::Release);
        return;
    }
    let (Some(total), Some(deallocations)) = (
        blocks.bytes.checked_sub(bytes),
        blocks.deallocations.checked_add(1),
    ) else {
        owner.failed.store(true, Ordering::Release);
        return;
    };
    // SAFETY: this exact live block is retired in order on the caller's stream.
    if unsafe { (owner.free)(address, stream) } != 0 {
        owner.failed.store(true, Ordering::Release);
        return;
    }
    blocks.live.remove(&address);
    blocks.bytes = total;
    blocks.deallocations = deallocations;
}

unsafe extern "C" fn release(state: *mut c_void) {
    if state.is_null() {
        return;
    }
    // SAFETY: the test keeps this state until it has observed native release.
    let owner = unsafe { &*state.cast::<ContextAllocator>() };
    if let Ok(blocks) = owner.blocks.lock() {
        if !blocks.live.is_empty() || blocks.bytes != 0 {
            owner.failed.store(true, Ordering::Release);
        }
    } else {
        owner.failed.store(true, Ordering::Release);
    }
    owner.releases.fetch_add(1, Ordering::Release);
}
