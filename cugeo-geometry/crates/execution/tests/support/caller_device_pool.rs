// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A caller's device memory resource for live session tests: a growing pool
//! of `cuMemAlloc` slabs on device 0's primary context, carved first fit, as
//! an RMM pool over cudaMalloc is. Several allocations share one slab, so the
//! driver reports the slab, not the allocation, as each pointer's range. A
//! block freed on a stream is reused only on that stream, which orders the
//! reuse after the free without synchronizing; memory never lent serves any
//! stream, and so do all freed blocks once the pool, at its maximum or
//! refused growth by the device, has synchronized the context. Counts the
//! live bytes it lends and its refusals, and reports the bytes it holds
//! unlent (never-lent and freed blocks) as available unless told not to; it
//! can reserve one slab up front, as an RMM pool's initial size does, and can
//! refuse any allocation that would lend more than a cap. Records every
//! allocation, free and refusal in order, as a trace independent of cuGeo's
//! own counters. Slabs are freed when the pool is dropped.

use cugeo_geometry_execution::native_grouped_request::{
    CallerDeviceAllocator, DeviceMemoryResource,
};
use std::{
    collections::{BTreeMap, HashMap},
    ffi::c_void,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
};

type CuInit = unsafe extern "C" fn(u32) -> i32;
type CuDevicePrimaryCtxRetain = unsafe extern "C" fn(*mut usize, i32) -> i32;
type CuDevicePrimaryCtxRelease = unsafe extern "C" fn(i32) -> i32;
type CuCtxPushCurrent = unsafe extern "C" fn(usize) -> i32;
type CuCtxPopCurrent = unsafe extern "C" fn(*mut usize) -> i32;
type CuMemAlloc = unsafe extern "C" fn(*mut u64, usize) -> i32;
type CuMemFree = unsafe extern "C" fn(u64) -> i32;
type CuCtxSynchronize = unsafe extern "C" fn() -> i32;

const SLAB: u64 = 1 << 30;
const GRANULE: u64 = 256;

/// Free blocks by address, coalesced within a slab.
type Free = BTreeMap<u64, u64>;

/// One call on the pool, in the order the pool served them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolEvent {
    Allocate { base: u64, bytes: u64 },
    Free { base: u64, bytes: u64 },
    Refuse { bytes: u64 },
}

#[derive(Default)]
struct Blocks {
    slabs: Vec<u64>,
    /// Memory never lent.
    fresh: Free,
    /// Memory freed on each stream.
    freed: HashMap<usize, Free>,
    live: BTreeMap<u64, u64>,
    live_bytes: u64,
    peak_bytes: u64,
    capacity: u64,
    /// Slab bytes the pool may hold; growth past it refuses.
    maximum: u64,
    /// Lent bytes past which an allocation refuses.
    cap: Option<u64>,
    events: Vec<PoolEvent>,
}

pub struct CallerDevicePool {
    driver: libloading::Library,
    context: usize,
    blocks: Mutex<Blocks>,
    reports_available: AtomicBool,
    refuses_allocations: AtomicBool,
    refusals: AtomicU64,
}

impl CallerDevicePool {
    /// A pool on device 0 holding at most `maximum_bytes` of slabs.
    pub fn new(maximum_bytes: u64) -> Arc<Self> {
        // SAFETY: libcuda is the process CUDA driver; it stays loaded for
        // every call resolved from it.
        let driver = unsafe { libloading::Library::new("libcuda.so.1") }.expect("CUDA driver");
        let mut context = 0;
        // SAFETY: device 0 exists for a live test; the output is live.
        unsafe {
            assert_eq!(call::<CuInit>(&driver, b"cuInit\0")(0), 0);
            assert_eq!(
                call::<CuDevicePrimaryCtxRetain>(&driver, b"cuDevicePrimaryCtxRetain\0")(
                    &mut context,
                    0
                ),
                0
            );
        }
        Arc::new(Self {
            driver,
            context,
            blocks: Mutex::new(Blocks {
                maximum: maximum_bytes,
                ..Blocks::default()
            }),
            reports_available: AtomicBool::new(true),
            refuses_allocations: AtomicBool::new(false),
            refusals: AtomicU64::new(0),
        })
    }

    pub fn allocator(self: &Arc<Self>) -> CallerDeviceAllocator {
        CallerDeviceAllocator::new(Arc::clone(self) as Arc<dyn DeviceMemoryResource>)
    }

    /// Bytes lent and not yet returned, and how many allocations those are.
    pub fn live(&self) -> (u64, usize) {
        let blocks = self.blocks.lock().unwrap();
        (blocks.live_bytes, blocks.live.len())
    }

    /// The most bytes lent at once.
    pub fn peak_bytes(&self) -> u64 {
        self.blocks.lock().unwrap().peak_bytes
    }

    fn in_context<T>(&self, run: impl FnOnce() -> T) -> T {
        let mut popped = 0;
        // SAFETY: pushes the retained primary context and pops it after
        // `run`, on this thread.
        unsafe {
            assert_eq!(
                call::<CuCtxPushCurrent>(&self.driver, b"cuCtxPushCurrent_v2\0")(self.context),
                0
            );
        }
        let result = run();
        // SAFETY: as above.
        unsafe {
            call::<CuCtxPopCurrent>(&self.driver, b"cuCtxPopCurrent_v2\0")(&mut popped);
        }
        result
    }

    /// Once growth would pass the maximum or the device refuses it: waits
    /// for the device, returns every stream's freed blocks to the memory any
    /// stream may use, and tries `bytes` there.
    fn reclaim(&self, bytes: u64) -> Option<NonNull<c_void>> {
        // SAFETY: the primary context is current.
        let status = self.in_context(|| unsafe {
            call::<CuCtxSynchronize>(&self.driver, b"cuCtxSynchronize\0")()
        });
        if status != 0 {
            return None;
        }
        let mut blocks = self.blocks.lock().unwrap();
        let Blocks {
            slabs,
            fresh,
            freed,
            ..
        } = &mut *blocks;
        for (base, size) in freed.drain().flat_map(|(_, free)| free) {
            Self::give(fresh, slabs, base, size);
        }
        let Some(base) = Self::take(fresh, bytes) else {
            blocks.events.push(PoolEvent::Refuse { bytes });
            return None;
        };
        Some(Self::lend(&mut blocks, base, bytes))
    }

    fn lend(blocks: &mut Blocks, base: u64, bytes: u64) -> NonNull<c_void> {
        blocks.events.push(PoolEvent::Allocate { base, bytes });
        blocks.live.insert(base, bytes);
        blocks.live_bytes += bytes;
        blocks.peak_bytes = blocks.peak_bytes.max(blocks.live_bytes);
        NonNull::new(base as *mut c_void).expect("CUDA allocations are not null")
    }

    fn take(free: &mut Free, bytes: u64) -> Option<u64> {
        let (&base, &size) = free.iter().find(|(_, &size)| size >= bytes)?;
        free.remove(&base);
        if size > bytes {
            free.insert(base + bytes, size - bytes);
        }
        Some(base)
    }

    fn give(free: &mut Free, slabs: &[u64], mut base: u64, mut bytes: u64) {
        if let Some((&next, &size)) = free.range(base + bytes..).next() {
            if next == base + bytes && !slabs.contains(&next) {
                free.remove(&next);
                bytes += size;
            }
        }
        if let Some((&previous, &size)) = free.range(..base).next_back() {
            if previous + size == base && !slabs.contains(&base) {
                free.remove(&previous);
                base = previous;
                bytes += size;
            }
        }
        free.insert(base, bytes);
    }
}

impl CallerDevicePool {
    /// Reserves one slab of `bytes` from the device for later loans.
    pub fn reserve(&self, bytes: u64) {
        let mut blocks = self.blocks.lock().unwrap();
        assert!(blocks.capacity + bytes <= blocks.maximum);
        let mut pointer = 0;
        // SAFETY: the output is live; the primary context is current.
        let status = self.in_context(|| unsafe {
            call::<CuMemAlloc>(&self.driver, b"cuMemAlloc_v2\0")(&mut pointer, bytes as usize)
        });
        assert_eq!(status, 0, "reserve {bytes} bytes");
        blocks.slabs.push(pointer);
        blocks.capacity += bytes;
        blocks.fresh.insert(pointer, bytes);
    }

    /// Whether `available_bytes` reports the bytes held unlent.
    pub fn set_reports_available(&self, reports: bool) {
        self.reports_available.store(reports, Ordering::Relaxed);
    }

    /// Whether allocations refuse without changing the pool's held memory.
    pub fn set_refuses_allocations(&self, refuses: bool) {
        self.refuses_allocations.store(refuses, Ordering::Relaxed);
    }

    /// Allocations refused so far.
    pub fn refusals(&self) -> u64 {
        self.refusals.load(Ordering::Relaxed)
    }

    /// Refuse every allocation that would lend more than `cap` bytes at
    /// once; `None` lifts the cap.
    pub fn set_cap(&self, cap: Option<u64>) {
        self.blocks.lock().unwrap().cap = cap;
    }

    /// Reset the peak to the bytes currently lent.
    pub fn reset_peak(&self) {
        let mut blocks = self.blocks.lock().unwrap();
        blocks.peak_bytes = blocks.live_bytes;
    }

    /// The live allocations: base address to bytes.
    pub fn live_blocks(&self) -> BTreeMap<u64, u64> {
        self.blocks.lock().unwrap().live.clone()
    }

    /// The trace so far.
    pub fn events(&self) -> Vec<PoolEvent> {
        self.blocks.lock().unwrap().events.clone()
    }
}

fn call<F: Copy>(driver: &libloading::Library, name: &[u8]) -> F {
    // SAFETY: each name is the CUDA driver entry point of type `F`.
    *unsafe { driver.get::<F>(name) }.expect("CUDA driver entry point")
}

impl DeviceMemoryResource for CallerDevicePool {
    fn allocate(&self, bytes: u64, alignment: u64, stream: usize) -> Option<NonNull<c_void>> {
        if self.refuses_allocations.load(Ordering::Relaxed) {
            self.blocks
                .lock()
                .unwrap()
                .events
                .push(PoolEvent::Refuse { bytes });
            self.refusals.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        assert!(alignment <= GRANULE, "alignment {alignment}");
        let bytes = bytes.div_ceil(GRANULE) * GRANULE;
        let mut blocks = self.blocks.lock().unwrap();
        if blocks
            .cap
            .is_some_and(|cap| blocks.live_bytes + bytes > cap)
        {
            blocks.events.push(PoolEvent::Refuse { bytes });
            self.refusals.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let reused = blocks
            .freed
            .get_mut(&stream)
            .and_then(|free| Self::take(free, bytes))
            .or_else(|| Self::take(&mut blocks.fresh, bytes));
        let base = match reused {
            Some(base) => base,
            None => {
                let slab = bytes.max(SLAB);
                if blocks.capacity + slab > blocks.maximum {
                    drop(blocks);
                    let reclaimed = self.reclaim(bytes);
                    if reclaimed.is_none() {
                        self.refusals.fetch_add(1, Ordering::Relaxed);
                    }
                    return reclaimed;
                }
                let mut pointer = 0;
                // SAFETY: the output is live; the primary context is current.
                let status = self.in_context(|| unsafe {
                    call::<CuMemAlloc>(&self.driver, b"cuMemAlloc_v2\0")(
                        &mut pointer,
                        slab as usize,
                    )
                });
                if status != 0 {
                    drop(blocks);
                    let reclaimed = self.reclaim(bytes);
                    if reclaimed.is_none() {
                        self.refusals.fetch_add(1, Ordering::Relaxed);
                    }
                    return reclaimed;
                }
                blocks.slabs.push(pointer);
                blocks.capacity += slab;
                blocks.fresh.insert(pointer, slab);
                Self::take(&mut blocks.fresh, bytes).expect("a fresh slab fits")
            }
        };
        Some(Self::lend(&mut blocks, base, bytes))
    }

    fn available_bytes(&self) -> Option<u64> {
        if !self.reports_available.load(Ordering::Relaxed) {
            return None;
        }
        let blocks = self.blocks.lock().unwrap();
        let held = blocks.fresh.values().sum::<u64>()
            + blocks
                .freed
                .values()
                .flat_map(|free| free.values())
                .sum::<u64>();
        Some(held)
    }

    fn deallocate(&self, pointer: NonNull<c_void>, _bytes: u64, _alignment: u64, stream: usize) {
        let mut blocks = self.blocks.lock().unwrap();
        let base = pointer.as_ptr() as u64;
        let bytes = blocks
            .live
            .remove(&base)
            .unwrap_or_else(|| panic!("{base:#x} is not a live allocation"));
        blocks.live_bytes -= bytes;
        blocks.events.push(PoolEvent::Free { base, bytes });
        let Blocks { slabs, freed, .. } = &mut *blocks;
        Self::give(freed.entry(stream).or_default(), slabs, base, bytes);
    }
}

impl Drop for CallerDevicePool {
    fn drop(&mut self) {
        let blocks = self.blocks.get_mut().unwrap();
        assert!(
            blocks.live.is_empty(),
            "{} live allocations",
            blocks.live.len()
        );
        let slabs = std::mem::take(&mut blocks.slabs);
        self.in_context(|| {
            // SAFETY: the primary context is current.
            unsafe { call::<CuCtxSynchronize>(&self.driver, b"cuCtxSynchronize\0")() };
            for slab in slabs {
                // SAFETY: each slab came from cuMemAlloc in this context.
                unsafe { call::<CuMemFree>(&self.driver, b"cuMemFree_v2\0")(slab) };
            }
        });
        // SAFETY: releases the retain taken in `new`.
        unsafe {
            call::<CuDevicePrimaryCtxRelease>(&self.driver, b"cuDevicePrimaryCtxRelease_v2\0")(0);
        }
    }
}
