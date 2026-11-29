// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counts the bytes the calling thread allocates, reallocations at their new
//! size, so a test can bound an operation's cumulative allocation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct ThreadCountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATED_BYTES: Cell<u64> = const { Cell::new(0) };
}

#[global_allocator]
static TEST_ALLOCATOR: ThreadCountingAllocator = ThreadCountingAllocator;

fn record(bytes: usize) {
    let _ = COUNTING.try_with(|counting| {
        if counting.get() {
            let _ = ALLOCATED_BYTES
                .try_with(|total| total.set(total.get().saturating_add(bytes as u64)));
        }
    });
}

unsafe impl GlobalAlloc for ThreadCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

/// Runs `operation` and returns its value with the bytes this thread
/// allocated meanwhile.
pub(crate) fn allocated_bytes<T>(operation: impl FnOnce() -> T) -> (T, u64) {
    ALLOCATED_BYTES.with(|total| total.set(0));
    COUNTING.with(|counting| counting.set(true));
    let value = operation();
    COUNTING.with(|counting| counting.set(false));
    (value, ALLOCATED_BYTES.with(Cell::get))
}
