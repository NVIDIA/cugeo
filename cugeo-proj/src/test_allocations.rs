// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Counts the heap allocations that the calling thread makes, for tests of
//! entry points whose contract forbids allocation, and refuses allocations of
//! one chosen size, for tests of allocation failure.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static REFUSED_SIZE: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

fn refused(size: usize) -> bool {
    REFUSED_SIZE
        .try_with(|refused| refused.get() == Some(size))
        .unwrap_or(false)
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        if refused(layout.size()) {
            return std::ptr::null_mut();
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record();
        if refused(size) {
            return std::ptr::null_mut();
        }
        System.realloc(pointer, layout, size)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Run `operation` and return its result with the number of allocations and
/// reallocations the calling thread made during it.
pub(crate) fn allocations<R>(operation: impl FnOnce() -> R) -> (R, usize) {
    let before = ALLOCATIONS.with(Cell::get);
    let result = operation();
    (result, ALLOCATIONS.with(Cell::get) - before)
}

/// Run `operation` while the calling thread's allocations of exactly `size`
/// bytes fail.
pub(crate) fn refusing<R>(size: usize, operation: impl FnOnce() -> R) -> R {
    REFUSED_SIZE.with(|refused| refused.set(Some(size)));
    let result = operation();
    REFUSED_SIZE.with(|refused| refused.set(None));
    result
}
