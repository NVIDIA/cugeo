// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::memory::{RasterSample, RasterView, RasterViewMut};
use cugeo_raster::{
    PreparedLayoutCopyHost, PreparedLayoutCopyOptions, PreparedLayoutCopyPolicy,
    PreparedLayoutCopyRoute,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

struct CountingAllocator;

static COUNT_ALLOCATIONS: AtomicBool = AtomicBool::new(false);
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static TEST_ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ALLOCATIONS.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

// The allocation counter is process-wide, so every test in this binary holds
// this lock to keep other tests' allocations out of a counted window.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn options(
    policy: PreparedLayoutCopyPolicy,
    max_workers: usize,
    threshold: usize,
    budget: usize,
) -> PreparedLayoutCopyOptions {
    PreparedLayoutCopyOptions::new(policy, max_workers, threshold, budget).unwrap()
}

fn can_thread() -> bool {
    std::thread::available_parallelism().is_ok_and(|count| count.get() >= 2)
}

fn tight_views<'a, T: RasterSample>(
    bip_to_bsq: bool,
    source: &'a [T],
    destination: &'a mut [T],
    width: usize,
    height: usize,
    bands: usize,
) -> (RasterView<'a>, RasterViewMut<'a>) {
    if bip_to_bsq {
        (
            RasterView::bip(source, width, height, bands).unwrap(),
            RasterViewMut::bsq(destination, width, height, bands).unwrap(),
        )
    } else {
        (
            RasterView::bsq(source, width, height, bands).unwrap(),
            RasterViewMut::bip(destination, width, height, bands).unwrap(),
        )
    }
}

fn expected_layout<T: Copy + Default>(
    bip_to_bsq: bool,
    source: &[T],
    width: usize,
    height: usize,
    bands: usize,
) -> Vec<T> {
    let mut expected = vec![T::default(); source.len()];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let bip = (row * width + column) * bands + band;
                let bsq = band * width * height + row * width + column;
                if bip_to_bsq {
                    expected[bsq] = source[bip];
                } else {
                    expected[bip] = source[bsq];
                }
            }
        }
    }
    expected
}

fn check_tight<T>(values: Vec<T>, width: usize, height: usize, bands: usize)
where
    T: RasterSample + Copy + Default + std::fmt::Debug + PartialEq,
{
    if !can_thread() {
        return;
    }
    for bip_to_bsq in [true, false] {
        let expected = expected_layout(bip_to_bsq, &values, width, height, bands);
        let mut destination = vec![T::default(); values.len()];
        let plan = {
            let (source, destination_view) =
                tight_views(bip_to_bsq, &values, &mut destination, width, height, bands);
            PreparedLayoutCopyHost::new(
                &source,
                &destination_view,
                options(
                    PreparedLayoutCopyPolicy::RequireThreaded,
                    4,
                    0,
                    64 * 1024 * 1024,
                ),
            )
            .unwrap()
        };
        let (source, destination_view) =
            tight_views(bip_to_bsq, &values, &mut destination, width, height, bands);
        let receipt = plan.execute(source, destination_view).unwrap();
        assert_eq!(receipt.route(), PreparedLayoutCopyRoute::PersistentWorkers);
        assert_eq!(
            receipt.copy().logical_bytes(),
            std::mem::size_of_val(&*values)
        );
        assert_eq!(receipt.execution_allocation_count(), 0);
        assert_eq!(receipt.execution_allocated_bytes(), 0);
        assert_eq!(destination, expected);
    }
}

#[test]
fn threaded_tight_paths_preserve_u8_u16_and_f32_bits_with_block_tails() {
    let _serial = serial();
    let sample_count = 263 * 11 * 5;
    check_tight(
        (0_usize..sample_count)
            .map(|index| (index.wrapping_mul(37).wrapping_add(11)) as u8)
            .collect(),
        263,
        11,
        5,
    );
    check_tight(
        (0_usize..sample_count)
            .map(|index| (index.wrapping_mul(977).wrapping_add(19)) as u16)
            .collect(),
        263,
        11,
        5,
    );
    let f32_values = (0..263 * 11 * 3)
        .map(|index| (index as f32).mul_add(0.25, -1000.0))
        .collect();
    check_tight(f32_values, 263, 11, 3);
}

#[test]
fn threaded_f32_copy_preserves_nan_payloads_and_signed_zero_bits() {
    let _serial = serial();
    if !can_thread() {
        return;
    }
    let bits = [
        0_u32,
        0x8000_0000,
        0x7fc0_1234,
        0xffc0_abcd,
        1.0_f32.to_bits(),
        (-2.5_f32).to_bits(),
        0x7fa0_4321,
        0xff80_0000,
        0x7f80_0000,
        0x0000_0001,
        0x8000_0001,
        42.0_f32.to_bits(),
    ];
    let source: Vec<f32> = bits.into_iter().map(f32::from_bits).collect();
    for bip_to_bsq in [true, false] {
        let expected = expected_layout(bip_to_bsq, &bits, 2, 2, 3);
        let mut destination = vec![0.0_f32; source.len()];
        let plan = {
            let (source_view, destination_view) =
                tight_views(bip_to_bsq, &source, &mut destination, 2, 2, 3);
            PreparedLayoutCopyHost::new(
                &source_view,
                &destination_view,
                options(
                    PreparedLayoutCopyPolicy::RequireThreaded,
                    2,
                    0,
                    64 * 1024 * 1024,
                ),
            )
            .unwrap()
        };
        let (source_view, destination_view) =
            tight_views(bip_to_bsq, &source, &mut destination, 2, 2, 3);
        plan.execute(source_view, destination_view).unwrap();
        assert_eq!(
            destination
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn pitched_threaded_path_preserves_samples_and_all_padding() {
    let _serial = serial();
    if !can_thread() {
        return;
    }
    let (width, height, bands) = (19, 7, 3);
    let source_row_bytes = 128;
    let destination_row_bytes = 48;
    let destination_band_bytes = 400;
    let mut source = vec![0_u16; source_row_bytes * height / 2];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                source[row * source_row_bytes / 2 + column * bands + band] =
                    (row * 1000 + column * 10 + band) as u16;
            }
        }
    }
    let mut destination = vec![0xdead_u16; destination_band_bytes * bands / 2];
    let plan = {
        let source_view =
            RasterView::pitched_bip(&source, width, height, bands, source_row_bytes).unwrap();
        let destination_view = unsafe {
            RasterViewMut::pitched_bsq(
                &mut destination,
                width,
                height,
                bands,
                destination_row_bytes,
                destination_band_bytes,
            )
        }
        .unwrap();
        PreparedLayoutCopyHost::new(
            &source_view,
            &destination_view,
            options(
                PreparedLayoutCopyPolicy::RequireThreaded,
                4,
                0,
                64 * 1024 * 1024,
            ),
        )
        .unwrap()
    };
    let receipt = plan
        .execute(
            RasterView::pitched_bip(&source, width, height, bands, source_row_bytes).unwrap(),
            unsafe {
                RasterViewMut::pitched_bsq(
                    &mut destination,
                    width,
                    height,
                    bands,
                    destination_row_bytes,
                    destination_band_bytes,
                )
            }
            .unwrap(),
        )
        .unwrap();
    assert_eq!(receipt.route(), PreparedLayoutCopyRoute::PersistentWorkers);
    let mut touched = vec![false; destination.len()];
    for row in 0..height {
        for column in 0..width {
            for band in 0..bands {
                let index =
                    band * destination_band_bytes / 2 + row * destination_row_bytes / 2 + column;
                touched[index] = true;
                assert_eq!(destination[index], (row * 1000 + column * 10 + band) as u16);
            }
        }
    }
    for (index, value) in destination.into_iter().enumerate() {
        if !touched[index] {
            assert_eq!(value, 0xdead);
        }
    }
}

#[test]
fn memory_budget_boundary_is_exact_and_atomic() {
    let _serial = serial();
    if !can_thread() {
        return;
    }
    let source = vec![1_u8; 64 * 64 * 3];
    let mut destination = vec![0xa5_u8; source.len()];
    let source_view = RasterView::bip(&source, 64, 64, 3).unwrap();
    let query_options = options(
        PreparedLayoutCopyPolicy::RequireThreaded,
        4,
        0,
        64 * 1024 * 1024,
    );
    let info = {
        let destination_view = RasterViewMut::bsq(&mut destination, 64, 64, 3).unwrap();
        PreparedLayoutCopyHost::memory_info_for(&source_view, &destination_view, query_options)
            .unwrap()
    };
    assert!(info.requested_byte_accounting_is_exact());
    assert!(!info.allocator_bytes_are_measured());
    assert_eq!(info.queue_requested_bytes(), 0);
    assert_eq!(info.worker_stack_count(), info.worker_thread_count());
    let exact = info.minimum_memory_budget_bytes();
    let plan = {
        let destination_view = RasterViewMut::bsq(&mut destination, 64, 64, 3).unwrap();
        PreparedLayoutCopyHost::new(
            &source_view,
            &destination_view,
            options(PreparedLayoutCopyPolicy::RequireThreaded, 4, 0, exact),
        )
        .unwrap()
    };
    assert_eq!(plan.memory_info(), info);
    drop(plan);
    let before = destination.clone();
    let error = {
        let destination_view = RasterViewMut::bsq(&mut destination, 64, 64, 3).unwrap();
        PreparedLayoutCopyHost::new(
            &source_view,
            &destination_view,
            options(PreparedLayoutCopyPolicy::RequireThreaded, 4, 0, exact - 1),
        )
        .unwrap_err()
    };
    assert!(error.to_string().contains("memory budget"));
    assert_eq!(destination, before);
}

#[test]
fn auto_fallback_is_visible_and_explicit_threading_rejects_general_stride() {
    let _serial = serial();
    let source = [1_u8, 2, 3, 4, 5, 6, 7, 8];
    let mut destination = [0xa5_u8; 8];
    let source_view = RasterView::new(&source, 2, 2, 2, 4, 2, 1).unwrap();
    let destination_view =
        unsafe { RasterViewMut::new(&mut destination, 2, 2, 2, 4, 1, 2) }.unwrap();
    let plan = PreparedLayoutCopyHost::new(
        &source_view,
        &destination_view,
        options(PreparedLayoutCopyPolicy::Auto, 4, 0, 64 * 1024 * 1024),
    )
    .unwrap();
    assert_eq!(plan.memory_info().route(), PreparedLayoutCopyRoute::Serial);
    let receipt = plan.execute(source_view, destination_view).unwrap();
    assert_eq!(receipt.route(), PreparedLayoutCopyRoute::Serial);
    assert_eq!(destination, [1, 3, 2, 4, 5, 7, 6, 8]);

    let mut rejected_destination = [0xa5_u8; 8];
    let before = rejected_destination;
    let error = PreparedLayoutCopyHost::new(
        &RasterView::new(&source, 2, 2, 2, 4, 2, 1).unwrap(),
        &unsafe { RasterViewMut::new(&mut rejected_destination, 2, 2, 2, 4, 1, 2) }.unwrap(),
        options(
            PreparedLayoutCopyPolicy::RequireThreaded,
            4,
            0,
            64 * 1024 * 1024,
        ),
    )
    .unwrap_err();
    assert!(error.to_string().contains("recognized BIP-to-BSQ"));
    assert_eq!(rejected_destination, before);
}

#[test]
fn schema_mismatch_rejects_before_mutation_and_plan_is_reusable_at_new_addresses() {
    let _serial = serial();
    if !can_thread() {
        return;
    }
    let width = 17;
    let height = 9;
    let bands = 3;
    let initial_source = vec![1_u16; width * height * bands];
    let mut initial_destination = vec![0_u16; initial_source.len()];
    let plan = {
        let source = RasterView::bip(&initial_source, width, height, bands).unwrap();
        let destination =
            RasterViewMut::bsq(&mut initial_destination, width, height, bands).unwrap();
        PreparedLayoutCopyHost::new(
            &source,
            &destination,
            options(
                PreparedLayoutCopyPolicy::RequireThreaded,
                4,
                0,
                64 * 1024 * 1024,
            ),
        )
        .unwrap()
    };
    for seed in [5_u16, 91_u16] {
        let source: Vec<u16> = (0..width * height * bands)
            .map(|index| (index as u16).wrapping_mul(37).wrapping_add(seed))
            .collect();
        let mut destination = vec![0xa5a5_u16; source.len()];
        plan.execute(
            RasterView::bip(&source, width, height, bands).unwrap(),
            RasterViewMut::bsq(&mut destination, width, height, bands).unwrap(),
        )
        .unwrap();
        assert_eq!(
            destination,
            expected_layout(true, &source, width, height, bands)
        );
    }
    let wrong_source = vec![1_u16; width * height * 4];
    let mut sentinel = vec![0xdead_u16; wrong_source.len()];
    let before = sentinel.clone();
    let error = plan
        .execute(
            RasterView::bip(&wrong_source, width, height, 4).unwrap(),
            RasterViewMut::bsq(&mut sentinel, width, height, 4).unwrap(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("differs"));
    assert_eq!(sentinel, before);
}

#[test]
fn execution_performs_no_heap_allocation_on_any_participating_thread() {
    let _serial = serial();
    if !can_thread() {
        return;
    }
    let (width, height, bands) = (1024, 1024, 3);
    let source = vec![7_u16; width * height * bands];
    let mut destination = vec![0_u16; source.len()];
    let plan = {
        let source_view = RasterView::bip(&source, width, height, bands).unwrap();
        let destination_view = RasterViewMut::bsq(&mut destination, width, height, bands).unwrap();
        PreparedLayoutCopyHost::new(
            &source_view,
            &destination_view,
            options(
                PreparedLayoutCopyPolicy::RequireThreaded,
                4,
                0,
                64 * 1024 * 1024,
            ),
        )
        .unwrap()
    };
    ALLOCATION_COUNT.store(0, Ordering::Relaxed);
    COUNT_ALLOCATIONS.store(true, Ordering::SeqCst);
    let result = plan.execute(
        RasterView::bip(&source, width, height, bands).unwrap(),
        RasterViewMut::bsq(&mut destination, width, height, bands).unwrap(),
    );
    COUNT_ALLOCATIONS.store(false, Ordering::SeqCst);
    let allocation_count = ALLOCATION_COUNT.load(Ordering::Relaxed);
    let receipt = result.unwrap();
    assert_eq!(allocation_count, 0);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(receipt.execution_allocated_bytes(), 0);
}

#[test]
fn distinct_prepared_plans_execute_concurrently() {
    let _serial = serial();
    if !can_thread() {
        return;
    }
    let (width, height, bands) = (257, 67, 4);
    let source_a: Vec<u8> = (0_usize..width * height * bands)
        .map(|index| index.wrapping_mul(13) as u8)
        .collect();
    let source_b: Vec<u8> = (0_usize..width * height * bands)
        .map(|index| index.wrapping_mul(29).wrapping_add(3) as u8)
        .collect();
    let mut destination_a = vec![0_u8; source_a.len()];
    let mut destination_b = vec![0_u8; source_b.len()];
    let make_plan = |source: &[u8], destination: &mut [u8]| {
        let source_view = RasterView::bip(source, width, height, bands).unwrap();
        let destination_view = RasterViewMut::bsq(destination, width, height, bands).unwrap();
        PreparedLayoutCopyHost::new(
            &source_view,
            &destination_view,
            options(
                PreparedLayoutCopyPolicy::RequireThreaded,
                2,
                0,
                64 * 1024 * 1024,
            ),
        )
        .unwrap()
    };
    let plan_a = make_plan(&source_a, &mut destination_a);
    let plan_b = make_plan(&source_b, &mut destination_b);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            plan_a
                .execute(
                    RasterView::bip(&source_a, width, height, bands).unwrap(),
                    RasterViewMut::bsq(&mut destination_a, width, height, bands).unwrap(),
                )
                .unwrap();
        });
        scope.spawn(|| {
            plan_b
                .execute(
                    RasterView::bip(&source_b, width, height, bands).unwrap(),
                    RasterViewMut::bsq(&mut destination_b, width, height, bands).unwrap(),
                )
                .unwrap();
        });
    });
    assert_eq!(
        destination_a,
        expected_layout(true, &source_a, width, height, bands)
    );
    assert_eq!(
        destination_b,
        expected_layout(true, &source_b, width, height, bands)
    );
}
