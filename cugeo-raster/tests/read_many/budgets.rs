// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::TempFile;
use crate::common::tiff_builder::classic_u8_tiled;
use crate::fixtures::{classic_big_endian_u16_sparse_strip, destination, destination_spec};
use crate::{counted_allocation_profile, counted_allocations};
use cugeo_raster::io::{
    BackendPolicy, ReadBatchCompletion, ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult,
    ReadStatus,
};
use cugeo_raster::{Dataset, NativeSampleType, Window};
use std::fs::OpenOptions;
use std::path::Path;

#[test]
fn large_gap_slabs_are_exact_atomic_and_allocation_free() {
    let (full_file, second_sample_offset) = classic_big_endian_u16_sparse_strip();
    let fixture = TempFile::write("large-gap-slabs", &full_file);
    let dataset = Dataset::open(fixture.path()).unwrap();
    let schema = destination_spec(1, 1, 1, NativeSampleType::U16, 2, 2, 2);
    let windows = [
        Window::new(0, 0, 1, 1).unwrap(),
        Window::new(0, 1, 1, 1).unwrap(),
    ];
    let specs = [
        ReadRequestSpec::new(41, 0, windows[0], schema),
        ReadRequestSpec::new(42, 0, windows[1], schema),
    ];
    let plan = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 2)
                .unwrap(),
        )
        .unwrap();
    assert_eq!(plan.unique_blocks(), 1);
    assert_eq!(plan.duplicate_blocks(), 1);
    assert_eq!(plan.worker_count(), 2);
    assert_eq!(plan.stored_bytes(), 4);
    assert_eq!(plan.decoded_bytes(), 4);
    assert_eq!(plan.requested_bytes(), 4);
    assert_eq!(plan.read_amplification(), Some(1.0));

    OpenOptions::new()
        .write(true)
        .open(fixture.path())
        .unwrap()
        .set_len(second_sample_offset as u64)
        .unwrap();
    let mut first = [0x5au8; 2];
    let mut second = [0x6bu8; 2];
    let mut results = [ReadResult::default(), ReadResult::default()];
    let (execution, observed_allocations) = counted_allocations(|| {
        let mut requests = [
            ReadRequest::new(41, 0, windows[0], unsafe {
                destination(&mut first, schema)
            }),
            ReadRequest::new(42, 0, windows[1], unsafe {
                destination(&mut second, schema)
            }),
        ];
        dataset.read_many_into(&plan, &mut requests, &mut results, None)
    });
    let failed = execution.unwrap();
    assert_eq!(failed.completion(), ReadBatchCompletion::Failed);
    assert_eq!(failed.physical_storage_range_count(), 2);
    assert_eq!(failed.system_calls(), 2);
    assert_eq!(failed.stored_bytes(), 0);
    assert_eq!(failed.decoded_bytes(), 0);
    assert_eq!(failed.execution_allocation_count(), 0);
    assert_eq!(observed_allocations, 0);
    assert_eq!(results[0].status(), ReadStatus::Failed);
    assert_eq!(results[1].status(), ReadStatus::Failed);
    assert_eq!(first, [0x5a; 2]);
    assert_eq!(second, [0x6b; 2]);

    std::fs::write(fixture.path(), &full_file).unwrap();
    let (execution, observed_allocations) = counted_allocations(|| {
        let mut requests = [
            ReadRequest::new(41, 0, windows[0], unsafe {
                destination(&mut first, schema)
            }),
            ReadRequest::new(42, 0, windows[1], unsafe {
                destination(&mut second, schema)
            }),
        ];
        dataset.read_many_into(&plan, &mut requests, &mut results, None)
    });
    let completed = execution.unwrap();
    assert_eq!(completed.completion(), ReadBatchCompletion::Complete);
    assert_eq!(completed.physical_storage_range_count(), 2);
    assert_eq!(completed.system_calls(), 2);
    assert_eq!(completed.stored_bytes(), 4);
    assert_eq!(completed.decoded_bytes(), 4);
    assert_eq!(completed.output_bytes(), 4);
    assert_eq!(completed.execution_allocation_count(), 0);
    assert_eq!(observed_allocations, 0);
    assert_eq!(results[0].status(), ReadStatus::Completed);
    assert_eq!(results[1].status(), ReadStatus::Completed);
    assert_eq!(first, 0x1234u16.to_ne_bytes());
    assert_eq!(second, 0xabcdu16.to_ne_bytes());
}

#[test]
fn exact_total_retained_budget_executes_and_one_byte_below_rejects() {
    let fixture = TempFile::write("exact-total-budget", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, 2, 2).unwrap();
    let schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let specs = [ReadRequestSpec::new(71, 0, window, schema)];
    let probe = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    let minimum = probe.minimum_required_bytes();
    drop(probe);

    let sentinel = [0xacu8; 4];
    let error = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, minimum - 1, true, 1).unwrap(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("retained plan needs at least"));
    assert_eq!(sentinel, [0xac; 4]);

    let plan = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, minimum, true, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(plan.minimum_required_bytes(), minimum);
    assert_eq!(
        plan.memory_info().total_retained_host_requested_bytes(),
        minimum
    );
    let mut output = sentinel;
    let mut results = [ReadResult::default()];
    let receipt = {
        let mut requests = [ReadRequest::new(71, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        dataset
            .read_many_into(&plan, &mut requests, &mut results, None)
            .unwrap()
    };
    assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
    assert_eq!(receipt.active_payload_high_water_bytes(), 4);
    assert_eq!(output, [1, 2, 5, 6]);
}

#[test]
fn successful_reuse_performs_no_execution_heap_allocations() {
    let fixture = TempFile::write("no-execution-allocation", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, 2, 2).unwrap();
    let schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let specs = [ReadRequestSpec::new(73, 0, window, schema)];
    let plan = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    let mut output = [0u8; 4];
    let mut requests = [ReadRequest::new(73, 0, window, unsafe {
        destination(&mut output, schema)
    })];
    let mut results = [ReadResult::default()];

    let (execution, allocation_count) =
        counted_allocations(|| dataset.read_many_into(&plan, &mut requests, &mut results, None));
    let receipt = execution.unwrap();
    assert_eq!(allocation_count, 0);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(receipt.execution_allocation_bytes(), 0);
    assert_eq!(output, [1, 2, 5, 6]);
}

#[test]
fn portable_lzw_batch_reuse_is_exact_and_allocation_free() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/portable_tiff");
    let dataset = Dataset::open(root.join("lzw_tile_big_p1.tif")).unwrap();
    let oracle = std::fs::read(root.join("oracle_u16_c3.bip")).unwrap();
    let window = Window::new(0, 0, 19, 17).unwrap();
    let schema = destination_spec(19, 17, 3, NativeSampleType::U16, 19 * 3 * 2, 3 * 2, 2);
    let specs = [ReadRequestSpec::new(74, 0, window, schema)];
    let plan = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    assert!(plan.memory_info().codec_scratch_bytes() > 0);
    for _ in 0..2 {
        let mut output = vec![0xa5; oracle.len()];
        let mut requests = [ReadRequest::new(74, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        let mut results = [ReadResult::default()];
        let (execution, allocations) = counted_allocations(|| {
            dataset.read_many_into(&plan, &mut requests, &mut results, None)
        });
        let receipt = execution.unwrap();
        assert_eq!(allocations, 0);
        assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
        assert_eq!(receipt.execution_allocation_count(), 0);
        assert_eq!(
            receipt.codec_scratch_bytes(),
            plan.memory_info().codec_scratch_bytes()
        );
        assert_eq!(output, oracle);
    }

    let corrupt = Dataset::open(root.join("lzw_tile_little_p2_corrupt.tif")).unwrap();
    let corrupt_plan = corrupt
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    let mut output = vec![0xa5; oracle.len()];
    let before = output.clone();
    let mut requests = [ReadRequest::new(74, 0, window, unsafe {
        destination(&mut output, schema)
    })];
    let mut results = [ReadResult::default()];
    let (execution, allocations) = counted_allocations(|| {
        corrupt.read_many_into(&corrupt_plan, &mut requests, &mut results, None)
    });
    let receipt = execution.unwrap();
    assert_eq!(allocations, 0);
    assert_eq!(receipt.completion(), ReadBatchCompletion::Failed);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(output, before);
}

#[test]
fn compressed_codec_owner_state_is_exactly_budgeted_and_uncompressed_is_zero() {
    let (lzw_owner, lzw_owner_allocations, lzw_owner_bytes) = counted_allocation_profile(|| {
        weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
    });
    assert_eq!(lzw_owner_allocations, 4);
    assert_eq!(lzw_owner_bytes, 28_784);
    drop(lzw_owner);
    let (deflate_owner, deflate_owner_allocations, deflate_owner_bytes) =
        counted_allocation_profile(|| {
            miniz_oxide::inflate::stream::InflateState::new_boxed(miniz_oxide::DataFormat::Zlib)
        });
    assert_eq!(deflate_owner_allocations, 1);
    assert_eq!(deflate_owner_bytes, 43_296);
    drop(deflate_owner);

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/portable_tiff");
    let compressed = Dataset::open(root.join("lzw_tile_big_p1.tif")).unwrap();
    let window = Window::new(0, 0, 1, 1).unwrap();
    let compressed_schema = destination_spec(1, 1, 3, NativeSampleType::U16, 6, 6, 2);
    let compressed_specs = [ReadRequestSpec::new(75, 0, window, compressed_schema)];
    let large_policy =
        ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1).unwrap();
    let probe = compressed
        .plan_reads(&compressed_specs, large_policy)
        .unwrap();
    let compressed_memory = probe.memory_info();
    assert_eq!(
        compressed_memory.codec_scratch_bytes(),
        28_784 + probe.decoded_bytes() + 1
    );
    assert_eq!(
        compressed_memory.total_retained_host_requested_bytes(),
        compressed_memory.payload_arena_required_bytes()
            + compressed_memory.schedule_bytes()
            + compressed_memory.workspace_io_scratch_bytes()
            + compressed_memory.worker_stack_bytes()
            + compressed_memory.worker_queue_requested_bytes()
    );
    let minimum = probe.minimum_required_bytes();
    drop(probe);
    let exact = compressed
        .plan_reads(
            &compressed_specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, minimum, true, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(
        exact.memory_info().total_retained_host_requested_bytes(),
        minimum
    );
    let one_below = compressed
        .plan_reads(
            &compressed_specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, minimum - 1, true, 1).unwrap(),
        )
        .unwrap_err();
    assert!(one_below
        .to_string()
        .contains("retained plan needs at least"));

    let uncompressed_fixture = TempFile::write("no-codec-owner", &classic_u8_tiled());
    let uncompressed = Dataset::open(uncompressed_fixture.path()).unwrap();
    let uncompressed_schema = destination_spec(1, 1, 1, NativeSampleType::U8, 1, 1, 1);
    let uncompressed_plan = uncompressed
        .plan_reads(
            &[ReadRequestSpec::new(76, 0, window, uncompressed_schema)],
            large_policy,
        )
        .unwrap();
    let uncompressed_memory = uncompressed_plan.memory_info();
    assert_eq!(uncompressed_memory.codec_scratch_bytes(), 0);
    assert_eq!(
        compressed_memory.workspace_io_scratch_bytes(),
        uncompressed_memory.workspace_io_scratch_bytes() + 28_784
    );
    assert_eq!(
        compressed_memory.retained_allocation_count(),
        uncompressed_memory.retained_allocation_count() + 4
    );
    let deflate = Dataset::open(root.join("deflate_tile_big_p1.tif")).unwrap();
    let deflate_probe = deflate.plan_reads(&compressed_specs, large_policy).unwrap();
    let deflate_memory = deflate_probe.memory_info();
    assert_eq!(
        deflate_memory.codec_scratch_bytes(),
        43_296 + deflate_probe.decoded_bytes() + 1
    );
    assert_eq!(
        deflate_memory.workspace_io_scratch_bytes(),
        uncompressed_memory.workspace_io_scratch_bytes() + 43_296
    );
    assert_eq!(
        deflate_memory.retained_allocation_count(),
        uncompressed_memory.retained_allocation_count() + 1
    );
    let deflate_minimum = deflate_probe.minimum_required_bytes();
    drop(deflate_probe);
    let deflate_exact = deflate
        .plan_reads(
            &compressed_specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, deflate_minimum, true, 1)
                .unwrap(),
        )
        .unwrap();
    assert_eq!(
        deflate_exact
            .memory_info()
            .total_retained_host_requested_bytes(),
        deflate_minimum
    );
    assert!(deflate
        .plan_reads(
            &compressed_specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, deflate_minimum - 1, true, 1,)
                .unwrap(),
        )
        .is_err());
}

#[test]
fn retained_schedule_budget_rejects_many_tiny_duplicate_requests() {
    let fixture = TempFile::write("tiny-duplicates", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, 1, 1).unwrap();
    let schema = destination_spec(1, 1, 1, NativeSampleType::U8, 1, 1, 1);
    let specs = (0..512)
        .map(|index| ReadRequestSpec::new(index, 0, window, schema))
        .collect::<Vec<_>>();
    let error = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 4096, true, 1).unwrap(),
        )
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("retained request schedule needs at least"));
}

#[test]
fn separately_owned_cache_is_visible_but_excluded_from_plan_budget() {
    let fixture = TempFile::write("cache-growth", &classic_u8_tiled());
    let dataset = Dataset::open_with_cache_capacity(fixture.path(), 4).unwrap();
    let window = Window::new(0, 0, 1, 1).unwrap();
    let schema = destination_spec(1, 1, 1, NativeSampleType::U8, 1, 1, 1);
    let specs = [ReadRequestSpec::new(72, 0, window, schema)];
    let probe = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    assert_eq!(probe.memory_info().chunk_cache_capacity_bytes(), 4);
    assert_eq!(probe.memory_info().chunk_cache_resident_bytes(), 0);
    let minimum = probe.minimum_required_bytes();
    drop(probe);
    let exact = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, minimum, true, 1).unwrap(),
        )
        .unwrap();

    let mut seed = [0u8; 1];
    let mut scalar_destination = unsafe { destination(&mut seed, schema) };
    dataset
        .read_native_host(0, window, &mut scalar_destination)
        .unwrap();
    assert_eq!(seed, [1]);

    let after_growth = dataset.plan_reads(&specs, ReadPolicy::default()).unwrap();
    assert_eq!(after_growth.memory_info().chunk_cache_resident_bytes(), 4);
    assert_eq!(after_growth.memory_info().chunk_cache_high_water_bytes(), 4);

    let mut output = [0u8; 1];
    let mut results = [ReadResult::default()];
    let receipt = {
        let mut requests = [ReadRequest::new(72, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        dataset
            .read_many_into(&exact, &mut requests, &mut results, None)
            .unwrap()
    };
    assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
    assert_eq!(receipt.cache_hits(), 1);
    assert_eq!(receipt.system_calls(), 0);
    assert_eq!(
        receipt.retained_plan_requested_bytes(),
        exact.memory_info().total_retained_host_requested_bytes()
    );
    assert_eq!(
        exact.memory_info().total_retained_host_requested_bytes(),
        minimum
    );
}
