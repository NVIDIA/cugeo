// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::TempFile;
use crate::common::tiff_builder::classic_u8_tiled;
use crate::counted_allocations;
use crate::fixtures::{classic_u8_large_discontiguous_tiles, destination, destination_spec};
use cugeo_raster::io::{
    BackendPolicy, ReadBatchCompletion, ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult,
    ReadStatus,
};
use cugeo_raster::{Dataset, NativeRasterMut, NativeSampleType, Window};
use std::fs::OpenOptions;

#[test]
fn parallel_worker_failure_drains_results_and_plan_remains_reusable() {
    const WIDTH: usize = 2048;
    const HEIGHT: usize = 600;
    const TILE_BYTES: usize = 1024 * HEIGHT;

    let (full_file, second_pixels_offset) = classic_u8_large_discontiguous_tiles();
    let fixture = TempFile::write("parallel-failure-reuse", &full_file);
    let dataset = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, WIDTH, HEIGHT).unwrap();
    let schema = destination_spec(WIDTH, HEIGHT, 1, NativeSampleType::U8, WIDTH, 1, 1);
    let plan = dataset
        .plan_reads(
            &[ReadRequestSpec::new(89, 0, window, schema)],
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 2)
                .unwrap(),
        )
        .unwrap();
    assert_eq!(plan.worker_count(), 2);

    OpenOptions::new()
        .write(true)
        .open(fixture.path())
        .unwrap()
        .set_len((second_pixels_offset + TILE_BYTES / 2) as u64)
        .unwrap();
    let mut output = vec![0x5a; WIDTH * HEIGHT];
    let mut results = [ReadResult::default()];
    let (failed, observed_allocations) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let (execution, observed_allocations) = counted_allocations(|| {
                    let mut requests = [ReadRequest::new(89, 0, window, unsafe {
                        destination(&mut output, schema)
                    })];
                    dataset.read_many_into(&plan, &mut requests, &mut results, None)
                });
                (execution.unwrap(), observed_allocations)
            })
            .join()
            .unwrap()
    });
    assert_eq!(failed.completion(), ReadBatchCompletion::Failed);
    assert_eq!(failed.physical_storage_range_count(), 2);
    assert!(failed.system_calls() >= 3);
    assert!(failed.failure_message().unwrap().contains("unexpected EOF"));
    assert_eq!(failed.execution_allocation_count(), 0);
    assert_eq!(failed.execution_allocation_bytes(), 0);
    assert_eq!(failed.transient_host_high_water_bytes(), 0);
    assert_eq!(observed_allocations, 0);
    assert_eq!(results[0].status(), ReadStatus::Failed);
    assert!(output.iter().all(|value| *value == 0x5a));

    std::fs::write(fixture.path(), &full_file).unwrap();
    let (execution, observed_allocations) = counted_allocations(|| {
        let mut requests = [ReadRequest::new(89, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        dataset.read_many_into(&plan, &mut requests, &mut results, None)
    });
    let completed = execution.unwrap();
    assert_eq!(completed.completion(), ReadBatchCompletion::Complete);
    assert_eq!(completed.physical_storage_range_count(), 2);
    assert_eq!(completed.execution_allocation_count(), 0);
    assert_eq!(completed.execution_allocation_bytes(), 0);
    assert_eq!(completed.transient_host_high_water_bytes(), 0);
    assert_eq!(observed_allocations, 0);
    assert_eq!(results[0].status(), ReadStatus::Completed);
    for row in output.chunks_exact(WIDTH) {
        assert!(row[..1024].iter().all(|value| *value == 0x11));
        assert!(row[1024..].iter().all(|value| *value == 0x22));
    }
}

#[test]
fn rejects_insufficient_capacity_identity_and_wrong_dataset_before_mutation() {
    let fixture = TempFile::write("preflight", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let other = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, 2, 2).unwrap();
    let destination_schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let specs = [
        ReadRequestSpec::new(1, 0, window, destination_schema),
        ReadRequestSpec::new(2, 0, window, destination_schema),
    ];
    assert!(dataset
        .plan_reads(
            &specs,
            ReadPolicy::new(BackendPolicy::NativeTiff, 3, true).unwrap()
        )
        .is_err());
    let plan = dataset.plan_reads(&specs, ReadPolicy::default()).unwrap();

    let mut bytes = vec![0x5au8; 8];
    let pointer = bytes.as_mut_ptr();
    let mut results = [ReadResult::default(), ReadResult::default()];
    {
        let mut requests = unsafe {
            [
                ReadRequest::new(
                    1,
                    0,
                    window,
                    NativeRasterMut::from_raw(pointer, 4, 2, 2, 1, 2, 1, 1, NativeSampleType::U8)
                        .unwrap(),
                ),
                ReadRequest::new(
                    99,
                    0,
                    window,
                    NativeRasterMut::from_raw(
                        pointer.add(4),
                        4,
                        2,
                        2,
                        1,
                        2,
                        1,
                        1,
                        NativeSampleType::U8,
                    )
                    .unwrap(),
                ),
            ]
        };
        assert!(dataset
            .read_many_into(&plan, &mut requests, &mut results, None)
            .is_err());
    }
    assert_eq!(bytes, [0x5a; 8]);
    assert_eq!(results, [ReadResult::default(), ReadResult::default()]);
    let mut left = vec![0x33; 4];
    let mut right = vec![0x44; 4];
    {
        let mut requests = [
            ReadRequest::new(1, 0, window, unsafe {
                destination(&mut left, destination_schema)
            }),
            ReadRequest::new(2, 0, window, unsafe {
                destination(&mut right, destination_schema)
            }),
        ];
        assert!(other
            .read_many_into(&plan, &mut requests, &mut results, None)
            .is_err());
    }
    assert_eq!(left, [0x33; 4]);
    assert_eq!(right, [0x44; 4]);
}

#[test]
fn cancellation_and_runtime_failure_keep_atomic_subbatches_observable() {
    let fixture = TempFile::write("cancel-failure", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let windows = [
        Window::new(0, 0, 2, 2).unwrap(),
        Window::new(2, 0, 2, 2).unwrap(),
    ];
    let destination_schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let specs = [
        ReadRequestSpec::new(1, 0, windows[0], destination_schema),
        ReadRequestSpec::new(2, 0, windows[1], destination_schema),
    ];
    let probe = dataset.plan_reads(&specs, ReadPolicy::default()).unwrap();
    let fixed_retained_bytes = probe.memory_info().total_retained_host_requested_bytes()
        - probe.memory_info().payload_arena_required_bytes();
    drop(probe);
    let plan = dataset
        .plan_reads(
            &specs,
            ReadPolicy::new(BackendPolicy::NativeTiff, fixed_retained_bytes + 4, true).unwrap(),
        )
        .unwrap();
    assert_eq!(plan.subbatch_count(), 2);

    let cancellation = cugeo_raster::io::ReadCancellation::new();
    cancellation.cancel();
    let mut left = vec![0x33; 4];
    let mut right = vec![0x44; 4];
    let mut results = [ReadResult::default(), ReadResult::default()];
    let receipt = {
        let mut requests = [
            ReadRequest::new(1, 0, windows[0], unsafe {
                destination(&mut left, destination_schema)
            }),
            ReadRequest::new(2, 0, windows[1], unsafe {
                destination(&mut right, destination_schema)
            }),
        ];
        dataset
            .read_many_into(&plan, &mut requests, &mut results, Some(&cancellation))
            .unwrap()
    };
    assert_eq!(receipt.completion(), ReadBatchCompletion::Cancelled);
    assert_eq!(receipt.cancelled_requests(), 2);
    assert_eq!(receipt.subbatch_count(), 0);
    assert_eq!(receipt.read_amplification(), None);
    assert_eq!(receipt.active_payload_high_water_bytes(), 0);
    assert_eq!(receipt.transient_host_high_water_bytes(), 0);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(receipt.execution_allocation_bytes(), 0);
    assert_eq!(receipt.physical_storage_range_count(), 0);
    assert_eq!(receipt.storage_read_time_ns(), 0);
    assert_eq!(receipt.decode_endian_predictor_time_ns(), 0);
    assert_eq!(receipt.scatter_conversion_time_ns(), 0);
    assert!(results
        .iter()
        .all(|result| result.status() == ReadStatus::Cancelled));
    assert_eq!(left, [0x33; 4]);
    assert_eq!(right, [0x44; 4]);

    cancellation.reset();
    OpenOptions::new()
        .write(true)
        .open(fixture.path())
        .unwrap()
        .set_len(172)
        .unwrap();
    let mut left = vec![0x55; 4];
    let mut right = vec![0x66; 4];
    let (execution, observed_allocations) = counted_allocations(|| {
        let mut requests = [
            ReadRequest::new(1, 0, windows[0], unsafe {
                destination(&mut left, destination_schema)
            }),
            ReadRequest::new(2, 0, windows[1], unsafe {
                destination(&mut right, destination_schema)
            }),
        ];
        dataset.read_many_into(&plan, &mut requests, &mut results, None)
    });
    let receipt = execution.unwrap();
    assert_eq!(receipt.completion(), ReadBatchCompletion::Failed);
    let failure = receipt.failure_message().unwrap();
    assert!(failure.contains("unexpected EOF"));
    assert!(failure.contains("offset"));
    assert_eq!(observed_allocations, 0);
    assert_eq!(receipt.failed_requests(), 1);
    assert_eq!(receipt.completed_requests(), 1);
    assert_eq!(receipt.completed_prefix_count(), 1);
    assert_eq!(receipt.subbatch_count(), 1);
    assert_eq!(receipt.unique_blocks(), 1);
    assert_eq!(receipt.stored_bytes(), 4);
    assert_eq!(receipt.decoded_bytes(), 4);
    assert_eq!(receipt.output_bytes(), 4);
    assert_eq!(receipt.read_amplification(), Some(1.0));
    assert_eq!(receipt.active_payload_high_water_bytes(), 4);
    assert_eq!(receipt.transient_host_high_water_bytes(), 0);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(receipt.execution_allocation_bytes(), 0);
    assert_eq!(receipt.physical_storage_range_count(), 2);
    assert!(receipt.storage_read_time_ns() > 0);
    assert!(receipt.decode_endian_predictor_time_ns() > 0);
    assert!(receipt.scatter_conversion_time_ns() > 0);
    // One successful first-subbatch preadv, then a short preadv and the EOF
    // retry needed to prove the second atomic subbatch failed.
    assert_eq!(receipt.system_calls(), 3);
    assert_eq!(results[0].status(), ReadStatus::Completed);
    assert_eq!(results[1].status(), ReadStatus::Failed);
    assert_eq!(left, [1, 2, 5, 6]);
    assert_eq!(right, [0x66; 4]);
}

#[test]
fn failed_atomic_subbatch_does_not_commit_a_probed_cache_hit() {
    let fixture = TempFile::write("failed-cache-probe", &classic_u8_tiled());
    let dataset = Dataset::open_with_cache_capacity(fixture.path(), 4).unwrap();
    let cached_window = Window::new(0, 0, 2, 2).unwrap();
    let cached_schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let mut seed = [0u8; 4];
    {
        let mut cached_destination = unsafe { destination(&mut seed, cached_schema) };
        dataset
            .read_native_host(0, cached_window, &mut cached_destination)
            .unwrap();
    }
    assert_eq!(seed, [1, 2, 5, 6]);

    let window = Window::new(0, 0, 4, 2).unwrap();
    let schema = destination_spec(4, 2, 1, NativeSampleType::U8, 4, 1, 1);
    let plan = dataset
        .plan_reads(
            &[ReadRequestSpec::new(90, 0, window, schema)],
            ReadPolicy::default(),
        )
        .unwrap();
    OpenOptions::new()
        .write(true)
        .open(fixture.path())
        .unwrap()
        .set_len(172)
        .unwrap();

    let mut output = [0x5au8; 8];
    let mut results = [ReadResult::default()];
    let (execution, observed_allocations) = counted_allocations(|| {
        let mut requests = [ReadRequest::new(90, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        dataset.read_many_into(&plan, &mut requests, &mut results, None)
    });
    let receipt = execution.unwrap();
    assert_eq!(receipt.completion(), ReadBatchCompletion::Failed);
    assert_eq!(receipt.completed_requests(), 0);
    assert_eq!(receipt.failed_requests(), 1);
    assert_eq!(receipt.cache_hits(), 0);
    assert_eq!(receipt.unique_blocks(), 0);
    assert_eq!(receipt.stored_bytes(), 0);
    assert_eq!(receipt.decoded_bytes(), 0);
    assert_eq!(receipt.output_bytes(), 0);
    assert_eq!(receipt.read_amplification(), None);
    assert_eq!(receipt.system_calls(), 2);
    assert_eq!(receipt.active_payload_high_water_bytes(), 8);
    assert_eq!(observed_allocations, 0);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(receipt.execution_allocation_bytes(), 0);
    assert_eq!(receipt.transient_host_high_water_bytes(), 0);
    assert_eq!(receipt.physical_storage_range_count(), 1);
    assert!(receipt.storage_read_time_ns() > 0);
    assert_eq!(receipt.decode_endian_predictor_time_ns(), 0);
    assert_eq!(receipt.scatter_conversion_time_ns(), 0);
    assert_eq!(results[0].status(), ReadStatus::Failed);
    assert_eq!(output, [0x5a; 8]);
}
