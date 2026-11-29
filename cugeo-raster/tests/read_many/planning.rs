// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::temp_file::TempFile;
use crate::common::tiff_builder::{
    classic_native_strip, classic_u8_planar_separate, classic_u8_tiled, native_scalar, TestEndian,
};
use crate::counted_allocations;
use crate::fixtures::{classic_u8_large_discontiguous_tiles, destination, destination_spec};
use cugeo_raster::io::{
    BackendPolicy, IoStrategy, ReadBatchCompletion, ReadPolicy, ReadRequest, ReadRequestSpec,
    ReadResult, ReadStatus,
};
use cugeo_raster::{Dataset, NativeSampleType, Window};

#[test]
fn deduplicates_connected_windows_coalesces_reads_and_reuses_the_plan() {
    let fixture = TempFile::write("dedup", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let windows = [
        Window::new(0, 0, 2, 2).unwrap(),
        Window::new(0, 0, 2, 2).unwrap(),
        Window::new(1, 1, 1, 1).unwrap(),
        Window::new(2, 0, 2, 2).unwrap(),
        Window::new(2, 2, 2, 1).unwrap(),
    ];
    let specs = windows
        .iter()
        .enumerate()
        .map(|(index, window)| {
            let destination = destination_spec(
                window.width(),
                window.height(),
                1,
                NativeSampleType::U8,
                window.width(),
                1,
                1,
            );
            ReadRequestSpec::new(100 + index as u64, 0, *window, destination)
        })
        .collect::<Vec<_>>();
    let probe = dataset.plan_reads(&specs, ReadPolicy::default()).unwrap();
    let fixed_retained_bytes = probe.memory_info().total_retained_host_requested_bytes()
        - probe.memory_info().payload_arena_required_bytes();
    drop(probe);
    let policy =
        ReadPolicy::new(BackendPolicy::NativeTiff, fixed_retained_bytes + 8, true).unwrap();
    let plan = dataset.plan_reads(&specs, policy).unwrap();
    assert_eq!(plan.unique_blocks(), 3);
    assert_eq!(plan.duplicate_blocks(), 2);
    assert_eq!(plan.subbatch_count(), 2);
    assert_eq!(plan.minimum_required_bytes(), fixed_retained_bytes + 4);
    assert_eq!(plan.peak_planned_live_bytes(), 8);
    let memory = plan.memory_info();
    assert_eq!(memory.payload_arena_required_bytes(), 8);
    assert_eq!(memory.payload_arena_alignment_bytes(), 1);
    assert_eq!(memory.peak_encoded_staging_bytes(), 8);
    assert_eq!(memory.peak_endian_conversion_scratch_bytes(), 0);
    assert_eq!(
        memory.total_retained_host_requested_bytes(),
        memory.schedule_bytes()
            + memory.workspace_io_scratch_bytes()
            + memory.worker_stack_bytes()
            + memory.worker_queue_requested_bytes()
            + memory.payload_arena_required_bytes()
    );
    assert!(memory.total_retained_host_requested_bytes() <= policy.memory_budget_bytes());
    assert!(memory.retained_allocation_count() > 0);
    assert!(memory.requested_byte_accounting_is_exact());
    assert!(!memory.allocator_bytes_are_exact());
    assert!(!memory.allocator_bytes_are_measured());
    assert_eq!(memory.chunk_cache_capacity_bytes(), 0);
    assert_eq!(memory.chunk_cache_resident_bytes(), 0);
    assert_eq!(memory.chunk_cache_high_water_bytes(), 0);
    assert_eq!(memory.device_bytes(), 0);
    assert_eq!(memory.pinned_host_bytes(), 0);
    assert_eq!(memory.host_to_device_transfer_bytes(), 0);
    assert_eq!(memory.device_to_host_transfer_bytes(), 0);
    assert_eq!(memory.codec_scratch_bytes(), 0);
    assert!((plan.read_amplification().unwrap() - (2.0 / 3.0)).abs() < f64::EPSILON);

    for _ in 0..2 {
        let mut outputs = [vec![0u8; 4], vec![0; 7], vec![0; 1], vec![0; 4], vec![0; 2]];
        let (receipt, results) = {
            let mut requests = specs
                .iter()
                .zip(outputs.iter_mut())
                .map(|(spec, output)| {
                    ReadRequest::new(
                        spec.request_id(),
                        spec.image_index(),
                        spec.window(),
                        unsafe { destination(output, spec.destination()) },
                    )
                })
                .collect::<Vec<_>>();
            let mut results = vec![ReadResult::default(); specs.len()];
            let receipt = dataset
                .read_many_into(&plan, &mut requests, &mut results, None)
                .unwrap();
            (receipt, results)
        };
        assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
        assert_eq!(receipt.completed_prefix_count(), 5);
        assert_eq!(receipt.unique_blocks(), 3);
        assert_eq!(receipt.duplicate_blocks(), 2);
        assert_eq!(receipt.subbatch_count(), 2);
        assert_eq!(receipt.cache_hits(), 0);
        assert_eq!(receipt.active_payload_high_water_bytes(), 8);
        assert_eq!(receipt.transient_host_high_water_bytes(), 0);
        assert_eq!(
            receipt.retained_plan_requested_bytes(),
            memory.total_retained_host_requested_bytes()
        );
        assert_eq!(receipt.execution_allocation_count(), 0);
        assert_eq!(receipt.execution_allocation_bytes(), 0);
        assert_eq!(receipt.physical_storage_range_count(), 2);
        assert_eq!(receipt.device_bytes(), 0);
        assert_eq!(receipt.pinned_host_bytes(), 0);
        assert_eq!(receipt.host_to_device_transfer_bytes(), 0);
        assert_eq!(receipt.device_to_host_transfer_bytes(), 0);
        assert_eq!(receipt.codec_scratch_bytes(), 0);
        assert!((receipt.read_amplification().unwrap() - (2.0 / 3.0)).abs() < f64::EPSILON);
        #[cfg(target_os = "linux")]
        assert_eq!(receipt.system_calls(), 2);
        assert!(results
            .iter()
            .all(|result| result.status() == ReadStatus::Completed));
        assert_eq!(outputs[0][..4], [1, 2, 5, 6]);
        assert_eq!(outputs[1][..4], [1, 2, 5, 6]);
        assert_eq!(outputs[2], [6]);
        assert_eq!(outputs[3], [3, 4, 7, 8]);
        assert_eq!(outputs[4], [11, 12]);
    }
}

#[test]
fn scatters_one_planar_source_to_bip_bil_bsq_and_general_destinations() {
    let fixture = TempFile::write("layouts", &classic_u8_planar_separate());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, 2, 2).unwrap();
    let destination_specs = [
        destination_spec(2, 2, 2, NativeSampleType::U8, 4, 2, 1),
        destination_spec(2, 2, 2, NativeSampleType::U8, 4, 1, 2),
        destination_spec(2, 2, 2, NativeSampleType::U8, 2, 1, 4),
        destination_spec(2, 2, 2, NativeSampleType::U8, 10, 3, 1),
    ];
    let specs = destination_specs
        .iter()
        .enumerate()
        .map(|(index, destination)| ReadRequestSpec::new(index as u64, 0, window, *destination))
        .collect::<Vec<_>>();
    let plan = dataset.plan_reads(&specs, ReadPolicy::default()).unwrap();
    assert_eq!(plan.unique_blocks(), 2);
    assert_eq!(plan.duplicate_blocks(), 6);
    assert_eq!(plan.conversion_bytes(), 24);

    let mut bip = vec![0u8; 8];
    let mut bil = vec![0u8; 8];
    let mut bsq = vec![0u8; 8];
    let mut general = vec![0xadu8; 15];
    let (receipt, results) = {
        let mut requests = vec![
            ReadRequest::new(0, 0, window, unsafe {
                destination(&mut bip, specs[0].destination())
            }),
            ReadRequest::new(1, 0, window, unsafe {
                destination(&mut bil, specs[1].destination())
            }),
            ReadRequest::new(2, 0, window, unsafe {
                destination(&mut bsq, specs[2].destination())
            }),
            ReadRequest::new(3, 0, window, unsafe {
                destination(&mut general, specs[3].destination())
            }),
        ];
        let mut results = vec![ReadResult::default(); 4];
        let receipt = dataset
            .read_many_into(&plan, &mut requests, &mut results, None)
            .unwrap();
        (receipt, results)
    };
    assert_eq!(receipt.output_bytes(), 32);
    assert_eq!(receipt.conversion_bytes(), 24);
    assert!(results
        .iter()
        .all(|result| result.status() == ReadStatus::Completed));
    assert_eq!(bip, [1, 10, 2, 20, 3, 30, 4, 40]);
    assert_eq!(bil, [1, 2, 10, 20, 3, 4, 30, 40]);
    assert_eq!(bsq, [1, 2, 3, 4, 10, 20, 30, 40]);
    assert_eq!(&general[0..5], &[1, 10, 0xad, 2, 20]);
    assert_eq!(&general[10..15], &[3, 30, 0xad, 4, 40]);
}

#[test]
fn every_native_sample_type_is_bit_exact_in_both_byte_orders() {
    let cases = [
        (NativeSampleType::U8, 8, 1, vec![1, 250]),
        (NativeSampleType::U16, 16, 1, vec![1, 0xfedc]),
        (
            NativeSampleType::I16,
            16,
            2,
            vec![(-7i16) as u16 as u64, 123],
        ),
        (
            NativeSampleType::I32,
            32,
            2,
            vec![(-77i32) as u32 as u64, 123_456],
        ),
        (
            NativeSampleType::F32,
            32,
            3,
            vec![f32::to_bits(-1.25) as u64, f32::to_bits(3.5) as u64],
        ),
        (
            NativeSampleType::F64,
            64,
            3,
            vec![f64::to_bits(-1.25), f64::to_bits(3.5)],
        ),
    ];
    for endian in [TestEndian::Little, TestEndian::Big] {
        for (sample_type, bits, format, values) in &cases {
            let fixture = TempFile::write(
                "native-types",
                &classic_native_strip(endian, *bits, *format, values.len() as u32, 1, values),
            );
            let dataset = Dataset::open(fixture.path()).unwrap();
            let element = sample_type.size();
            let window = Window::new(0, 0, 2, 1).unwrap();
            let destination_schema =
                destination_spec(2, 1, 1, *sample_type, element * 2, element, element);
            let spec = ReadRequestSpec::new(9, 0, window, destination_schema);
            let plan = dataset
                .plan_reads(&[spec.clone()], ReadPolicy::default())
                .unwrap();
            let mut output = vec![0u8; element * 2];
            let receipt = {
                let mut requests = [ReadRequest::new(9, 0, window, unsafe {
                    destination(&mut output, destination_schema)
                })];
                let mut results = [ReadResult::default()];
                dataset
                    .read_many_into(&plan, &mut requests, &mut results, None)
                    .unwrap()
            };
            let expected = values
                .iter()
                .flat_map(|value| native_scalar(*value, element))
                .collect::<Vec<_>>();
            assert_eq!(output, expected);
            let converts = !matches!(sample_type, NativeSampleType::U8)
                && matches!(endian, TestEndian::Big) == cfg!(target_endian = "little");
            assert_eq!(
                receipt.conversion_bytes(),
                if converts { output.len() } else { 0 }
            );
        }
    }
}

#[test]
fn one_plan_serializes_safe_concurrent_reuse() {
    let fixture = TempFile::write("concurrent-reuse", &classic_u8_tiled());
    let dataset = Dataset::open(fixture.path()).unwrap();
    let window = Window::new(0, 0, 2, 2).unwrap();
    let schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let plan = dataset
        .plan_reads(
            &[ReadRequestSpec::new(88, 0, window, schema)],
            ReadPolicy::default(),
        )
        .unwrap();

    std::thread::scope(|scope| {
        let run = || {
            let mut output = [0u8; 4];
            let mut requests = [ReadRequest::new(88, 0, window, unsafe {
                destination(&mut output, schema)
            })];
            let mut results = [ReadResult::default()];
            let receipt = dataset
                .read_many_into(&plan, &mut requests, &mut results, None)
                .unwrap();
            assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
            assert_eq!(results[0].status(), ReadStatus::Completed);
            output
        };
        let first = scope.spawn(run);
        let second = scope.spawn(run);
        assert_eq!(first.join().unwrap(), [1, 2, 5, 6]);
        assert_eq!(second.join().unwrap(), [1, 2, 5, 6]);
    });
}

#[test]
fn cached_parallel_scatter_is_exact_and_execution_allocation_free() {
    const WIDTH: usize = 2048;
    const HEIGHT: usize = 600;
    const TILE_BYTES: usize = 1024 * HEIGHT;

    let (full_file, _) = classic_u8_large_discontiguous_tiles();
    let fixture = TempFile::write("parallel-scatter", &full_file);
    let dataset = Dataset::open_with_cache_capacity(fixture.path(), 2 * TILE_BYTES).unwrap();
    let window = Window::new(0, 0, WIDTH, HEIGHT).unwrap();
    let schema = destination_spec(WIDTH, HEIGHT, 1, NativeSampleType::U8, WIDTH, 1, 1);

    let cache_seed_schema = destination_spec(1, 1, 1, NativeSampleType::U8, 1, 1, 1);
    for (x, expected) in [(0, 0x11), (1024, 0x22)] {
        let cache_seed_window = Window::new(x, 0, 1, 1).unwrap();
        let mut cache_seed = [0u8; 1];
        let mut cache_seed_destination = unsafe { destination(&mut cache_seed, cache_seed_schema) };
        dataset
            .read_native_host(0, cache_seed_window, &mut cache_seed_destination)
            .unwrap();
        assert_eq!(cache_seed, [expected]);
    }
    let plan = dataset
        .plan_reads(
            &[ReadRequestSpec::new(91, 0, window, schema)],
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 2)
                .unwrap(),
        )
        .unwrap();
    assert_eq!(plan.worker_count(), 2);

    let mut output = vec![0x5a; WIDTH * HEIGHT];
    let mut results = [ReadResult::default()];
    let (execution, observed_allocations) = counted_allocations(|| {
        let mut requests = [ReadRequest::new(91, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        dataset.read_many_into(&plan, &mut requests, &mut results, None)
    });
    let receipt = execution.unwrap();
    assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
    assert_eq!(receipt.cache_hits(), 2);
    assert_eq!(receipt.system_calls(), 0);
    assert_eq!(receipt.worker_count(), 2);
    assert_eq!(receipt.execution_allocation_count(), 0);
    assert_eq!(receipt.execution_allocation_bytes(), 0);
    assert_eq!(observed_allocations, 0);
    assert_eq!(results[0].status(), ReadStatus::Completed);
    for row in output.chunks_exact(WIDTH) {
        assert!(row[..1024].iter().all(|value| *value == 0x11));
        assert!(row[1024..].iter().all(|value| *value == 0x22));
    }
}

#[test]
fn reports_encoded_cache_hits_and_rejects_unsplittable_or_changed_requests() {
    let fixture = TempFile::write("cache-identity", &classic_u8_tiled());
    let dataset = Dataset::open_with_cache_capacity(fixture.path(), 4).unwrap();
    let window = Window::new(1, 1, 1, 1).unwrap();
    let schema = destination_spec(1, 1, 1, NativeSampleType::U8, 1, 1, 1);

    let mut seed = [0u8; 1];
    {
        let mut destination = unsafe { destination(&mut seed, schema) };
        dataset
            .read_native_host(0, window, &mut destination)
            .unwrap();
    }
    assert_eq!(seed, [6]);

    let spec = ReadRequestSpec::new(41, 0, window, schema);
    let plan = dataset
        .plan_reads(&[spec.clone()], ReadPolicy::default())
        .unwrap();
    let mut output = [0u8; 2];
    let mut results = [ReadResult::default()];
    let receipt = {
        let mut requests = [ReadRequest::new(41, 0, window, unsafe {
            destination(&mut output, schema)
        })];
        dataset
            .read_many_into(&plan, &mut requests, &mut results, None)
            .unwrap()
    };
    assert_eq!(output[0], 6);
    assert_eq!(receipt.cache_hits(), 1);
    assert_eq!(receipt.system_calls(), 0);
    assert_eq!(receipt.io_strategy(), IoStrategy::BoundedChunkCache);
    assert_eq!(results[0].io_strategy(), IoStrategy::BoundedChunkCache);

    let left_window = Window::new(0, 0, 2, 2).unwrap();
    let right_window = Window::new(2, 0, 2, 2).unwrap();
    let wide_window = Window::new(0, 0, 4, 2).unwrap();
    let tile_schema = destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1);
    let wide_schema = destination_spec(4, 2, 1, NativeSampleType::U8, 4, 1, 1);
    let mixed_specs = [
        ReadRequestSpec::new(43, 0, left_window, tile_schema),
        ReadRequestSpec::new(44, 0, right_window, tile_schema),
        ReadRequestSpec::new(45, 0, wide_window, wide_schema),
    ];
    let mixed_plan = dataset
        .plan_reads(&mixed_specs, ReadPolicy::default())
        .unwrap();
    let mut left_output = [0u8; 4];
    let mut right_output = [0u8; 4];
    let mut wide_output = [0u8; 8];
    let mut mixed_results = [
        ReadResult::default(),
        ReadResult::default(),
        ReadResult::default(),
    ];
    let mixed_receipt = {
        let mut requests = [
            ReadRequest::new(43, 0, left_window, unsafe {
                destination(&mut left_output, tile_schema)
            }),
            ReadRequest::new(44, 0, right_window, unsafe {
                destination(&mut right_output, tile_schema)
            }),
            ReadRequest::new(45, 0, wide_window, unsafe {
                destination(&mut wide_output, wide_schema)
            }),
        ];
        dataset
            .read_many_into(&mixed_plan, &mut requests, &mut mixed_results, None)
            .unwrap()
    };
    assert_eq!(mixed_receipt.cache_hits(), 1);
    assert_eq!(mixed_receipt.io_strategy(), IoStrategy::BoundedChunkStaging);
    assert_eq!(
        mixed_results[0].io_strategy(),
        IoStrategy::BoundedChunkCache
    );
    assert_eq!(
        mixed_results[1].io_strategy(),
        IoStrategy::BoundedChunkStaging
    );
    assert_eq!(
        mixed_results[2].io_strategy(),
        IoStrategy::BoundedChunkStaging
    );
    assert_eq!(left_output, [1, 2, 5, 6]);
    assert_eq!(right_output, [3, 4, 7, 8]);
    assert_eq!(wide_output, [1, 2, 3, 4, 5, 6, 7, 8]);

    let mut unchanged = [0x7au8; 1];
    {
        let mut changed = [ReadRequest::new(42, 0, window, unsafe {
            destination(&mut unchanged, schema)
        })];
        assert!(dataset
            .read_many_into(&plan, &mut changed, &mut results, None)
            .is_err());
    }
    assert_eq!(unchanged, [0x7a]);

    let separate = [
        ReadRequestSpec::new(
            1,
            0,
            Window::new(0, 0, 2, 2).unwrap(),
            destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1),
        ),
        ReadRequestSpec::new(
            2,
            0,
            Window::new(2, 0, 2, 2).unwrap(),
            destination_spec(2, 2, 1, NativeSampleType::U8, 2, 1, 1),
        ),
    ];
    assert!(dataset
        .plan_reads(
            &separate,
            ReadPolicy::new(BackendPolicy::NativeTiff, 4, false).unwrap(),
        )
        .is_err());
}
