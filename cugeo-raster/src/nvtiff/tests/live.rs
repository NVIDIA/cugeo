// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[test]
#[ignore = "requires a visible GPU, nvTIFF 0.9, and external Python GDAL"]
fn prepared_64_region_matrix_matches_native_and_gdal() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    reset_test_buffer_ledger();
    let stream = TestStream::non_blocking();
    let path = fixture();
    let dataset = Dataset::open(&path).unwrap();
    let path_text = path.to_str().unwrap();
    let free_before = device_mem_info().0;

    // Exercise both real CUDA pool resources before nvTIFF owns them. The
    // invalid frees must be rejected from the preallocated record table
    // without reaching CUDA, while the valid free remains event ordered.
    for pinned in [false, true] {
        let prepared = unsafe { bounded_prepared(path_text, stream.raw()) };
        let stats = validate_allocator_free_contract(&prepared, pinned).unwrap();
        let tested = if pinned { stats.pinned } else { stats.device };
        assert_eq!(tested.allocation_calls, 1);
        assert_eq!(tested.successful_allocations, 1);
        assert_eq!(tested.free_calls, 3);
        assert_eq!(tested.successful_frees, 1);
        assert_eq!(tested.invalid_free_count, 2);
        assert_eq!(tested.free_failures, 2);
        assert_eq!(tested.tracker_failures, 2);
        assert_eq!(tested.pending_frees, 0);
        assert_eq!(tested.current_bytes, 0);
    }

    // Reusing one decoder from 128 to 512 distinguishes retained scratch
    // from transient peak and forces old allocations through the pending
    // state until the completion event is proven.
    let prepared = unsafe { bounded_prepared(path_text, stream.raw()) };
    let free_after_prepare = device_mem_info().0;
    run_live_batch_case(&prepared, &dataset, &path, 128, true, false, false);
    let observed = run_live_batch_case(&prepared, &dataset, &path, 512, false, true, true);
    assert!(observed.execution_start_retained_device_bytes > 0);
    assert!(observed.execution_start_retained_pinned_bytes > 0);
    assert!(observed.execution_transient_device_peak_bytes > 0);
    assert!(observed.execution_transient_pinned_peak_bytes > 0);
    prove_atomic_batch_rejection(&prepared);
    let free_after_generous = device_mem_info().0;
    drop(prepared);

    let required_device = usize::try_from(observed.device.current_bytes).unwrap();
    let required_pinned = usize::try_from(observed.pinned.current_bytes).unwrap();
    assert!(required_device > 1);
    assert!(required_pinned > 1);

    // Recreate the decoder so the measured lifetime peak is also the
    // exact clean-start cap. Exact capacity succeeds with identical native
    // and GDAL hashes; one byte less in either resource is rejected.
    let exact = unsafe {
        NvTiffPrepared::new_bounded(
            path_text,
            stream.raw(),
            required_device,
            required_pinned,
            ALLOCATION_RECORD_CAPACITY,
        )
        .unwrap()
    };
    let exact_receipt = run_live_batch_case(&exact, &dataset, &path, 512, false, false, false);
    assert_eq!(
        exact_receipt.device.hard_capacity_bytes,
        observed.device.current_bytes
    );
    assert_eq!(
        exact_receipt.pinned.hard_capacity_bytes,
        observed.pinned.current_bytes
    );
    assert_eq!(exact_receipt.device.allocation_failures, 0);
    assert_eq!(exact_receipt.pinned.allocation_failures, 0);
    assert_eq!(exact_receipt.device.tracker_failures, 0);
    assert_eq!(exact_receipt.pinned.tracker_failures, 0);
    assert_eq!(exact_receipt.device.pending_frees, 0);
    assert_eq!(exact_receipt.pinned.pending_frees, 0);
    drop(exact);

    prove_capacity_rejection_without_mutation(
        path_text,
        stream.raw(),
        required_device - 1,
        required_pinned,
        "device",
    );
    prove_capacity_rejection_without_mutation(
        path_text,
        stream.raw(),
        required_device,
        required_pinned - 1,
        "pinned",
    );

    let free_after_all = device_mem_info().0;
    eprintln!(
        concat!(
            "{{\"nvtiff_allocator_isolation\":true,",
            "\"cuda_mem_free_before\":{},\"cuda_mem_free_after_prepare\":{},",
            "\"cuda_mem_free_after_generous_execution\":{},",
            "\"cuda_mem_free_after_all_pool_destruction\":{},",
            "\"allocator_bypass_count\":null,",
            "\"unknown_foreign_device_bytes\":null}}"
        ),
        free_before, free_after_prepare, free_after_generous, free_after_all,
    );
    let ledger = test_buffer_ledger();
    assert_eq!(ledger.allocation_calls, 323);
    assert_eq!(ledger.free_calls, 323);
    assert_eq!(ledger.allocation_bytes, 413_275_188);
    assert_eq!(ledger.free_bytes, 413_275_188);
    assert_eq!(ledger.current_bytes, 0);
    // The busy/backpressure probe owns its 220-byte destination while the
    // 64 main 512-square destinations remain live.
    assert_eq!(ledger.peak_bytes, 101_682_396);
    eprintln!(
        concat!(
            "{{\"nvtiff_test_destination_ledger\":true,",
            "\"allocation_calls\":{},\"free_calls\":{},",
            "\"allocation_bytes\":{},\"free_bytes\":{},",
            "\"current_bytes\":{},\"peak_bytes\":{}}}"
        ),
        ledger.allocation_calls,
        ledger.free_calls,
        ledger.allocation_bytes,
        ledger.free_bytes,
        ledger.current_bytes,
        ledger.peak_bytes,
    );
}

#[test]
#[ignore = "requires a visible GPU, nvTIFF 0.9, and external Python GDAL"]
fn prepared_64_mixed_region_sizes_match_native_and_gdal() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    reset_test_buffer_ledger();
    let stream = TestStream::non_blocking();
    let path = fixture();
    let dataset = Dataset::open(&path).unwrap();
    let prepared = unsafe { bounded_prepared(path.to_str().unwrap(), stream.raw()) };
    let windows = deterministic_mixed_windows();
    let (buffers, pitches) = allocate_batch_destinations(&windows);
    let destination_declared_bytes = buffers.iter().map(|buffer| buffer.bytes).sum::<usize>();
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let mut batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    assert_eq!(batch.receipt().support_probe_calls, 1);
    assert_eq!(batch.receipt().decode_calls, 1);
    assert_eq!(batch.receipt().subbatch_count, 1);
    assert_eq!(batch.receipt().results.len(), 64);
    batch.close().unwrap();
    assert!(batch.receipt().device_complete);
    let allocator = batch.receipt().allocator;
    drop(batch);

    let (decoded, native) = verify_batch_destinations(&dataset, &windows, &pitches, &buffers);
    let gdal = gdal_oracle_bytes(&path, &windows);
    assert_eq!(decoded, native);
    assert_eq!(decoded, gdal);
    let hash = fnv1a64(&decoded);
    eprintln!(
        concat!(
            "{{\"nvtiff_mixed_batch_live\":true,\"requests\":64,",
            "\"destination_declared_bytes\":{},\"logical_bytes\":{},",
            "\"decoded_fnv1a64\":\"{:016x}\",",
            "\"support_probe_calls\":1,\"decode_calls\":1,",
            "\"subbatch_count\":1,\"allocator\":{}}}"
        ),
        destination_declared_bytes,
        decoded.len(),
        hash,
        allocator.explain_json(),
    );
    drop(buffers);
    drop(prepared);
    let ledger = test_buffer_ledger();
    assert_eq!(ledger.allocation_calls, 64);
    assert_eq!(ledger.free_calls, 64);
    assert_eq!(ledger.allocation_bytes, destination_declared_bytes as u64);
    assert_eq!(ledger.free_bytes, destination_declared_bytes as u64);
    assert_eq!(ledger.current_bytes, 0);
}

#[test]
#[ignore = "requires a visible GPU, nvTIFF 0.9, and external gdal_translate"]
fn upstream_status_14_distinguishes_individually_supported_ifds() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let source = fixture();
    let fixture = std::env::temp_dir().join(format!(
        "cugeo-raster-nvtiff-status14-{}.tif",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&fixture);
    let first = Command::new("gdal_translate")
        .args([
            "-q",
            "-of",
            "GTiff",
            "-co",
            "TILED=NO",
            "-co",
            "COMPRESS=NONE",
        ])
        .arg(&source)
        .arg(&fixture)
        .status()
        .expect("launch gdal_translate for the first IFD");
    assert!(first.success());
    let second = Command::new("gdal_translate")
        .args([
            "-q",
            "-of",
            "GTiff",
            "-co",
            "TILED=YES",
            "-co",
            "BLOCKXSIZE=256",
            "-co",
            "BLOCKYSIZE=256",
            "-co",
            "COMPRESS=DEFLATE",
            "-co",
            "APPEND_SUBDATASET=YES",
        ])
        .arg(&source)
        .arg(&fixture)
        .status()
        .expect("append the incompatible second IFD");
    assert!(second.success());

    let dataset = Dataset::open(&fixture).unwrap();
    assert_eq!(dataset.info().images().len(), 2);
    let second_ifd = usize::try_from(dataset.info().images()[1].ifd_offset()).unwrap();
    let prepared = unsafe { NvTiffPrepared::new(fixture.to_str().unwrap(), stream.raw()) }.unwrap();
    assert_eq!(probe_ifd_offsets_for_test(&prepared, &[0]).unwrap(), 0);
    assert_eq!(
        probe_ifd_offsets_for_test(&prepared, &[second_ifd]).unwrap(),
        0
    );
    let combined = probe_ifd_offsets_for_test(&prepared, &[0, second_ifd]).unwrap();
    assert_eq!(combined, NVTIFF_STATUS_BATCH_INCOMPATIBLE);
    eprintln!(
        concat!(
            "{{\"nvtiff_status14_live\":true,\"first_status\":0,",
            "\"second_status\":0,\"combined_status\":{},",
            "\"second_ifd_offset\":{}}}"
        ),
        combined, second_ifd,
    );
    drop(prepared);
    drop(dataset);
    std::fs::remove_file(&fixture).unwrap();
}

#[test]
#[ignore = "requires a visible GPU, nvTIFF 0.9, external GDAL, and attribution env"]
fn prepared_allocator_cold_warm_attribution() {
    let side = std::env::var("CUGEO_RASTER_NVTIFF_ATTRIBUTION_SIDE")
        .expect("set CUGEO_RASTER_NVTIFF_ATTRIBUTION_SIDE to 128 or 512")
        .parse::<usize>()
        .unwrap();
    assert!(matches!(side, 128 | 512));
    let warm = std::env::var_os("CUGEO_RASTER_NVTIFF_ATTRIBUTION_WARM").as_deref()
        == Some(std::ffi::OsStr::new("1"));
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let dataset = Dataset::open(&path).unwrap();
    let free_after_context_init = device_mem_info().0;
    let prepared = unsafe { bounded_prepared(path.to_str().unwrap(), stream.raw()) };
    let free_after_prepare = device_mem_info().0;

    if warm {
        run_live_batch_case(&prepared, &dataset, &path, side, false, false, false);
    }
    reset_test_buffer_ledger();
    let free_before_target = device_mem_info().0;
    let allocator = run_live_batch_case(&prepared, &dataset, &path, side, false, false, false);
    let free_after_target = device_mem_info().0;
    drop(prepared);
    let free_after_prepared_drop = device_mem_info().0;
    let ledger = test_buffer_ledger();
    assert_eq!(ledger.allocation_calls, 64);
    assert_eq!(ledger.free_calls, 64);
    assert_eq!(ledger.current_bytes, 0);
    if warm {
        assert_eq!(allocator.device.epoch_allocation_calls, 0);
        assert_eq!(allocator.device.epoch_free_calls, 0);
        assert_eq!(allocator.pinned.epoch_allocation_calls, 0);
        assert_eq!(allocator.pinned.epoch_free_calls, 0);
        assert_eq!(
            allocator.device.epoch_start_bytes,
            allocator.device.epoch_peak_bytes
        );
        assert_eq!(
            allocator.pinned.epoch_start_bytes,
            allocator.pinned.epoch_peak_bytes
        );
    } else {
        assert_eq!(allocator.device.epoch_start_bytes, 0);
        assert_eq!(allocator.pinned.epoch_start_bytes, 0);
        assert!(allocator.device.epoch_allocation_calls > 0);
        assert!(allocator.pinned.epoch_allocation_calls > 0);
    }
    eprintln!(
        concat!(
            "{{\"nvtiff_attribution_child\":true,\"side\":{},\"warm\":{},",
            "\"cuda_mem_free_after_context_init\":{},",
            "\"cuda_mem_free_after_prepare\":{},",
            "\"cuda_mem_free_before_target\":{},",
            "\"cuda_mem_free_after_target\":{},",
            "\"cuda_mem_free_after_prepared_drop\":{},",
            "\"destination_allocation_calls\":{},",
            "\"destination_allocation_bytes\":{},",
            "\"callback_device_epoch_start_bytes\":{},",
            "\"callback_device_epoch_peak_bytes\":{},",
            "\"callback_pinned_epoch_start_bytes\":{},",
            "\"callback_pinned_epoch_peak_bytes\":{},",
            "\"foreign_device_bytes\":null,\"foreign_pinned_bytes\":null}}"
        ),
        side,
        warm,
        free_after_context_init,
        free_after_prepare,
        free_before_target,
        free_after_target,
        free_after_prepared_drop,
        ledger.allocation_calls,
        ledger.allocation_bytes,
        allocator.device.epoch_start_bytes,
        allocator.device.epoch_peak_bytes,
        allocator.pinned.epoch_start_bytes,
        allocator.pinned.epoch_peak_bytes,
    );
}

#[test]
#[ignore = "requires a visible GPU and nvTIFF 0.9"]
fn scalar_decode_retains_external_resources_after_prepared_drop() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let context = current_context().unwrap();
    let make_resource = |residency, alignment| {
        let options = unsafe {
            MemoryResourceOptions::new(
                MemoryResourceKind::CudaAsyncPool,
                residency,
                context,
                0,
                alignment,
                GENEROUS_DEVICE_CAPACITY,
                ALLOCATION_RECORD_CAPACITY,
            )
        }
        .unwrap();
        MemoryResource::cuda_async_pool(options).unwrap()
    };
    let mut device_resource = make_resource(Residency::CudaDevice, 256);
    let mut pinned_resource = make_resource(Residency::PinnedHost, 64);
    let path = fixture();
    let prepared = unsafe {
        NvTiffPrepared::new_resources(
            path.to_str().unwrap(),
            stream.raw(),
            device_resource.clone(),
            pinned_resource.clone(),
        )
    }
    .unwrap();
    let window = Window::new(10, 20, 3, 2).unwrap();
    let row_stride = 32;
    let output = TestBuffer::new(row_stride * window.height());
    let mut decode = unsafe {
        prepared.enqueue(
            Some(window.as_array()),
            output.pointer,
            output.bytes,
            window.width(),
            window.height(),
            3,
            row_stride,
            6,
            2,
            DataType::U16 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    assert!(decode
        .explain_json()
        .contains("\"allocator\":\"generic-memory-resources\""));

    for (source_window, extent, pixel_stride, dtype, buffer_error) in [
        (
            Some([1001, 0, 3, 2]),
            output.bytes,
            6,
            DataType::U16 as u32,
            false,
        ),
        (Some(window.as_array()), 1, 6, DataType::U16 as u32, true),
        (
            Some(window.as_array()),
            output.bytes,
            5,
            DataType::U16 as u32,
            true,
        ),
        (
            Some(window.as_array()),
            output.bytes,
            6,
            DataType::U8 as u32,
            false,
        ),
    ] {
        let invalid = unsafe {
            prepared.enqueue(
                source_window,
                output.pointer,
                extent,
                3,
                2,
                3,
                row_stride,
                pixel_stride,
                2,
                dtype,
                stream.raw(),
            )
        };
        assert!(if buffer_error {
            matches!(invalid, Err(Error::Buffer(_)))
        } else {
            matches!(invalid, Err(Error::InvalidArgument(_)))
        });
    }

    drop(prepared);
    assert!(device_resource
        .close()
        .unwrap_err()
        .to_string()
        .contains("retained"));
    assert!(pinned_resource
        .close()
        .unwrap_err()
        .to_string()
        .contains("retained"));

    decode.close().unwrap();
    let mut storage = vec![0_u8; output.bytes];
    output.copy_to(&mut storage);
    assert_eq!(
        unpack_pitched_u16_c3(&storage, window.width(), window.height(), row_stride),
        host_reference(&Dataset::open(&path).unwrap(), window)
    );
    device_resource.close().unwrap();
    pinned_resource.close().unwrap();

    for (device_capacity, pinned_capacity) in
        [(1, GENEROUS_PINNED_CAPACITY), (GENEROUS_DEVICE_CAPACITY, 1)]
    {
        let bounded = unsafe {
            NvTiffPrepared::new_bounded(
                path.to_str().unwrap(),
                stream.raw(),
                device_capacity,
                pinned_capacity,
                ALLOCATION_RECORD_CAPACITY,
            )
        }
        .unwrap();
        let enqueue = || unsafe {
            bounded.enqueue(
                Some(window.as_array()),
                output.pointer,
                output.bytes,
                window.width(),
                window.height(),
                3,
                row_stride,
                6,
                2,
                DataType::U16 as u32,
                stream.raw(),
            )
        };
        assert!(matches!(enqueue(), Err(Error::ResourceLimit(_))));
        let stats = prepared_allocator_stats(bounded.test_handle().unwrap()).unwrap();
        assert!(stats.device.epoch_failures != 0 || stats.pinned.epoch_failures != 0);
        set_allocator_generation_for_test(&bounded, u64::MAX).unwrap();
        assert!(matches!(enqueue(), Err(Error::ResourceLimit(_))));
        assert!(matches!(enqueue(), Err(Error::Internal(_))));
    }
}

#[test]
#[ignore = "requires a visible GPU and nvTIFF 0.9"]
fn completed_allocator_generation_is_frozen_during_decoder_reuse() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let path = path.to_str().unwrap();

    // Cover an old handle's repeated query/wait/explicit close and the
    // implicit Drop close as separate interleavings while its successor
    // owns the active allocator epoch and pending frees.
    prove_completed_generation_cannot_touch_reuse(path, stream.raw(), true);
    prove_completed_generation_cannot_touch_reuse(path, stream.raw(), false);
}

#[test]
#[ignore = "requires a visible GPU and nvTIFF 0.9"]
fn allocator_generation_never_wraps_or_releases_the_lease_on_error() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let prepared = unsafe { bounded_prepared(path.to_str().unwrap(), stream.raw()) };
    set_allocator_generation_for_test(&prepared, u64::MAX).unwrap();

    let windows = [Window::new(17, 19, 7, 5).unwrap()];
    let pitches = [64];
    let buffers = [TestBuffer::new(pitches[0] * windows[0].height())];
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let mut last = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    assert_eq!(last.receipt().allocator.execution_generation, u64::MAX);
    last.close().unwrap();
    assert!(last.receipt().allocator.completion_snapshot);
    assert_eq!(last.receipt().allocator.active_generation_at_snapshot, 0);
    drop(last);

    let before = copy_batch_storage(&buffers);
    for _ in 0..2 {
        let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
        let error = match unsafe { prepared.enqueue_batch(requests) } {
            Err(error) => error,
            Ok(_) => panic!("exhausted allocator generation counter wrapped"),
        };
        assert!(matches!(error, Error::Internal(_)), "{error}");
        assert!(
            error.to_string().contains("generation exhausted"),
            "{error}"
        );
        assert_eq!(copy_batch_storage(&buffers), before);
        let stats = prepared_allocator_stats(prepared.test_handle().unwrap()).unwrap();
        assert_eq!(stats.active_generation, 0);
    }
}

#[test]
#[ignore = "requires a visible GPU and intentionally aborts child processes"]
fn batch_failure_injection_retains_owners_and_drop_is_fail_closed() {
    const CHILD: &str = "CUGEO_RASTER_NVTIFF_FAIL_CLOSED_CHILD";
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let prepared = unsafe { bounded_prepared(path.to_str().unwrap(), stream.raw()) };
    let windows = [
        Window::new(10, 20, 3, 2).unwrap(),
        Window::new(101, 203, 5, 4).unwrap(),
    ];
    let (buffers, pitches) = allocate_batch_destinations(&windows);
    if let Some(failure) = std::env::var_os(CHILD) {
        let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
        let mut doomed = unsafe { prepared.enqueue_batch(requests) }.unwrap();
        match failure.to_str().unwrap() {
            "wait" => FAIL_NEXT_BATCH_WAIT.store(true, Ordering::Release),
            "close" => {
                doomed.wait().unwrap();
                FAIL_NEXT_BATCH_CLOSE.store(true, Ordering::Release);
            }
            value => panic!("unknown injected failure {value}"),
        }
        drop(doomed);
        panic!("failed nvTIFF batch Drop returned after unproven cleanup");
    }
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let mut batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    let source_lifetime = Arc::downgrade(prepared.retained_dataset());
    drop(prepared);
    assert!(source_lifetime.upgrade().is_some());
    let first_pointer = batch.requests()[0].destination().as_ptr();
    assert_eq!(first_pointer, buffers[0].pointer.cast());
    assert_eq!(batch.receipt().stream, stream.raw());

    FAIL_NEXT_BATCH_WAIT.store(true, Ordering::Release);
    let wait_error = batch.wait().unwrap_err();
    assert!(wait_error
        .to_string()
        .contains("injected nvTIFF batch wait"));
    assert!(!batch.decode.handle.is_null());
    assert_eq!(batch.requests().len(), 2);
    assert!(source_lifetime.upgrade().is_some());
    assert!(batch
        .receipt()
        .results
        .iter()
        .all(|result| result.status == NvTiffBatchRequestStatus::DecodeFailed));
    batch.wait().unwrap();
    assert!(batch.receipt().device_complete);

    FAIL_NEXT_BATCH_CLOSE.store(true, Ordering::Release);
    let close_error = batch.close().unwrap_err();
    assert!(close_error
        .to_string()
        .contains("injected nvTIFF batch close"));
    assert!(!batch.decode.handle.is_null());
    assert_eq!(batch.requests().len(), 2);
    assert!(source_lifetime.upgrade().is_some());
    batch.close().unwrap();
    assert!(batch.decode.handle.is_null());
    drop(batch);
    assert!(source_lifetime.upgrade().is_none());
    let (decoded, native) =
        verify_batch_destinations(&Dataset::open(&path).unwrap(), &windows, &pitches, &buffers);
    assert_eq!(decoded, native);

    for failure in ["wait", "close"] {
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "nvtiff::tests::batch_failure_injection_retains_owners_and_drop_is_fail_closed",
                "--ignored",
            ])
            .env(CHILD, failure)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap();
        assert!(
            !status.success(),
            "injected nvTIFF batch {failure} failure must fail closed"
        );
    }
}

#[test]
#[ignore = "requires CUGEO_RASTER_RUN_NVTIFF_BATCH_BENCHMARK=1 and a CUDA device"]
fn benchmark_prepared_true_batch_against_independent_decoders() {
    if std::env::var_os("CUGEO_RASTER_RUN_NVTIFF_BATCH_BENCHMARK").as_deref()
        != Some(std::ffi::OsStr::new("1"))
    {
        eprintln!("set CUGEO_RASTER_RUN_NVTIFF_BATCH_BENCHMARK=1 to run this benchmark");
        return;
    }
    let iterations = std::env::var("CUGEO_RASTER_NVTIFF_BATCH_BENCHMARK_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|value| *value != 0)
        .unwrap_or(3);
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let path = path.to_str().unwrap();
    let prepared = unsafe { bounded_prepared(path, stream.raw()) };
    benchmark_lane(&prepared, path, stream.raw(), 128, iterations);
    benchmark_lane(&prepared, path, stream.raw(), 512, iterations);
}
