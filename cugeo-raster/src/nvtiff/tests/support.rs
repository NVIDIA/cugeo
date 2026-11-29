// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaMemset(pointer: *mut c_void, value: c_int, bytes: usize) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
    fn cuCtxSetCurrent(context: *mut c_void) -> c_int;
}

struct TestBuffer(DeviceAllocation);

impl TestBuffer {
    fn new(bytes: usize) -> Self {
        let memory = DeviceAllocation::new(bytes);
        assert_eq!(unsafe { cudaMemset(memory.pointer, 0xa5, bytes) }, 0);
        TEST_BUFFER_LEDGER.with(|ledger| {
            let mut ledger = ledger.borrow_mut();
            let bytes = u64::try_from(bytes).unwrap();
            ledger.allocation_calls += 1;
            ledger.allocation_bytes += bytes;
            ledger.current_bytes += bytes;
            ledger.peak_bytes = ledger.peak_bytes.max(ledger.current_bytes);
        });
        Self(memory)
    }
}

impl std::ops::Deref for TestBuffer {
    type Target = DeviceAllocation;

    fn deref(&self) -> &DeviceAllocation {
        &self.0
    }
}

impl Drop for TestBuffer {
    fn drop(&mut self) {
        TEST_BUFFER_LEDGER.with(|ledger| {
            let mut ledger = ledger.borrow_mut();
            let bytes = u64::try_from(self.0.bytes).unwrap();
            ledger.free_calls += 1;
            ledger.free_bytes += bytes;
            ledger.current_bytes -= bytes;
        });
    }
}

fn host_reference(dataset: &Dataset, window: Window) -> Vec<u16> {
    let mut values = vec![0_u16; window.width() * window.height() * 3];
    let mut view = RasterViewMut::bip(&mut values, window.width(), window.height(), 3).unwrap();
    dataset.read_into(0, window, &mut view).unwrap();
    values
}

fn unpack_pitched_u16_c3(
    storage: &[u8],
    width: usize,
    height: usize,
    row_stride: usize,
) -> Vec<u16> {
    let mut values = Vec::with_capacity(width * height * 3);
    for row in 0..height {
        for column in 0..width {
            for band in 0..3 {
                let offset = row * row_stride + column * 6 + band * 2;
                values.push(u16::from_ne_bytes([storage[offset], storage[offset + 1]]));
            }
        }
    }
    values
}

fn deterministic_windows(side: usize) -> Vec<Window> {
    let maximum_origin = 1001 - side;
    let mut windows = Vec::with_capacity(64);
    for index in 0..64 {
        let (x, y) = match index {
            0 => (0, 0),
            1 => (maximum_origin, 0),
            2 => (0, maximum_origin),
            3 => (maximum_origin, maximum_origin),
            4 | 5 => (1, 3),
            _ => (
                (index * 37 + 11) % (maximum_origin + 1),
                (index * 53 + 17) % (maximum_origin + 1),
            ),
        };
        windows.push(Window::new(x, y, side, side).unwrap());
    }
    assert_eq!(windows[4], windows[5], "source-window duplicate was lost");
    windows
}

fn deterministic_mixed_windows() -> Vec<Window> {
    const SHAPES: [(usize, usize); 16] = [
        (1, 1),
        (7, 5),
        (31, 17),
        (64, 63),
        (127, 64),
        (128, 129),
        (191, 192),
        (256, 255),
        (319, 320),
        (384, 383),
        (511, 509),
        (512, 512),
        (73, 211),
        (257, 97),
        (13, 499),
        (499, 13),
    ];
    let mut windows = Vec::with_capacity(64);
    for index in 0..64 {
        if index == 5 {
            windows.push(windows[4]);
            continue;
        }
        let (width, height) = SHAPES[index % SHAPES.len()];
        let maximum_x = 1001 - width;
        let maximum_y = 1001 - height;
        let (x, y) = match index {
            0 => (0, 0),
            1 => (maximum_x, 0),
            2 => (0, maximum_y),
            3 => (maximum_x, maximum_y),
            _ => (
                (index * 37 + 11) % (maximum_x + 1),
                (index * 53 + 17) % (maximum_y + 1),
            ),
        };
        windows.push(Window::new(x, y, width, height).unwrap());
    }
    assert_eq!(windows.len(), 64);
    assert_eq!(windows[4], windows[5]);
    assert!(windows.iter().any(|window| window.width() == 1));
    assert!(windows.iter().any(|window| window.height() == 512));
    windows
}

fn request_id(index: usize) -> u64 {
    10_000 + ((index * 37) % 64) as u64
}

fn allocate_batch_destinations(windows: &[Window]) -> (Vec<TestBuffer>, Vec<usize>) {
    let pitches = windows
        .iter()
        .enumerate()
        .map(|(index, window)| window.width() * 6 + 2 * (index % 31 + 1))
        .collect::<Vec<_>>();
    let buffers = windows
        .iter()
        .zip(&pitches)
        .map(|(window, pitch)| TestBuffer::new(pitch * window.height()))
        .collect::<Vec<_>>();
    (buffers, pitches)
}

fn copy_batch_storage(buffers: &[TestBuffer]) -> Vec<Vec<u8>> {
    buffers
        .iter()
        .map(|buffer| {
            let mut bytes = vec![0_u8; buffer.bytes];
            buffer.copy_to(&mut bytes);
            bytes
        })
        .collect()
}

fn device_mem_info() -> (usize, usize) {
    let mut free = 0;
    let mut total = 0;
    assert_eq!(unsafe { cudaMemGetInfo(&mut free, &mut total) }, 0);
    (free, total)
}

fn without_pool_attribute_volatility(mut stats: NativeAllocatorStats) -> NativeAllocatorStats {
    for resource in [&mut stats.device, &mut stats.pinned] {
        resource.pool_reserved_current = 0;
        resource.pool_reserved_high = 0;
        resource.pool_used_current = 0;
        resource.pool_used_high = 0;
    }
    stats
}

unsafe fn batch_requests<'a>(
    windows: &[Window],
    pitches: &[usize],
    buffers: &[TestBuffer],
) -> Vec<NvTiffBatchRequest<'a>> {
    windows
        .iter()
        .zip(pitches)
        .zip(buffers)
        .enumerate()
        .map(|(index, ((window, pitch), buffer))| {
            let view = RasterViewMut::from_raw(
                buffer.pointer.cast(),
                buffer.bytes,
                window.width(),
                window.height(),
                3,
                *pitch,
                6,
                2,
                DataType::U16,
                Residency::CudaDevice,
            )
            .unwrap();
            NvTiffBatchRequest::new(request_id(index), 0, *window, view)
        })
        .collect()
}

fn append_u16_le(values: &[u16], output: &mut Vec<u8>) {
    for value in values {
        output.extend_from_slice(&value.to_le_bytes());
    }
}

fn verify_batch_destinations(
    dataset: &Dataset,
    windows: &[Window],
    pitches: &[usize],
    buffers: &[TestBuffer],
) -> (Vec<u8>, Vec<u8>) {
    let logical_bytes = windows
        .iter()
        .map(|window| window.width() * window.height() * 6)
        .sum();
    let mut decoded_bytes = Vec::with_capacity(logical_bytes);
    let mut native_bytes = Vec::with_capacity(logical_bytes);
    for (index, ((window, pitch), buffer)) in windows.iter().zip(pitches).zip(buffers).enumerate() {
        let mut storage = vec![0_u8; buffer.bytes];
        buffer.copy_to(&mut storage);
        let row_bytes = window.width() * 6;
        for row in 0..window.height() {
            assert!(
                storage[row * pitch + row_bytes..(row + 1) * pitch]
                    .iter()
                    .all(|byte| *byte == 0xa5),
                "nvTIFF batch request {index} modified row {row} padding"
            );
        }
        let decoded = unpack_pitched_u16_c3(&storage, window.width(), window.height(), *pitch);
        let native = host_reference(dataset, *window);
        assert_eq!(
            decoded, native,
            "nvTIFF batch request {index} differs from native TIFF"
        );
        append_u16_le(&decoded, &mut decoded_bytes);
        append_u16_le(&native, &mut native_bytes);
    }
    (decoded_bytes, native_bytes)
}

fn gdal_oracle_bytes(path: &std::path::Path, windows: &[Window]) -> Vec<u8> {
    let windows_json = format!(
        "[{}]",
        windows
            .iter()
            .map(|window| {
                let [x, y, width, height] = window.as_array();
                format!("[{x},{y},{width},{height}]")
            })
            .collect::<Vec<_>>()
            .join(",")
    );
    let script = concat!(
        "import json,sys,numpy as np\n",
        "from osgeo import gdal\n",
        "gdal.UseExceptions()\n",
        "dataset=gdal.Open(sys.argv[1])\n",
        "assert dataset is not None\n",
        "for window in json.loads(sys.argv[2]):\n",
        " array=dataset.ReadAsArray(*window)\n",
        " interleaved=np.asarray(array).transpose(1,2,0)\n",
        " sys.stdout.buffer.write(interleaved.astype('<u2',copy=False).tobytes(order='C'))\n",
    );
    let output = Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .arg(windows_json)
        .output()
        .expect("launch external Python GDAL oracle");
    assert!(
        output.status.success(),
        "external GDAL oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
    })
}

fn run_live_batch_case(
    prepared: &NvTiffPrepared,
    dataset: &Dataset,
    path: &std::path::Path,
    side: usize,
    exercise_context_retry: bool,
    exercise_busy_backpressure: bool,
    expect_pending_frees: bool,
) -> NvTiffAllocatorReceipt {
    let windows = deterministic_windows(side);
    let free_before_destinations = device_mem_info().0;
    let (buffers, pitches) = allocate_batch_destinations(&windows);
    let destination_declared_bytes = buffers.iter().map(|buffer| buffer.bytes).sum::<usize>();
    let free_after_destinations = device_mem_info().0;
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let mut batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    let free_after_submission = device_mem_info().0;
    assert_eq!(batch.receipt().support_probe_calls, 1);
    assert_eq!(batch.receipt().decode_calls, 1);
    assert_eq!(batch.receipt().subbatch_count, 1);
    assert_eq!(batch.receipt().conversion_bytes, 0);
    assert_eq!(batch.receipt().fallback, None);
    assert_eq!(batch.receipt().results.len(), 64);
    for (index, result) in batch.receipt().results.iter().enumerate() {
        assert_eq!(result.request_index, index);
        assert_eq!(result.request_id, request_id(index));
        assert_eq!(result.window, windows[index]);
    }
    if expect_pending_frees {
        assert!(batch.receipt().allocator.device.pending_frees > 0);
        assert!(batch.receipt().allocator.pinned.pending_frees > 0);
        assert!(
            batch.receipt().allocator.device.current_bytes
                > batch.receipt().allocator.device.epoch_start_bytes
        );
        assert!(
            batch.receipt().allocator.pinned.current_bytes
                > batch.receipt().allocator.pinned.epoch_start_bytes
        );
    }

    if exercise_busy_backpressure {
        let busy_windows = [Window::new(13, 17, 7, 5).unwrap()];
        let (busy_buffers, busy_pitches) = allocate_batch_destinations(&busy_windows);
        let before = copy_batch_storage(&busy_buffers);
        let busy_requests = unsafe { batch_requests(&busy_windows, &busy_pitches, &busy_buffers) };
        let error = match unsafe { prepared.enqueue_batch(busy_requests) } {
            Err(error) => error,
            Ok(_) => panic!("single-flight nvTIFF decoder accepted concurrent work"),
        };
        assert!(error.to_string().contains("already has a decode in flight"));
        assert_eq!(copy_batch_storage(&busy_buffers), before);
    }

    if exercise_context_retry {
        let mut context = ptr::null_mut();
        assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
        assert!(!context.is_null());
        assert_eq!(unsafe { cuCtxSetCurrent(ptr::null_mut()) }, 0);
        assert!(matches!(batch.close(), Err(Error::CudaUnavailable(_))));
        assert!(batch
            .receipt()
            .results
            .iter()
            .all(|result| result.status == NvTiffBatchRequestStatus::Submitted));
        assert_eq!(unsafe { cuCtxSetCurrent(context) }, 0);
    } else {
        // Exercise the nonblocking lifecycle even if this fast fixture has
        // already reached its event by the time the host asks.
        let _ = batch.query().unwrap();
    }
    batch.close().unwrap();
    let free_after_completion = device_mem_info().0;
    assert!(batch.receipt().device_complete);
    assert!(batch
        .receipt()
        .results
        .iter()
        .all(|result| result.status == NvTiffBatchRequestStatus::Completed));
    eprintln!(
        "{{\"nvtiff_allocator_live\":true,\"side\":{},\"allocator\":{}}}",
        side,
        batch.receipt().allocator.explain_json()
    );
    let allocator = batch.receipt().allocator;
    drop(batch);

    let (decoded, native) = verify_batch_destinations(dataset, &windows, &pitches, &buffers);
    let gdal = gdal_oracle_bytes(path, &windows);
    assert_eq!(decoded, native, "nvTIFF/native aggregate differs");
    assert_eq!(decoded, gdal, "nvTIFF/GDAL aggregate differs");
    let decoded_hash = fnv1a64(&decoded);
    let native_hash = fnv1a64(&native);
    let gdal_hash = fnv1a64(&gdal);
    assert_eq!(decoded_hash, native_hash);
    assert_eq!(decoded_hash, gdal_hash);
    eprintln!(
        concat!(
            "{{\"nvtiff_batch_live\":true,\"requests\":64,",
            "\"side\":{},\"logical_bytes\":{},",
            "\"decoded_fnv1a64\":\"{:016x}\",",
            "\"native_fnv1a64\":\"{:016x}\",",
            "\"gdal_fnv1a64\":\"{:016x}\"}}"
        ),
        side,
        decoded.len(),
        decoded_hash,
        native_hash,
        gdal_hash,
    );
    drop(buffers);
    let free_after_destination_release = device_mem_info().0;
    eprintln!(
        concat!(
            "{{\"nvtiff_request_memory_live\":true,\"side\":{},",
            "\"destination_declared_bytes\":{},",
            "\"tracked_requested_device_peak_bytes\":{},",
            "\"tracked_requested_pinned_peak_bytes\":{},",
            "\"tracked_requested_combined_peak_bytes\":{},",
            "\"device_pool_reserved_high_bytes\":{},",
            "\"pinned_pool_reserved_high_bytes\":{},",
            "\"cuda_mem_free_before_destinations\":{},",
            "\"cuda_mem_free_after_destinations\":{},",
            "\"cuda_mem_free_after_submission\":{},",
            "\"cuda_mem_free_after_completion\":{},",
            "\"cuda_mem_free_after_destination_release\":{},",
            "\"foreign_device_bytes\":null,\"foreign_pinned_bytes\":null}}"
        ),
        side,
        destination_declared_bytes,
        u64::try_from(destination_declared_bytes).unwrap() + allocator.device.epoch_peak_bytes,
        allocator.pinned.epoch_peak_bytes,
        u64::try_from(destination_declared_bytes).unwrap()
            + allocator.device.epoch_peak_bytes
            + allocator.pinned.epoch_peak_bytes,
        allocator.device.pool_reserved_high,
        allocator.pinned.pool_reserved_high,
        free_before_destinations,
        free_after_destinations,
        free_after_submission,
        free_after_completion,
        free_after_destination_release,
    );
    allocator
}

fn prove_capacity_rejection_without_mutation(
    path: &str,
    stream: usize,
    device_capacity: usize,
    pinned_capacity: usize,
    expected_resource: &str,
) {
    let prepared = unsafe {
        NvTiffPrepared::new_bounded(
            path,
            stream,
            device_capacity,
            pinned_capacity,
            ALLOCATION_RECORD_CAPACITY,
        )
        .unwrap()
    };
    let windows = deterministic_windows(512);
    let (buffers, pitches) = allocate_batch_destinations(&windows);
    let before = copy_batch_storage(&buffers);
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let error = match unsafe { prepared.enqueue_batch(requests) } {
        Err(error) => error,
        Ok(_) => panic!("one-byte-short {expected_resource} capacity was accepted"),
    };
    assert!(matches!(error, Error::ResourceLimit(_)), "{error}");
    assert!(
        error.to_string().contains("bounded nvTIFF allocator"),
        "{error}"
    );
    assert_eq!(copy_batch_storage(&buffers), before);
    let stats = prepared_allocator_stats(prepared.test_handle().unwrap()).unwrap();
    let rejected = if expected_resource == "device" {
        stats.device
    } else {
        stats.pinned
    };
    assert!(rejected.allocation_failures >= 1);
    assert_eq!(rejected.pending_frees, 0);
    assert!(rejected.current_bytes <= rejected.hard_capacity_bytes);
    assert_eq!(rejected.tracker_failures, 0);
    eprintln!(
        concat!(
            "{{\"nvtiff_allocator_boundary\":\"one-byte-below\",",
            "\"resource\":\"{}\",\"capacity_bytes\":{},",
            "\"allocation_failures\":{},\"destination_unchanged\":true,",
            "\"upstream_error\":{:?}}}"
        ),
        expected_resource,
        rejected.hard_capacity_bytes,
        rejected.allocation_failures,
        error.to_string(),
    );
}

fn prove_completed_generation_cannot_touch_reuse(path: &str, stream: usize, close_old: bool) {
    let prepared = unsafe { bounded_prepared(path, stream) };
    let first_windows = deterministic_windows(128);
    let (first_buffers, first_pitches) = allocate_batch_destinations(&first_windows);
    let first_requests = unsafe { batch_requests(&first_windows, &first_pitches, &first_buffers) };
    let mut first = unsafe { prepared.enqueue_batch(first_requests) }.unwrap();
    first.wait().unwrap();
    let first_frozen = first.receipt().clone();
    let first_generation = first_frozen.allocator.execution_generation;
    assert_ne!(first_generation, 0);
    assert!(first_frozen.allocator.completion_snapshot);
    assert_eq!(first_frozen.allocator.active_generation_at_snapshot, 0);

    let second_windows = deterministic_windows(512);
    let (second_buffers, second_pitches) = allocate_batch_destinations(&second_windows);
    let second_requests =
        unsafe { batch_requests(&second_windows, &second_pitches, &second_buffers) };
    let mut second = unsafe { prepared.enqueue_batch(second_requests) }.unwrap();
    let second_submission = second.receipt().allocator;
    let second_generation = second_submission.execution_generation;
    assert_eq!(second_generation, first_generation + 1);
    assert_eq!(
        second_submission.active_generation_at_snapshot,
        second_generation
    );
    assert!(!second_submission.completion_snapshot);
    assert!(second_submission.device.pending_frees > 0);
    assert!(second_submission.pinned.pending_frees > 0);
    let global_before = prepared_allocator_stats(prepared.test_handle().unwrap()).unwrap();
    assert_eq!(global_before.active_generation, second_generation);

    if close_old {
        assert!(first.query().unwrap());
        assert_eq!(first.receipt(), &first_frozen);
        first.wait().unwrap();
        assert_eq!(first.receipt(), &first_frozen);
        first.close().unwrap();
        assert_eq!(first.receipt(), &first_frozen);
    }
    drop(first);

    let global_after = prepared_allocator_stats(prepared.test_handle().unwrap()).unwrap();
    assert_eq!(
        without_pool_attribute_volatility(global_after),
        without_pool_attribute_volatility(global_before)
    );
    assert_eq!(second.receipt().allocator, second_submission);
    assert_eq!(global_after.active_generation, second_generation);
    assert!(global_after.device.pending_frees > 0);
    assert!(global_after.pinned.pending_frees > 0);
    assert!(global_after.device.current_bytes <= global_after.device.hard_capacity_bytes);
    assert!(global_after.pinned.current_bytes <= global_after.pinned.hard_capacity_bytes);

    second.close().unwrap();
    assert!(second.receipt().allocator.completion_snapshot);
    assert_eq!(second.receipt().allocator.active_generation_at_snapshot, 0);
    assert_eq!(second.receipt().allocator.device.pending_frees, 0);
    assert_eq!(second.receipt().allocator.pinned.pending_frees, 0);
}

fn prove_atomic_batch_rejection(prepared: &NvTiffPrepared) {
    let valid_window = Window::new(10, 20, 3, 2).unwrap();
    let invalid_window = Window::new(1000, 1000, 2, 1).unwrap();
    let windows = [valid_window, invalid_window];
    let pitches = [32, 24];
    let buffers = [
        TestBuffer::new(pitches[0] * windows[0].height()),
        TestBuffer::new(pitches[1] * windows[1].height()),
    ];
    let mut before = [vec![0_u8; buffers[0].bytes], vec![0_u8; buffers[1].bytes]];
    buffers[0].copy_to(&mut before[0]);
    buffers[1].copy_to(&mut before[1]);
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let error = match unsafe { prepared.enqueue_batch(requests) } {
        Err(error) => error,
        Ok(_) => panic!("invalid whole batch was submitted"),
    };
    assert!(matches!(error, Error::InvalidArgument(_)));
    let mut after = [vec![0_u8; buffers[0].bytes], vec![0_u8; buffers[1].bytes]];
    buffers[0].copy_to(&mut after[0]);
    buffers[1].copy_to(&mut after[1]);
    assert_eq!(after, before);
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn timed_true_batch(
    prepared: &NvTiffPrepared,
    windows: &[Window],
    pitches: &[usize],
    buffers: &[TestBuffer],
) -> (f64, f64, NvTiffAllocatorReceipt) {
    let requests = unsafe { batch_requests(windows, pitches, buffers) };
    let started = Instant::now();
    let mut execution = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    let host_submission_ms = execution.receipt().host_submission_time_ns as f64 / 1.0e6;
    assert_eq!(execution.receipt().support_probe_calls, 1);
    assert_eq!(execution.receipt().decode_calls, 1);
    assert_eq!(execution.receipt().subbatch_count, 1);
    execution.close().unwrap();
    let allocator = execution.receipt().allocator;
    (
        started.elapsed().as_secs_f64() * 1.0e3,
        host_submission_ms,
        allocator,
    )
}

fn timed_independent_decoders(
    path: &str,
    stream: usize,
    windows: &[Window],
    pitches: &[usize],
    buffers: &[TestBuffer],
) -> f64 {
    let started = Instant::now();
    for ((window, pitch), buffer) in windows.iter().zip(pitches).zip(buffers) {
        let mut execution = unsafe {
            NvTiffDecode::enqueue(
                path,
                Some(window.as_array()),
                buffer.pointer,
                buffer.bytes,
                window.width(),
                window.height(),
                3,
                *pitch,
                6,
                2,
                DataType::U16 as u32,
                stream,
            )
        }
        .unwrap();
        execution.close().unwrap();
    }
    started.elapsed().as_secs_f64() * 1.0e3
}

fn benchmark_lane(
    prepared: &NvTiffPrepared,
    path: &str,
    stream: usize,
    side: usize,
    iterations: usize,
) {
    let windows = deterministic_windows(side);
    let (buffers, pitches) = allocate_batch_destinations(&windows);
    let _ = timed_true_batch(prepared, &windows, &pitches, &buffers);
    let _ = timed_independent_decoders(path, stream, &windows, &pitches, &buffers);
    let mut batch_ms = Vec::with_capacity(iterations);
    let mut batch_submission_ms = Vec::with_capacity(iterations);
    let mut independent_ms = Vec::with_capacity(iterations);
    let mut allocator = None;
    for _ in 0..iterations {
        let (end_to_end_ms, submission_ms, receipt) =
            timed_true_batch(prepared, &windows, &pitches, &buffers);
        batch_ms.push(end_to_end_ms);
        batch_submission_ms.push(submission_ms);
        allocator = Some(receipt);
        independent_ms.push(timed_independent_decoders(
            path, stream, &windows, &pitches, &buffers,
        ));
    }
    let batch_median_ms = median(batch_ms);
    let batch_submission_median_ms = median(batch_submission_ms);
    let independent_median_ms = median(independent_ms);
    eprintln!(
        concat!(
            "{{\"benchmark\":\"nvtiff-prepared-true-batch\",",
            "\"requests\":64,\"side\":{},\"iterations\":{},",
            "\"logical_bytes\":{},\"batch_support_probe_calls\":1,",
            "\"batch_decode_calls\":1,\"batch_subbatch_count\":1,",
            "\"independent_decoder_count\":64,",
            "\"batch_host_submission_median_ms\":{:.6},",
            "\"batch_end_to_end_median_ms\":{:.6},",
            "\"independent_end_to_end_median_ms\":{:.6},",
            "\"independent_setup_per_request\":true,",
            "\"speedup_x\":{:.3},\"allocator\":{},",
            "\"qualified\":false,",
            "\"qualification_blocker\":\"foreign allocator bypass remains unknown and fixture coverage is narrow\"}}"
        ),
        side,
        iterations,
        side * side * 6 * 64,
        batch_submission_median_ms,
        batch_median_ms,
        independent_median_ms,
        independent_median_ms / batch_median_ms,
        allocator.unwrap().explain_json(),
    );
}
