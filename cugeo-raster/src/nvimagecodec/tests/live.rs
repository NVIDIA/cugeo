// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

extern "C" {
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaStreamQuery(stream: *mut c_void) -> c_int;
    fn cudaMemsetAsync(
        pointer: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
}

struct TestBuffer {
    memory: DeviceAllocation,
    stream: *mut c_void,
}

impl TestBuffer {
    fn new(bytes: usize, stream: &TestStream) -> Self {
        let memory = DeviceAllocation::new(bytes);
        assert_eq!(
            unsafe { cudaMemsetAsync(memory.pointer, 0xa5, bytes, stream.0) },
            0
        );
        Self {
            memory,
            stream: stream.0,
        }
    }

    fn copy(&self) -> Vec<u8> {
        assert_eq!(unsafe { crate::cuda::synchronize(self.stream) }, 0);
        self.copy_without_stream_sync()
    }

    fn copy_without_stream_sync(&self) -> Vec<u8> {
        let mut bytes = vec![0_u8; self.memory.bytes];
        self.memory.copy_to(&mut bytes);
        bytes
    }
}

impl std::ops::Deref for TestBuffer {
    type Target = DeviceAllocation;

    fn deref(&self) -> &DeviceAllocation {
        &self.memory
    }
}

unsafe fn batch_requests<'a>(
    windows: &[Window],
    pitches: &[usize],
    buffers: &[TestBuffer],
) -> Vec<NvImageCodecBatchRequest<'a>> {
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
            NvImageCodecBatchRequest::new(1000 + index as u64 * 17, *window, view)
        })
        .collect()
}

fn host_reference(dataset: &Dataset, window: Window) -> Vec<u16> {
    let mut values = vec![0_u16; window.width() * window.height() * 3];
    let mut view = RasterViewMut::bip(&mut values, window.width(), window.height(), 3).unwrap();
    dataset.read_into(0, window, &mut view).unwrap();
    values
}

fn unpack_pitched(storage: &[u8], window: Window, pitch: usize) -> Vec<u16> {
    let mut values = Vec::with_capacity(window.width() * window.height() * 3);
    for row in 0..window.height() {
        for column in 0..window.width() {
            for band in 0..3 {
                let offset = row * pitch + column * 6 + band * 2;
                values.push(u16::from_ne_bytes([storage[offset], storage[offset + 1]]));
            }
        }
    }
    values
}

fn append_u16_le(values: &[u16], output: &mut Vec<u8>) {
    for value in values {
        output.extend_from_slice(&value.to_le_bytes());
    }
}

fn gdal_oracle(path: &Path, windows: &[Window]) -> Vec<u8> {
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
    let output = Command::new("/usr/bin/python3")
        .arg("-c")
        .arg(script)
        .arg(path)
        .arg(windows_json)
        .output()
        .expect("launch external Python GDAL oracle");
    assert!(
        output.status.success(),
        "GDAL oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
    })
}

fn qualification_windows(side: usize) -> Vec<Window> {
    let coordinate_count = 1001 - side + 1;
    (0..64)
        .map(|index| {
            let (x, y) = match index {
                0 => (0, 0),
                1 => (coordinate_count - 1, coordinate_count - 1),
                // Duplicate source windows are valid; only destinations
                // are required to be disjoint.
                2 => (0, 0),
                _ => (
                    (index * 73 + (index / 8) * 17) % coordinate_count,
                    (index * 151 + (index / 8) * 29) % coordinate_count,
                ),
            };
            Window::new(x, y, side, side).unwrap()
        })
        .collect()
}

fn run_qualified_64_request_case(
    prepared: &NvImageCodecPrepared,
    dataset: &Dataset,
    stream: &TestStream,
    side: usize,
) {
    let windows = qualification_windows(side);
    let pitches = windows
        .iter()
        .enumerate()
        .map(|(index, window)| window.width() * 6 + 2 * (1 + index % 16))
        .collect::<Vec<_>>();
    let buffers = windows
        .iter()
        .zip(&pitches)
        .map(|(window, pitch)| TestBuffer::new(pitch * window.height(), stream))
        .collect::<Vec<_>>();
    let expected_capacity = buffers.iter().map(|buffer| buffer.bytes).sum::<usize>();
    let expected_addressed = windows
        .iter()
        .zip(&pitches)
        .map(|(window, pitch)| (window.height() - 1) * pitch + window.width() * 6)
        .sum::<usize>();
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let mut batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    assert_eq!(batch.receipt().results.len(), 64);
    assert_eq!(batch.receipt().request_count, 64);
    assert_eq!(batch.receipt().support_probe_calls, 1);
    assert_eq!(batch.receipt().decode_calls, 1);
    assert_eq!(batch.receipt().subbatch_count, 1);
    assert_eq!(
        batch.receipt().logical_output_bytes,
        (64 * side * side * 6) as u64
    );
    assert_eq!(
        batch.receipt().addressed_output_bytes,
        expected_addressed as u64
    );
    assert_eq!(
        batch.receipt().caller_output_capacity_bytes,
        expected_capacity as u64
    );
    assert_eq!(batch.receipt().cugeo_raster_output_allocation_calls, 0);
    assert_eq!(batch.receipt().output_layout_detail, "pitched-bip");
    assert_eq!(batch.receipt().conversion_bytes, 0);
    assert!(!batch.receipt().has_fallback);
    assert_eq!(batch.receipt().allocator, "nvimagecodec-default");
    assert!(!batch.receipt().bounded_allocator_reused);
    assert!(batch.receipt().plan_construction_time_ns > 0);
    assert!(batch.receipt().backend_prepare_time_ns > 0);
    assert!(batch.receipt().host_submission_time_ns > 0);
    assert!(!batch.receipt().support_probe_time_known);
    assert!(!batch.receipt().device_execution_time_known);
    assert!(!batch.receipt().enqueue_to_wait_time_known);
    assert!(!batch.receipt().h2d_known);
    assert!(!batch.receipt().d2h_known);
    assert!(!batch.receipt().d2d_known);
    assert!(!batch.receipt().storage_read_bytes_known);
    assert!(!batch.receipt().foreign_device_bytes_known);
    assert!(!batch.receipt().foreign_pinned_bytes_known);
    assert!(!batch.receipt().allocator_bypass_count_known);
    assert_eq!(
        batch.receipt().host_submission_boundary,
        concat!(
            "host-entry-through-preflight-support-decode-future-host-completion-",
            "event-record-and-execution-construction"
        )
    );
    batch.wait().unwrap();
    batch.close().unwrap();
    assert!(batch.receipt().device_complete);
    assert!(batch.receipt().enqueue_to_wait_time_known);
    assert!(batch.receipt().enqueue_to_wait_time_ns > 0);
    assert!(batch.receipt().results.iter().all(|result| {
        result.status == NvImageCodecBatchRequestStatus::Completed
            && result.support_status == 1
            && result.processing_status == Some(1)
    }));
    eprintln!("{}", batch.receipt().explain_json());
    drop(batch);

    let mut decoded_bytes = Vec::with_capacity(64 * side * side * 6);
    let mut native_bytes = Vec::with_capacity(decoded_bytes.capacity());
    for (index, ((window, pitch), buffer)) in windows.iter().zip(&pitches).zip(&buffers).enumerate()
    {
        let storage = buffer.copy();
        let row_bytes = window.width() * 6;
        for row in 0..window.height() {
            assert!(
                storage[row * pitch + row_bytes..(row + 1) * pitch]
                    .iter()
                    .all(|byte| *byte == 0xa5),
                "nvImageCodec {side}-square request {index} modified row {row} padding"
            );
        }
        let decoded = unpack_pitched(&storage, *window, *pitch);
        let native = host_reference(dataset, *window);
        assert_eq!(
            decoded, native,
            "nvImageCodec {side}-square request {index} differs from native TIFF"
        );
        append_u16_le(&decoded, &mut decoded_bytes);
        append_u16_le(&native, &mut native_bytes);
    }
    let gdal_bytes = gdal_oracle(&fixture(), &windows);
    assert_eq!(decoded_bytes, native_bytes);
    assert_eq!(decoded_bytes, gdal_bytes);
    eprintln!(
        concat!(
            "{{\"nvimagecodec_multi_roi_qualification\":true,",
            "\"request_count\":64,\"window_side\":{},",
            "\"logical_bytes\":{},\"addressed_bytes\":{},",
            "\"caller_capacity_bytes\":{},",
            "\"fnv1a64\":\"{:016x}\",",
            "\"native_tiff_exact\":true,\"gdal_exact\":true,",
            "\"padding_unchanged\":true}}"
        ),
        side,
        decoded_bytes.len(),
        expected_addressed,
        expected_capacity,
        fnv1a64(&decoded_bytes),
    );
}

#[test]
#[ignore = "requires a visible GPU and nvImageCodec 0.9.0"]
fn live_public_scalar_wait_orders_future_before_completion_event() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let dataset = Dataset::open(&path).unwrap();
    let window = Window::new(127, 251, 512, 512).unwrap();
    let pitch = window.width() * 6 + 22;
    let buffer = TestBuffer::new(pitch * window.height(), &stream);

    let mut decode = unsafe {
        NvImageCodecDecode::enqueue(
            path.to_str().unwrap(),
            None,
            Some(window.as_array()),
            buffer.pointer,
            buffer.bytes,
            window.width(),
            window.height(),
            3,
            pitch,
            6,
            2,
            DataType::U16 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    decode.wait().unwrap();
    assert!(decode.query().unwrap());
    assert_eq!(
        unsafe { cudaStreamQuery(stream.0) },
        0,
        "nvImageCodec wait returned before caller-stream device completion"
    );
    drop(decode);

    // No incidental caller-stream synchronization is allowed between the
    // lifecycle proof above, owner release, and validation of the pixels.
    let storage = buffer.copy_without_stream_sync();
    let decoded = unpack_pitched(&storage, window, pitch);
    assert_eq!(decoded, host_reference(&dataset, window));
    let row_bytes = window.width() * 6;
    for row in 0..window.height() {
        assert!(storage[row * pitch + row_bytes..(row + 1) * pitch]
            .iter()
            .all(|byte| *byte == 0xa5));
    }
    let mut decoded_bytes = Vec::with_capacity(decoded.len() * 2);
    append_u16_le(&decoded, &mut decoded_bytes);

    let release_window = Window::new(601, 17, 257, 129).unwrap();
    let release_pitch = release_window.width() * 6 + 18;
    let release_buffer = TestBuffer::new(release_pitch * release_window.height(), &stream);
    let release_without_wait = unsafe {
        NvImageCodecDecode::enqueue(
            path.to_str().unwrap(),
            None,
            Some(release_window.as_array()),
            release_buffer.pointer,
            release_buffer.bytes,
            release_window.width(),
            release_window.height(),
            3,
            release_pitch,
            6,
            2,
            DataType::U16 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    drop(release_without_wait);
    assert_eq!(
        unsafe { cudaStreamQuery(stream.0) },
        0,
        "nvImageCodec release returned before caller-stream device completion"
    );
    let release_storage = release_buffer.copy_without_stream_sync();
    let release_decoded = unpack_pitched(&release_storage, release_window, release_pitch);
    assert_eq!(release_decoded, host_reference(&dataset, release_window));
    let release_row_bytes = release_window.width() * 6;
    for row in 0..release_window.height() {
        assert!(release_storage
            [row * release_pitch + release_row_bytes..(row + 1) * release_pitch]
            .iter()
            .all(|byte| *byte == 0xa5));
    }
    append_u16_le(&release_decoded, &mut decoded_bytes);
    eprintln!(
        "{{\"nvimagecodec_public_scalar_ordering\":true,\"wait_then_release_exact\":true,\"release_before_wait_exact\":true,\"logical_bytes\":{},\"fnv1a64\":\"{:016x}\",\"padding_unchanged\":true}}",
        decoded_bytes.len(),
        fnv1a64(&decoded_bytes),
    );
}

#[test]
#[ignore = "requires a visible GPU, nvImageCodec 0.9.0, and external Python GDAL"]
fn live_exact_multi_roi_batch_and_atomic_preflight() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let dataset = Dataset::open(&path).unwrap();
    let base = dataset.image_info(0).unwrap();
    let path_c = CString::new(path.to_str().unwrap()).unwrap();
    let missing_exact_extension = CString::new("tests/data").unwrap();
    let mut rejected_handle = ptr::null_mut();
    let mut rejected_identity = NativeModuleIdentity {
        runtime_version: 0,
        extension_version: 0,
        extension_api_version: 0,
        canonical_path: [0; 4096],
        sha256: [0; 32],
    };
    let mut exact_error = [0 as c_char; 512];
    let exact_status = unsafe {
        cugeo_raster_nvimagecodec_prepare_impl(
            path_c.as_ptr(),
            missing_exact_extension.as_ptr(),
            stream.raw(),
            base.width(),
            base.height(),
            base.bands(),
            &mut rejected_handle,
            &mut rejected_identity,
            exact_error.as_mut_ptr(),
            exact_error.len(),
        )
    };
    assert_ne!(exact_status, 0);
    assert!(rejected_handle.is_null());
    assert!(unsafe { CStr::from_ptr(exact_error.as_ptr()) }
        .to_string_lossy()
        .contains("exact nvTIFF extension module failed"));
    let prepared =
        unsafe { NvImageCodecPrepared::new(path.to_str().unwrap(), stream.raw()) }.unwrap();
    let windows = [
        Window::new(0, 0, 5, 4).unwrap(),
        Window::new(996, 997, 5, 4).unwrap(),
        Window::new(13, 17, 7, 3).unwrap(),
        Window::new(251, 509, 11, 6).unwrap(),
        Window::new(1, 3, 9, 5).unwrap(),
        Window::new(1, 3, 9, 5).unwrap(),
        Window::new(777, 31, 8, 7).unwrap(),
        Window::new(401, 883, 6, 9).unwrap(),
    ];
    let pitches = windows
        .iter()
        .enumerate()
        .map(|(index, window)| window.width() * 6 + 2 * (index + 1))
        .collect::<Vec<_>>();
    let buffers = windows
        .iter()
        .zip(&pitches)
        .map(|(window, pitch)| TestBuffer::new(pitch * window.height(), &stream))
        .collect::<Vec<_>>();
    let requests = unsafe { batch_requests(&windows, &pitches, &buffers) };
    let mut batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    assert_eq!(batch.receipt().support_probe_calls, 1);
    assert_eq!(batch.receipt().decode_calls, 1);
    assert_eq!(batch.receipt().subbatch_count, 1);
    assert_eq!(batch.receipt().conversion_bytes, 0);
    assert!(!batch.receipt().has_fallback);
    assert!(!batch.receipt().foreign_device_bytes_known);
    assert!(!batch.receipt().foreign_pinned_bytes_known);
    assert!(!batch.receipt().bounded_allocator_reused);
    assert_eq!(batch.receipt().nvimagecodec_runtime_version, 900);
    assert_eq!(batch.receipt().extension_version, 900);
    assert_eq!(batch.receipt().extension_api_version, 900);
    assert!(batch
        .receipt()
        .extension_canonical_path
        .ends_with("/libnvtiff_ext.so.0.9.0"));
    let sha256sum = Command::new("sha256sum")
        .arg(&batch.receipt().extension_canonical_path)
        .output()
        .expect("launch external SHA-256 oracle");
    assert!(sha256sum.status.success());
    assert_eq!(
        batch.receipt().extension_sha256,
        String::from_utf8_lossy(&sha256sum.stdout)
            .split_whitespace()
            .next()
            .unwrap()
    );
    assert_eq!(batch.stream(), stream.raw());

    let busy_windows = [Window::new(10, 20, 3, 2).unwrap()];
    let busy_pitches = vec![24];
    let busy_buffers = vec![TestBuffer::new(48, &stream)];
    let busy_before = busy_buffers[0].copy();
    let busy_requests = unsafe { batch_requests(&busy_windows, &busy_pitches, &busy_buffers) };
    let busy_error = match unsafe { prepared.enqueue_batch(busy_requests) } {
        Err(error) => error,
        Ok(_) => panic!("single-flight nvImageCodec decoder accepted concurrent work"),
    };
    assert!(busy_error
        .to_string()
        .contains("already has work in flight"));
    assert_eq!(busy_buffers[0].copy(), busy_before);

    let query_complete = batch.query().unwrap();
    assert_eq!(
        batch.receipt().processing_status_observation,
        NvImageCodecProcessingStatusObservation::Pending
    );
    assert!(batch.receipt().results.iter().all(|result| {
        result.status == NvImageCodecBatchRequestStatus::Submitted
            && result.processing_status.is_none()
    }));
    assert_eq!(batch.receipt().device_complete, query_complete);
    batch.wait().unwrap();
    batch.wait().unwrap();
    batch.close().unwrap();
    assert!(batch.receipt().device_complete);
    assert_eq!(
        batch.receipt().processing_status_observation,
        NvImageCodecProcessingStatusObservation::Observed
    );
    assert!(batch.receipt().results.iter().all(|result| {
        result.support_status == 1
            && result.processing_status == Some(1)
            && result.status == NvImageCodecBatchRequestStatus::Completed
    }));
    eprintln!("{}", batch.receipt().explain_json());
    drop(batch);

    let mut decoded_bytes = Vec::new();
    let mut native_bytes = Vec::new();
    for (index, ((window, pitch), buffer)) in windows.iter().zip(&pitches).zip(&buffers).enumerate()
    {
        let storage = buffer.copy();
        let row_bytes = window.width() * 6;
        for row in 0..window.height() {
            assert!(
                storage[row * pitch + row_bytes..(row + 1) * pitch]
                    .iter()
                    .all(|byte| *byte == 0xa5),
                "nvImageCodec request {index} modified row {row} padding"
            );
        }
        let decoded = unpack_pitched(&storage, *window, *pitch);
        let native = host_reference(&dataset, *window);
        assert_eq!(decoded, native, "request {index} differs from native TIFF");
        append_u16_le(&decoded, &mut decoded_bytes);
        append_u16_le(&native, &mut native_bytes);
    }
    let gdal_bytes = gdal_oracle(&path, &windows);
    assert_eq!(decoded_bytes, native_bytes);
    assert_eq!(decoded_bytes, gdal_bytes);

    let reuse_windows = [Window::new(10, 20, 3, 2).unwrap()];
    let reuse_pitches = vec![24];
    let reuse_buffers = vec![TestBuffer::new(48, &stream)];
    let reuse_requests = unsafe { batch_requests(&reuse_windows, &reuse_pitches, &reuse_buffers) };
    let mut reuse_batch = unsafe { prepared.enqueue_batch(reuse_requests) }.unwrap();
    reuse_batch.close().unwrap();
    drop(reuse_batch);
    assert_eq!(
        unpack_pitched(&reuse_buffers[0].copy(), reuse_windows[0], reuse_pitches[0]),
        host_reference(&dataset, reuse_windows[0])
    );

    let invalid_windows = [
        Window::new(2, 2, 3, 2).unwrap(),
        Window::new(1000, 1000, 2, 2).unwrap(),
    ];
    let invalid_pitches = vec![20, 16];
    let invalid_buffers = invalid_windows
        .iter()
        .zip(&invalid_pitches)
        .map(|(window, pitch)| TestBuffer::new(pitch * window.height(), &stream))
        .collect::<Vec<_>>();
    let before = invalid_buffers
        .iter()
        .map(TestBuffer::copy)
        .collect::<Vec<_>>();
    let invalid_requests =
        unsafe { batch_requests(&invalid_windows, &invalid_pitches, &invalid_buffers) };
    let error = match unsafe { prepared.enqueue_batch(invalid_requests) } {
        Err(error) => error,
        Ok(_) => panic!("invalid whole-array preflight unexpectedly submitted"),
    };
    assert!(error.to_string().contains("outside the native base image"));
    let after = invalid_buffers
        .iter()
        .map(TestBuffer::copy)
        .collect::<Vec<_>>();
    assert_eq!(after, before, "atomic preflight mutated a destination");

    // Public v1/Rust scalar decode must continue to accept None/null and
    // delegate extension discovery to nvImageCodec. This is deliberately
    // separate from the exact-loader internal prepared path above.
    let public_window = Window::new(10, 20, 3, 2).unwrap();
    let public_pitch = 24;
    let public_buffer = TestBuffer::new(public_pitch * public_window.height(), &stream);
    let mut public_decode = unsafe {
        NvImageCodecDecode::enqueue(
            path.to_str().unwrap(),
            None,
            Some(public_window.as_array()),
            public_buffer.pointer,
            public_buffer.bytes,
            public_window.width(),
            public_window.height(),
            3,
            public_pitch,
            6,
            2,
            DataType::U16 as u32,
            stream.raw(),
        )
    }
    .unwrap();
    public_decode.wait().unwrap();
    let public_explain = public_decode.explain_json();
    assert!(public_explain.contains("\"device_complete\":true"));
    assert!(!public_explain.contains("explicit_extension"));
    assert!(!public_explain.contains("extension_version"));
    assert!(!public_explain.contains("runtime_version"));
    drop(public_decode);
    let public_storage = public_buffer.copy();
    assert_eq!(
        unpack_pitched(&public_storage, public_window, public_pitch),
        host_reference(&dataset, public_window)
    );
    for row in 0..public_window.height() {
        assert!(
            public_storage[row * public_pitch + 18..(row + 1) * public_pitch]
                .iter()
                .all(|byte| *byte == 0xa5)
        );
    }

    eprintln!(
        concat!(
            "{{\"nvimagecodec_batch_live\":true,\"requests\":8,",
            "\"logical_bytes\":{},\"fnv1a64\":\"{:016x}\",",
            "\"atomic_preflight_unchanged\":true,",
            "\"public_null_decode\":true}}"
        ),
        decoded_bytes.len(),
        fnv1a64(&decoded_bytes),
    );
}

#[test]
#[ignore = "requires a visible GPU, nvImageCodec 0.9.0, and external Python GDAL"]
fn live_exact_64_request_multi_roi_matrix() {
    assert_eq!(unsafe { cudaSetDevice(0) }, 0);
    let stream = TestStream::non_blocking();
    let path = fixture();
    let dataset = Dataset::open(&path).unwrap();
    let prepared =
        unsafe { NvImageCodecPrepared::new(path.to_str().unwrap(), stream.raw()) }.unwrap();

    run_qualified_64_request_case(&prepared, &dataset, &stream, 128);
    run_qualified_64_request_case(&prepared, &dataset, &stream, 512);

    // Destruction is the release-before-wait path. It must drain the
    // caller-stream event and explicitly observe future host completion
    // before releasing child code streams, images, the prepared lease,
    // and the destination borrow.
    let window = Window::new(47, 53, 17, 19).unwrap();
    let pitch = window.width() * 6 + 14;
    let buffers = vec![TestBuffer::new(pitch * window.height(), &stream)];
    let requests = unsafe { batch_requests(&[window], &[pitch], &buffers) };
    let batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
    drop(batch);
    assert_eq!(
        unsafe { cudaStreamQuery(stream.0) },
        0,
        "release-before-wait returned before its post-future event completed"
    );
    assert_eq!(
        unpack_pitched(&buffers[0].copy_without_stream_sync(), window, pitch),
        host_reference(&dataset, window)
    );
    eprintln!(concat!(
        "{{\"nvimagecodec_release_before_wait\":true,",
        "\"post_future_event_complete_before_copy\":true,",
        "\"device_pixels_exact\":true}}"
    ));
}
