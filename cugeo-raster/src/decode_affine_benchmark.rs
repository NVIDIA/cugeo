// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DC0 decode-to-affine benchmark engine.
//!
//! The public benchmark launcher lives in `benchmarks/benchmark_decode_affine.py`.
//! This test-only engine is intentionally inside the crate so it can compose
//! the private prepared codec and affine owners without promoting a route.

use crate::codec_test_support::qualification::{
    assert_compute_receipt, compute_plan, device_context, fixture, gdal_oracle, read_outputs,
    Buffer, ALLOCATION_RECORD_CAPACITY, BANDS, DESTINATION_SENTINEL, GENEROUS_CODEC_CAPACITY,
    HEIGHT, ITEM, LOGICAL_BYTES, SOURCE_SENTINEL, STATUS_SENTINEL, VALIDITY_SENTINEL, WIDTH,
};
use crate::codec_test_support::{cuda_ok, TestStream};
use crate::cuda;
use crate::diagnostics::elapsed_ns;
use crate::io::{
    Backend, BackendPolicy, Dataset, IoStrategy, NativeRasterMut, NativeSampleType,
    ReadBatchCompletion, ReadDestinationSpec, ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult,
    ReadStatus,
};
use crate::nvimagecodec::{
    NvImageCodecBatchRequest, NvImageCodecBatchRequestStatus, NvImageCodecPrepared,
    NvImageCodecProcessingStatusObservation,
};
use crate::nvtiff::{NvTiffBatchRequest, NvTiffBatchRequestStatus, NvTiffPrepared};
use crate::{ComputeReceipt, PixelStatus, Window};
use std::ffi::{c_int, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

const PIXELS: usize = WIDTH * HEIGHT;
const VALIDITY_BYTES: usize = PIXELS.div_ceil(8);
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const PORTABLE_HOST_BUDGET: usize = 512 * 1024 * 1024;

extern "C" {
    fn cudaEventCreate(event: *mut *mut c_void) -> c_int;
    fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaEventSynchronize(event: *mut c_void) -> c_int;
    fn cudaEventElapsedTime(milliseconds: *mut f32, start: *mut c_void, end: *mut c_void) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    fn cudaMemcpy2DAsync(
        destination: *mut c_void,
        destination_pitch: usize,
        source: *const c_void,
        source_pitch: usize,
        width: usize,
        height: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

struct TimingEvent(*mut c_void);

impl TimingEvent {
    fn new() -> Self {
        let mut event = ptr::null_mut();
        cuda_ok(unsafe { cudaEventCreate(&mut event) }, "cudaEventCreate");
        assert!(!event.is_null());
        Self(event)
    }

    fn record(&self, stream: &TestStream) {
        cuda_ok(
            unsafe { cudaEventRecord(self.0, stream.0) },
            "cudaEventRecord",
        );
    }

    fn synchronize(&self) {
        cuda_ok(
            unsafe { cudaEventSynchronize(self.0) },
            "cudaEventSynchronize",
        );
    }

    fn ns_since(&self, start: &Self) -> u64 {
        let mut milliseconds = 0.0_f32;
        cuda_ok(
            unsafe { cudaEventElapsedTime(&mut milliseconds, start.0, self.0) },
            "cudaEventElapsedTime",
        );
        (f64::from(milliseconds) * 1_000_000.0).round() as u64
    }
}

impl Drop for TimingEvent {
    fn drop(&mut self) {
        cuda_ok(unsafe { cudaEventDestroy(self.0) }, "cudaEventDestroy");
    }
}

#[derive(Default)]
struct Samples {
    decode_submit_ns: Vec<u64>,
    decode_device_ns: Vec<u64>,
    affine_submit_ns: Vec<u64>,
    affine_device_ns: Vec<u64>,
    warm_composition_ns: Vec<u64>,
}

struct Iteration {
    decode_submit_ns: u64,
    decode_device_ns: u64,
    affine_submit_ns: u64,
    affine_device_ns: u64,
    warm_composition_ns: u64,
    cold_full_ns: Option<u64>,
    decoded_hash: u64,
    output_hash: u64,
    status_hash: u64,
    validity_hash: u64,
    stored_bytes: Option<u64>,
    retained_plan_requested_bytes: Option<usize>,
    codec_receipt: String,
    compute_receipt: ComputeReceipt,
}

fn expected_affine(source: &[u16]) -> (Vec<u16>, Vec<u8>, Vec<u8>) {
    let mut pixels = vec![0_u16; source.len()];
    let mut status = vec![PixelStatus::Valid as u8; PIXELS];
    let mut validity = vec![VALIDITY_SENTINEL; VALIDITY_BYTES];
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let pixel = row * WIDTH + column;
            let valid = column + 1 != WIDTH;
            status[pixel] = if valid {
                PixelStatus::Valid as u8
            } else {
                PixelStatus::OutsideSource as u8
            };
            let mask = 1_u8 << (pixel % 8);
            if valid {
                validity[pixel / 8] |= mask;
            } else {
                validity[pixel / 8] &= !mask;
            }
            if valid {
                for band in 0..BANDS {
                    pixels[pixel * BANDS + band] = source[(pixel + 1) * BANDS + band];
                }
            }
        }
    }
    (pixels, status, validity)
}

fn fnv1a64(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

fn hash_u16(values: &[u16]) -> u64 {
    fnv1a64(values.iter().flat_map(|value| value.to_ne_bytes()))
}

fn validate_outputs(
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    validity: &Buffer,
    oracle: &[u16],
) -> (u64, u64, u64, u64) {
    let (decoded, output, status_storage) =
        read_outputs(source, destination, status, "affine destination");
    let validity_storage = validity.copy();
    let (expected_output, expected_status, expected_validity) = expected_affine(&decoded);
    assert_eq!(decoded, oracle, "decoded pixels differ from GDAL oracle");
    assert_eq!(output, expected_output, "affine pixels differ from oracle");
    assert_eq!(status_storage, expected_status, "affine status differs");
    assert_eq!(
        validity_storage, expected_validity,
        "affine validity differs"
    );
    (
        hash_u16(&decoded),
        hash_u16(&output),
        fnv1a64(status_storage),
        fnv1a64(validity_storage),
    )
}

fn enqueue_compute(
    prepared: &cuda::Prepared,
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    validity: &Buffer,
    stream: &TestStream,
) -> cuda::Execution {
    prepared
        .enqueue(
            source.pointer,
            source.bytes,
            source.pitch,
            BANDS * ITEM,
            ITEM,
            destination.pointer,
            destination.bytes,
            WIDTH,
            HEIGHT,
            destination.pitch,
            BANDS * ITEM,
            ITEM,
            ptr::null(),
            validity.pointer.cast(),
            status.pointer.cast(),
            (0, 0),
            stream.raw(),
            None,
        )
        .unwrap()
}

fn compute_receipt_json(receipt: &ComputeReceipt) -> String {
    format!(
        concat!(
            "{{\"source_layout\":\"pitched-bip\",\"destination_layout\":\"pitched-bip\",",
            "\"route\":\"{}\",\"backend\":\"{}\",\"logical_bytes\":{},",
            "\"output_bytes\":{},\"copy_bytes\":{},\"layout_conversion_bytes\":{},",
            "\"allocation_count\":{},\"allocated_bytes\":{},",
            "\"h2d_bytes\":{},\"d2h_bytes\":{},\"d2d_bytes\":{},",
            "\"submission_time_ns\":{}}}"
        ),
        receipt.route.as_str(),
        receipt.backend.as_str(),
        receipt.logical_bytes,
        receipt.output_bytes,
        receipt.copy_bytes,
        receipt.layout_conversion_bytes,
        receipt.allocation_count,
        receipt.allocated_bytes,
        receipt.host_to_device_transfer_bytes,
        receipt.device_to_host_transfer_bytes,
        receipt.device_to_device_transfer_bytes,
        receipt.submission_time_ns.unwrap(),
    )
}

fn reset(
    stream: &TestStream,
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    validity: &Buffer,
) {
    source.reset(SOURCE_SENTINEL, stream);
    destination.reset(DESTINATION_SENTINEL, stream);
    status.reset_tight(STATUS_SENTINEL, stream);
    validity.reset_tight(VALIDITY_SENTINEL, stream);
    stream.synchronize();
}

fn append(samples: &mut Samples, iteration: &Iteration) {
    samples.decode_submit_ns.push(iteration.decode_submit_ns);
    samples.decode_device_ns.push(iteration.decode_device_ns);
    samples.affine_submit_ns.push(iteration.affine_submit_ns);
    samples.affine_device_ns.push(iteration.affine_device_ns);
    samples
        .warm_composition_ns
        .push(iteration.warm_composition_ns);
}

#[allow(clippy::too_many_arguments)]
fn run_nvtiff_iteration(
    prepared: &NvTiffPrepared,
    compute: &cuda::Prepared,
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    validity: &Buffer,
    stream: &TestStream,
    oracle: &[u16],
    request_id: u64,
    cold_started: Option<Instant>,
) -> Iteration {
    let begin = TimingEvent::new();
    let decoded = TimingEvent::new();
    let completed = TimingEvent::new();
    let warm_started = Instant::now();
    begin.record(stream);
    let decode_submit_started = Instant::now();
    let request = NvTiffBatchRequest::new(
        request_id,
        0,
        Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
        unsafe { source.view() },
    );
    let mut batch = unsafe { prepared.enqueue_batch(vec![request]) }.unwrap();
    let decode_submit_ns = elapsed_ns(decode_submit_started);
    decoded.record(stream);
    let affine_submit_started = Instant::now();
    let mut affine = enqueue_compute(compute, source, destination, status, validity, stream);
    let affine_submit_ns = elapsed_ns(affine_submit_started);
    completed.record(stream);
    completed.synchronize();
    let warm_composition_ns = elapsed_ns(warm_started);
    let cold_full_ns = cold_started.map(elapsed_ns);
    let decode_device_ns = decoded.ns_since(&begin);
    let affine_device_ns = completed.ns_since(&decoded);
    affine.wait().unwrap();
    affine.close_current().unwrap();
    batch.close().unwrap();
    let codec_receipt = batch.receipt().clone();
    assert!(codec_receipt.device_complete);
    assert_eq!(codec_receipt.output_layout_detail(), "pitched-bip");
    assert_eq!(codec_receipt.conversion_bytes(), 0);
    assert_eq!(codec_receipt.decoded_output_bytes(), LOGICAL_BYTES);
    assert_eq!(codec_receipt.results().len(), 1);
    assert_eq!(
        codec_receipt.results()[0].status(),
        NvTiffBatchRequestStatus::Completed
    );
    assert_eq!(
        codec_receipt.allocator().unknown_foreign_device_bytes(),
        None
    );
    assert_eq!(
        codec_receipt.allocator().unknown_foreign_pinned_bytes(),
        None
    );
    let compute_receipt = affine.receipt().clone();
    assert_compute_receipt(&compute_receipt);
    let (decoded_hash, output_hash, status_hash, validity_hash) =
        validate_outputs(source, destination, status, validity, oracle);
    Iteration {
        decode_submit_ns,
        decode_device_ns,
        affine_submit_ns,
        affine_device_ns,
        warm_composition_ns,
        cold_full_ns,
        decoded_hash,
        output_hash,
        status_hash,
        validity_hash,
        stored_bytes: None,
        retained_plan_requested_bytes: None,
        codec_receipt: codec_receipt.explain_json(),
        compute_receipt,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_nvimagecodec_iteration(
    prepared: &NvImageCodecPrepared,
    compute: &cuda::Prepared,
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    validity: &Buffer,
    stream: &TestStream,
    oracle: &[u16],
    request_id: u64,
    cold_started: Option<Instant>,
) -> Iteration {
    let begin = TimingEvent::new();
    let decoded = TimingEvent::new();
    let completed = TimingEvent::new();
    let warm_started = Instant::now();
    begin.record(stream);
    let decode_submit_started = Instant::now();
    let request = NvImageCodecBatchRequest::new(
        request_id,
        Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
        unsafe { source.view() },
    );
    let mut batch = unsafe { prepared.enqueue_batch(vec![request]) }.unwrap();
    let decode_submit_ns = elapsed_ns(decode_submit_started);
    decoded.record(stream);
    let affine_submit_started = Instant::now();
    let mut affine = enqueue_compute(compute, source, destination, status, validity, stream);
    let affine_submit_ns = elapsed_ns(affine_submit_started);
    completed.record(stream);
    completed.synchronize();
    let warm_composition_ns = elapsed_ns(warm_started);
    let cold_full_ns = cold_started.map(elapsed_ns);
    let decode_device_ns = decoded.ns_since(&begin);
    let affine_device_ns = completed.ns_since(&decoded);
    affine.wait().unwrap();
    affine.close_current().unwrap();
    batch.close().unwrap();
    let codec_receipt = batch.receipt().clone();
    assert!(codec_receipt.device_complete);
    assert_eq!(
        codec_receipt.processing_status_observation,
        NvImageCodecProcessingStatusObservation::Observed
    );
    assert_eq!(codec_receipt.output_layout_detail, "pitched-bip");
    assert_eq!(codec_receipt.conversion_bytes, 0);
    assert_eq!(codec_receipt.logical_output_bytes, LOGICAL_BYTES as u64);
    assert_eq!(codec_receipt.results.len(), 1);
    assert_eq!(
        codec_receipt.results[0].status,
        NvImageCodecBatchRequestStatus::Completed
    );
    assert!(!codec_receipt.foreign_device_bytes_known);
    assert!(!codec_receipt.foreign_pinned_bytes_known);
    let compute_receipt = affine.receipt().clone();
    assert_compute_receipt(&compute_receipt);
    let (decoded_hash, output_hash, status_hash, validity_hash) =
        validate_outputs(source, destination, status, validity, oracle);
    Iteration {
        decode_submit_ns,
        decode_device_ns,
        affine_submit_ns,
        affine_device_ns,
        warm_composition_ns,
        cold_full_ns,
        decoded_hash,
        output_hash,
        status_hash,
        validity_hash,
        stored_bytes: None,
        retained_plan_requested_bytes: None,
        codec_receipt: codec_receipt.explain_json(),
        compute_receipt,
    }
}

fn portable_spec() -> ReadRequestSpec {
    ReadRequestSpec::new(
        1,
        0,
        Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
        ReadDestinationSpec::new(
            WIDTH,
            HEIGHT,
            BANDS,
            NativeSampleType::U16,
            WIDTH * BANDS * ITEM,
            BANDS * ITEM,
            ITEM,
            LOGICAL_BYTES,
        )
        .unwrap(),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_portable_iteration(
    dataset: &Dataset,
    plan: &crate::io::ReadBatchPlan,
    compute: &cuda::Prepared,
    host_source: &mut [u8],
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    validity: &Buffer,
    stream: &TestStream,
    oracle: &[u16],
    cold_started: Option<Instant>,
) -> Iteration {
    let request_spec = portable_spec();
    host_source.fill(SOURCE_SENTINEL);
    let warm_started = Instant::now();
    let decode_started = Instant::now();
    let host_view = unsafe {
        NativeRasterMut::from_raw(
            host_source.as_mut_ptr(),
            host_source.len(),
            WIDTH,
            HEIGHT,
            BANDS,
            WIDTH * BANDS * ITEM,
            BANDS * ITEM,
            ITEM,
            NativeSampleType::U16,
        )
        .unwrap()
    };
    let mut requests = vec![ReadRequest::new(
        1,
        0,
        Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
        host_view,
    )];
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].request_id(), request_spec.request_id());
    assert_eq!(requests[0].image_index(), request_spec.image_index());
    assert_eq!(requests[0].window(), request_spec.window());
    assert_eq!(
        requests[0].destination_spec().unwrap(),
        request_spec.destination()
    );
    let mut results = vec![ReadResult::default()];
    let receipt = dataset
        .read_many_into(plan, &mut requests, &mut results, None)
        .unwrap();
    let decode_submit_ns = elapsed_ns(decode_started);
    assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
    assert_eq!(receipt.completed_requests(), 1);
    assert_eq!(receipt.failed_requests(), 0);
    assert_eq!(receipt.conversion_bytes(), 0);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].request_id(), request_spec.request_id());
    assert_eq!(results[0].status(), ReadStatus::Completed);
    assert_eq!(results[0].backend(), Backend::NativeTiff);
    assert_eq!(results[0].io_strategy(), IoStrategy::BoundedChunkStaging);
    assert_eq!(results[0].requested_bytes(), LOGICAL_BYTES);
    assert_eq!(results[0].stored_bytes(), LOGICAL_BYTES as u64);
    assert_eq!(results[0].decoded_bytes(), LOGICAL_BYTES);
    assert_eq!(results[0].output_bytes(), LOGICAL_BYTES);
    assert_eq!(results[0].conversion_bytes(), 0);
    drop(requests);

    let transfer_begin = TimingEvent::new();
    let transferred = TimingEvent::new();
    let completed = TimingEvent::new();
    transfer_begin.record(stream);
    cuda_ok(
        unsafe {
            cudaMemcpy2DAsync(
                source.pointer,
                source.pitch,
                host_source.as_ptr().cast(),
                WIDTH * BANDS * ITEM,
                WIDTH * BANDS * ITEM,
                HEIGHT,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.0,
            )
        },
        "cudaMemcpy2DAsync(portable host-to-device)",
    );
    transferred.record(stream);
    let affine_submit_started = Instant::now();
    let mut affine = enqueue_compute(compute, source, destination, status, validity, stream);
    let affine_submit_ns = elapsed_ns(affine_submit_started);
    completed.record(stream);
    completed.synchronize();
    let warm_composition_ns = elapsed_ns(warm_started);
    let cold_full_ns = cold_started.map(elapsed_ns);
    let decode_device_ns = transferred.ns_since(&transfer_begin);
    let affine_device_ns = completed.ns_since(&transferred);
    affine.wait().unwrap();
    affine.close_current().unwrap();
    let compute_receipt = affine.receipt().clone();
    assert_compute_receipt(&compute_receipt);
    let host_values = host_source
        .chunks_exact(2)
        .map(|bytes| u16::from_ne_bytes([bytes[0], bytes[1]]))
        .collect::<Vec<_>>();
    assert_eq!(
        host_values, oracle,
        "portable decoded pixels differ from GDAL"
    );
    let (decoded_hash, output_hash, status_hash, validity_hash) =
        validate_outputs(source, destination, status, validity, oracle);
    let codec_receipt = format!(
        concat!(
            "{{\"storage\":\"native-positional-io\",",
            "\"container_parser\":\"native-tiff\",",
            "\"codec_backend\":\"portable-host\",\"backend\":\"{}\",",
            "\"io_strategy\":\"{}\",\"completion\":\"complete\",",
            "\"request_count\":1,",
            "\"source_selection\":{{\"image_index\":0,\"level\":0,",
            "\"window\":[0,0,{},{}]}},",
            "\"counts\":{{\"selected_blocks\":{},\"requested_bytes\":{},",
            "\"stored_bytes\":{},\"decoded_bytes\":{},\"output_bytes\":{},",
            "\"conversion_bytes\":{}}},",
            "\"output_residency\":\"host-then-explicit-h2d\",",
            "\"output_layout\":\"tight-bip-host-to-pitched-bip-device\",",
            "\"storage_read_ns\":{},\"decode_ns\":{},\"scatter_ns\":{},",
            "\"stored_bytes\":{},\"logical_output_bytes\":{},",
            "\"h2d_bytes\":{},\"conversion_bytes\":0,",
            "\"retained_plan_requested_bytes\":{},",
            "\"fallback\":null,\"device_complete\":true,",
            "\"results\":[{{\"request_id\":1,\"request_index\":0,",
            "\"image_index\":0,\"level\":0,\"source_window\":[0,0,{},{}],",
            "\"destination\":{{\"width\":{},\"height\":{},\"bands\":{},",
            "\"dtype\":\"uint16\",\"layout\":\"tight-bip\",",
            "\"row_stride_bytes\":{},\"pixel_stride_bytes\":{},",
            "\"band_stride_bytes\":{},\"required_extent_bytes\":{}}},",
            "\"status\":\"completed\",\"output_bytes\":{}}}]}}"
        ),
        results[0].backend().name(),
        results[0].io_strategy().name(),
        WIDTH,
        HEIGHT,
        results[0].selected_blocks(),
        results[0].requested_bytes(),
        results[0].stored_bytes(),
        results[0].decoded_bytes(),
        results[0].output_bytes(),
        results[0].conversion_bytes(),
        receipt.storage_read_time_ns(),
        receipt.decode_endian_predictor_time_ns(),
        receipt.scatter_conversion_time_ns(),
        receipt.stored_bytes(),
        LOGICAL_BYTES,
        LOGICAL_BYTES,
        receipt.retained_plan_requested_bytes(),
        WIDTH,
        HEIGHT,
        WIDTH,
        HEIGHT,
        BANDS,
        WIDTH * BANDS * ITEM,
        BANDS * ITEM,
        ITEM,
        LOGICAL_BYTES,
        results[0].output_bytes(),
    );
    Iteration {
        decode_submit_ns,
        decode_device_ns,
        affine_submit_ns,
        affine_device_ns,
        warm_composition_ns,
        cold_full_ns,
        decoded_hash,
        output_hash,
        status_hash,
        validity_hash,
        stored_bytes: Some(receipt.stored_bytes()),
        retained_plan_requested_bytes: Some(receipt.retained_plan_requested_bytes()),
        codec_receipt,
        compute_receipt,
    }
}

fn count(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn array(values: &[u64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

#[allow(clippy::too_many_arguments)]
fn write_raw(
    backend: &str,
    controller_wait: bool,
    mode: &str,
    warmups: usize,
    samples: &Samples,
    open_parse_ns: u64,
    codec_prepare_ns: u64,
    affine_prepare_ns: u64,
    cold_full_ns: u64,
    source: &Buffer,
    destination: &Buffer,
    last: &Iteration,
) {
    let output = std::env::var_os("CUGEO_RASTER_DECODE_AFFINE_RAW_OUTPUT")
        .map(PathBuf::from)
        .expect("CUGEO_RASTER_DECODE_AFFINE_RAW_OUTPUT is required");
    let compressed_semantics = match backend {
        "nvtiff-prepared" => {
            "nvTIFF-owned file read and codec staging; not independently observable"
        }
        "portable-host-h2d" => {
            "native read receipt retains storage/decode/scatter stages in the codec child receipt"
        }
        _ => {
            "nvImageCodec/nvTIFF-extension-owned file read and staging; not independently observable"
        }
    };
    let portable = backend == "portable-host-h2d";
    let h2d_bytes = if portable { LOGICAL_BYTES } else { 0 };
    let caller_allocation_count = if portable { 5 } else { 4 };
    let caller_capacity = source.bytes
        + destination.bytes
        + PIXELS
        + VALIDITY_BYTES
        + if portable { LOGICAL_BYTES } else { 0 };
    let compressed_bytes = last
        .stored_bytes
        .map_or_else(|| "null".to_owned(), |value| value.to_string());
    let retained_plan_requested_bytes = last
        .retained_plan_requested_bytes
        .map_or_else(|| "null".to_owned(), |value| value.to_string());
    let foreign_transfer_bytes = if portable { "0" } else { "null" };
    let controller: String = if controller_wait {
        concat!(
            "{\"required\":true,\"measurement\":\"unavailable-unseparated\",",
            "\"boundary\":\"future host completion before caller-stream completion event\",",
            "\"samples_ns\":[]}"
        )
        .into()
    } else {
        "{\"required\":false,\"measurement\":\"not-applicable\",\"boundary\":null,\"samples_ns\":[]}".into()
    };
    let json = format!(
        concat!(
            "{{\"schema\":\"cugeo.raster.decode-affine-raw/v1\",\"backend\":\"{}\",",
            "\"fixture_path\":\"tests/data/sentinel2_bgr_10m_1001x1001.tif\",",
            "\"fixture_sha256\":\"90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce\",",
            "\"shape\":[{},{},{}],\"dtype\":\"uint16\",\"source_window\":[0,0,{},{}],",
            "\"affine\":[1.0,1.0,0.0,0.0,0.0,1.0],\"interpolation\":\"nearest\",",
            "\"stream\":{{\"explicit\":true,\"non_default\":true,\"count\":1}},",
            "\"ordering\":{{\"mechanism\":\"same-caller-stream-and-completion-events\",",
            "\"host_wait_between_decode_and_affine\":false}},",
            "\"reuse\":{{\"decoder\":true,\"affine_plan\":true,\"source_allocation\":true}},",
            "\"allocation\":{{\"source_count\":1,\"source_layout\":\"pitched-bip\",",
            "\"source_pitch_bytes\":{},\"source_extent_bytes\":{},",
            "\"destination_pitch_bytes\":{},\"destination_extent_bytes\":{}}},",
            "\"protocol\":{{\"mode\":\"{}\",\"warmups\":{},\"samples\":{},",
            "\"validation_transfer_inside_timing\":false}},",
            "\"stages\":{{\"open_native_parse\":{{\"clock\":\"host-monotonic\",\"samples_ns\":[{}]}},",
            "\"codec_prepare\":{{\"clock\":\"host-monotonic\",\"samples_ns\":[{}]}},",
            "\"compressed_read_staging\":{{\"clock\":\"unavailable\",\"samples_ns\":[],",
            "\"reason\":\"{}\"}},",
            "\"decode_submit\":{{\"clock\":\"host-monotonic\",\"samples_ns\":{}}},",
            "\"decode_device_complete\":{{\"clock\":\"cuda-events-same-stream\",\"samples_ns\":{}}},",
            "\"affine_prepare\":{{\"clock\":\"host-monotonic\",\"samples_ns\":[{}]}},",
            "\"affine_submit\":{{\"clock\":\"host-monotonic\",\"samples_ns\":{}}},",
            "\"affine_device_complete\":{{\"clock\":\"cuda-events-same-stream\",\"samples_ns\":{}}},",
            "\"warm_composition\":{{\"clock\":\"host-monotonic\",\"samples_ns\":{}}},",
            "\"cold_full_composition\":{{\"clock\":\"host-monotonic\",\"samples_ns\":[{}]}}}},",
            "\"controller_scheduling\":{},",
            "\"correctness\":{{\"decoded_pixels_exact\":true,\"output_pixels_exact\":true,",
            "\"status_exact\":true,\"validity_exact\":true,\"source_padding_exact\":true,",
            "\"destination_padding_exact\":true,\"validity_unused_bits_exact\":true,",
            "\"decoded_fnv1a64\":\"{:016x}\",\"output_fnv1a64\":\"{:016x}\",",
            "\"status_fnv1a64\":\"{:016x}\",\"validity_fnv1a64\":\"{:016x}\"}},",
            "\"resources\":{{\"cugeo_raster_h2d_bytes\":{},\"cugeo_raster_d2h_bytes\":0,",
            "\"cugeo_raster_d2d_bytes\":0,\"codec_conversion_bytes\":0,",
            "\"foreign_transfer_bytes\":{},\"encoded_file_bytes\":6018396,",
            "\"compressed_bytes_read\":{},\"caller_allocation_count\":{},",
            "\"caller_source_capacity_bytes\":{},\"caller_destination_capacity_bytes\":{},",
            "\"caller_host_staging_capacity_bytes\":{},",
            "\"caller_status_capacity_bytes\":{},\"caller_validity_capacity_bytes\":{},",
            "\"caller_capacity_high_water_bytes\":{},",
            "\"cugeo_raster_retained_plan_requested_bytes\":{},",
            "\"validation_d2h_bytes_per_iteration\":{},",
            "\"validation_iteration_count\":{}}},",
            "\"child_receipts\":{{\"codec\":{},\"affine\":{}}}}}"
        ),
        backend,
        WIDTH,
        HEIGHT,
        BANDS,
        WIDTH,
        HEIGHT,
        source.pitch,
        source.bytes,
        destination.pitch,
        destination.bytes,
        mode,
        warmups,
        samples.warm_composition_ns.len(),
        open_parse_ns,
        codec_prepare_ns,
        compressed_semantics,
        array(&samples.decode_submit_ns),
        array(&samples.decode_device_ns),
        affine_prepare_ns,
        array(&samples.affine_submit_ns),
        array(&samples.affine_device_ns),
        array(&samples.warm_composition_ns),
        cold_full_ns,
        controller,
        last.decoded_hash,
        last.output_hash,
        last.status_hash,
        last.validity_hash,
        h2d_bytes,
        foreign_transfer_bytes,
        compressed_bytes,
        caller_allocation_count,
        source.bytes,
        destination.bytes,
        if portable { LOGICAL_BYTES } else { 0 },
        PIXELS,
        VALIDITY_BYTES,
        caller_capacity,
        retained_plan_requested_bytes,
        source.bytes + destination.bytes + PIXELS + VALIDITY_BYTES,
        1 + if mode == "warm" {
            warmups + samples.warm_composition_ns.len()
        } else {
            0
        },
        last.codec_receipt,
        compute_receipt_json(&last.compute_receipt),
    );
    std::fs::write(output, json).unwrap();
}

#[test]
#[ignore = "dedicated DC0 runtime benchmark; requires a visible GPU, codecs, and GDAL"]
fn decode_to_affine_packet() {
    let backend = std::env::var("CUGEO_RASTER_DECODE_AFFINE_BACKEND")
        .unwrap_or_else(|_| "nvtiff-prepared".into());
    let mode = std::env::var("CUGEO_RASTER_DECODE_AFFINE_MODE").unwrap_or_else(|_| "warm".into());
    assert!(matches!(mode.as_str(), "cold" | "warm"));
    let warmups = count("CUGEO_RASTER_DECODE_AFFINE_WARMUPS", 5);
    let repetitions = count("CUGEO_RASTER_DECODE_AFFINE_SAMPLES", 30);
    if mode == "warm" {
        assert!(warmups >= 5, "warm mode requires at least five warmups");
        assert!(
            repetitions >= 30,
            "warm mode requires at least 30 measured samples"
        );
    } else {
        assert_eq!(warmups, 0, "cold mode does not run warmups");
        assert_eq!(repetitions, 0, "cold mode does not run warm samples");
    }
    let context = device_context();
    let stream = TestStream::non_blocking();
    let source = Buffer::pitched(WIDTH * BANDS * ITEM, HEIGHT, "DC0 source/output");
    let destination = Buffer::pitched(WIDTH * BANDS * ITEM, HEIGHT, "DC0 source/output");
    let status = Buffer::tight(PIXELS);
    let validity = Buffer::tight(VALIDITY_BYTES);
    let oracle = gdal_oracle(&fixture());
    reset(&stream, &source, &destination, &status, &validity);

    let cold_started = Instant::now();
    let open_started = Instant::now();
    let dataset = Arc::new(Dataset::open(fixture()).unwrap());
    let open_parse_ns = elapsed_ns(open_started);
    let codec_prepare_started = Instant::now();

    match backend.as_str() {
        "portable-host-h2d" => {
            let policy = ReadPolicy::with_max_workers(
                BackendPolicy::NativeTiff,
                PORTABLE_HOST_BUDGET,
                false,
                1,
            )
            .unwrap();
            let plan = dataset.plan_reads(&[portable_spec()], policy).unwrap();
            let codec_prepare_ns = elapsed_ns(codec_prepare_started);
            let affine_prepare_started = Instant::now();
            let compute = compute_plan(context);
            let affine_prepare_ns = elapsed_ns(affine_prepare_started);
            let mut host_source = vec![SOURCE_SENTINEL; LOGICAL_BYTES];
            let cold = run_portable_iteration(
                &dataset,
                &plan,
                &compute,
                &mut host_source,
                &source,
                &destination,
                &status,
                &validity,
                &stream,
                &oracle,
                Some(cold_started),
            );
            for _ in 0..warmups {
                reset(&stream, &source, &destination, &status, &validity);
                let _ = run_portable_iteration(
                    &dataset,
                    &plan,
                    &compute,
                    &mut host_source,
                    &source,
                    &destination,
                    &status,
                    &validity,
                    &stream,
                    &oracle,
                    None,
                );
            }
            let mut samples = Samples::default();
            let mut last = None;
            for _ in 0..repetitions {
                reset(&stream, &source, &destination, &status, &validity);
                let iteration = run_portable_iteration(
                    &dataset,
                    &plan,
                    &compute,
                    &mut host_source,
                    &source,
                    &destination,
                    &status,
                    &validity,
                    &stream,
                    &oracle,
                    None,
                );
                append(&mut samples, &iteration);
                last = Some(iteration);
            }
            write_raw(
                &backend,
                false,
                &mode,
                warmups,
                &samples,
                open_parse_ns,
                codec_prepare_ns,
                affine_prepare_ns,
                cold.cold_full_ns.unwrap(),
                &source,
                &destination,
                last.as_ref().unwrap_or(&cold),
            );
        }
        "nvtiff-prepared" => {
            let prepared = unsafe {
                NvTiffPrepared::new_bounded_from_dataset(
                    fixture().to_str().unwrap(),
                    stream.raw(),
                    GENEROUS_CODEC_CAPACITY,
                    GENEROUS_CODEC_CAPACITY,
                    ALLOCATION_RECORD_CAPACITY,
                    dataset,
                )
            }
            .unwrap();
            let codec_prepare_ns = elapsed_ns(codec_prepare_started);
            let affine_prepare_started = Instant::now();
            let compute = compute_plan(context);
            let affine_prepare_ns = elapsed_ns(affine_prepare_started);
            let cold = run_nvtiff_iteration(
                &prepared,
                &compute,
                &source,
                &destination,
                &status,
                &validity,
                &stream,
                &oracle,
                1,
                Some(cold_started),
            );
            for index in 0..warmups {
                reset(&stream, &source, &destination, &status, &validity);
                let _ = run_nvtiff_iteration(
                    &prepared,
                    &compute,
                    &source,
                    &destination,
                    &status,
                    &validity,
                    &stream,
                    &oracle,
                    100 + index as u64,
                    None,
                );
            }
            let mut samples = Samples::default();
            let mut last = None;
            for index in 0..repetitions {
                reset(&stream, &source, &destination, &status, &validity);
                let iteration = run_nvtiff_iteration(
                    &prepared,
                    &compute,
                    &source,
                    &destination,
                    &status,
                    &validity,
                    &stream,
                    &oracle,
                    1000 + index as u64,
                    None,
                );
                append(&mut samples, &iteration);
                last = Some(iteration);
            }
            write_raw(
                &backend,
                false,
                &mode,
                warmups,
                &samples,
                open_parse_ns,
                codec_prepare_ns,
                affine_prepare_ns,
                cold.cold_full_ns.unwrap(),
                &source,
                &destination,
                last.as_ref().unwrap_or(&cold),
            );
        }
        "nvimagecodec-tiff-prepared" => {
            let prepared = unsafe {
                NvImageCodecPrepared::new_from_dataset(
                    fixture().to_str().unwrap(),
                    stream.raw(),
                    dataset,
                )
            }
            .unwrap();
            let codec_prepare_ns = elapsed_ns(codec_prepare_started);
            let affine_prepare_started = Instant::now();
            let compute = compute_plan(context);
            let affine_prepare_ns = elapsed_ns(affine_prepare_started);
            let cold = run_nvimagecodec_iteration(
                &prepared,
                &compute,
                &source,
                &destination,
                &status,
                &validity,
                &stream,
                &oracle,
                1,
                Some(cold_started),
            );
            for index in 0..warmups {
                reset(&stream, &source, &destination, &status, &validity);
                let _ = run_nvimagecodec_iteration(
                    &prepared,
                    &compute,
                    &source,
                    &destination,
                    &status,
                    &validity,
                    &stream,
                    &oracle,
                    100 + index as u64,
                    None,
                );
            }
            let mut samples = Samples::default();
            let mut last = None;
            for index in 0..repetitions {
                reset(&stream, &source, &destination, &status, &validity);
                let iteration = run_nvimagecodec_iteration(
                    &prepared,
                    &compute,
                    &source,
                    &destination,
                    &status,
                    &validity,
                    &stream,
                    &oracle,
                    1000 + index as u64,
                    None,
                );
                append(&mut samples, &iteration);
                last = Some(iteration);
            }
            write_raw(
                &backend,
                true,
                &mode,
                warmups,
                &samples,
                open_parse_ns,
                codec_prepare_ns,
                affine_prepare_ns,
                cold.cold_full_ns.unwrap(),
                &source,
                &destination,
                last.as_ref().unwrap_or(&cold),
            );
        }
        other => panic!("unsupported DC0 backend {other}"),
    }
}
