// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only exact prepared-codec to affine qualification.

use crate::codec_test_support::qualification::{
    assert_compute_receipt, compute_plan, cudaMallocPitch, cudaMemset2DAsync, device_context,
    fixture, gdal_oracle, read_outputs, Buffer, ALLOCATION_RECORD_CAPACITY, BANDS,
    DESTINATION_SENTINEL, GENEROUS_CODEC_CAPACITY, HEIGHT, ITEM, LOGICAL_BYTES, SOURCE_SENTINEL,
    STATUS_SENTINEL, VALIDITY_SENTINEL, WIDTH,
};
use crate::codec_test_support::{
    cudaFree, cudaMalloc, cudaMemcpy, cuda_ok, TestStream, CUDA_MEMCPY_DEVICE_TO_HOST,
};
use crate::cuda;
use crate::memory::{Layout, RasterViewMut, Residency};
use crate::nvimagecodec::{
    NvImageCodecBatchRequest, NvImageCodecBatchRequestStatus, NvImageCodecPrepared,
    NvImageCodecProcessingStatusObservation,
};
use crate::nvtiff::{
    NvTiffBatchReceipt, NvTiffBatchRequest, NvTiffBatchRequestStatus, NvTiffPrepared,
};
use crate::{
    AffinePlan, ComputeBackend, ComputeReceipt, ComputeRoute, DataType, Interpolation, PixelStatus,
    Raster, RasterMut, WarpOptions, Window,
};
use std::ffi::{c_int, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

fn translated_oracle(source: &[u16]) -> (Vec<u16>, Vec<u8>) {
    let mut pixels = vec![0_u16; source.len()];
    let mut status = vec![PixelStatus::Valid as u8; WIDTH * HEIGHT];
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            if column + 1 == WIDTH {
                status[row * WIDTH + column] = PixelStatus::OutsideSource as u8;
            } else {
                for band in 0..BANDS {
                    pixels[(row * WIDTH + column) * BANDS + band] =
                        source[(row * WIDTH + column + 1) * BANDS + band];
                }
            }
        }
    }
    (pixels, status)
}

fn run_compute(
    prepared: &cuda::Prepared,
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    stream: &TestStream,
) -> ComputeReceipt {
    let mut execution = prepared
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
            ptr::null_mut(),
            status.pointer.cast(),
            (0, 0),
            stream.raw(),
            None,
        )
        .unwrap();
    execution.wait().unwrap();
    execution.receipt().clone()
}

fn compute_receipt_json(receipt: &ComputeReceipt) -> String {
    fn layout(value: Layout) -> &'static str {
        match value {
            Layout::TightlyPackedBip => "tight-bip",
            Layout::PitchedBip => "pitched-bip",
            Layout::TightlyPackedBil => "tight-bil",
            Layout::PitchedBil => "pitched-bil",
            Layout::TightlyPackedBsq => "tight-bsq",
            Layout::PitchedBsq => "pitched-bsq",
            Layout::SingleBandPacked => "single-band-packed",
            Layout::GeneralStrided => "general-strided",
        }
    }
    format!(
        concat!(
            "{{\"source_layout\":\"{}\",\"destination_layout\":\"{}\",",
            "\"route\":\"{}\",\"backend\":\"{}\",\"logical_bytes\":{},",
            "\"output_bytes\":{},\"copy_bytes\":{},\"layout_conversion_bytes\":{},",
            "\"allocation_count\":{},\"allocated_bytes\":{},",
            "\"host_to_device_transfer_bytes\":{},\"device_to_host_transfer_bytes\":{},",
            "\"device_to_device_transfer_bytes\":{},\"submission_time_ns\":{}}}"
        ),
        receipt.source_layout.map(layout).unwrap_or("none"),
        layout(receipt.destination_layout),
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

fn validate_outputs(
    source: &Buffer,
    destination: &Buffer,
    status: &Buffer,
    gdal: &[u16],
    iteration: usize,
) -> (u64, u64) {
    let (decoded, computed, status_storage) =
        read_outputs(source, destination, status, "compute destination");
    let (expected_pixels, expected_status) = translated_oracle(&decoded);
    assert_eq!(
        decoded, gdal,
        "iteration {iteration} decode differs from GDAL"
    );
    assert_eq!(
        computed, expected_pixels,
        "iteration {iteration} affine pixels differ"
    );
    assert_eq!(
        status_storage, expected_status,
        "iteration {iteration} status differs"
    );
    (fnv1a64_u16(&decoded), fnv1a64_u16(&computed))
}

fn fnv1a64_u16(values: &[u16]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, value| {
        value.to_ne_bytes().iter().fold(hash, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
        })
    })
}

fn setup() -> (TestStream, usize, Buffer, Buffer, Buffer, Vec<u16>) {
    let context = device_context();
    let stream = TestStream::non_blocking();
    let source = Buffer::pitched(WIDTH * BANDS * ITEM, HEIGHT, "qualification allocation");
    let destination = Buffer::pitched(WIDTH * BANDS * ITEM, HEIGHT, "qualification allocation");
    let status = Buffer::tight(WIDTH * HEIGHT);
    let oracle = gdal_oracle(&fixture());
    (stream, context, source, destination, status, oracle)
}

fn reset_and_complete(stream: &TestStream, source: &Buffer, destination: &Buffer, status: &Buffer) {
    source.reset(SOURCE_SENTINEL, stream);
    destination.reset(DESTINATION_SENTINEL, stream);
    status.reset_tight(STATUS_SENTINEL, stream);
    // Reset is outside the codec/compute caller boundary and proven complete.
    stream.synchronize();
}

fn iterations() -> usize {
    std::env::var("CUGEO_RASTER_CODEC_COMPUTE_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(3)
}

#[test]
#[ignore = "requires visible GPU, nvTIFF 0.9, nvImageCodec 0.9, and GDAL"]
fn exact_nvtiff_pitched_bip_to_affine() {
    let (stream, context, source, destination, status, gdal) = setup();
    let prepared = unsafe {
        NvTiffPrepared::new_bounded(
            fixture().to_str().unwrap(),
            stream.raw(),
            GENEROUS_CODEC_CAPACITY,
            GENEROUS_CODEC_CAPACITY,
            ALLOCATION_RECORD_CAPACITY,
        )
    }
    .unwrap();
    let compute = compute_plan(context);
    for iteration in 0..iterations() {
        reset_and_complete(&stream, &source, &destination, &status);
        let started = Instant::now();
        let request = NvTiffBatchRequest::new(
            9000 + iteration as u64,
            0,
            Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
            unsafe { source.view() },
        );
        let mut batch = unsafe { prepared.enqueue_batch(vec![request]) }.unwrap();
        batch.close().unwrap();
        let codec_receipt = batch.receipt().clone();
        drop(batch);
        assert!(codec_receipt.device_complete);
        assert_eq!(codec_receipt.output_layout_detail(), "pitched-bip");
        assert_eq!(codec_receipt.conversion_bytes, 0);
        assert_eq!(codec_receipt.decoded_output_bytes, LOGICAL_BYTES);
        assert_eq!(codec_receipt.results.len(), 1);
        assert_eq!(
            codec_receipt.results[0].status,
            NvTiffBatchRequestStatus::Completed
        );
        assert_eq!(codec_receipt.results[0].output_bytes, LOGICAL_BYTES);
        assert_eq!(codec_receipt.allocator.unknown_foreign_device_bytes, None);
        assert_eq!(codec_receipt.allocator.unknown_foreign_pinned_bytes, None);
        let compute_receipt = run_compute(&compute, &source, &destination, &status, &stream);
        let reset_complete_through_device_completion_ns = started.elapsed().as_nanos();
        assert_compute_receipt(&compute_receipt);
        let (decoded_hash, computed_hash) =
            validate_outputs(&source, &destination, &status, &gdal, iteration);
        eprintln!(
            concat!(
                "{{\"schema\":\"cugeo.raster.phase3.codec-compute/v2\",",
                "\"backend\":\"nvtiff-internal-prepared-batch\",\"iteration\":{},",
                "\"timing_qualification\":\"none-correctness-only\",",
                "\"caller_boundary\":\"after completed reset through full decode and BIP affine device completion; excludes D2H and CPU oracle validation\",",
                "\"source_window\":[0,0,{},{}],\"output_extent\":[{},{}],",
                "\"output_layout\":\"pitched-bip\",\"row_pitch_bytes\":{},",
                "\"allocation_extent_bytes\":{},\"logical_bytes\":{},\"output_bytes\":{},",
                "\"codec_conversion_bytes\":0,\"cugeo_raster_explicit_h2d_bytes\":0,",
                "\"cugeo_raster_explicit_d2h_bytes\":0,\"cugeo_raster_explicit_d2d_bytes\":0,",
                "\"foreign_transfer_bytes\":null,\"device_complete\":true,",
                "\"compute_route\":\"bip-direct\",\"compute_backend\":\"cuda-u16-bip-pixel-double\",",
                "\"compute_conversion_bytes\":0,\"compute_d2d_bytes\":0,",
                "\"pixels_status_source_padding_destination_padding_validated\":true,",
                "\"decoded_fnv1a64\":\"{:016x}\",\"computed_fnv1a64\":\"{:016x}\",",
                "\"caller_reset_complete_through_device_completion_ns\":{},",
                "\"codec_receipt\":{},\"compute_receipt\":{}}}"
            ),
            iteration,
            WIDTH,
            HEIGHT,
            WIDTH,
            HEIGHT,
            source.pitch,
            source.bytes,
            LOGICAL_BYTES,
            codec_receipt.decoded_output_bytes,
            decoded_hash,
            computed_hash,
            reset_complete_through_device_completion_ns,
            codec_receipt.explain_json(),
            compute_receipt_json(&compute_receipt),
        );
    }
}

#[test]
#[ignore = "requires visible GPU, nvTIFF 0.9, nvImageCodec 0.9, and GDAL"]
fn exact_nvimagecodec_pitched_bip_to_affine() {
    let (stream, context, source, destination, status, gdal) = setup();
    let prepared =
        unsafe { NvImageCodecPrepared::new(fixture().to_str().unwrap(), stream.raw()) }.unwrap();
    let compute = compute_plan(context);
    for iteration in 0..iterations() {
        reset_and_complete(&stream, &source, &destination, &status);
        let started = Instant::now();
        let request = NvImageCodecBatchRequest::new(
            9100 + iteration as u64,
            Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
            unsafe { source.view() },
        );
        let mut batch = unsafe { prepared.enqueue_batch(vec![request]) }.unwrap();
        batch.close().unwrap();
        let codec_receipt = batch.receipt().clone();
        drop(batch);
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
        assert_eq!(codec_receipt.results[0].processing_status, Some(1));
        assert_eq!(codec_receipt.results[0].output_bytes, LOGICAL_BYTES as u64);
        assert!(!codec_receipt.foreign_device_bytes_known);
        assert!(!codec_receipt.foreign_pinned_bytes_known);
        let compute_receipt = run_compute(&compute, &source, &destination, &status, &stream);
        let reset_complete_through_device_completion_ns = started.elapsed().as_nanos();
        assert_compute_receipt(&compute_receipt);
        let (decoded_hash, computed_hash) =
            validate_outputs(&source, &destination, &status, &gdal, iteration);
        eprintln!(
            concat!(
                "{{\"schema\":\"cugeo.raster.phase3.codec-compute/v2\",",
                "\"backend\":\"nvimagecodec-exact-extension-internal-prepared-batch\",",
                "\"timing_qualification\":\"none-correctness-only\",",
                "\"iteration\":{},\"caller_boundary\":\"after completed reset through full decode and BIP affine device completion; excludes D2H and CPU oracle validation\",",
                "\"source_window\":[0,0,{},{}],\"output_extent\":[{},{}],",
                "\"output_layout\":\"pitched-bip\",\"row_pitch_bytes\":{},",
                "\"allocation_extent_bytes\":{},\"logical_bytes\":{},\"output_bytes\":{},",
                "\"codec_conversion_bytes\":0,\"cugeo_raster_explicit_h2d_bytes\":0,",
                "\"cugeo_raster_explicit_d2h_bytes\":0,\"cugeo_raster_explicit_d2d_bytes\":0,",
                "\"foreign_transfer_bytes\":null,\"device_complete\":true,",
                "\"processing_status_observed\":true,\"compute_route\":\"bip-direct\",",
                "\"compute_backend\":\"cuda-u16-bip-pixel-double\",\"compute_conversion_bytes\":0,",
                "\"compute_d2d_bytes\":0,\"pixels_status_source_padding_destination_padding_validated\":true,",
                "\"decoded_fnv1a64\":\"{:016x}\",\"computed_fnv1a64\":\"{:016x}\",",
                "\"caller_reset_complete_through_device_completion_ns\":{},",
                "\"codec_receipt\":{},\"compute_receipt\":{}}}"
            ),
            iteration,
            WIDTH,
            HEIGHT,
            WIDTH,
            HEIGHT,
            source.pitch,
            source.bytes,
            LOGICAL_BYTES,
            codec_receipt.logical_output_bytes,
            decoded_hash,
            computed_hash,
            reset_complete_through_device_completion_ns,
            codec_receipt.explain_json(),
            compute_receipt_json(&compute_receipt),
        );
    }
}

#[derive(Clone, Copy)]
struct Dc1Lane {
    name: &'static str,
    windows: &'static [[usize; 4]],
    destination: (usize, usize),
    transform: [f64; 6],
    pitched: bool,
}

struct Dc1Buffer {
    pointer: *mut c_void,
    bytes: usize,
    pitch: usize,
    row_bytes: usize,
    height: usize,
}

impl Dc1Buffer {
    fn new(width: usize, height: usize, pitched: bool) -> Self {
        let row_bytes = width * BANDS * ITEM;
        let (pointer, pitch) = if pitched {
            let mut pointer = ptr::null_mut();
            let mut pitch = 0;
            cuda_ok(
                unsafe { cudaMallocPitch(&mut pointer, &mut pitch, row_bytes, height) },
                "cudaMallocPitch(DC1)",
            );
            assert!(pitch > row_bytes, "DC1 pitched lane must have real padding");
            (pointer, pitch)
        } else {
            let mut pointer = ptr::null_mut();
            cuda_ok(
                unsafe { cudaMalloc(&mut pointer, row_bytes * height) },
                "cudaMalloc(DC1)",
            );
            (pointer, row_bytes)
        };
        Self {
            pointer,
            bytes: pitch * height,
            pitch,
            row_bytes,
            height,
        }
    }

    fn byte_buffer(bytes: usize) -> Self {
        let mut pointer = ptr::null_mut();
        cuda_ok(
            unsafe { cudaMalloc(&mut pointer, bytes) },
            "cudaMalloc(DC1 bytes)",
        );
        Self {
            pointer,
            bytes,
            pitch: bytes,
            row_bytes: bytes,
            height: 1,
        }
    }

    fn reset(&self, value: u8, stream: &TestStream) {
        cuda_ok(
            unsafe {
                cudaMemset2DAsync(
                    self.pointer,
                    self.pitch,
                    c_int::from(value),
                    self.pitch,
                    self.height,
                    stream.0,
                )
            },
            "cudaMemset2DAsync(DC1)",
        );
    }

    fn copy(&self) -> Vec<u8> {
        let mut host = vec![0_u8; self.bytes];
        cuda_ok(
            unsafe {
                cudaMemcpy(
                    host.as_mut_ptr().cast(),
                    self.pointer,
                    self.bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy(DC1 validation)",
        );
        host
    }

    unsafe fn view(&self, width: usize, height: usize) -> RasterViewMut<'_> {
        RasterViewMut::from_raw(
            self.pointer.cast(),
            self.bytes,
            width,
            height,
            BANDS,
            self.pitch,
            BANDS * ITEM,
            ITEM,
            DataType::U16,
            Residency::CudaDevice,
        )
        .unwrap()
    }
}

impl Drop for Dc1Buffer {
    fn drop(&mut self) {
        cuda_ok(unsafe { cudaFree(self.pointer) }, "cudaFree(DC1)");
    }
}

fn dc1_unpack(buffer: &Dc1Buffer, width: usize, height: usize, sentinel: u8) -> Vec<u16> {
    let storage = buffer.copy();
    let mut pixels = Vec::with_capacity(width * height * BANDS);
    for row in 0..height {
        for column in 0..width {
            for band in 0..BANDS {
                let offset = row * buffer.pitch + (column * BANDS + band) * ITEM;
                pixels.push(u16::from_ne_bytes([storage[offset], storage[offset + 1]]));
            }
        }
        assert!(
            storage[row * buffer.pitch + buffer.row_bytes..(row + 1) * buffer.pitch]
                .iter()
                .all(|byte| *byte == sentinel),
            "DC1 row padding changed"
        );
    }
    pixels
}

fn dc1_crop(full: &[u16], window: [usize; 4]) -> Vec<u16> {
    let [x, y, width, height] = window;
    let mut output = Vec::with_capacity(width * height * BANDS);
    for row in y..y + height {
        let start = (row * WIDTH + x) * BANDS;
        output.extend_from_slice(&full[start..start + width * BANDS]);
    }
    output
}

fn dc1_host_expected(
    source: &[u16],
    source_extent: (usize, usize),
    destination_extent: (usize, usize),
    transform: [f64; 6],
) -> (Vec<u16>, Vec<u8>, Vec<u8>) {
    let (source_width, source_height) = source_extent;
    let (destination_width, destination_height) = destination_extent;
    let mut output = vec![0_u16; destination_width * destination_height * BANDS];
    let mut status = vec![PixelStatus::Valid; destination_width * destination_height];
    let mut validity =
        vec![VALIDITY_SENTINEL; (destination_width * destination_height).div_ceil(8)];
    let plan = AffinePlan::new(
        source_width,
        source_height,
        destination_width,
        destination_height,
        BANDS,
        DataType::U16,
        transform,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .unwrap();
    let source_raster = unsafe {
        Raster::from_raw(
            source.as_ptr().cast(),
            std::mem::size_of_val(source),
            source_width,
            source_height,
            BANDS,
            source_width * BANDS * ITEM,
            BANDS * ITEM,
            ITEM,
            DataType::U16,
        )
        .unwrap()
    };
    let destination_raster = unsafe {
        RasterMut::from_raw(
            output.as_mut_ptr().cast(),
            output.len() * ITEM,
            destination_width,
            destination_height,
            BANDS,
            destination_width * BANDS * ITEM,
            BANDS * ITEM,
            ITEM,
            DataType::U16,
        )
        .unwrap()
    };
    plan.warp_host(
        source_raster,
        destination_raster,
        None,
        Some(&mut validity),
        &mut status,
        (0, 0),
    )
    .unwrap();
    (
        output,
        status.into_iter().map(|value| value as u8).collect(),
        validity,
    )
}

fn dc1_compute(
    context: usize,
    source_extent: (usize, usize),
    destination_extent: (usize, usize),
    transform: [f64; 6],
) -> cuda::Prepared {
    let plan = AffinePlan::new(
        source_extent.0,
        source_extent.1,
        destination_extent.0,
        destination_extent.1,
        BANDS,
        DataType::U16,
        transform,
        WarpOptions {
            nodata_policy: crate::warp::NodataPolicy::AnyBand,
            invalid_output_policy: crate::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 0.0,
        },
    )
    .unwrap();
    cuda::Prepared::new(Arc::new(plan), context).unwrap()
}

fn assert_dc1_compute_receipt(lane: &Dc1Lane, source: (usize, usize), value: &ComputeReceipt) {
    let expected_layout = if lane.pitched {
        Layout::PitchedBip
    } else {
        Layout::TightlyPackedBip
    };
    let identity = lane.transform == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0] && source == lane.destination;
    let logical_bytes = source.0 * source.1 * BANDS * ITEM;
    let output_bytes = lane.destination.0 * lane.destination.1 * BANDS * ITEM;
    assert_eq!(value.source_layout, Some(expected_layout));
    assert_eq!(value.destination_layout, expected_layout);
    assert_eq!(
        value.route,
        if identity {
            ComputeRoute::IdentityCopy
        } else {
            ComputeRoute::Bip
        }
    );
    assert_eq!(
        value.backend,
        if identity {
            ComputeBackend::CudaMemcpy2D
        } else {
            ComputeBackend::CudaU16BipPixelDouble
        }
    );
    assert_eq!(value.logical_bytes, logical_bytes);
    assert_eq!(value.output_bytes, output_bytes);
    assert_eq!(value.copy_bytes, if identity { output_bytes } else { 0 });
    assert_eq!(value.layout_conversion_bytes, 0);
    assert_eq!(value.allocation_count, 0);
    assert_eq!(value.allocated_bytes, 0);
    assert_eq!(value.host_to_device_transfer_bytes, 0);
    assert_eq!(value.device_to_host_transfer_bytes, 0);
    assert_eq!(
        value.device_to_device_transfer_bytes,
        if identity { output_bytes } else { 0 }
    );
}

fn dc1_codec_receipt_json(lane: &Dc1Lane, receipt: &NvTiffBatchReceipt) -> String {
    assert!(receipt.device_complete);
    assert!(receipt.fallback.is_none());
    assert_eq!(receipt.output_residency, Residency::CudaDevice);
    // The nvTIFF batch receipt's established category is pitched-BIP even
    // when row pitch equals row bytes. The affine receipt below retains the
    // exact tight-versus-pitched layout classification.
    assert_eq!(receipt.output_layout_detail, "pitched-bip");
    assert_eq!(receipt.conversion_bytes, 0);
    assert_eq!(receipt.support_probe_calls, 1);
    assert_eq!(receipt.decode_calls, 1);
    assert_eq!(receipt.subbatch_count, 1);
    assert_eq!(receipt.caller_output_allocation_calls, 0);
    assert_eq!(receipt.results.len(), lane.windows.len());
    assert!(receipt.h2d_bytes.is_none());
    assert!(receipt.d2h_bytes.is_none());
    assert!(receipt.d2d_bytes.is_none());
    assert!(receipt.storage_read_bytes.is_none());
    assert!(receipt.allocator.completion_snapshot);
    assert_eq!(
        receipt.allocator.device.hard_capacity_bytes,
        GENEROUS_CODEC_CAPACITY as u64
    );
    assert_eq!(
        receipt.allocator.pinned.hard_capacity_bytes,
        GENEROUS_CODEC_CAPACITY as u64
    );
    assert!(receipt.allocator.unknown_foreign_device_bytes.is_none());
    assert!(receipt.allocator.unknown_foreign_pinned_bytes.is_none());
    let results = receipt
        .results
        .iter()
        .enumerate()
        .map(|(index, result)| {
            assert_eq!(result.request_index, index);
            assert_eq!(result.status, NvTiffBatchRequestStatus::Completed);
            let window = lane.windows[index];
            assert_eq!(
                [
                    result.window.x(),
                    result.window.y(),
                    result.window.width(),
                    result.window.height(),
                ],
                window
            );
            format!(
                "{{\"request_id\":{},\"request_index\":{},\"source_window\":[{},{},{},{}],\"status\":\"{}\",\"output_bytes\":{}}}",
                result.request_id,
                result.request_index,
                window[0],
                window[1],
                window[2],
                window[3],
                result.status.as_str(),
                result.output_bytes,
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        concat!(
            "{{\"storage\":\"{}\",\"container_parser\":\"{}\",",
            "\"codec_backend\":\"{}\",\"output_residency\":\"cuda-device\",",
            "\"output_layout\":\"{}\",\"conversion_bytes\":{},\"fallback\":null,",
            "\"device_complete\":true,\"request_count\":{},\"support_probe_calls\":{},",
            "\"decode_calls\":{},\"subbatch_count\":{},\"logical_output_bytes\":{},",
            "\"addressed_output_bytes\":{},\"caller_output_capacity_bytes\":{},",
            "\"caller_output_allocation_calls\":{},",
            "\"transfers\":{{\"h2d_bytes\":null,\"d2h_bytes\":null,",
            "\"d2d_bytes\":null,\"storage_read_bytes\":null}},",
            "\"allocator\":{{\"device_hard_capacity_bytes\":{},",
            "\"pinned_hard_capacity_bytes\":{},\"device_allocation_calls\":{},",
            "\"pinned_allocation_calls\":{},\"device_peak_bytes\":{},",
            "\"pinned_peak_bytes\":{},\"unknown_foreign_device_bytes\":null,",
            "\"unknown_foreign_pinned_bytes\":null}},\"results\":[{}]}}"
        ),
        receipt.storage,
        receipt.container_parser,
        receipt.codec_backend,
        receipt.output_layout_detail,
        receipt.conversion_bytes,
        receipt.results.len(),
        receipt.support_probe_calls,
        receipt.decode_calls,
        receipt.subbatch_count,
        receipt.decoded_output_bytes,
        receipt.addressed_output_bytes,
        receipt.caller_output_capacity_bytes,
        receipt.caller_output_allocation_calls,
        receipt.allocator.device.hard_capacity_bytes,
        receipt.allocator.pinned.hard_capacity_bytes,
        receipt.allocator.device.allocation_calls,
        receipt.allocator.pinned.allocation_calls,
        receipt.allocator.device.peak_bytes,
        receipt.allocator.pinned.peak_bytes,
        results,
    )
}

fn dc1_validate(
    lane: &Dc1Lane,
    sources: &[Dc1Buffer],
    destinations: &[Dc1Buffer],
    statuses: &[Dc1Buffer],
    validities: &[Dc1Buffer],
    oracle: &[u16],
) -> Vec<String> {
    lane.windows
        .iter()
        .enumerate()
        .map(|(index, window)| {
            let source_extent = (window[2], window[3]);
            let decoded = dc1_unpack(
                &sources[index],
                source_extent.0,
                source_extent.1,
                SOURCE_SENTINEL,
            );
            assert_eq!(decoded, dc1_crop(oracle, *window), "{} decoded pixels", lane.name);
            let actual = dc1_unpack(
                &destinations[index],
                lane.destination.0,
                lane.destination.1,
                DESTINATION_SENTINEL,
            );
            let actual_status = statuses[index].copy();
            let actual_validity = validities[index].copy();
            let (expected, expected_status, expected_validity) =
                dc1_host_expected(&decoded, source_extent, lane.destination, lane.transform);
            assert_eq!(actual, expected, "{} affine pixels", lane.name);
            assert_eq!(actual_status, expected_status, "{} status", lane.name);
            assert_eq!(actual_validity, expected_validity, "{} validity", lane.name);
            format!(
                "{{\"request\":{},\"decoded_fnv1a64\":\"{:016x}\",\"output_fnv1a64\":\"{:016x}\",\"status_fnv1a64\":\"{:016x}\",\"validity_fnv1a64\":\"{:016x}\"}}",
                index,
                fnv1a64_u16(&decoded),
                fnv1a64_u16(&actual),
                status_hash(&actual_status),
                status_hash(&actual_validity),
            )
        })
        .collect()
}

fn status_hash(values: &[u8]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, value| {
        (hash ^ u64::from(*value)).wrapping_mul(0x100_0000_01b3)
    })
}

#[test]
#[ignore = "DC1 direct-nvTIFF matrix; requires visible RTX GPU, nvTIFF 0.9, and GDAL"]
fn dc1_nvtiff_matrix() {
    const FULL: &[[usize; 4]] = &[[0, 0, 1001, 1001]];
    const ODD_ROI: &[[usize; 4]] = &[[173, 91, 513, 769]];
    const EDGE_ROI: &[[usize; 4]] = &[[745, 745, 256, 256]];
    const BATCH: &[[usize; 4]] = &[
        [0, 0, 128, 128],
        [127, 0, 128, 128],
        [255, 127, 128, 128],
        [383, 255, 128, 128],
        [511, 383, 128, 128],
        [639, 511, 128, 128],
        [767, 639, 128, 128],
        [873, 873, 128, 128],
    ];
    let lanes = [
        Dc1Lane {
            name: "full-identity-tight",
            windows: FULL,
            destination: (1001, 1001),
            transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            pitched: false,
        },
        Dc1Lane {
            name: "full-scale-pitched",
            windows: FULL,
            destination: (501, 501),
            transform: [0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            pitched: true,
        },
        Dc1Lane {
            name: "full-rotation-pitched",
            windows: FULL,
            destination: (1001, 1001),
            transform: [1001.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            pitched: true,
        },
        Dc1Lane {
            name: "odd-roi-identity-pitched",
            windows: ODD_ROI,
            destination: (513, 769),
            transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            pitched: true,
        },
        Dc1Lane {
            name: "edge-roi-scale-tight",
            windows: EDGE_ROI,
            destination: (128, 128),
            transform: [0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
            pitched: false,
        },
        Dc1Lane {
            name: "batch8-identity-pitched",
            windows: BATCH,
            destination: (128, 128),
            transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            pitched: true,
        },
    ];

    let context = device_context();
    let stream = TestStream::non_blocking();
    let oracle = gdal_oracle(&fixture());
    let prepared = unsafe {
        NvTiffPrepared::new_bounded(
            fixture().to_str().unwrap(),
            stream.raw(),
            GENEROUS_CODEC_CAPACITY,
            GENEROUS_CODEC_CAPACITY,
            ALLOCATION_RECORD_CAPACITY,
        )
    }
    .unwrap();
    let mut results = Vec::new();

    for (lane_index, lane) in lanes.iter().enumerate() {
        let mut sources = Vec::new();
        let mut destinations = Vec::new();
        let mut statuses = Vec::new();
        let mut validities = Vec::new();
        let mut computes = Vec::new();
        for window in lane.windows {
            let source = Dc1Buffer::new(window[2], window[3], lane.pitched);
            let destination = Dc1Buffer::new(lane.destination.0, lane.destination.1, lane.pitched);
            let status = Dc1Buffer::byte_buffer(lane.destination.0 * lane.destination.1);
            let validity =
                Dc1Buffer::byte_buffer((lane.destination.0 * lane.destination.1).div_ceil(8));
            source.reset(SOURCE_SENTINEL, &stream);
            destination.reset(DESTINATION_SENTINEL, &stream);
            status.reset(STATUS_SENTINEL, &stream);
            validity.reset(VALIDITY_SENTINEL, &stream);
            computes.push(dc1_compute(
                context,
                (window[2], window[3]),
                lane.destination,
                lane.transform,
            ));
            sources.push(source);
            destinations.push(destination);
            statuses.push(status);
            validities.push(validity);
        }
        stream.synchronize();
        let requests = lane
            .windows
            .iter()
            .enumerate()
            .map(|(index, window)| {
                NvTiffBatchRequest::new(
                    (lane_index * 100 + index) as u64,
                    0,
                    Window::new(window[0], window[1], window[2], window[3]).unwrap(),
                    unsafe { sources[index].view(window[2], window[3]) },
                )
            })
            .collect();
        let started = Instant::now();
        let mut batch = unsafe { prepared.enqueue_batch(requests) }.unwrap();
        let mut executions = Vec::new();
        for index in 0..lane.windows.len() {
            let source_extent = (lane.windows[index][2], lane.windows[index][3]);
            executions.push(
                computes[index]
                    .enqueue(
                        sources[index].pointer,
                        sources[index].bytes,
                        sources[index].pitch,
                        BANDS * ITEM,
                        ITEM,
                        destinations[index].pointer,
                        destinations[index].bytes,
                        lane.destination.0,
                        lane.destination.1,
                        destinations[index].pitch,
                        BANDS * ITEM,
                        ITEM,
                        ptr::null(),
                        validities[index].pointer.cast(),
                        statuses[index].pointer.cast(),
                        (0, 0),
                        stream.raw(),
                        None,
                    )
                    .unwrap(),
            );
            assert_eq!(
                source_extent,
                (lane.windows[index][2], lane.windows[index][3])
            );
        }
        stream.synchronize();
        let elapsed_ns = started.elapsed().as_nanos();
        let mut compute_receipts = Vec::new();
        for (index, execution) in executions.iter_mut().enumerate() {
            execution.wait().unwrap();
            assert_dc1_compute_receipt(
                lane,
                (lane.windows[index][2], lane.windows[index][3]),
                execution.receipt(),
            );
            compute_receipts.push(compute_receipt_json(execution.receipt()));
            execution.close_current().unwrap();
        }
        batch.close().unwrap();
        assert_eq!(batch.receipt().results.len(), lane.windows.len());
        assert_eq!(batch.receipt().conversion_bytes, 0);
        assert!(batch
            .receipt()
            .results
            .iter()
            .all(|result| result.status == NvTiffBatchRequestStatus::Completed));
        let codec_receipt = dc1_codec_receipt_json(lane, batch.receipt());
        let fingerprints = dc1_validate(
            lane,
            &sources,
            &destinations,
            &statuses,
            &validities,
            &oracle,
        );
        let source_windows = lane
            .windows
            .iter()
            .map(|window| format!("[{},{},{},{}]", window[0], window[1], window[2], window[3]))
            .collect::<Vec<_>>()
            .join(",");
        results.push(format!(
            "{{\"name\":\"{}\",\"selection\":\"{}\",\"source_windows\":[{}],\"output_extent\":[{},{}],\"request_count\":{},\"layout\":\"{}\",\"transform\":[{},{},{},{},{},{}],\"host_wait_between_decode_and_affine\":false,\"same_stream\":true,\"codec_conversion_bytes\":0,\"compute_conversion_bytes\":0,\"composition_wall_ns\":{},\"fingerprints\":[{}],\"codec_receipt\":{},\"compute_receipts\":[{}]}}",
            lane.name,
            if lane.windows.len() > 1 { "batch" } else if lane.windows[0][2] == WIDTH && lane.windows[0][3] == HEIGHT { "full" } else { "roi" },
            source_windows,
            lane.destination.0,
            lane.destination.1,
            lane.windows.len(),
            if lane.pitched { "pitched-bip" } else { "tight-bip" },
            lane.transform[0], lane.transform[1], lane.transform[2], lane.transform[3], lane.transform[4], lane.transform[5],
            elapsed_ns,
            fingerprints.join(","),
            codec_receipt,
            compute_receipts.join(","),
        ));
    }
    let output = std::env::var_os("CUGEO_RASTER_DC1_RAW_OUTPUT")
        .map(PathBuf::from)
        .expect("CUGEO_RASTER_DC1_RAW_OUTPUT is required");
    std::fs::write(
        output,
        format!(
            "{{\"schema\":\"cugeo.raster.dc1-tiff-affine-raw/v1\",\"backend\":\"direct-nvtiff-0.9\",\"fixture_sha256\":\"90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce\",\"stream\":{{\"explicit\":true,\"non_default\":true,\"count\":1}},\"validation_transfer_inside_timing\":false,\"lanes\":[{}]}}",
            results.join(",")
        ),
    )
    .unwrap();
}
