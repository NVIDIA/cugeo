// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::cuda_runtime::{
    check_runtime, cudaSetDevice, current_context, DeviceBuffer, Stream,
};
use crate::scene::{
    expected_cuda_route, native_sample_bytes, read_native_sample, require_opt_in, TILE,
};
use cugeo_raster::memory::Layout;
use cugeo_raster::{
    CompositeCudaCandidate, CompositeCudaOutput, CompositePixelStatus, CompositePlan,
    CompositePolicy, CompositePrepared, DataType, GridSchema, OutputProducts, Provenance,
    RasterSchema, Reducer,
};
use std::ptr;
use std::sync::Arc;

#[test]
#[ignore = "requires CUGEO_RASTER_RUN_CUDA_RUNTIME=1 and a CUDA device"]
fn recognized_and_generic_layout_matrix_is_exact_without_hidden_conversion() {
    if !require_opt_in() {
        return;
    }
    check_runtime(unsafe { cudaSetDevice(0) }, "select CUDA device 0");
    let context_probe = DeviceBuffer::zeroed(1);
    let context = current_context();
    // TILE is a genuine partial tile of this larger output grid.
    for dtype in [DataType::U8, DataType::U16, DataType::F32] {
        let element = dtype.size();
        for bands in [1usize, 3, 4, 8, 5] {
            let plan = Arc::new(
                CompositePlan::new(
                    GridSchema::new(3, 2, bands, dtype, [0.0, 1.0, 0.0, 0.0, 0.0, -1.0], None)
                        .unwrap(),
                    RasterSchema::new(bands, dtype).unwrap(),
                    Reducer::first_valid(bands, dtype, 0.0).unwrap(),
                    CompositePolicy::default(),
                    OutputProducts::default(),
                )
                .unwrap(),
            );
            let prepared = CompositePrepared::new(Arc::clone(&plan), context).unwrap();
            let state_layout = prepared.state_layout(TILE).unwrap();
            let scratch_layout = prepared.scratch_layout(TILE).unwrap();
            let state = DeviceBuffer::new(state_layout.bytes);
            let scratch = DeviceBuffer::new(scratch_layout.bytes);
            let stream = Stream::non_blocking();
            let width = TILE.width;
            let height = TILE.height;
            let packed_bip_row = width * bands * element;
            let packed_bsq_row = width * element;
            let cases = [
                (packed_bip_row, bands * element, element),
                (packed_bip_row + 3 * element, bands * element, element),
                (packed_bsq_row, element, height * packed_bsq_row),
                (
                    packed_bsq_row + 2 * element,
                    element,
                    height * (packed_bsq_row + 2 * element) + 3 * element,
                ),
                (bands * packed_bsq_row, element, packed_bsq_row),
                (
                    width * (bands + 2) * element + element,
                    (bands + 2) * element,
                    element,
                ),
            ];

            for (source_row, source_pixel, source_band) in cases {
                let source_required = (height - 1) * source_row
                    + (width - 1) * source_pixel
                    + (bands - 1) * source_band
                    + element;
                let mut source_bytes = vec![0xcc_u8; source_required];
                let expected = (0..width * height * bands)
                    .map(|index| index + 1)
                    .collect::<Vec<_>>();
                for pixel in 0..width * height {
                    for band in 0..bands {
                        let offset = (pixel / width) * source_row
                            + (pixel % width) * source_pixel
                            + band * source_band;
                        source_bytes[offset..offset + element].copy_from_slice(
                            &native_sample_bytes(dtype, expected[pixel * bands + band]),
                        );
                    }
                }
                let source_layout = Layout::classify(
                    width,
                    height,
                    bands,
                    source_row,
                    source_pixel,
                    source_band,
                    dtype,
                )
                .unwrap();
                let source = DeviceBuffer::from_slice(&source_bytes);
                let mut session = unsafe {
                    prepared
                        .begin_with_scratch(
                            TILE,
                            state.pointer,
                            state.bytes,
                            scratch.pointer,
                            scratch.bytes,
                            stream.raw(),
                        )
                        .unwrap()
                };
                let candidate = unsafe {
                    CompositeCudaCandidate::from_raw(
                        source.pointer,
                        source.bytes,
                        source_row,
                        source_pixel,
                        source_band,
                        Provenance::new(41, 42, 0),
                    )
                }
                .with_replay_digest([1, 2, 3, 4]);
                unsafe { session.accumulate(&candidate).unwrap() };

                // Direct BSQ consumption is finalized to BIP; all other
                // sources finalize directly to a padded BSQ destination.
                let source_is_bsq =
                    matches!(source_layout, Layout::TightlyPackedBsq | Layout::PitchedBsq);
                let (output_row, output_pixel, output_band) = if source_is_bsq {
                    (
                        width * bands * element + 3 * element,
                        bands * element,
                        element,
                    )
                } else {
                    let row = width * element + 2 * element;
                    (row, element, height * row + 3 * element)
                };
                let output_required = (height - 1) * output_row
                    + (width - 1) * output_pixel
                    + (bands - 1) * output_band
                    + element;
                let output_seed = vec![0xcc_u8; output_required];
                let output_values = DeviceBuffer::from_slice(&output_seed);
                let output_validity = DeviceBuffer::from_slice(&[0xfc_u8]);
                let output_status = DeviceBuffer::from_slice(&[0xcc_u8; 2]);
                let output_count = DeviceBuffer::from_slice(&[0xcccc_cccc_cccc_cccc_u64; 2]);
                let output = CompositeCudaOutput {
                    values: output_values.pointer,
                    values_extent: output_values.bytes,
                    value_row_stride: output_row,
                    value_pixel_stride: output_pixel,
                    value_band_stride: output_band,
                    validity: output_validity.pointer.cast(),
                    validity_extent: output_validity.bytes,
                    status: output_status.pointer.cast(),
                    status_extent: output_status.bytes,
                    count: output_count.pointer.cast(),
                    count_extent: output_count.bytes,
                    scene_id: ptr::null_mut(),
                    scene_id_extent: 0,
                    timestamp: ptr::null_mut(),
                    timestamp_extent: 0,
                    scene_ordinal: ptr::null_mut(),
                    scene_ordinal_extent: 0,
                    selected_key: ptr::null_mut(),
                    selected_key_extent: 0,
                    uncertainty: ptr::null_mut(),
                    uncertainty_extent: 0,
                };
                let output_layout = Layout::classify(
                    width,
                    height,
                    bands,
                    output_row,
                    output_pixel,
                    output_band,
                    dtype,
                )
                .unwrap();
                let mut execution = unsafe { session.finalize(&output).unwrap() };
                execution.wait().unwrap();
                let receipt = execution.dispatch_receipt();
                assert!(receipt.completion_observed);
                assert_eq!(receipt.cuda_event_count, 1);
                assert_eq!(receipt.layout_conversion_bytes, 0);
                assert_eq!(receipt.copy_bytes, 0);
                assert_eq!(receipt.host_to_device_transfer_bytes, 0);
                // Finalization validates the stream-local device status word.
                assert_eq!(receipt.device_to_host_transfer_bytes, 4);
                assert_eq!(receipt.device_to_device_copy_bytes, 0);
                assert_eq!(receipt.native_to_f64_input_bytes, 0);
                assert_eq!(receipt.native_to_f64_output_bytes, 0);
                assert_eq!(receipt.library_allocation_count, 0);
                assert_eq!(receipt.library_allocated_bytes, 0);
                assert_eq!(receipt.caller_state_bytes, state_layout.bytes);
                assert_eq!(receipt.caller_scratch_bytes, scratch_layout.bytes);
                assert_eq!(receipt.last_source.unwrap().layout, source_layout);
                assert_eq!(
                    receipt.last_source.unwrap().route,
                    expected_cuda_route(source_layout, bands, true)
                );
                assert_eq!(receipt.destination.unwrap().layout, output_layout);
                assert_eq!(
                    receipt.destination.unwrap().route,
                    expected_cuda_route(output_layout, bands, false)
                );

                let mut actual_bytes = vec![0_u8; output_required];
                output_values.copy_to(&mut actual_bytes);
                let mut logical = vec![false; output_required];
                let mut actual = Vec::with_capacity(expected.len());
                for pixel in 0..width * height {
                    for band in 0..bands {
                        let offset = (pixel / width) * output_row
                            + (pixel % width) * output_pixel
                            + band * output_band;
                        logical[offset..offset + element].fill(true);
                        actual.push(read_native_sample(
                            dtype,
                            &actual_bytes[offset..offset + element],
                        ));
                    }
                }
                assert_eq!(
                    actual,
                    expected
                        .iter()
                        .map(|value| *value as f64)
                        .collect::<Vec<_>>()
                );
                assert!(actual_bytes
                    .iter()
                    .zip(logical)
                    .all(|(byte, logical)| logical || *byte == 0xcc));
                let mut validity = [0_u8; 1];
                let mut status = [0_u8; 2];
                let mut count = [0_u64; 2];
                output_validity.copy_to(&mut validity);
                output_status.copy_to(&mut status);
                output_count.copy_to(&mut count);
                assert_eq!(validity, [0xff]);
                assert_eq!(status, [CompositePixelStatus::Valid as u8; 2]);
                assert_eq!(count, [1; 2]);
                assert_eq!(current_context(), context);
                execution.release().unwrap();
                unsafe { session.release().unwrap() };
            }
        }
    }
    drop(context_probe);
}
