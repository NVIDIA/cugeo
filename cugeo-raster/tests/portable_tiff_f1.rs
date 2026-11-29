// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::io::{
    BackendPolicy, Dataset, IoStrategy, NativeRasterMut, NativeSampleType, ReadDestinationSpec,
    ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult, ReadStatus, Window,
};
use std::path::{Path, PathBuf};

fn f1(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/f1")
        .join(name)
}

fn native_oracle(name: &str, sample_type: NativeSampleType) -> Vec<u8> {
    let mut bytes = std::fs::read(f1(name)).unwrap();
    if cfg!(target_endian = "big") && sample_type.size() > 1 {
        for sample in bytes.chunks_exact_mut(sample_type.size()) {
            sample.reverse();
        }
    }
    bytes
}

#[derive(Clone, Copy)]
struct ExactCase {
    tiff: &'static str,
    image_index: usize,
    window: [usize; 4],
    oracle: &'static str,
    sample_type: NativeSampleType,
    bands: usize,
    compressed: bool,
}

fn read_case(case: ExactCase) -> Vec<u8> {
    let dataset = Dataset::open(f1(case.tiff)).unwrap();
    let [x, y, width, height] = case.window;
    let window = Window::new(x, y, width, height).unwrap();
    let element = case.sample_type.size();
    let pixel_stride = case.bands * element;
    let packed_row_bytes = width * pixel_stride;
    let row_stride = packed_row_bytes + 3 * element;
    let extent = (height - 1) * row_stride + packed_row_bytes;
    let mut output = vec![0xa5; extent + 19];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            extent,
            width,
            height,
            case.bands,
            row_stride,
            pixel_stride,
            element,
            case.sample_type,
        )
        .unwrap()
    };
    let plan = dataset
        .plan_read_native_into(case.image_index, window, &destination)
        .unwrap();
    assert!(plan.is_executable(), "{}: {:?}", case.tiff, plan.status());
    if case.compressed {
        assert_eq!(plan.io_strategy(), IoStrategy::BoundedChunkStaging);
        assert!(plan.temporary_bytes() > 0);
    }
    dataset
        .read_native_host(case.image_index, window, &mut destination)
        .unwrap_or_else(|error| panic!("{}: {error}", case.tiff));
    assert!(output[extent..].iter().all(|byte| *byte == 0xa5));

    let mut packed = Vec::with_capacity(width * height * pixel_stride);
    for row in 0..height {
        packed.extend_from_slice(&output[row * row_stride..row * row_stride + packed_row_bytes]);
        if row + 1 != height {
            assert!(
                output[row * row_stride + packed_row_bytes..(row + 1) * row_stride]
                    .iter()
                    .all(|byte| *byte == 0xa5)
            );
        }
    }
    assert_eq!(
        packed,
        native_oracle(case.oracle, case.sample_type),
        "{}",
        case.tiff
    );
    packed
}

#[test]
fn frozen_f1_required_portable_matrix_matches_independent_oracles() {
    let cases = [
        ExactCase {
            tiff: "tiff-classic-le-strip-u8-c1-none.tif",
            image_index: 0,
            window: [0, 0, 73, 61],
            oracle: "oracles/tiff-classic-le-strip-u8-c1-none.full.bip",
            sample_type: NativeSampleType::U8,
            bands: 1,
            compressed: false,
        },
        ExactCase {
            tiff: "tiff-classic-be-tile-u8-c3-lzw-p2.tif",
            image_index: 0,
            window: [0, 0, 131, 99],
            oracle: "oracles/tiff-classic-be-tile-u8-c3-lzw-p2.full.bip",
            sample_type: NativeSampleType::U8,
            bands: 3,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-le-strip-u8-c4-deflate-p2.tif",
            image_index: 0,
            window: [0, 0, 97, 83],
            oracle: "oracles/tiff-classic-le-strip-u8-c4-deflate-p2.full.bip",
            sample_type: NativeSampleType::U8,
            bands: 4,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-be-tile-u16-c1-none.tif",
            image_index: 0,
            window: [0, 0, 129, 101],
            oracle: "oracles/tiff-classic-be-tile-u16-c1-none.full.bip",
            sample_type: NativeSampleType::U16,
            bands: 1,
            compressed: false,
        },
        ExactCase {
            tiff: "tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.tif",
            image_index: 0,
            window: [0, 0, 135, 103],
            oracle: "oracles/tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.full.bip",
            sample_type: NativeSampleType::U16,
            bands: 3,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.tif",
            image_index: 1,
            window: [0, 0, 68, 52],
            oracle: "oracles/tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview.overview.bip",
            sample_type: NativeSampleType::U16,
            bands: 3,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-be-tile-u16-c4-deflate-p2.tif",
            image_index: 0,
            window: [0, 0, 127, 95],
            oracle: "oracles/tiff-classic-be-tile-u16-c4-deflate-p2.full.bip",
            sample_type: NativeSampleType::U16,
            bands: 4,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-le-tile-f32-c1-deflate-p3.tif",
            image_index: 0,
            window: [0, 0, 133, 91],
            oracle: "oracles/tiff-classic-le-tile-f32-c1-deflate-p3.full.bip",
            sample_type: NativeSampleType::F32,
            bands: 1,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-le-tile-u16-c3-separate-lzw-p2.tif",
            image_index: 0,
            window: [0, 0, 139, 105],
            oracle: "oracles/tiff-classic-le-tile-u16-c3-separate-lzw-p2.full.bip",
            sample_type: NativeSampleType::U16,
            bands: 3,
            compressed: true,
        },
    ];
    for case in cases {
        read_case(case);
    }
}

#[test]
fn frozen_tiled_lzw_odd_edge_and_block_crossing_windows_are_exact() {
    for case in [
        ExactCase {
            tiff: "tiff-classic-be-tile-u8-c3-lzw-p2.tif",
            image_index: 0,
            window: [7, 9, 65, 49],
            oracle: "oracles/tiff-classic-be-tile-u8-c3-lzw-p2.odd.bip",
            sample_type: NativeSampleType::U8,
            bands: 3,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-be-tile-u8-c3-lzw-p2.tif",
            image_index: 0,
            window: [100, 72, 31, 27],
            oracle: "oracles/tiff-classic-be-tile-u8-c3-lzw-p2.edge.bip",
            sample_type: NativeSampleType::U8,
            bands: 3,
            compressed: true,
        },
        ExactCase {
            tiff: "tiff-classic-be-tile-u8-c3-lzw-p2.tif",
            image_index: 0,
            window: [55, 51, 31, 29],
            oracle: "oracles/tiff-classic-be-tile-u8-c3-lzw-p2.physical-boundary-crossing.bip",
            sample_type: NativeSampleType::U8,
            bands: 3,
            compressed: true,
        },
    ] {
        read_case(case);
    }
}

#[test]
fn predictor3_read_many_uses_bounded_reusable_scratch_and_exact_output() {
    const STORED_TILE_WIDTH: usize = 64;
    const STORED_TILE_HEIGHT: usize = 64;
    const SELECTED_TILE_COUNT: usize = 2;
    const EXPANSION_GUARD_BYTES: usize = 1;
    const DEFLATE_OWNER_REQUESTED_BYTES: usize = 43_296;

    let dataset = Dataset::open(f1("tiff-classic-le-tile-f32-c1-deflate-p3.tif")).unwrap();
    let window = Window::new(7, 9, 65, 49).unwrap();
    let element = NativeSampleType::F32.size();
    let row_stride = window.width() * element + 2 * element;
    let extent = (window.height() - 1) * row_stride + window.width() * element;
    let destination = ReadDestinationSpec::new(
        window.width(),
        window.height(),
        1,
        NativeSampleType::F32,
        row_stride,
        element,
        element,
        extent,
    )
    .unwrap();
    let specs = [ReadRequestSpec::new(3, 0, window, destination)];
    let probe = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 8 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    let minimum = probe.minimum_required_bytes();
    assert!(minimum > 0);
    let decoded_tile_bytes = STORED_TILE_WIDTH * STORED_TILE_HEIGHT * element;
    let predictor_row_bytes = STORED_TILE_WIDTH * element;
    let exact_codec_scratch_bytes = SELECTED_TILE_COUNT
        * (decoded_tile_bytes + EXPANSION_GUARD_BYTES + predictor_row_bytes)
        + DEFLATE_OWNER_REQUESTED_BYTES;
    assert_eq!(decoded_tile_bytes, 16_384);
    assert_eq!(predictor_row_bytes, 256);
    assert_eq!(exact_codec_scratch_bytes, 76_578);
    assert_eq!(
        probe.memory_info().codec_scratch_bytes(),
        exact_codec_scratch_bytes
    );
    drop(probe);

    let one_below = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, minimum - 1, true, 1).unwrap(),
        )
        .unwrap_err();
    assert!(one_below
        .to_string()
        .contains("retained plan needs at least"));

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
    assert_eq!(
        plan.memory_info().codec_scratch_bytes(),
        exact_codec_scratch_bytes
    );

    let full = native_oracle(
        "oracles/tiff-classic-le-tile-f32-c1-deflate-p3.full.bip",
        NativeSampleType::F32,
    );
    let mut expected = Vec::with_capacity(window.width() * window.height() * element);
    for row in window.y()..window.y() + window.height() {
        let start = (row * 133 + window.x()) * element;
        expected.extend_from_slice(&full[start..start + window.width() * element]);
    }
    let mut retained_outputs = Vec::with_capacity(2);
    for sentinel in [0xa5, 0x5a] {
        let mut output = vec![sentinel; extent + 19];
        let mut results = [ReadResult::default()];
        let receipt = {
            let mut requests = [ReadRequest::new(3, 0, window, unsafe {
                NativeRasterMut::from_raw(
                    output.as_mut_ptr(),
                    extent,
                    window.width(),
                    window.height(),
                    1,
                    row_stride,
                    element,
                    element,
                    NativeSampleType::F32,
                )
                .unwrap()
            })];
            dataset
                .read_many_into(&plan, &mut requests, &mut results, None)
                .unwrap()
        };
        assert_eq!(results[0].status(), ReadStatus::Completed);
        assert_eq!(receipt.execution_allocation_count(), 0);
        assert_eq!(receipt.codec_scratch_bytes(), exact_codec_scratch_bytes);
        assert!(output[extent..].iter().all(|byte| *byte == sentinel));

        let mut packed = Vec::with_capacity(expected.len());
        for row in 0..window.height() {
            let packed_end = row * row_stride + window.width() * element;
            packed.extend_from_slice(&output[row * row_stride..packed_end]);
            if row + 1 != window.height() {
                assert!(output[packed_end..(row + 1) * row_stride]
                    .iter()
                    .all(|byte| *byte == sentinel));
            }
        }
        assert_eq!(packed, expected);
        retained_outputs.push(packed);
    }
    assert_eq!(retained_outputs[0], retained_outputs[1]);
}

#[test]
fn frozen_f1_negative_inputs_reject_without_destination_mutation_or_fallback() {
    for (name, message) in [
        ("tiff-truncated.tif", "exceeds file length"),
        ("tiff-corrupt-byte-count.tif", "exceeds file length"),
    ] {
        let error = Dataset::open(f1(name))
            .err()
            .expect("corrupt TIFF must fail open");
        assert!(
            error.to_string().to_ascii_lowercase().contains(message),
            "{name}: {error}"
        );
    }

    let unsupported = Dataset::open(f1("tiff-unsupported-compression.tif")).unwrap();
    let mut sentinel = vec![0x6b; 73 * 61];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            sentinel.as_mut_ptr(),
            sentinel.len(),
            73,
            61,
            1,
            73,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let full = Window::new(0, 0, 73, 61).unwrap();
    let plan = unsupported
        .plan_read_native_into(0, full, &destination)
        .unwrap();
    assert!(!plan.is_executable());
    let error = unsupported
        .read_native_host(0, full, &mut destination)
        .unwrap_err();
    assert!(error.to_string().contains("compression"));
    assert!(sentinel.iter().all(|byte| *byte == 0x6b));

    let valid = Dataset::open(f1("tiff-classic-le-strip-u8-c1-none.tif")).unwrap();
    let outside = Window::new(72, 60, 2, 2).unwrap();
    let mut small = [0x7d; 4];
    let destination = unsafe {
        NativeRasterMut::from_raw(
            small.as_mut_ptr(),
            small.len(),
            2,
            2,
            1,
            2,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let error = valid
        .plan_read_native_into(0, outside, &destination)
        .unwrap_err();
    assert!(error.to_string().contains("exceeds the image"));
    assert_eq!(small, [0x7d; 4]);
}

#[test]
fn frozen_probe_codecs_remain_explicit_unsupported_routes() {
    for (name, sample_type, bands) in [
        (
            "tiff-probe-zstd-le-tile-u16-c3-p2.tif",
            NativeSampleType::U16,
            3,
        ),
        (
            "tiff-probe-packbits-be-strip-u8-c1.tif",
            NativeSampleType::U8,
            1,
        ),
        ("tiff-probe-jpeg-le-tile-u8-c3.tif", NativeSampleType::U8, 3),
    ] {
        let dataset = Dataset::open(f1(name)).unwrap();
        let image = dataset.image_info(0).unwrap();
        let element = sample_type.size();
        let row_stride = image.width() * bands * element;
        let mut output = vec![0x39; row_stride * image.height()];
        let mut destination = unsafe {
            NativeRasterMut::from_raw(
                output.as_mut_ptr(),
                output.len(),
                image.width(),
                image.height(),
                bands,
                row_stride,
                bands * element,
                element,
                sample_type,
            )
            .unwrap()
        };
        let window = Window::new(0, 0, image.width(), image.height()).unwrap();
        let plan = dataset
            .plan_read_native_into(0, window, &destination)
            .unwrap();
        assert!(!plan.is_executable(), "{name}");
        let error = dataset
            .read_native_host(0, window, &mut destination)
            .unwrap_err();
        assert!(error.to_string().contains("compression"), "{name}: {error}");
        assert!(output.iter().all(|byte| *byte == 0x39));
    }
}
