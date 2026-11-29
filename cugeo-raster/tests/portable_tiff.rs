// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::io::{
    BackendPolicy, Compression, Dataset, IoStrategy, NativeRasterMut, NativeSampleType,
    ReadBatchCompletion, ReadDestinationSpec, ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult,
    ReadStatus, Window,
};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const WIDTH: usize = 19;
const HEIGHT: usize = 17;
const BANDS: usize = 3;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/portable_tiff")
        .join(name)
}

struct TemporaryTiff(PathBuf);

impl TemporaryTiff {
    fn write(label: &str, bytes: &[u8]) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cugeo-raster-portable-tiff-{label}-{}-{nonce}.tif",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for TemporaryTiff {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn entry(tag: u16, field_type: u16, count: u32, value: [u8; 4]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    bytes.extend(tag.to_le_bytes());
    bytes.extend(field_type.to_le_bytes());
    bytes.extend(count.to_le_bytes());
    bytes.extend(value);
    bytes
}

fn short(tag: u16, value: u16) -> Vec<u8> {
    let mut inline = [0; 4];
    inline[..2].copy_from_slice(&value.to_le_bytes());
    entry(tag, 3, 1, inline)
}

fn long(tag: u16, value: u32) -> Vec<u8> {
    entry(tag, 4, 1, value.to_le_bytes())
}

fn long_array(tag: u16, count: u32, offset: usize) -> Vec<u8> {
    entry(tag, 4, count, (offset as u32).to_le_bytes())
}

fn deflate_scalar_strip(
    sample_type: NativeSampleType,
    bits: u16,
    sample_format: u16,
    values: &[u64],
    big_endian: bool,
    compression: u16,
) -> (Vec<u8>, Vec<u8>) {
    fn push_u16(bytes: &mut Vec<u8>, value: u16, big_endian: bool) {
        bytes.extend(if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        });
    }
    fn push_u32(bytes: &mut Vec<u8>, value: u32, big_endian: bool) {
        bytes.extend(if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        });
    }
    fn scalar_entry(tag: u16, field_type: u16, value: u32, big_endian: bool) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(12);
        push_u16(&mut bytes, tag, big_endian);
        push_u16(&mut bytes, field_type, big_endian);
        push_u32(&mut bytes, 1, big_endian);
        if field_type == 3 {
            push_u16(&mut bytes, value as u16, big_endian);
            push_u16(&mut bytes, 0, big_endian);
        } else {
            push_u32(&mut bytes, value, big_endian);
        }
        bytes
    }

    let element = sample_type.size();
    let mut stored = Vec::with_capacity(values.len() * element);
    let mut oracle = Vec::with_capacity(values.len() * element);
    for value in values {
        let file_bytes = if big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        if big_endian {
            stored.extend_from_slice(&file_bytes[8 - element..]);
        } else {
            stored.extend_from_slice(&file_bytes[..element]);
        }
        match element {
            1 => oracle.push(*value as u8),
            2 => oracle.extend_from_slice(&(*value as u16).to_ne_bytes()),
            4 => oracle.extend_from_slice(&(*value as u32).to_ne_bytes()),
            8 => oracle.extend_from_slice(&value.to_ne_bytes()),
            _ => unreachable!(),
        }
    }
    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&stored, 6);
    let entry_count = 11u16;
    let data_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let mut bytes = Vec::new();
    bytes.extend(if big_endian { b"MM" } else { b"II" });
    push_u16(&mut bytes, 42, big_endian);
    push_u32(&mut bytes, 8, big_endian);
    push_u16(&mut bytes, entry_count, big_endian);
    for entry in [
        scalar_entry(256, 4, 3, big_endian),
        scalar_entry(257, 4, 2, big_endian),
        scalar_entry(258, 3, u32::from(bits), big_endian),
        scalar_entry(259, 3, u32::from(compression), big_endian),
        scalar_entry(262, 3, 1, big_endian),
        scalar_entry(273, 4, data_offset as u32, big_endian),
        scalar_entry(277, 3, 1, big_endian),
        scalar_entry(278, 4, 2, big_endian),
        scalar_entry(279, 4, compressed.len() as u32, big_endian),
        scalar_entry(284, 3, 1, big_endian),
        scalar_entry(339, 3, u32::from(sample_format), big_endian),
    ] {
        bytes.extend(entry);
    }
    push_u32(&mut bytes, 0, big_endian);
    bytes.extend(compressed);
    (bytes, oracle)
}

fn predictor_u16_plane(values: &[u16], width: usize) -> Vec<u8> {
    let mut encoded = Vec::with_capacity(values.len() * 2);
    for row in values.chunks_exact(width) {
        for (column, value) in row.iter().copied().enumerate() {
            let difference = if column == 0 {
                value
            } else {
                value.wrapping_sub(row[column - 1])
            };
            encoded.extend(difference.to_le_bytes());
        }
    }
    encoded
}

fn deflate_planar_separate_u16() -> (Vec<u8>, Vec<u8>) {
    let width = 3usize;
    let height = 2usize;
    let planes = [
        vec![1u16, 2, 3, 4, 5, 6],
        vec![101u16, 102, 103, 104, 105, 106],
        vec![201u16, 202, 203, 204, 205, 206],
    ];
    let compressed = planes
        .iter()
        .map(|plane| {
            miniz_oxide::deflate::compress_to_vec_zlib(&predictor_u16_plane(plane, width), 6)
        })
        .collect::<Vec<_>>();
    let entry_count = 11usize;
    let ifd_end = 8 + 2 + entry_count * 12 + 4;
    let bits_offset = ifd_end;
    let offsets_offset = bits_offset + 6;
    let counts_offset = offsets_offset + 12;
    let data_offset = counts_offset + 12;
    let mut chunk_offsets = Vec::new();
    let mut cursor = data_offset;
    for chunk in &compressed {
        chunk_offsets.push(cursor as u32);
        cursor += chunk.len();
    }
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend((entry_count as u16).to_le_bytes());
    for value in [
        long(256, width as u32),
        long(257, height as u32),
        entry(258, 3, 3, (bits_offset as u32).to_le_bytes()),
        short(259, 8),
        short(262, 2),
        long_array(273, 3, offsets_offset),
        short(277, 3),
        long(278, height as u32),
        long_array(279, 3, counts_offset),
        short(284, 2),
        short(317, 2),
    ] {
        bytes.extend(value);
    }
    bytes.extend(0u32.to_le_bytes());
    for _ in 0..3 {
        bytes.extend(16u16.to_le_bytes());
    }
    for offset in chunk_offsets {
        bytes.extend(offset.to_le_bytes());
    }
    for chunk in &compressed {
        bytes.extend((chunk.len() as u32).to_le_bytes());
    }
    for chunk in compressed {
        bytes.extend(chunk);
    }
    let mut oracle = Vec::new();
    for pixel in 0..width * height {
        for plane in &planes {
            oracle.extend(plane[pixel].to_le_bytes());
        }
    }
    (bytes, oracle)
}

fn deflate_base_and_overview_u8() -> Vec<u8> {
    fn image_ifd(
        width: u32,
        height: u32,
        reduced: bool,
        data_offset: usize,
        byte_count: usize,
        next_ifd: usize,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend(11u16.to_le_bytes());
        for value in [
            long(254, u32::from(reduced)),
            long(256, width),
            long(257, height),
            short(258, 8),
            short(259, 8),
            short(262, 1),
            long(273, data_offset as u32),
            short(277, 1),
            long(278, height),
            long(279, byte_count as u32),
            short(284, 1),
        ] {
            bytes.extend(value);
        }
        bytes.extend((next_ifd as u32).to_le_bytes());
        bytes
    }
    let base = miniz_oxide::deflate::compress_to_vec_zlib(&(0u8..16).collect::<Vec<_>>(), 6);
    let overview_pixels = [40u8, 41, 42, 43];
    let overview = miniz_oxide::deflate::compress_to_vec_zlib(&overview_pixels, 6);
    let ifd_size = 2 + 11 * 12 + 4;
    let overview_ifd = 8 + ifd_size;
    let data_offset = overview_ifd + ifd_size;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(image_ifd(
        4,
        4,
        false,
        data_offset,
        base.len(),
        overview_ifd,
    ));
    bytes.extend(image_ifd(
        2,
        2,
        true,
        data_offset + base.len(),
        overview.len(),
        0,
    ));
    bytes.extend(base);
    bytes.extend(overview);
    bytes
}

fn read_pitched(path: &Path, window: Window) -> (Vec<u8>, usize) {
    let dataset = Dataset::open(path).unwrap();
    let row_stride = window.width() * BANDS * 2 + 12;
    let extent = (window.height() - 1) * row_stride + window.width() * BANDS * 2;
    let mut output = vec![0xa5; extent + 17];
    let mut view = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            extent,
            window.width(),
            window.height(),
            BANDS,
            row_stride,
            BANDS * 2,
            2,
            NativeSampleType::U16,
        )
        .unwrap()
    };
    let plan = dataset.plan_read_native_into(0, window, &view).unwrap();
    assert!(plan.is_executable());
    assert_eq!(plan.io_strategy(), IoStrategy::BoundedChunkStaging);
    assert!(matches!(
        plan.compression(),
        Compression::Lzw | Compression::Deflate
    ));
    assert!(plan.temporary_bytes() > 0);
    assert!(plan.working_memory_high_water_bytes() >= plan.temporary_bytes());
    dataset.read_native_host(0, window, &mut view).unwrap();
    assert!(output[extent..].iter().all(|byte| *byte == 0xa5));
    (output, row_stride)
}

fn extract_oracle(oracle: &[u8], window: Window) -> Vec<u8> {
    let mut expected = Vec::with_capacity(window.width() * window.height() * BANDS * 2);
    for row in window.y()..window.y() + window.height() {
        let start = (row * WIDTH + window.x()) * BANDS * 2;
        expected.extend_from_slice(&oracle[start..start + window.width() * BANDS * 2]);
    }
    expected
}

fn extract_pitched(output: &[u8], row_stride: usize, window: Window) -> Vec<u8> {
    let row_bytes = window.width() * BANDS * 2;
    let mut packed = Vec::with_capacity(row_bytes * window.height());
    for row in 0..window.height() {
        packed.extend_from_slice(&output[row * row_stride..row * row_stride + row_bytes]);
        if row + 1 != window.height() {
            assert!(output[row * row_stride + row_bytes..(row + 1) * row_stride]
                .iter()
                .all(|byte| *byte == 0xa5));
        }
    }
    packed
}

fn batch_destination(window: Window, row_stride: usize) -> ReadDestinationSpec {
    let extent = (window.height() - 1) * row_stride + window.width() * BANDS * 2;
    ReadDestinationSpec::new(
        window.width(),
        window.height(),
        BANDS,
        NativeSampleType::U16,
        row_stride,
        BANDS * 2,
        2,
        extent,
    )
    .unwrap()
}

#[test]
fn frozen_lzw_deflate_strip_tile_endian_predictor_matrix_is_exact() {
    let oracle = std::fs::read(fixture("oracle_u16_c3.bip")).unwrap();
    let fixtures = [
        "lzw_strip_little_p1.tif",
        "lzw_strip_big_p2.tif",
        "lzw_tile_little_p2.tif",
        "lzw_tile_big_p1.tif",
        "deflate_strip_little_p1.tif",
        "deflate_strip_big_p2.tif",
        "deflate_tile_little_p2.tif",
        "deflate_tile_big_p1.tif",
    ];
    for name in fixtures {
        let path = fixture(name);
        for window in [
            Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
            Window::new(13, 11, 6, 6).unwrap(),
            Window::new(7, 5, 9, 8).unwrap(),
        ] {
            let (output, row_stride) = read_pitched(&path, window);
            assert_eq!(
                extract_pitched(&output, row_stride, window),
                extract_oracle(&oracle, window),
                "fixture {name}, window {:?}",
                window.as_array()
            );
        }
    }
}

#[test]
fn deflate_predictor_one_preserves_every_native_scalar_bit_pattern_in_both_byte_orders() {
    let cases = [
        (NativeSampleType::U8, 8, 1, [0, 1, 0x7f, 0xff, 0x11, 0xc8]),
        (
            NativeSampleType::U16,
            16,
            1,
            [0, 1, 0x8000, 0xffff, 0x1234, 0xabcd],
        ),
        (
            NativeSampleType::I16,
            16,
            2,
            [0, 1, 0x8000, 0xffff, 0x1234, 0xabcd],
        ),
        (
            NativeSampleType::I32,
            32,
            2,
            [0, 1, 0x8000_0000, 0xffff_ffff, 0x1234_5678, 0xdead_beef],
        ),
        (
            NativeSampleType::F32,
            32,
            3,
            [
                0,
                0x8000_0000,
                0x3f80_0000,
                0x7fc0_1234,
                0x7f80_0000,
                0xbf00_0000,
            ],
        ),
        (
            NativeSampleType::F64,
            64,
            3,
            [
                0,
                0x8000_0000_0000_0000,
                0x3ff0_0000_0000_0000,
                0x7ff8_0000_0000_1234,
                0x7ff0_0000_0000_0000,
                0xbfe0_0000_0000_0000,
            ],
        ),
    ];
    for (sample_type, bits, sample_format, values) in cases {
        for big_endian in [false, true] {
            let (bytes, oracle) =
                deflate_scalar_strip(sample_type, bits, sample_format, &values, big_endian, 8);
            let fixture = TemporaryTiff::write("scalar-matrix", &bytes);
            let dataset = Dataset::open(&fixture.0).unwrap();
            let mut output = vec![0xa5; oracle.len()];
            let mut view = unsafe {
                NativeRasterMut::from_raw(
                    output.as_mut_ptr(),
                    output.len(),
                    3,
                    2,
                    1,
                    3 * sample_type.size(),
                    sample_type.size(),
                    sample_type.size(),
                    sample_type,
                )
                .unwrap()
            };
            dataset
                .read_native_host(0, Window::new(0, 0, 3, 2).unwrap(), &mut view)
                .unwrap();
            assert_eq!(output, oracle, "{sample_type:?}, big_endian={big_endian}");
        }
    }

    let values = [0, 1, 2, 3, 4, 5];
    let (bytes, oracle) = deflate_scalar_strip(NativeSampleType::U8, 8, 1, &values, false, 32946);
    let fixture = TemporaryTiff::write("adobe-deflate", &bytes);
    let dataset = Dataset::open(&fixture.0).unwrap();
    let mut output = [0xa5; 6];
    let mut view = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            output.len(),
            3,
            2,
            1,
            3,
            1,
            1,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    dataset
        .read_native_host(0, Window::new(0, 0, 3, 2).unwrap(), &mut view)
        .unwrap();
    assert_eq!(output.as_slice(), oracle);
}

#[test]
fn corrupt_streams_return_failure_instead_of_false_completion() {
    for name in [
        "lzw_tile_little_p2_corrupt.tif",
        "deflate_tile_little_p2_corrupt.tif",
    ] {
        let dataset = Dataset::open(fixture(name)).unwrap();
        let row_stride = WIDTH * BANDS * 2;
        let mut output = vec![0xa5; row_stride * HEIGHT];
        let mut view = unsafe {
            NativeRasterMut::from_raw(
                output.as_mut_ptr(),
                output.len(),
                WIDTH,
                HEIGHT,
                BANDS,
                row_stride,
                BANDS * 2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        };
        let plan = dataset
            .plan_read_native_into(0, Window::new(0, 0, WIDTH, HEIGHT).unwrap(), &view)
            .unwrap();
        assert!(plan.is_executable());
        let error = dataset
            .read_native_host(0, Window::new(0, 0, WIDTH, HEIGHT).unwrap(), &mut view)
            .unwrap_err();
        assert!(
            error.to_string().contains("chunk 1 failed"),
            "{name}: {error}"
        );
    }
}

#[test]
fn insufficient_destination_is_rejected_before_codec_execution() {
    let dataset = Dataset::open(fixture("deflate_strip_big_p2.tif")).unwrap();
    let destination_width = WIDTH - 1;
    let mut output = vec![0xa5; destination_width * HEIGHT * BANDS * 2];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            output.len(),
            destination_width,
            HEIGHT,
            BANDS,
            destination_width * BANDS * 2,
            BANDS * 2,
            2,
            NativeSampleType::U16,
        )
    }
    .unwrap();
    let error = dataset
        .read_native_host(
            0,
            Window::new(0, 0, WIDTH, HEIGHT).unwrap(),
            &mut destination,
        )
        .unwrap_err();
    assert!(error.to_string().contains("destination shape"));
    assert!(output.iter().all(|byte| *byte == 0xa5));
}

#[test]
fn compressed_read_many_decodes_once_and_commits_an_atomic_subbatch() {
    let dataset = Dataset::open(fixture("lzw_tile_big_p1.tif")).unwrap();
    let oracle = std::fs::read(fixture("oracle_u16_c3.bip")).unwrap();
    let windows = [
        Window::new(3, 4, 9, 7).unwrap(),
        Window::new(14, 12, 5, 5).unwrap(),
    ];
    let strides = [
        windows[0].width() * BANDS * 2 + 10,
        windows[1].width() * BANDS * 2,
    ];
    let schemas = [
        batch_destination(windows[0], strides[0]),
        batch_destination(windows[1], strides[1]),
    ];
    let specs = [
        ReadRequestSpec::new(11, 0, windows[0], schemas[0]),
        ReadRequestSpec::new(12, 0, windows[1], schemas[1]),
    ];
    let plan = dataset
        .plan_reads(
            &specs,
            ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1)
                .unwrap(),
        )
        .unwrap();
    assert!(plan.memory_info().codec_scratch_bytes() > 0);
    let mut outputs = [
        vec![0xa5; schemas[0].required_extent_bytes()],
        vec![0xa5; schemas[1].required_extent_bytes()],
    ];
    let mut results = [ReadResult::default(), ReadResult::default()];
    let receipt = {
        let mut requests = [
            ReadRequest::new(11, 0, windows[0], unsafe {
                NativeRasterMut::from_raw(
                    outputs[0].as_mut_ptr(),
                    outputs[0].len(),
                    windows[0].width(),
                    windows[0].height(),
                    BANDS,
                    strides[0],
                    BANDS * 2,
                    2,
                    NativeSampleType::U16,
                )
                .unwrap()
            }),
            ReadRequest::new(12, 0, windows[1], unsafe {
                NativeRasterMut::from_raw(
                    outputs[1].as_mut_ptr(),
                    outputs[1].len(),
                    windows[1].width(),
                    windows[1].height(),
                    BANDS,
                    strides[1],
                    BANDS * 2,
                    2,
                    NativeSampleType::U16,
                )
                .unwrap()
            }),
        ];
        dataset
            .read_many_into(&plan, &mut requests, &mut results, None)
            .unwrap()
    };
    assert_eq!(receipt.completion(), ReadBatchCompletion::Complete);
    assert_eq!(
        receipt.codec_scratch_bytes(),
        plan.memory_info().codec_scratch_bytes()
    );
    assert!(results
        .iter()
        .all(|result| result.status() == ReadStatus::Completed));
    for index in 0..2 {
        assert_eq!(
            extract_pitched(&outputs[index], strides[index], windows[index]),
            extract_oracle(&oracle, windows[index])
        );
    }

    let corrupt = Dataset::open(fixture("lzw_tile_little_p2_corrupt.tif")).unwrap();
    let full = Window::new(0, 0, WIDTH, HEIGHT).unwrap();
    let row_stride = WIDTH * BANDS * 2;
    let schema = batch_destination(full, row_stride);
    let corrupt_plan = corrupt
        .plan_reads(
            &[ReadRequestSpec::new(99, 0, full, schema)],
            ReadPolicy::default(),
        )
        .unwrap();
    let mut sentinel = vec![0x6b; schema.required_extent_bytes()];
    let mut corrupt_results = [ReadResult::default()];
    let failed = {
        let mut requests = [ReadRequest::new(99, 0, full, unsafe {
            NativeRasterMut::from_raw(
                sentinel.as_mut_ptr(),
                sentinel.len(),
                WIDTH,
                HEIGHT,
                BANDS,
                row_stride,
                BANDS * 2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        })];
        corrupt
            .read_many_into(&corrupt_plan, &mut requests, &mut corrupt_results, None)
            .unwrap()
    };
    assert_eq!(failed.completion(), ReadBatchCompletion::Failed);
    assert_eq!(corrupt_results[0].status(), ReadStatus::Failed);
    assert!(sentinel.iter().all(|byte| *byte == 0x6b));
}

#[test]
fn compressed_request_metrics_charge_full_chunks_before_deduplication() {
    let dataset = Dataset::open(fixture("lzw_tile_big_p1.tif")).unwrap();
    let oracle = std::fs::read(fixture("oracle_u16_c3.bip")).unwrap();
    let schema = batch_destination(Window::new(0, 0, 1, 1).unwrap(), BANDS * 2);
    let policy =
        ReadPolicy::with_max_workers(BackendPolicy::NativeTiff, 64 * 1024 * 1024, true, 1).unwrap();

    let first_window = Window::new(0, 0, 1, 1).unwrap();
    let single_spec = [ReadRequestSpec::new(201, 0, first_window, schema)];
    let single_plan = dataset.plan_reads(&single_spec, policy).unwrap();
    assert_eq!(single_plan.requested_bytes(), BANDS * 2);
    assert_eq!(single_plan.unique_blocks(), 1);
    assert_eq!(single_plan.decoded_bytes(), 16 * 16 * BANDS * 2);
    assert!(single_plan.stored_bytes() > (BANDS * 2) as u64);
    let mut single_output = [0xa5; BANDS * 2];
    let mut single_result = [ReadResult::default()];
    let single_receipt = {
        let mut requests = [ReadRequest::new(201, 0, first_window, unsafe {
            NativeRasterMut::from_raw(
                single_output.as_mut_ptr(),
                single_output.len(),
                1,
                1,
                BANDS,
                BANDS * 2,
                BANDS * 2,
                2,
                NativeSampleType::U16,
            )
            .unwrap()
        })];
        dataset
            .read_many_into(&single_plan, &mut requests, &mut single_result, None)
            .unwrap()
    };
    assert_eq!(single_result[0].stored_bytes(), single_plan.stored_bytes());
    assert_eq!(
        single_result[0].decoded_bytes(),
        single_plan.decoded_bytes()
    );
    assert_eq!(single_receipt.stored_bytes(), single_plan.stored_bytes());
    assert_eq!(single_receipt.decoded_bytes(), single_plan.decoded_bytes());
    assert_eq!(single_output.as_slice(), &oracle[..BANDS * 2]);

    let second_window = Window::new(1, 1, 1, 1).unwrap();
    let overlap_specs = [
        ReadRequestSpec::new(202, 0, first_window, schema),
        ReadRequestSpec::new(203, 0, second_window, schema),
    ];
    let overlap_plan = dataset.plan_reads(&overlap_specs, policy).unwrap();
    assert_eq!(overlap_plan.unique_blocks(), 1);
    assert_eq!(overlap_plan.duplicate_blocks(), 1);
    assert_eq!(overlap_plan.stored_bytes(), single_plan.stored_bytes());
    assert_eq!(overlap_plan.decoded_bytes(), single_plan.decoded_bytes());
    let mut outputs = [[0xa5; BANDS * 2], [0xa5; BANDS * 2]];
    let mut results = [ReadResult::default(), ReadResult::default()];
    let receipt = {
        let mut requests = [
            ReadRequest::new(202, 0, first_window, unsafe {
                NativeRasterMut::from_raw(
                    outputs[0].as_mut_ptr(),
                    outputs[0].len(),
                    1,
                    1,
                    BANDS,
                    BANDS * 2,
                    BANDS * 2,
                    2,
                    NativeSampleType::U16,
                )
                .unwrap()
            }),
            ReadRequest::new(203, 0, second_window, unsafe {
                NativeRasterMut::from_raw(
                    outputs[1].as_mut_ptr(),
                    outputs[1].len(),
                    1,
                    1,
                    BANDS,
                    BANDS * 2,
                    BANDS * 2,
                    2,
                    NativeSampleType::U16,
                )
                .unwrap()
            }),
        ];
        dataset
            .read_many_into(&overlap_plan, &mut requests, &mut results, None)
            .unwrap()
    };
    for result in &results {
        assert_eq!(result.stored_bytes(), overlap_plan.stored_bytes());
        assert_eq!(result.decoded_bytes(), overlap_plan.decoded_bytes());
    }
    assert_eq!(receipt.stored_bytes(), overlap_plan.stored_bytes());
    assert_eq!(receipt.decoded_bytes(), overlap_plan.decoded_bytes());
    assert_eq!(
        results.iter().map(ReadResult::stored_bytes).sum::<u64>(),
        2 * receipt.stored_bytes()
    );
    assert_eq!(
        results.iter().map(ReadResult::decoded_bytes).sum::<usize>(),
        2 * receipt.decoded_bytes()
    );
    assert_eq!(outputs[0].as_slice(), &oracle[..BANDS * 2]);
    let second_offset = (WIDTH + 1) * BANDS * 2;
    assert_eq!(
        outputs[1].as_slice(),
        &oracle[second_offset..second_offset + BANDS * 2]
    );
}

#[test]
fn compressed_separate_planes_scatter_to_pitched_bip_without_band_reordering() {
    let (bytes, oracle) = deflate_planar_separate_u16();
    let fixture = TemporaryTiff::write("separate-planar", &bytes);
    let dataset = Dataset::open(&fixture.0).unwrap();
    let image = dataset.image_info(0).unwrap();
    assert_eq!(image.planar_configuration().name(), "separate");
    let window = Window::new(0, 0, 3, 2).unwrap();
    let row_stride = 3 * 3 * 2 + 8;
    let extent = row_stride + 3 * 3 * 2;
    let mut output = vec![0xa5; extent];
    let mut view = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            extent,
            3,
            2,
            3,
            row_stride,
            6,
            2,
            NativeSampleType::U16,
        )
        .unwrap()
    };
    let plan = dataset.plan_read_native_into(0, window, &view).unwrap();
    assert!(plan
        .conversions()
        .iter()
        .any(|conversion| conversion.name() == "layout"));
    assert!(plan
        .conversions()
        .iter()
        .any(|conversion| conversion.name() == "predictor"));
    assert!(!plan
        .conversions()
        .iter()
        .any(|conversion| matches!(conversion.name(), "color" | "radiometric")));
    dataset.read_native_host(0, window, &mut view).unwrap();
    assert_eq!(extract_pitched(&output, row_stride, window), oracle);
    assert!(output[18..row_stride].iter().all(|byte| *byte == 0xa5));
}

#[test]
fn compressed_overview_requires_and_honors_explicit_image_selection() {
    let fixture = TemporaryTiff::write("overview", &deflate_base_and_overview_u8());
    let dataset = Dataset::open(&fixture.0).unwrap();
    assert_eq!(dataset.info().overview_image_indices(), &[1]);
    assert_eq!(dataset.image_info(0).unwrap().role().name(), "base");
    assert_eq!(dataset.image_info(1).unwrap().role().name(), "overview");
    let window = Window::new(0, 0, 2, 2).unwrap();
    let mut base_output = [0xa5u8; 4];
    let mut base_view = unsafe {
        NativeRasterMut::from_raw(
            base_output.as_mut_ptr(),
            4,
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
    dataset.read_native_host(0, window, &mut base_view).unwrap();
    assert_eq!(base_output, [0, 1, 4, 5]);
    let mut output = [0xa5u8; 4];
    let mut view = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            4,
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
    let plan = dataset.plan_read_native_into(1, window, &view).unwrap();
    assert_eq!(plan.image_index(), 1);
    dataset.read_native_host(1, window, &mut view).unwrap();
    assert_eq!(output, [40, 41, 42, 43]);
}
