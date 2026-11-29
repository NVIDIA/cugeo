// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_raster::io::{ReadBatchCompletion, ReadPolicy, ReadSampling};
use cugeo_raster::{
    Dataset, Interpolation, NativeRasterMut, NativeSampleType, RasterExtent, ReadGeometryRequest,
};

#[test]
fn scalar_native_reads_match_generated_warp_and_rational_pixels() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/read_sampling");
    let mut compared = 0;
    for case in CASES {
        let shape = case.output;
        let geometry = ReadGeometryRequest {
            window: case.window,
            image: RasterExtent::new(case.image[1], case.image[0]).unwrap(),
            output_shape: if case.default_shape {
                None
            } else {
                Some(shape)
            },
            boundless: case.boundless,
            fill_value: case.fill,
        };
        let method = case.method;
        if shape.contains(&0) {
            let plan = ReadSampling::new(geometry, method).unwrap();
            assert_eq!(plan.geometry.output_shape, shape);
            assert!(plan.source.is_none());
            continue;
        }
        let dtype = case.dtype;
        compared += 1;
        let bands = case.bands;
        let bytes = shape[0] * shape[1] * bands * dtype.size();
        let mut backing = vec![0xa5a5_a5a5_a5a5_a5a5u64; bytes.div_ceil(8) + 1];
        let mut destination = unsafe {
            NativeRasterMut::from_raw(
                backing.as_mut_ptr().cast(),
                backing.len() * 8,
                shape[1],
                shape[0],
                bands,
                shape[1] * bands * dtype.size(),
                bands * dtype.size(),
                dtype.size(),
                dtype,
            )
            .unwrap()
        };
        let source = Dataset::open(root.join(case.source_file)).unwrap();
        let receipt = source
            .read_window_into(
                0,
                geometry,
                method,
                None,
                &mut destination,
                ReadPolicy::default(),
                None,
            )
            .unwrap();
        assert_eq!(receipt.completion, ReadBatchCompletion::Complete);
        let storage =
            unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), backing.len() * 8) };
        for r in 0..shape[0] {
            for c in 0..shape[1] {
                for b in 0..bands {
                    let expected = case.expected[(r * shape[1] + c) * bands + b];
                    let offset = ((r * shape[1] + c) * bands + b) * dtype.size();
                    let sample = &storage[offset..offset + dtype.size()];
                    let actual = match dtype {
                        NativeSampleType::U8 => sample[0] as f64,
                        NativeSampleType::U16 => {
                            u16::from_ne_bytes(sample.try_into().unwrap()) as f64
                        }
                        NativeSampleType::I16 => {
                            i16::from_ne_bytes(sample.try_into().unwrap()) as f64
                        }
                        NativeSampleType::I32 => {
                            i32::from_ne_bytes(sample.try_into().unwrap()) as f64
                        }
                        NativeSampleType::F32 => {
                            f32::from_ne_bytes(sample.try_into().unwrap()) as f64
                        }
                        NativeSampleType::F64 => f64::from_ne_bytes(sample.try_into().unwrap()),
                    };
                    assert!(
                        (expected.is_nan() && actual.is_nan())
                            || (actual - expected).abs() <= case.atol,
                        "{} pixel ({r},{c},{b}): actual={actual}, expected={expected}",
                        case.name
                    );
                }
            }
        }
        assert!(storage[bytes..].iter().all(|v| *v == 0xa5));
    }
    assert!(compared != 0);
}

struct Case {
    name: &'static str,
    source_file: &'static str,
    window: [f64; 4],
    image: [usize; 2],
    output: [usize; 2],
    default_shape: bool,
    dtype: NativeSampleType,
    bands: usize,
    method: Interpolation,
    boundless: bool,
    fill: Option<f64>,
    expected: &'static [f64],
    atol: f64,
}
include!("../data/read_sampling/native.rs");

#[test]
fn every_native_storage_pair_matches_independent_model() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/read_conversion");
    let mut compared = 0;
    for case in CONVERSION_CASES {
        let [bands, height, width] = case.shape;
        let element = case.dtype.size();
        let mut backing = vec![0xa5a5_a5a5_a5a5_a5a5_u64; case.expected.len().div_ceil(8) + 1];
        let mut destination = unsafe {
            NativeRasterMut::from_raw(
                backing.as_mut_ptr().cast(),
                backing.len() * 8,
                width,
                height,
                bands,
                width * element,
                element,
                width * height * element,
                case.dtype,
            )
            .unwrap()
        };
        let source = Dataset::open(root.join(case.source)).unwrap();
        let receipt = source
            .read_window_into(
                0,
                ReadGeometryRequest {
                    window: [0.0, 0.0, width as f64, height as f64],
                    image: RasterExtent::new(width, height).unwrap(),
                    output_shape: None,
                    boundless: false,
                    fill_value: None,
                },
                Interpolation::Nearest,
                None,
                &mut destination,
                ReadPolicy::default(),
                None,
            )
            .unwrap();
        assert_eq!(receipt.completion, ReadBatchCompletion::Complete);
        assert_eq!(receipt.output_bytes, case.expected.len());
        assert!(!receipt.sampling_executed);
        let actual =
            unsafe { std::slice::from_raw_parts(backing.as_ptr().cast::<u8>(), backing.len() * 8) };
        for (actual, expected) in actual[..case.expected.len()]
            .chunks_exact(element)
            .zip(case.expected.chunks_exact(element))
        {
            let nan_pair = match case.dtype {
                NativeSampleType::F32 => {
                    f32::from_ne_bytes(actual.try_into().unwrap()).is_nan()
                        && f32::from_le_bytes(expected.try_into().unwrap()).is_nan()
                }
                NativeSampleType::F64 => {
                    f64::from_ne_bytes(actual.try_into().unwrap()).is_nan()
                        && f64::from_le_bytes(expected.try_into().unwrap()).is_nan()
                }
                _ => false,
            };
            assert!(
                nan_pair || actual == expected,
                "{} -> {:?}: {actual:?} != {expected:?}",
                case.source,
                case.dtype
            );
            compared += 1;
        }
        assert!(actual[case.expected.len()..].iter().all(|v| *v == 0xa5));
    }
    assert!(compared > 0);
}

struct ConversionCase {
    source: &'static str,
    dtype: NativeSampleType,
    shape: [usize; 3],
    expected: &'static [u8],
}
include!("../data/read_conversion/native.rs");

#[test]
fn cancelled_bounded_fill_reports_mask_storage_without_writing_output() {
    let source = Dataset::open(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/read_conversion/fill_uint16.tif"),
    )
    .unwrap();
    let mut output = [17_u8; 16];
    let mut destination = unsafe {
        NativeRasterMut::from_raw(
            output.as_mut_ptr(),
            output.len(),
            4,
            2,
            2,
            4,
            1,
            8,
            NativeSampleType::U8,
        )
        .unwrap()
    };
    let cancellation = cugeo_raster::io::ReadCancellation::new();
    cancellation.cancel();
    let receipt = source
        .read_window_into(
            0,
            ReadGeometryRequest {
                window: [0.0, 0.0, 4.0, 2.0],
                image: RasterExtent::new(4, 2).unwrap(),
                output_shape: None,
                boundless: false,
                fill_value: Some(300.0),
            },
            Interpolation::Nearest,
            None,
            &mut destination,
            ReadPolicy::default(),
            Some(&cancellation),
        )
        .unwrap();
    assert_eq!(receipt.completion, ReadBatchCompletion::Cancelled);
    assert_eq!(receipt.output_bytes, output.len());
    // The array contract charges independently resolved mask intermediates.
    assert!(receipt.staging_bytes >= output.len());
    assert_eq!(output, [17; 16]);
}
