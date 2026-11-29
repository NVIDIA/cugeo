// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::rpc::identity_rpc;
use crate::source_pixel_map::Case;
use cugeo_raster::{
    DataType, Interpolation, OrthorectifyGrid, OrthorectifyOptions, OrthorectifyPixelStatus,
    OrthorectifyPlan, Raster, RasterMut, SensorModelHandle, TerrainDataType, TerrainGrid,
    TerrainOptions, TerrainPlan, TerrainView, WarpOptions,
};
use std::sync::Arc;

pub fn plan(case: &Case, index: usize) -> Arc<OrthorectifyPlan> {
    let x = f64::from_bits(case.x[index]) - case.origin.0 as f64;
    let y = f64::from_bits(case.y[index]) - case.origin.1 as f64;
    let transform = [x - 0.5, 1., 0., y - 0.5, 0., 1.];
    Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(identity_rpc())),
            Arc::new(
                TerrainPlan::raster(
                    TerrainGrid::new(1, 1, transform, "EPSG:4326").unwrap(),
                    TerrainOptions {
                        interpolation: Interpolation::Nearest,
                        dtype: TerrainDataType::F64,
                        ..TerrainOptions::default()
                    },
                )
                .unwrap(),
            ),
            OrthorectifyOptions::new(
                case.width,
                case.height,
                case.bands,
                dtype(case),
                OrthorectifyGrid::new(1, 1, transform, "EPSG:4326").unwrap(),
                WarpOptions {
                    nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                    invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                    interpolation: if case.bilinear {
                        Interpolation::Bilinear
                    } else {
                        Interpolation::Nearest
                    },
                    source_nodata: case.nodata,
                    output_fill: if case.dtype == 3 { -999. } else { 251. },
                },
            )
            .unwrap(),
        )
        .unwrap(),
    )
}

pub fn dtype(case: &Case) -> DataType {
    match case.dtype {
        1 => DataType::U8,
        2 => DataType::U16,
        _ => DataType::F32,
    }
}

pub fn storage(bytes: &[u8]) -> Vec<u32> {
    let mut words = vec![0u32; bytes.len().div_ceil(4)];
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast(), bytes.len());
    }
    words
}

pub fn check(case: &Case, index: usize, bytes: &[u8], status: u8, validity: u8) {
    assert_eq!(status, case.status[index], "{} query {index}", case.name);
    assert_eq!(
        validity,
        0xa4 | u8::from(status == 0),
        "{} query {index}",
        case.name
    );
    let item = dtype(case).size();
    for band in 0..case.bands {
        let offset = band * item;
        let actual = match case.dtype {
            1 => bytes[offset] as f64,
            2 => u16::from_ne_bytes(bytes[offset..offset + 2].try_into().unwrap()) as f64,
            _ => f32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap()) as f64,
        };
        let expected = f64::from_bits(case.pixels[index * case.bands + band]);
        assert!(
            (actual - expected).abs() <= f64::from_bits(case.bounds[index]),
            "{} query {index} band {band}: {actual} != {expected}",
            case.name
        );
    }
}

pub fn check_host(case: &Case, index: usize) -> Vec<u8> {
    let plan = plan(case, index);
    let source = storage(case.source);
    let item = dtype(case).size();
    let extent = case.bands * item;
    let mut output = vec![0u32; extent.div_ceil(4)];
    let mut status = [OrthorectifyPixelStatus::SensorFailure];
    let mut validity = [0xa5u8];
    let heights = [0f64];
    unsafe {
        plan.orthorectify_host(
            Raster::from_raw(
                source.as_ptr().cast(),
                case.source.len(),
                case.width,
                case.height,
                case.bands,
                case.width * case.bands * item,
                case.bands * item,
                item,
                dtype(case),
            )
            .unwrap(),
            TerrainView::from_raw(
                heights.as_ptr().cast(),
                8,
                1,
                1,
                8,
                8,
                TerrainDataType::F64,
                None,
            )
            .unwrap(),
            RasterMut::from_raw(
                output.as_mut_ptr().cast(),
                extent,
                1,
                1,
                case.bands,
                extent,
                extent,
                item,
                dtype(case),
            )
            .unwrap(),
            Some(case.mask),
            Some(&mut validity),
            &mut status,
        )
        .unwrap();
    }
    let bytes = unsafe { std::slice::from_raw_parts(output.as_ptr().cast::<u8>(), extent) };
    check(case, index, bytes, status[0] as u8, validity[0]);
    bytes.to_vec()
}
