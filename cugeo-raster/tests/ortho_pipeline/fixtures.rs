// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::rpc::identity_rpc;
use crate::common::tiff_builder::{geotiff_strip, geotiff_strip_endian, TestEndian};
use cugeo_raster::{
    DataType, Interpolation, OrthorectifyGrid, OrthorectifyOptions, RasterMut, RpcModel,
    SensorModelHandle, TerrainDataType, TerrainGrid, TerrainOptions, TerrainPlan, TerrainUnit,
    TerrainVerticalReference, TileShape, WarpOptions,
};
use std::sync::Arc;

pub fn image_tiff(width: usize, height: usize) -> Vec<u8> {
    let pixels = (0..width * height)
        .map(|value| (value * 7 + 3) as u8)
        .collect::<Vec<_>>();
    geotiff_strip(width, height, 8, 1, &pixels)
}

pub fn image_u16_tiff(endian: TestEndian, values: &[u16]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(values.len() * 2);
    for value in values {
        pixels.extend(endian.u16(*value));
    }
    geotiff_strip_endian(endian, values.len(), 1, 16, 1, &pixels)
}

pub fn image_f32_tiff(endian: TestEndian, values: &[f32]) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(values.len() * 4);
    for value in values {
        pixels.extend(endian.u32(value.to_bits()));
    }
    geotiff_strip_endian(endian, values.len(), 1, 32, 3, &pixels)
}

pub fn dem_f32_tiff(width: usize, height: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width * height * 4);
    for value in 0..width * height {
        pixels.extend((value as f32).to_le_bytes());
    }
    geotiff_strip(width, height, 32, 3, &pixels)
}

pub fn row_strips(mut tiff: Vec<u8>, width: usize, height: usize, bytes: usize) -> Vec<u8> {
    assert!(height > 1);
    let entries = u16::from_le_bytes(tiff[8..10].try_into().unwrap()) as usize;
    let entry = |tag| {
        (0..entries)
            .map(|i| 10 + 12 * i)
            .find(|&i| u16::from_le_bytes(tiff[i..i + 2].try_into().unwrap()) == tag)
            .unwrap()
    };
    let offsets = entry(273);
    let counts = entry(279);
    let rows = entry(278);
    let data = u32::from_le_bytes(tiff[offsets + 8..offsets + 12].try_into().unwrap()) as usize;
    let offset_array = tiff.len();
    for row in 0..height {
        tiff.extend(((data + row * width * bytes) as u32).to_le_bytes());
    }
    let count_array = tiff.len();
    for _ in 0..height {
        tiff.extend(((width * bytes) as u32).to_le_bytes());
    }
    for (field, array) in [(offsets, offset_array), (counts, count_array)] {
        tiff[field + 4..field + 8].copy_from_slice(&(height as u32).to_le_bytes());
        tiff[field + 8..field + 12].copy_from_slice(&(array as u32).to_le_bytes());
    }
    tiff[rows + 8..rows + 12].copy_from_slice(&1u32.to_le_bytes());
    tiff
}

pub fn typed_dem_tiff(dtype: TerrainDataType, endian: TestEndian, values: &[i32]) -> Vec<u8> {
    let (bits, sample_format) = match dtype {
        TerrainDataType::I16 => (16, 2),
        TerrainDataType::I32 => (32, 2),
        TerrainDataType::F32 => (32, 3),
        TerrainDataType::F64 => (64, 3),
    };
    let mut pixels = Vec::with_capacity(values.len() * dtype.size());
    for value in values {
        match dtype {
            TerrainDataType::I16 => pixels.extend(endian.u16((*value as i16) as u16)),
            TerrainDataType::I32 => pixels.extend(endian.u32(*value as u32)),
            TerrainDataType::F32 => pixels.extend(endian.u32((*value as f32).to_bits())),
            TerrainDataType::F64 => pixels.extend(endian.f64(*value as f64)),
        }
    }
    geotiff_strip_endian(endian, values.len(), 1, bits, sample_format, &pixels)
}

pub fn ortho_plan(
    width: usize,
    height: usize,
    terrain_dtype: TerrainDataType,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    ortho_plan_with_image_dtype(width, height, terrain_dtype, DataType::U8)
}

pub fn ortho_plan_with_image_dtype(
    width: usize,
    height: usize,
    terrain_dtype: TerrainDataType,
    image_dtype: DataType,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    ortho_plan_with_image_layout(width, height, terrain_dtype, image_dtype, 1)
}

pub fn ortho_plan_with_image_layout(
    width: usize,
    height: usize,
    terrain_dtype: TerrainDataType,
    image_dtype: DataType,
    bands: usize,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    let grid = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let terrain = TerrainPlan::raster(
        TerrainGrid::new(width, height, grid, "EPSG:4326").unwrap(),
        TerrainOptions {
            interpolation: Interpolation::Nearest,
            dtype: terrain_dtype,
            scale: 1.0,
            offset: 0.0,
            nodata: None,
            units: TerrainUnit::Metre,
            vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
        },
    )
    .unwrap();
    let options = OrthorectifyOptions::new(
        width,
        height,
        bands,
        image_dtype,
        OrthorectifyGrid::new(width, height, grid, "EPSG:4326").unwrap(),
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    Arc::new(
        cugeo_raster::OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(identity_rpc())),
            Arc::new(terrain),
            options,
        )
        .unwrap(),
    )
}

pub fn wide_image_plan(
    image_width: usize,
    output_width: usize,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    spaced_image_plan(image_width, output_width, 30)
}

pub fn spaced_image_plan(
    image_width: usize,
    output_width: usize,
    spacing: usize,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    let grid = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let terrain = TerrainPlan::raster(
        TerrainGrid::new(output_width, 1, grid, "EPSG:4326").unwrap(),
        TerrainOptions {
            interpolation: Interpolation::Nearest,
            dtype: TerrainDataType::F32,
            ..TerrainOptions::default()
        },
    )
    .unwrap();
    let mut values = *identity_rpc().geotiff_tag();
    values[3] = 0.0;
    values[5] = 0.5;
    values[8] = spacing as f64;
    let sensor = SensorModelHandle::rpc(RpcModel::from_geotiff_tag(&values).unwrap());
    let options = OrthorectifyOptions::new(
        image_width,
        1,
        1,
        DataType::U8,
        OrthorectifyGrid::new(output_width, 1, grid, "EPSG:4326").unwrap(),
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    Arc::new(
        cugeo_raster::OrthorectifyPlan::new(Arc::new(sensor), Arc::new(terrain), options).unwrap(),
    )
}

pub fn height_sensitive_plan(
    image_width: usize,
    output_width: usize,
    terrain_dtype: TerrainDataType,
) -> Arc<cugeo_raster::OrthorectifyPlan> {
    let grid = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let terrain = TerrainPlan::raster(
        TerrainGrid::new(output_width, 1, grid, "EPSG:4326").unwrap(),
        TerrainOptions {
            interpolation: Interpolation::Nearest,
            dtype: terrain_dtype,
            scale: 0.5,
            offset: 2.0,
            nodata: None,
            units: TerrainUnit::Metre,
            vertical_reference: TerrainVerticalReference::Wgs84Ellipsoid,
        },
    )
    .unwrap();
    let mut values = *identity_rpc().geotiff_tag();
    values[55] = 1.0; // Add normalized height to the sample coordinate.
    let sensor = SensorModelHandle::rpc(RpcModel::from_geotiff_tag(&values).unwrap());
    let options = OrthorectifyOptions::new(
        image_width,
        1,
        1,
        DataType::U8,
        OrthorectifyGrid::new(output_width, 1, grid, "EPSG:4326").unwrap(),
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: None,
            output_fill: 255.0,
        },
    )
    .unwrap();
    Arc::new(
        cugeo_raster::OrthorectifyPlan::new(Arc::new(sensor), Arc::new(terrain), options).unwrap(),
    )
}

pub fn output_view(bytes: &mut [u8], width: usize, height: usize) -> RasterMut<'_> {
    unsafe {
        RasterMut::from_raw(
            bytes.as_mut_ptr(),
            bytes.len(),
            width,
            height,
            1,
            width,
            1,
            1,
            DataType::U8,
        )
        .unwrap()
    }
}

pub fn output_view_u16(values: &mut [u16]) -> RasterMut<'_> {
    unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr().cast(),
            std::mem::size_of_val(values),
            values.len(),
            1,
            1,
            values.len() * 2,
            2,
            2,
            DataType::U16,
        )
        .unwrap()
    }
}

pub fn output_view_f32(values: &mut [f32]) -> RasterMut<'_> {
    unsafe {
        RasterMut::from_raw(
            values.as_mut_ptr().cast(),
            std::mem::size_of_val(values),
            values.len(),
            1,
            1,
            values.len() * 4,
            4,
            4,
            DataType::F32,
        )
        .unwrap()
    }
}

pub fn shape(width: usize, height: usize) -> TileShape {
    TileShape::new(width, height).unwrap()
}
