// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! R1: independently compiled Rust SIMT affine nearest/bilinear kernels.

use cuda_core::simt::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, cuda_module, device, kernel, thread};
use cugeo_raster::{AffinePlan, DataType, Interpolation, PixelStatus, Raster, RasterMut, WarpOptions};

#[cuda_module]
mod kernels {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    #[device]
    pub fn sample_one(
        source: &[u16],
        validity: &[u8],
        source_width: usize,
        source_height: usize,
        bands: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        band: usize,
        x: f64,
        y: f64,
        has_nodata: bool,
        nodata: u16,
        fill: u16,
    ) -> (u16, u8) {
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
            return (fill, 1);
        }
        let column = libm::floor(x) as usize;
        let row = libm::floor(y) as usize;
        if column >= source_width || row >= source_height {
            return (fill, 1);
        }
        if !source_valid(
            source,
            validity,
            row,
            column,
            source_width,
            bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            has_nodata,
            nodata,
        ) {
            return (fill, 2);
        }
        let value = source
            [row * source_row_stride + column * source_pixel_stride + band * source_band_stride];
        (value, 0)
    }

    #[device]
    fn source_valid(
        source: &[u16],
        validity: &[u8],
        row: usize,
        column: usize,
        source_width: usize,
        bands: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        has_nodata: bool,
        nodata: u16,
    ) -> bool {
        let pixel = row * source_width + column;
        if validity[pixel / 8] & (1 << (pixel % 8)) == 0 {
            return false;
        }
        if has_nodata {
            let mut band = 0;
            while band < bands {
                if source[row * source_row_stride
                    + column * source_pixel_stride
                    + band * source_band_stride]
                    == nodata
                {
                    return false;
                }
                band += 1;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    #[device]
    pub fn sample_bilinear_one(
        source: &[u16],
        validity: &[u8],
        source_width: usize,
        source_height: usize,
        bands: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        band: usize,
        x: f64,
        y: f64,
        has_nodata: bool,
        nodata: u16,
        fill: u16,
    ) -> (u16, u8) {
        let index_x = x - 0.5;
        let index_y = y - 0.5;
        if !index_x.is_finite() || !index_y.is_finite() || index_x < 0.0 || index_y < 0.0 {
            return (fill, 1);
        }
        let x0 = libm::floor(index_x) as usize;
        let y0 = libm::floor(index_y) as usize;
        let wx = index_x - x0 as f64;
        let wy = index_y - y0 as f64;
        let x1 = if wx == 0.0 { x0 } else { x0 + 1 };
        let y1 = if wy == 0.0 { y0 } else { y0 + 1 };
        if x1 >= source_width || y1 >= source_height {
            return (fill, 1);
        }
        if !source_valid(
            source,
            validity,
            y0,
            x0,
            source_width,
            bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            has_nodata,
            nodata,
        ) || !source_valid(
            source,
            validity,
            y0,
            x1,
            source_width,
            bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            has_nodata,
            nodata,
        ) || !source_valid(
            source,
            validity,
            y1,
            x0,
            source_width,
            bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            has_nodata,
            nodata,
        ) || !source_valid(
            source,
            validity,
            y1,
            x1,
            source_width,
            bands,
            source_row_stride,
            source_pixel_stride,
            source_band_stride,
            has_nodata,
            nodata,
        ) {
            return (fill, 2);
        }
        let band_offset = band * source_band_stride;
        let top = source[y0 * source_row_stride + x0 * source_pixel_stride + band_offset] as f64
            * (1.0 - wx)
            + source[y0 * source_row_stride + x1 * source_pixel_stride + band_offset] as f64 * wx;
        let bottom = source[y1 * source_row_stride + x0 * source_pixel_stride + band_offset] as f64
            * (1.0 - wx)
            + source[y1 * source_row_stride + x1 * source_pixel_stride + band_offset] as f64 * wx;
        let value = top * (1.0 - wy) + bottom * wy;
        let rounded = libm::rint(value.clamp(0.0, 65535.0));
        (rounded as u16, 0)
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn affine_nearest_u16(
        source: &[u16],
        validity: &[u8],
        mut destination: DisjointSlice<u16>,
        mut status: DisjointSlice<u8>,
        source_width: usize,
        source_height: usize,
        destination_width: usize,
        destination_height: usize,
        bands: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        c: f64,
        a: f64,
        b: f64,
        f: f64,
        d: f64,
        e: f64,
        has_nodata: bool,
        nodata: u16,
        fill: u16,
    ) {
        let thread_index = thread::index_1d();
        let index = thread_index.get();
        if index >= destination_width * destination_height {
            return;
        }
        let row = index / destination_width;
        let column = index % destination_width;
        let x = column as f64 + 0.5;
        let y = row as f64 + 0.5;
        let source_x = c + a * x + b * y;
        let source_y = f + d * x + e * y;
        let mut sampled_status = 0;
        let mut band = 0;
        while band < bands {
            let sampled = sample_one(
                source,
                validity,
                source_width,
                source_height,
                bands,
                source_row_stride,
                source_pixel_stride,
                source_band_stride,
                band,
                source_x,
                source_y,
                has_nodata,
                nodata,
                fill,
            );
            // SAFETY: positive non-overlapping strides give one thread
            // exclusive ownership of every band address for its pixel.
            unsafe {
                *destination.get_unchecked_mut(
                    row * destination_row_stride
                        + column * destination_pixel_stride
                        + band * destination_band_stride,
                ) = sampled.0;
            }
            sampled_status = sampled.1;
            band += 1;
        }
        if let Some(output) = status.get_mut(thread::index_1d()) {
            *output = sampled_status;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[kernel]
    pub fn affine_bilinear_u16(
        source: &[u16],
        validity: &[u8],
        mut destination: DisjointSlice<u16>,
        mut status: DisjointSlice<u8>,
        source_width: usize,
        source_height: usize,
        destination_width: usize,
        destination_height: usize,
        bands: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        c: f64,
        a: f64,
        b: f64,
        f: f64,
        d: f64,
        e: f64,
        has_nodata: bool,
        nodata: u16,
        fill: u16,
    ) {
        let thread_index = thread::index_1d();
        let index = thread_index.get();
        if index >= destination_width * destination_height {
            return;
        }
        let row = index / destination_width;
        let column = index % destination_width;
        let x = column as f64 + 0.5;
        let y = row as f64 + 0.5;
        let source_x = c + a * x + b * y;
        let source_y = f + d * x + e * y;
        let mut sampled_status = 0;
        let mut band = 0;
        while band < bands {
            let sampled = sample_bilinear_one(
                source,
                validity,
                source_width,
                source_height,
                bands,
                source_row_stride,
                source_pixel_stride,
                source_band_stride,
                band,
                source_x,
                source_y,
                has_nodata,
                nodata,
                fill,
            );
            // SAFETY: positive non-overlapping strides give one thread
            // exclusive ownership of every band address for its pixel.
            unsafe {
                *destination.get_unchecked_mut(
                    row * destination_row_stride
                        + column * destination_pixel_stride
                        + band * destination_band_stride,
                ) = sampled.0;
            }
            sampled_status = sampled.1;
            band += 1;
        }
        if let Some(output) = status.get_mut(thread::index_1d()) {
            *output = sampled_status;
        }
    }

    #[kernel]
    pub fn pack_validity(status: &[u8], mut validity: DisjointSlice<u8>, pixel_count: usize) {
        let thread_index = thread::index_1d();
        let byte_index = thread_index.get();
        if byte_index >= pixel_count.div_ceil(8) {
            return;
        }
        let mut active_mask = 0u8;
        let mut valid_mask = 0u8;
        let mut lane = 0;
        while lane < 8 {
            let pixel = byte_index * 8 + lane;
            if pixel < pixel_count {
                active_mask |= 1 << lane;
                if status[pixel] == 0 {
                    valid_mask |= 1 << lane;
                }
            }
            lane += 1;
        }
        if let Some(output) = validity.get_mut(thread_index) {
            *output = (*output & !active_mask) | valid_mask;
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let packed_source = [
        1u16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
    ];
    const SOURCE_ROW_STRIDE: usize = 14;
    const SOURCE_PIXEL_STRIDE: usize = 4;
    const SOURCE_BAND_STRIDE: usize = 1;
    let mut source = [60_000u16; 25];
    for row in 0..2 {
        for column in 0..3 {
            for band in 0..3 {
                source[row * SOURCE_ROW_STRIDE
                    + column * SOURCE_PIXEL_STRIDE
                    + band * SOURCE_BAND_STRIDE] = packed_source[(row * 3 + column) * 3 + band];
            }
        }
    }
    let source_validity = [0b0011_1011u8];
    let transform = [-1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let plan = AffinePlan::new(
        3,
        2,
        4,
        2,
        3,
        DataType::U16,
        transform,
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata: Some(5.0),
            output_fill: 65535.0,
        },
    )?;
    const NEAREST_ROW_STRIDE: usize = 18;
    const NEAREST_PIXEL_STRIDE: usize = 4;
    const NEAREST_BAND_STRIDE: usize = 1;
    let mut expected = [0u16; 33];
    let mut expected_status = [PixelStatus::Valid; 8];
    let source_raster = unsafe {
        Raster::from_raw(
            source.as_ptr().cast(),
            source.len() * 2,
            3,
            2,
            3,
            SOURCE_ROW_STRIDE * 2,
            SOURCE_PIXEL_STRIDE * 2,
            SOURCE_BAND_STRIDE * 2,
            DataType::U16,
        )?
    };
    let destination_raster = unsafe {
        RasterMut::from_raw(
            expected.as_mut_ptr().cast(),
            expected.len() * 2,
            4,
            2,
            3,
            NEAREST_ROW_STRIDE * 2,
            NEAREST_PIXEL_STRIDE * 2,
            NEAREST_BAND_STRIDE * 2,
            DataType::U16,
        )?
    };
    plan.warp_host(
        source_raster,
        destination_raster,
        Some(&source_validity),
        None,
        &mut expected_status,
        (0, 0),
    )?;

    let context = CudaContext::new(0)?;
    let stream = context.new_stream()?;
    let module = kernels::load(&context)?;
    let device_source = DeviceBuffer::from_host(&stream, &source)?;
    let device_validity = DeviceBuffer::from_host(&stream, &source_validity)?;
    let mut device_destination = DeviceBuffer::<u16>::zeroed(&stream, expected.len())?;
    let mut device_status = DeviceBuffer::<u8>::zeroed(&stream, expected_status.len())?;
    unsafe {
        module.affine_nearest_u16(
            &stream,
            LaunchConfig::for_num_elems(expected_status.len() as u32),
            &device_source,
            &device_validity,
            &mut device_destination,
            &mut device_status,
            3,
            2,
            4,
            2,
            3,
            SOURCE_ROW_STRIDE,
            SOURCE_PIXEL_STRIDE,
            SOURCE_BAND_STRIDE,
            NEAREST_ROW_STRIDE,
            NEAREST_PIXEL_STRIDE,
            NEAREST_BAND_STRIDE,
            transform[0],
            transform[1],
            transform[2],
            transform[3],
            transform[4],
            transform[5],
            true,
            5,
            65535,
        )?;
    }
    let actual = device_destination.to_host_vec(&stream)?;
    let actual_status = device_status.to_host_vec(&stream)?;
    assert_eq!(actual, expected);
    assert_eq!(
        actual_status,
        expected_status.map(|value| value as u8),
        "Rust SIMT status must match the cugeo-raster host contract"
    );
    let bilinear_plan = AffinePlan::new(
        3,
        2,
        3,
        2,
        3,
        DataType::U16,
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Bilinear,
            source_nodata: Some(5.0),
            output_fill: 65535.0,
        },
    )?;
    const BILINEAR_ROW_STRIDE: usize = 16;
    const BILINEAR_PIXEL_STRIDE: usize = 4;
    const BILINEAR_BAND_STRIDE: usize = 1;
    let mut expected_bilinear = [0u16; 27];
    let mut expected_bilinear_status = [PixelStatus::Valid; 6];
    let destination_raster = unsafe {
        RasterMut::from_raw(
            expected_bilinear.as_mut_ptr().cast(),
            expected_bilinear.len() * 2,
            3,
            2,
            3,
            BILINEAR_ROW_STRIDE * 2,
            BILINEAR_PIXEL_STRIDE * 2,
            BILINEAR_BAND_STRIDE * 2,
            DataType::U16,
        )?
    };
    bilinear_plan.warp_host(
        source_raster,
        destination_raster,
        Some(&source_validity),
        None,
        &mut expected_bilinear_status,
        (0, 0),
    )?;
    let mut device_bilinear = DeviceBuffer::<u16>::zeroed(&stream, expected_bilinear.len())?;
    let mut device_bilinear_status = DeviceBuffer::<u8>::zeroed(&stream, 6)?;
    unsafe {
        module.affine_bilinear_u16(
            &stream,
            LaunchConfig::for_num_elems(6),
            &device_source,
            &device_validity,
            &mut device_bilinear,
            &mut device_bilinear_status,
            3,
            2,
            3,
            2,
            3,
            SOURCE_ROW_STRIDE,
            SOURCE_PIXEL_STRIDE,
            SOURCE_BAND_STRIDE,
            BILINEAR_ROW_STRIDE,
            BILINEAR_PIXEL_STRIDE,
            BILINEAR_BAND_STRIDE,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            true,
            5,
            65535,
        )?;
    }
    assert_eq!(device_bilinear.to_host_vec(&stream)?, expected_bilinear);
    assert_eq!(
        device_bilinear_status.to_host_vec(&stream)?,
        expected_bilinear_status.map(|value| value as u8)
    );
    let initial_validity = [0b1100_0000u8];
    let mut device_destination_validity = DeviceBuffer::from_host(&stream, &initial_validity)?;
    unsafe {
        module.pack_validity(
            &stream,
            LaunchConfig::for_num_elems(1),
            &device_bilinear_status,
            &mut device_destination_validity,
            expected_bilinear_status.len(),
        )?;
    }
    let actual_validity = device_destination_validity.to_host_vec(&stream)?;
    let mut expected_validity = initial_validity[0];
    for (pixel, value) in expected_bilinear_status.iter().enumerate() {
        if *value == PixelStatus::Valid {
            expected_validity |= 1 << pixel;
        } else {
            expected_validity &= !(1 << pixel);
        }
    }
    assert_eq!(actual_validity, [expected_validity]);
    println!(
        "rust-simt-affine-u16-v1: strided multiband nearest/bilinear and validity match on a non-default stream"
    );
    Ok(())
}
