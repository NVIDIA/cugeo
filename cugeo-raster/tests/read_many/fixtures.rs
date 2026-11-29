// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::tiff_builder::{
    classic_u16, classic_u32, classic_u32_array, ordered_u16, ordered_u32, TestEndian,
};
use cugeo_raster::io::ReadDestinationSpec;
use cugeo_raster::{NativeRasterMut, NativeSampleType};

pub fn classic_u8_large_discontiguous_tiles() -> (Vec<u8>, usize) {
    const TILE_WIDTH: usize = 1024;
    const TILE_HEIGHT: usize = 600;
    const TILE_BYTES: usize = TILE_WIDTH * TILE_HEIGHT;
    const GAP_BYTES: usize = 4096;

    let entry_count = 10u16;
    let arrays_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let counts_offset = arrays_offset + 2 * 4;
    let pixels_offset = counts_offset + 2 * 4;
    let second_pixels_offset = pixels_offset + TILE_BYTES + GAP_BYTES;
    let mut bytes = Vec::with_capacity(second_pixels_offset + TILE_BYTES);
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, (2 * TILE_WIDTH) as u32),
        classic_u32(257, TILE_HEIGHT as u32),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u16(277, 1),
        classic_u32(322, TILE_WIDTH as u32),
        classic_u32(323, TILE_HEIGHT as u32),
        classic_u32_array(324, 2, arrays_offset as u32),
        classic_u32_array(325, 2, counts_offset as u32),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend((pixels_offset as u32).to_le_bytes());
    bytes.extend((second_pixels_offset as u32).to_le_bytes());
    bytes.extend((TILE_BYTES as u32).to_le_bytes());
    bytes.extend((TILE_BYTES as u32).to_le_bytes());
    bytes.resize(pixels_offset + TILE_BYTES, 0x11);
    bytes.resize(second_pixels_offset, 0xee);
    bytes.resize(second_pixels_offset + TILE_BYTES, 0x22);
    (bytes, second_pixels_offset)
}

pub fn classic_big_endian_u16_sparse_strip() -> (Vec<u8>, usize) {
    const WIDTH: usize = 35_000;
    const HEIGHT: usize = 2;
    const ROW_BYTES: usize = WIDTH * 2;

    let endian = TestEndian::Big;
    let entry_count = 11u16;
    let pixel_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let mut bytes = Vec::with_capacity(pixel_offset + ROW_BYTES * HEIGHT);
    bytes.extend(endian.marker());
    bytes.extend(endian.u16(42));
    bytes.extend(endian.u32(8));
    bytes.extend(endian.u16(entry_count));
    for entry in [
        ordered_u32(endian, 256, WIDTH as u32),
        ordered_u32(endian, 257, HEIGHT as u32),
        ordered_u16(endian, 258, 16),
        ordered_u16(endian, 259, 1),
        ordered_u16(endian, 262, 1),
        ordered_u32(endian, 273, pixel_offset as u32),
        ordered_u16(endian, 277, 1),
        ordered_u32(endian, 278, HEIGHT as u32),
        ordered_u32(endian, 279, (ROW_BYTES * HEIGHT) as u32),
        ordered_u16(endian, 284, 1),
        ordered_u16(endian, 339, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(endian.u32(0));
    bytes.resize(pixel_offset + ROW_BYTES * HEIGHT, 0xee);
    bytes[pixel_offset..pixel_offset + 2].copy_from_slice(&0x1234u16.to_be_bytes());
    let second_sample_offset = pixel_offset + ROW_BYTES;
    bytes[second_sample_offset..second_sample_offset + 2].copy_from_slice(&0xabcdu16.to_be_bytes());
    (bytes, second_sample_offset)
}

pub fn minimum_extent(
    width: usize,
    height: usize,
    bands: usize,
    row: usize,
    pixel: usize,
    band: usize,
    element: usize,
) -> usize {
    (height - 1) * row + (width - 1) * pixel + (bands - 1) * band + element
}

pub fn destination_spec(
    width: usize,
    height: usize,
    bands: usize,
    sample_type: NativeSampleType,
    row: usize,
    pixel: usize,
    band: usize,
) -> ReadDestinationSpec {
    ReadDestinationSpec::new(
        width,
        height,
        bands,
        sample_type,
        row,
        pixel,
        band,
        minimum_extent(width, height, bands, row, pixel, band, sample_type.size()),
    )
    .unwrap()
}

pub unsafe fn destination(bytes: &mut [u8], spec: ReadDestinationSpec) -> NativeRasterMut<'_> {
    NativeRasterMut::from_raw(
        bytes.as_mut_ptr(),
        bytes.len(),
        spec.width(),
        spec.height(),
        spec.bands(),
        spec.row_stride_bytes(),
        spec.pixel_stride_bytes(),
        spec.band_stride_bytes(),
        spec.sample_type(),
    )
    .unwrap()
}
