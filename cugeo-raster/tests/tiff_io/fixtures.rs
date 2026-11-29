// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common::rpc::normalized_identity_rpc_values;
use crate::common::tiff_builder::{classic_entry, classic_u16, classic_u32, classic_u32_array};

pub fn classic_u8_rpc_strip(pixel: u8) -> Vec<u8> {
    let entry_count = 11u16;
    let rpc_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let pixel_offset = rpc_offset + 92 * 8;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, 1),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 1),
        classic_u16(284, 1),
        classic_entry(50844, 12, 92, (rpc_offset as u32).to_le_bytes()),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    for value in normalized_identity_rpc_values() {
        bytes.extend(value.to_le_bytes());
    }
    bytes.push(pixel);
    bytes
}

pub fn classic_be_u8_rpc_strip(pixel: u8) -> Vec<u8> {
    let entry_count = 11u16;
    let rpc_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let pixel_offset = rpc_offset + 92 * 8;
    let mut bytes = Vec::new();
    bytes.extend(b"MM");
    bytes.extend(42u16.to_be_bytes());
    bytes.extend(8u32.to_be_bytes());
    bytes.extend(entry_count.to_be_bytes());
    for entry in [
        classic_be_u32(256, 1),
        classic_be_u32(257, 1),
        classic_be_u16(258, 8),
        classic_be_u16(259, 1),
        classic_be_u16(262, 1),
        classic_be_u32(273, pixel_offset as u32),
        classic_be_u16(277, 1),
        classic_be_u32(278, 1),
        classic_be_u32(279, 1),
        classic_be_u16(284, 1),
        classic_be_entry(50844, 12, 92, (rpc_offset as u32).to_be_bytes()),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_be_bytes());
    for value in normalized_identity_rpc_values() {
        bytes.extend(value.to_be_bytes());
    }
    bytes.push(pixel);
    bytes
}

pub fn classic_u8_strip_with_gdal_nodata(text: &[u8]) -> Vec<u8> {
    assert!(text.len() > 4);
    let entry_count = 11u16;
    let nodata_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let pixel_offset = nodata_offset + text.len();
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, 1),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 1),
        classic_u16(284, 1),
        classic_entry(
            42113,
            2,
            text.len() as u32,
            (nodata_offset as u32).to_le_bytes(),
        ),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(text);
    bytes.push(7);
    bytes
}

pub fn classic_u8_strip_with_wrong_type_gdal_nodata_tag() -> Vec<u8> {
    let entry_count = 11u16;
    let pixel_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, 1),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 1),
        classic_u16(284, 1),
        classic_u16(42113, 7),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.push(7);
    bytes
}

pub fn classic_rgb_strip_with_gdal_metadata(metadata: Option<&[u8]>) -> Vec<u8> {
    let entry_count = 10u16 + u16::from(metadata.is_some());
    let metadata_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let pixel_offset = metadata_offset + metadata.map_or(0, <[u8]>::len);
    let pixels = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    let mut entries = vec![
        classic_u32(256, 2),
        classic_u32(257, 2),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 2),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 3),
        classic_u32(278, 2),
        classic_u32(279, pixels.len() as u32),
        classic_u16(284, 1),
    ];
    if let Some(metadata) = metadata {
        entries.push(classic_entry(
            42112,
            2,
            metadata.len() as u32,
            (metadata_offset as u32).to_le_bytes(),
        ));
    }
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in entries {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    if let Some(metadata) = metadata {
        bytes.extend(metadata);
    }
    bytes.extend(pixels);
    bytes
}

pub fn classic_base_nodata_and_overview_without_nodata() -> Vec<u8> {
    let entries_per_ifd = 11usize;
    let ifd_bytes = 2 + entries_per_ifd * 12 + 4;
    let overview_ifd = 8 + ifd_bytes;
    let pixel_offset = 8 + 2 * ifd_bytes;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend((entries_per_ifd as u16).to_le_bytes());
    for entry in [
        classic_u32(256, 1),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 1),
        classic_u16(284, 1),
        classic_entry(42113, 2, 2, [b'7', 0, 0, 0]),
    ] {
        bytes.extend(entry);
    }
    bytes.extend((overview_ifd as u32).to_le_bytes());
    bytes.extend((entries_per_ifd as u16).to_le_bytes());
    for entry in [
        classic_u32(254, 1),
        classic_u32(256, 1),
        classic_u32(257, 1),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, (pixel_offset + 1) as u32),
        classic_u16(277, 1),
        classic_u32(278, 1),
        classic_u32(279, 1),
        classic_u16(284, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend([7, 9]);
    bytes
}

#[cfg(target_pointer_width = "64")]
pub fn bigtiff_overflowing_decoded_shape() -> Vec<u8> {
    let entry_count = 10u64;
    let pixel_offset = 16 + 8 + entry_count as usize * 20 + 8;
    let dimension = 1u64 << 32;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(43u16.to_le_bytes());
    bytes.extend(8u16.to_le_bytes());
    bytes.extend(0u16.to_le_bytes());
    bytes.extend(16u64.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        big_u64(256, dimension),
        big_u64(257, dimension),
        big_u16(258, 8),
        big_u16(259, 5),
        big_u16(262, 1),
        big_u64(273, pixel_offset as u64),
        big_u16(277, 1),
        big_u64(278, dimension),
        big_u64(279, 1),
        big_u16(284, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u64.to_le_bytes());
    bytes.push(0);
    bytes
}

pub fn classic_f32_strip(pixels: &[f32], width: u32, height: u32) -> Vec<u8> {
    let entry_count = 11u16;
    let pixel_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, width),
        classic_u32(257, height),
        classic_u16(258, 32),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 1),
        classic_u32(278, height),
        classic_u32(279, (pixels.len() * 4) as u32),
        classic_u16(284, 1),
        classic_u16(339, 3),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    for pixel in pixels {
        bytes.extend(pixel.to_le_bytes());
    }
    bytes
}

pub fn classic_be_entry(tag: u16, field_type: u16, count: u32, value: [u8; 4]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    bytes.extend(tag.to_be_bytes());
    bytes.extend(field_type.to_be_bytes());
    bytes.extend(count.to_be_bytes());
    bytes.extend(value);
    bytes
}

pub fn classic_be_u16(tag: u16, value: u16) -> Vec<u8> {
    let mut inline = [0; 4];
    inline[..2].copy_from_slice(&value.to_be_bytes());
    classic_be_entry(tag, 3, 1, inline)
}

pub fn classic_be_u32(tag: u16, value: u32) -> Vec<u8> {
    classic_be_entry(tag, 4, 1, value.to_be_bytes())
}

pub fn classic_be_u16_strip(pixels: &[u16]) -> Vec<u8> {
    let entry_count = 10u16;
    let pixel_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let mut bytes = Vec::new();
    bytes.extend(b"MM");
    bytes.extend(42u16.to_be_bytes());
    bytes.extend(8u32.to_be_bytes());
    bytes.extend(entry_count.to_be_bytes());
    for entry in [
        classic_be_u32(256, pixels.len() as u32),
        classic_be_u32(257, 1),
        classic_be_u16(258, 16),
        classic_be_u16(259, 1),
        classic_be_u16(262, 1),
        classic_be_u32(273, pixel_offset as u32),
        classic_be_u16(277, 1),
        classic_be_u32(278, 1),
        classic_be_u32(279, (pixels.len() * 2) as u32),
        classic_be_u16(284, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_be_bytes());
    for pixel in pixels {
        bytes.extend(pixel.to_be_bytes());
    }
    bytes
}

pub fn classic_i16_tiled(chunk_counts: [u32; 4]) -> Vec<u8> {
    let entry_count = 11u16;
    let arrays_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let counts_offset = arrays_offset + 4 * 4;
    let pixels_offset = counts_offset + 4 * 4;
    let chunks = [
        [1i16, 2, 5, 6],
        [3i16, 4, 7, 8],
        [9i16, 10, 0, 0],
        [11i16, 12, 0, 0],
    ];
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, 4),
        classic_u32(257, 3),
        classic_u16(258, 16),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u16(277, 1),
        classic_u32(322, 2),
        classic_u32(323, 2),
        classic_u32_array(324, 4, arrays_offset as u32),
        classic_u32_array(325, 4, counts_offset as u32),
        classic_u16(339, 2),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    for index in 0..4 {
        bytes.extend(((pixels_offset + index * 8) as u32).to_le_bytes());
    }
    for count in chunk_counts {
        bytes.extend(count.to_le_bytes());
    }
    for chunk in chunks {
        for value in chunk {
            bytes.extend(value.to_le_bytes());
        }
    }
    bytes
}

pub fn classic_i32_planar_separate() -> Vec<u8> {
    let entry_count = 11u16;
    let arrays_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let counts_offset = arrays_offset + 2 * 4;
    let pixels_offset = counts_offset + 2 * 4;
    let mut bits = [0; 4];
    bits[..2].copy_from_slice(&32u16.to_le_bytes());
    bits[2..].copy_from_slice(&32u16.to_le_bytes());
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, 2),
        classic_u32(257, 2),
        classic_entry(258, 3, 2, bits),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u32_array(273, 2, arrays_offset as u32),
        classic_u16(277, 2),
        classic_u32(278, 2),
        classic_u32_array(279, 2, counts_offset as u32),
        classic_u16(284, 2),
        classic_u16(339, 2),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend((pixels_offset as u32).to_le_bytes());
    bytes.extend((pixels_offset as u32 + 16).to_le_bytes());
    bytes.extend(16u32.to_le_bytes());
    bytes.extend(16u32.to_le_bytes());
    for value in [-1i32, 2, -3, 4, 10, -20, 30, -40] {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}

pub fn big_entry(tag: u16, field_type: u16, count: u64, value: [u8; 8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(20);
    bytes.extend(tag.to_le_bytes());
    bytes.extend(field_type.to_le_bytes());
    bytes.extend(count.to_le_bytes());
    bytes.extend(value);
    bytes
}

pub fn big_u16(tag: u16, value: u16) -> Vec<u8> {
    let mut inline = [0; 8];
    inline[..2].copy_from_slice(&value.to_le_bytes());
    big_entry(tag, 3, 1, inline)
}

pub fn big_u64(tag: u16, value: u64) -> Vec<u8> {
    big_entry(tag, 16, 1, value.to_le_bytes())
}

pub fn bigtiff_single_pixel(value: u8) -> Vec<u8> {
    let entry_count = 10u64;
    let pixel_offset = 16 + 8 + entry_count as usize * 20 + 8;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(43u16.to_le_bytes());
    bytes.extend(8u16.to_le_bytes());
    bytes.extend(0u16.to_le_bytes());
    bytes.extend(16u64.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        big_u64(256, 1),
        big_u64(257, 1),
        big_u16(258, 8),
        big_u16(259, 1),
        big_u16(262, 1),
        big_u64(273, pixel_offset as u64),
        big_u16(277, 1),
        big_u64(278, 1),
        big_u64(279, 1),
        big_u16(284, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u64.to_le_bytes());
    bytes.push(value);
    bytes
}

pub fn bigtiff_u8_rpc_strip(pixel: u8) -> Vec<u8> {
    let entry_count = 11u64;
    let rpc_offset = 16 + 8 + entry_count as usize * 20 + 8;
    let pixel_offset = rpc_offset + 92 * 8;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(43u16.to_le_bytes());
    bytes.extend(8u16.to_le_bytes());
    bytes.extend(0u16.to_le_bytes());
    bytes.extend(16u64.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        big_u64(256, 1),
        big_u64(257, 1),
        big_u16(258, 8),
        big_u16(259, 1),
        big_u16(262, 1),
        big_u64(273, pixel_offset as u64),
        big_u16(277, 1),
        big_u64(278, 1),
        big_u64(279, 1),
        big_u16(284, 1),
        big_entry(50844, 12, 92, (rpc_offset as u64).to_le_bytes()),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u64.to_le_bytes());
    for value in normalized_identity_rpc_values() {
        bytes.extend(value.to_le_bytes());
    }
    bytes.push(pixel);
    bytes
}
