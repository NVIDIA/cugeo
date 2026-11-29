// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Little- and big-endian classic TIFF builders for integration-test fixtures.

pub fn classic_entry(tag: u16, field_type: u16, count: u32, value: [u8; 4]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    bytes.extend(tag.to_le_bytes());
    bytes.extend(field_type.to_le_bytes());
    bytes.extend(count.to_le_bytes());
    bytes.extend(value);
    bytes
}

pub fn classic_u16(tag: u16, value: u16) -> Vec<u8> {
    let mut inline = [0; 4];
    inline[..2].copy_from_slice(&value.to_le_bytes());
    classic_entry(tag, 3, 1, inline)
}

pub fn classic_u32(tag: u16, value: u32) -> Vec<u8> {
    classic_entry(tag, 4, 1, value.to_le_bytes())
}

pub fn classic_u32_array(tag: u16, count: u32, offset: u32) -> Vec<u8> {
    classic_entry(tag, 4, count, offset.to_le_bytes())
}

pub fn classic_u8_strip(pixels: &[u8], width: u32, height: u32) -> Vec<u8> {
    classic_u8_strip_compressed(pixels, width, height, 1)
}

/// One gray `u8` strip whose Compression tag (259) is `compression` and whose
/// strip bytes are `pixels` as given.
pub fn classic_u8_strip_compressed(
    pixels: &[u8],
    width: u32,
    height: u32,
    compression: u16,
) -> Vec<u8> {
    let entry_count = 10u16;
    let pixel_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, width),
        classic_u32(257, height),
        classic_u16(258, 8),
        classic_u16(259, compression),
        classic_u16(262, 1),
        classic_u32(273, pixel_offset as u32),
        classic_u16(277, 1),
        classic_u32(278, height),
        classic_u32(279, pixels.len() as u32),
        classic_u16(284, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(pixels);
    bytes
}

#[derive(Clone, Copy, Debug)]
pub enum TestEndian {
    Little,
    Big,
}

impl TestEndian {
    pub fn marker(self) -> &'static [u8; 2] {
        match self {
            Self::Little => b"II",
            Self::Big => b"MM",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Little => "little",
            Self::Big => "big",
        }
    }

    pub fn u16(self, value: u16) -> [u8; 2] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }

    pub fn u32(self, value: u32) -> [u8; 4] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }

    pub fn f64(self, value: f64) -> [u8; 8] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }
}

pub fn ordered_entry(
    endian: TestEndian,
    tag: u16,
    field_type: u16,
    count: u32,
    value: [u8; 4],
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12);
    bytes.extend(endian.u16(tag));
    bytes.extend(endian.u16(field_type));
    bytes.extend(endian.u32(count));
    bytes.extend(value);
    bytes
}

pub fn ordered_u16(endian: TestEndian, tag: u16, value: u16) -> Vec<u8> {
    let mut inline = [0; 4];
    inline[..2].copy_from_slice(&endian.u16(value));
    ordered_entry(endian, tag, 3, 1, inline)
}

pub fn ordered_u32(endian: TestEndian, tag: u16, value: u32) -> Vec<u8> {
    ordered_entry(endian, tag, 4, 1, endian.u32(value))
}

pub fn encoded_scalar(endian: TestEndian, value_bits: u64, element: usize) -> Vec<u8> {
    let little = value_bits.to_le_bytes();
    match endian {
        TestEndian::Little => little[..element].to_vec(),
        TestEndian::Big => little[..element].iter().rev().copied().collect(),
    }
}

pub fn native_scalar(value_bits: u64, element: usize) -> Vec<u8> {
    encoded_scalar(
        if cfg!(target_endian = "little") {
            TestEndian::Little
        } else {
            TestEndian::Big
        },
        value_bits,
        element,
    )
}

pub fn classic_native_strip(
    endian: TestEndian,
    bits_per_sample: u16,
    sample_format: u16,
    width: u32,
    height: u32,
    values: &[u64],
) -> Vec<u8> {
    let entry_count = 11u16;
    let pixel_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let element = usize::from(bits_per_sample / 8);
    assert_eq!(values.len(), width as usize * height as usize);
    let byte_count = values.len() * element;
    let mut bytes = Vec::new();
    bytes.extend(endian.marker());
    bytes.extend(endian.u16(42));
    bytes.extend(endian.u32(8));
    bytes.extend(endian.u16(entry_count));
    for entry in [
        ordered_u32(endian, 256, width),
        ordered_u32(endian, 257, height),
        ordered_u16(endian, 258, bits_per_sample),
        ordered_u16(endian, 259, 1),
        ordered_u16(endian, 262, 1),
        ordered_u32(endian, 273, pixel_offset as u32),
        ordered_u16(endian, 277, 1),
        ordered_u32(endian, 278, height),
        ordered_u32(endian, 279, byte_count as u32),
        ordered_u16(endian, 284, 1),
        ordered_u16(endian, 339, sample_format),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(endian.u32(0));
    for value in values {
        bytes.extend(encoded_scalar(endian, *value, element));
    }
    bytes
}

pub fn classic_u8_tiled() -> Vec<u8> {
    let entry_count = 10u16;
    let arrays_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let counts_offset = arrays_offset + 4 * 4;
    let pixels_offset = counts_offset + 4 * 4;
    let mut bytes = Vec::new();
    bytes.extend(b"II");
    bytes.extend(42u16.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(entry_count.to_le_bytes());
    for entry in [
        classic_u32(256, 4),
        classic_u32(257, 3),
        classic_u16(258, 8),
        classic_u16(259, 1),
        classic_u16(262, 1),
        classic_u16(277, 1),
        classic_u32(322, 2),
        classic_u32(323, 2),
        classic_u32_array(324, 4, arrays_offset as u32),
        classic_u32_array(325, 4, counts_offset as u32),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    for index in 0..4 {
        bytes.extend(((pixels_offset + index * 4) as u32).to_le_bytes());
    }
    for _ in 0..4 {
        bytes.extend(4u32.to_le_bytes());
    }
    bytes.extend([1, 2, 5, 6]);
    bytes.extend([3, 4, 7, 8]);
    bytes.extend([9, 10, 0, 0]);
    bytes.extend([11, 12, 0, 0]);
    bytes
}

pub fn classic_u8_planar_separate() -> Vec<u8> {
    let entry_count = 11u16;
    let arrays_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let counts_offset = arrays_offset + 2 * 4;
    let pixels_offset = counts_offset + 2 * 4;
    let mut bits = [0; 4];
    bits[..2].copy_from_slice(&8u16.to_le_bytes());
    bits[2..].copy_from_slice(&8u16.to_le_bytes());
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
        classic_u16(339, 1),
    ] {
        bytes.extend(entry);
    }
    bytes.extend(0u32.to_le_bytes());
    bytes.extend((pixels_offset as u32).to_le_bytes());
    bytes.extend((pixels_offset as u32 + 4).to_le_bytes());
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(4u32.to_le_bytes());
    bytes.extend([1, 2, 3, 4]);
    bytes.extend([10, 20, 30, 40]);
    bytes
}

pub fn geotiff_strip(
    width: usize,
    height: usize,
    bits: u16,
    sample_format: u16,
    pixels: &[u8],
) -> Vec<u8> {
    geotiff_strip_endian(
        TestEndian::Little,
        width,
        height,
        bits,
        sample_format,
        pixels,
    )
}

pub fn geotiff_strip_endian(
    endian: TestEndian,
    width: usize,
    height: usize,
    bits: u16,
    sample_format: u16,
    pixels: &[u8],
) -> Vec<u8> {
    let entry_count = 13u16;
    let values_offset = 8 + 2 + usize::from(entry_count) * 12 + 4;
    let matrix_offset = values_offset;
    let keys_offset = matrix_offset + 16 * 8;
    let pixel_offset = keys_offset + 8 * 2;
    let entries = [
        ordered_u32(endian, 256, width as u32),
        ordered_u32(endian, 257, height as u32),
        ordered_u16(endian, 258, bits),
        ordered_u16(endian, 259, 1),
        ordered_u16(endian, 262, 1),
        ordered_u32(endian, 273, pixel_offset as u32),
        ordered_u16(endian, 277, 1),
        ordered_u32(endian, 278, height as u32),
        ordered_u32(endian, 279, pixels.len() as u32),
        ordered_u16(endian, 284, 1),
        ordered_u16(endian, 339, sample_format),
        ordered_entry(endian, 34264, 12, 16, endian.u32(matrix_offset as u32)),
        ordered_entry(endian, 34735, 3, 8, endian.u32(keys_offset as u32)),
    ];
    let mut bytes = Vec::new();
    bytes.extend(endian.marker());
    bytes.extend(endian.u16(42));
    bytes.extend(endian.u32(8));
    bytes.extend(endian.u16(entry_count));
    for entry in entries {
        bytes.extend(entry);
    }
    bytes.extend(endian.u32(0));

    let mut matrix = [0.0f64; 16];
    matrix[0] = 1.0;
    matrix[5] = 1.0;
    matrix[10] = 1.0;
    matrix[15] = 1.0;
    for value in matrix {
        bytes.extend(endian.f64(value));
    }
    for value in [1u16, 1, 0, 1, 2048, 0, 1, 4326] {
        bytes.extend(endian.u16(value));
    }
    bytes.extend(pixels);
    bytes
}
