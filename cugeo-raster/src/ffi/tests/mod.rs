// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::ffi::CString;
use std::fs;

fn c_error() -> CError {
    CError {
        abi_size: std::mem::size_of::<CError>() as u32,
        code: u32::MAX,
        message: [1; ERROR_CAPACITY],
    }
}

fn layout_raster(
    data: *mut c_void,
    extent_bytes: usize,
    width: usize,
    height: usize,
    bands: usize,
    strides: [usize; 3],
    dtype: u32,
) -> CRaster {
    CRaster {
        abi_size: std::mem::size_of::<CRaster>() as u32,
        dtype,
        data,
        extent_bytes,
        width,
        height,
        bands,
        row_stride_bytes: strides[0],
        pixel_stride_bytes: strides[1],
        band_stride_bytes: strides[2],
    }
}

fn layout_receipt() -> CLayoutCopyReceiptV1 {
    CLayoutCopyReceiptV1 {
        abi_size: std::mem::size_of::<CLayoutCopyReceiptV1>() as u32,
        flags: 0,
        source_layout: 99,
        destination_layout: 99,
        source_residency: 99,
        destination_residency: 99,
        backend: 99,
        path: 99,
        logical_bytes: 99,
        output_bytes: 99,
        conversion_bytes: 99,
        copy_bytes: 99,
        allocation_count: 99,
        allocated_bytes: 99,
        host_to_device_transfer_bytes: 99,
        device_to_host_transfer_bytes: 99,
        device_to_device_copy_bytes: 99,
        execution_time_ns: 99,
        reserved: [0; 4],
    }
}

fn push_ifd_entry(bytes: &mut Vec<u8>, tag: u16, field_type: u16, count: u32, value: u32) {
    bytes.extend_from_slice(&tag.to_le_bytes());
    bytes.extend_from_slice(&field_type.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn native_scalar_tiff(bits: u16, sample_format: u16, payload: &[u8]) -> Vec<u8> {
    const ENTRY_COUNT: u16 = 11;
    let data_offset = 8 + 2 + usize::from(ENTRY_COUNT) * 12 + 4;
    let mut bytes = Vec::with_capacity(data_offset + payload.len());
    bytes.extend_from_slice(b"II");
    bytes.extend_from_slice(&42_u16.to_le_bytes());
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    bytes.extend_from_slice(&ENTRY_COUNT.to_le_bytes());
    push_ifd_entry(&mut bytes, 256, 4, 1, 2);
    push_ifd_entry(&mut bytes, 257, 4, 1, 1);
    push_ifd_entry(&mut bytes, 258, 3, 1, u32::from(bits));
    push_ifd_entry(&mut bytes, 259, 3, 1, 1);
    push_ifd_entry(&mut bytes, 262, 3, 1, 1);
    push_ifd_entry(&mut bytes, 273, 4, 1, data_offset as u32);
    push_ifd_entry(&mut bytes, 277, 3, 1, 1);
    push_ifd_entry(&mut bytes, 278, 4, 1, 1);
    push_ifd_entry(&mut bytes, 279, 4, 1, payload.len() as u32);
    push_ifd_entry(&mut bytes, 284, 3, 1, 1);
    push_ifd_entry(&mut bytes, 339, 3, 1, u32::from(sample_format));
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    assert_eq!(bytes.len(), data_offset);
    bytes.extend_from_slice(payload);
    bytes
}

fn mixed_role_sub_ifd_tiff() -> Vec<u8> {
    const ENTRIES_PER_IFD: usize = 11;
    const IFD_BYTES: usize = 2 + ENTRIES_PER_IFD * 12 + 4;
    let overview_ifd = 8 + IFD_BYTES;
    let mask_ifd = overview_ifd + IFD_BYTES;
    let sub_ifd_array = mask_ifd + IFD_BYTES;
    let base_pixels = sub_ifd_array + 2 * std::mem::size_of::<u32>();
    let overview_pixel = base_pixels + 2;
    let mask_pixel = overview_pixel + 1;

    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"II");
    bytes.extend_from_slice(&42_u16.to_le_bytes());
    bytes.extend_from_slice(&8_u32.to_le_bytes());

    bytes.extend_from_slice(&(ENTRIES_PER_IFD as u16).to_le_bytes());
    for (tag, field_type, count, value) in [
        (256, 4, 1, 2),
        (257, 4, 1, 1),
        (258, 3, 1, 8),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, base_pixels as u32),
        (277, 3, 1, 1),
        (278, 4, 1, 1),
        (279, 4, 1, 2),
        (284, 3, 1, 1),
        (330, 4, 2, sub_ifd_array as u32),
    ] {
        push_ifd_entry(&mut bytes, tag, field_type, count, value);
    }
    bytes.extend_from_slice(&0_u32.to_le_bytes());

    for (new_subfile_type, pixel_offset) in [(1, overview_pixel), (4, mask_pixel)] {
        bytes.extend_from_slice(&(ENTRIES_PER_IFD as u16).to_le_bytes());
        for (tag, field_type, count, value) in [
            (254, 4, 1, new_subfile_type),
            (256, 4, 1, 1),
            (257, 4, 1, 1),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, pixel_offset as u32),
            (277, 3, 1, 1),
            (278, 4, 1, 1),
            (279, 4, 1, 1),
            (284, 3, 1, 1),
        ] {
            push_ifd_entry(&mut bytes, tag, field_type, count, value);
        }
        bytes.extend_from_slice(&0_u32.to_le_bytes());
    }

    assert_eq!(bytes.len(), sub_ifd_array);
    bytes.extend_from_slice(&(overview_ifd as u32).to_le_bytes());
    bytes.extend_from_slice(&(mask_ifd as u32).to_le_bytes());
    assert_eq!(bytes.len(), base_pixels);
    bytes.extend_from_slice(&[10, 11, 20, 30]);
    bytes
}

fn mixed_cache_i16_tiled_tiff(chunk_counts: [u32; 4]) -> Vec<u8> {
    const ENTRY_COUNT: u16 = 11;
    let offsets_offset = 8 + 2 + usize::from(ENTRY_COUNT) * 12 + 4;
    let counts_offset = offsets_offset + 4 * std::mem::size_of::<u32>();
    let pixels_offset = counts_offset + 4 * std::mem::size_of::<u32>();
    let chunks = [
        [1_i16, 2, 5, 6],
        [3_i16, 4, 7, 8],
        [9_i16, 10, 0, 0],
        [11_i16, 12, 0, 0],
    ];
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"II");
    bytes.extend_from_slice(&42_u16.to_le_bytes());
    bytes.extend_from_slice(&8_u32.to_le_bytes());
    bytes.extend_from_slice(&ENTRY_COUNT.to_le_bytes());
    for (tag, field_type, count, value) in [
        (256, 4, 1, 4),
        (257, 4, 1, 3),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (277, 3, 1, 1),
        (322, 4, 1, 2),
        (323, 4, 1, 2),
        (324, 4, 4, offsets_offset as u32),
        (325, 4, 4, counts_offset as u32),
        (339, 3, 1, 2),
    ] {
        push_ifd_entry(&mut bytes, tag, field_type, count, value);
    }
    bytes.extend_from_slice(&0_u32.to_le_bytes());
    for index in 0..4 {
        bytes.extend_from_slice(&((pixels_offset + index * 8) as u32).to_le_bytes());
    }
    for count in chunk_counts {
        bytes.extend_from_slice(&count.to_le_bytes());
    }
    for chunk in chunks {
        for value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

macro_rules! assert_layout {
    ($type:ty, $size:expr, {$($field:ident: $offset:expr),+ $(,)?}) => {{
        assert_eq!(std::mem::size_of::<$type>(), $size);
        assert_eq!(std::mem::align_of::<$type>(), 8);
        $(assert_eq!(std::mem::offset_of!($type, $field), $offset);)+
    }};
}

mod close_alias;
mod dataset_queries;
mod layout_cuda;
mod prepared_layout_write;
mod read_batch;
#[cfg(feature = "extension-sentinel2")]
mod surface_lut;

mod writer_session;
