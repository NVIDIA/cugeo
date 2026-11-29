// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{c_char, c_void};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Error {
    pub abi_size: u32,
    pub code: u32,
    pub message: [c_char; 512],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Raster {
    pub abi_size: u32,
    pub dtype: u32,
    pub data: *mut c_void,
    pub extent_bytes: usize,
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub row_stride_bytes: usize,
    pub pixel_stride_bytes: usize,
    pub band_stride_bytes: usize,
}

#[repr(C)]
pub struct WarpOptions {
    pub abi_size: u32,
    pub source_width: usize,
    pub source_height: usize,
    pub destination_width: usize,
    pub destination_height: usize,
    pub bands: usize,
    pub dtype: u32,
    pub interpolation: u32,
    pub destination_to_source: [f64; 6],
    pub has_source_nodata: u32,
    pub reserved: u32,
    pub source_nodata: f64,
    pub output_fill: f64,
    pub nodata_policy: u32,
    pub invalid_output_policy: u32,
}

#[repr(C)]
pub struct LayoutCopyIo {
    pub abi_size: u32,
    pub flags: u32,
    pub source_residency: u32,
    pub destination_residency: u32,
    pub source: Raster,
    pub destination: Raster,
    pub reserved: [u64; 4],
}

#[repr(C)]
pub struct LayoutCopyReceipt {
    pub abi_size: u32,
    pub flags: u32,
    pub source_layout: u32,
    pub destination_layout: u32,
    pub source_residency: u32,
    pub destination_residency: u32,
    pub backend: u32,
    pub path: u32,
    pub logical_bytes: u64,
    pub output_bytes: u64,
    pub conversion_bytes: u64,
    pub copy_bytes: u64,
    pub allocation_count: u64,
    pub allocated_bytes: u64,
    pub host_to_device_transfer_bytes: u64,
    pub device_to_host_transfer_bytes: u64,
    pub device_to_device_copy_bytes: u64,
    pub execution_time_ns: u64,
    pub reserved: [u64; 4],
}

#[repr(C)]
pub struct WarpIo {
    pub abi_size: u32,
    pub reserved: u32,
    pub source: Raster,
    pub destination: Raster,
    pub source_validity: *const u8,
    pub source_validity_bytes: usize,
    pub destination_validity: *mut u8,
    pub destination_validity_bytes: usize,
    pub status: *mut u8,
    pub status_bytes: usize,
    pub destination_x: usize,
    pub destination_y: usize,
}

#[link(name = "cugeo_raster")]
extern "C" {
    pub fn cugeo_raster_layout_copy_host_v1(
        io: *const LayoutCopyIo,
        receipt: *mut LayoutCopyReceipt,
        error: *mut Error,
    ) -> u32;
    pub fn cugeo_raster_plan_create(
        options: *const WarpOptions,
        output: *mut *mut c_void,
        error: *mut Error,
    ) -> u32;
    pub fn cugeo_raster_plan_release(plan: *mut c_void);
    pub fn cugeo_raster_warp_host(plan: *const c_void, io: *const WarpIo, error: *mut Error)
        -> u32;
}
