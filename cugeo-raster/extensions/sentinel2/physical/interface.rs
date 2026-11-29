// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{c_char, c_void};

pub const INTERFACE: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Default)]
/// Current known native payload capacity and native peak, in bytes. Caller
/// configuration extent is external and unretained; opaque backing is unknown.
pub struct MemoryInfo {
    pub limit_bytes: usize,
    pub retained_bytes: usize,
    pub peak_bytes: usize,
    pub caller_bytes: usize,
    pub opaque: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GridRequest {
    pub band: u32,
    pub granule: usize,
    pub width: usize,
    pub height: usize,
    pub offsets: [f64; 2],
    pub steps: [f64; 2],
    /// Concurrent core storage excluded from native counters but included in
    /// admission against the model's cap.
    pub external_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PreparedView {
    pub rows: *const f64,
    pub raw: *const f64,
    pub raw_count: usize,
    pub source_shape: [usize; 2],
}

#[repr(C)]
pub struct DeviceGrid {
    pub rows: *const f64,
    pub raw: *const f64,
    pub heights: *const f64,
    pub tree: *const f64,
    pub metadata: *const f64,
    pub output: *mut f64,
    pub status: *mut u8,
    pub width: usize,
    pub height: usize,
    pub raw_count: usize,
    pub pixel_offset: f64,
    pub pixel_step: f64,
    pub tiles: i32,
}
pub type DeviceLaunch = unsafe extern "C" fn(*const DeviceGrid, usize) -> i32;

// This private, size-checked table crosses only the separately built physics
// boundary. It contains no core handle, allocator, callback or provider ABI.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Api {
    pub size: usize,
    pub version: u32,
    pub prepare:
        unsafe extern "C" fn(*const u8, usize, usize, *mut *mut c_void, *mut c_char, usize) -> u32,
    pub close: unsafe extern "C" fn(*mut c_void),
    pub inspect: unsafe extern "C" fn(*const c_void, *mut c_char, usize, *mut usize) -> u32,
    pub grid_prepare: unsafe extern "C" fn(
        *const c_void,
        *const GridRequest,
        *mut *mut c_void,
        *mut PreparedView,
        *mut c_char,
        usize,
    ) -> u32,
    pub grid_close: unsafe extern "C" fn(*mut c_void),
    pub memory: unsafe extern "C" fn(*const c_void, *const c_void, *mut MemoryInfo) -> u32,
    pub device_layout: Option<unsafe extern "C" fn(*mut usize, usize) -> u32>,
    pub device_prepare: Option<unsafe extern "C" fn() -> i32>,
    pub device_enqueue: Option<DeviceLaunch>,
}
