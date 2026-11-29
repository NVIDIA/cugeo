// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional dependency-free Apache Arrow C Data and C Device ABI types, stream
//! adapters and release helpers.
//!
//! The ABI structures match Arrow's canonical definitions.
//!
//! Module map: `owned` (the `release_*` helpers for producer base structures),
//! `stream` (one-batch C streams, the producer stream reader and deep schema
//! copies).

mod owned;
mod stream;

pub use owned::{release_array, release_device_array, release_schema};
pub use stream::{
    copy_schema, device_batch_stream, one_batch_stream, one_device_batch_stream, ArrowArrayStream,
    ArrowDeviceArrayStream, ArrowStreamError, ArrowStreamReader, DeviceBatchSource, SchemaCopy,
};

use serde::Serialize;
use std::{
    ffi::{c_char, c_void},
    fmt, ptr,
};

pub const ARROW_FLAG_DICTIONARY_ORDERED: i64 = 1;
pub const ARROW_FLAG_NULLABLE: i64 = 2;
pub const ARROW_FLAG_MAP_KEYS_SORTED: i64 = 4;
pub const ARROW_DEVICE_CPU: i32 = 1;
pub const ARROW_DEVICE_CUDA: i32 = 2;
pub const ARROW_DEVICE_CUDA_HOST: i32 = 3;
pub const ARROW_DEVICE_OPENCL: i32 = 4;
pub const ARROW_DEVICE_VULKAN: i32 = 7;
pub const ARROW_DEVICE_METAL: i32 = 8;
pub const ARROW_DEVICE_VPI: i32 = 9;
pub const ARROW_DEVICE_ROCM: i32 = 10;
pub const ARROW_DEVICE_ROCM_HOST: i32 = 11;
pub const ARROW_DEVICE_EXT_DEV: i32 = 12;
pub const ARROW_DEVICE_CUDA_MANAGED: i32 = 13;
pub const ARROW_DEVICE_ONEAPI: i32 = 14;
pub const ARROW_DEVICE_WEBGPU: i32 = 15;
pub const ARROW_DEVICE_HEXAGON: i32 = 16;

pub type ArrowSchemaRelease = unsafe extern "C" fn(*mut ArrowSchema);
pub type ArrowArrayRelease = unsafe extern "C" fn(*mut ArrowArray);

/// Canonical Arrow C Data Interface schema layout.
#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<ArrowSchemaRelease>,
    pub private_data: *mut c_void,
}

impl Default for ArrowSchema {
    fn default() -> Self {
        Self {
            format: ptr::null(),
            name: ptr::null(),
            metadata: ptr::null(),
            flags: 0,
            n_children: 0,
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

/// Canonical Arrow C Data Interface array layout.
#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<ArrowArrayRelease>,
    pub private_data: *mut c_void,
}

impl Default for ArrowArray {
    fn default() -> Self {
        Self {
            length: 0,
            null_count: 0,
            offset: 0,
            n_buffers: 0,
            n_children: 0,
            buffers: ptr::null_mut(),
            children: ptr::null_mut(),
            dictionary: ptr::null_mut(),
            release: None,
            private_data: ptr::null_mut(),
        }
    }
}

/// Canonical Arrow C Device Data Interface array layout.
#[repr(C)]
pub struct ArrowDeviceArray {
    pub array: ArrowArray,
    pub device_id: i64,
    pub device_type: i32,
    pub sync_event: *mut c_void,
    pub reserved: [i64; 3],
}

impl Default for ArrowDeviceArray {
    fn default() -> Self {
        Self {
            array: ArrowArray::default(),
            device_id: -1,
            device_type: ARROW_DEVICE_CPU,
            sync_event: ptr::null_mut(),
            reserved: [0; 3],
        }
    }
}

/// Stable, bounded Arrow adapter failures.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrowErrorCode {
    Released,
    InvalidSchema,
}

/// Error context contains only stable categories and bounded numeric positions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ArrowError {
    code: ArrowErrorCode,
    field: Option<usize>,
}

impl ArrowError {
    const fn new(code: ArrowErrorCode) -> Self {
        Self { code, field: None }
    }

    const fn at(mut self, field: usize) -> Self {
        self.field = Some(field);
        self
    }

    pub const fn code(&self) -> ArrowErrorCode {
        self.code
    }

    pub const fn field(&self) -> Option<usize> {
        self.field
    }
}

impl fmt::Display for ArrowError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Arrow adapter error: {:?}", self.code)?;
        if let Some(field) = self.field {
            write!(formatter, ", field {field}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ArrowError {}
