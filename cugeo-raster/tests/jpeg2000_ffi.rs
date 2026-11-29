// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(not(any(feature = "nvimagecodec", feature = "nvjpeg2k")))]

use cugeo_raster::ABI_VERSION;
use std::ffi::{c_char, c_void, CString};
use std::ptr;

const UNSUPPORTED: u32 = 2;
const SUCCESS: u32 = 0;

#[repr(C)]
struct CError {
    abi_size: u32,
    code: u32,
    message: [c_char; 512],
}

impl CError {
    fn new() -> Self {
        Self {
            abi_size: std::mem::size_of::<Self>() as u32,
            code: 0,
            message: [0; 512],
        }
    }
}

#[repr(C)]
struct Jpeg2000InfoV1 {
    abi_size: u32,
    flags: u32,
    container: u32,
    metadata_authority: u32,
    dtype: u32,
    precision: u32,
    width: u64,
    height: u64,
    components: u64,
    codec: u32,
    reserved0: u32,
    tile_width: u64,
    tile_height: u64,
    tile_x_origin: u64,
    tile_y_origin: u64,
    tiles_x: u64,
    tiles_y: u64,
}

impl Jpeg2000InfoV1 {
    fn new() -> Self {
        Self {
            abi_size: std::mem::size_of::<Self>() as u32,
            flags: 0,
            container: u32::MAX,
            metadata_authority: u32::MAX,
            dtype: u32::MAX,
            precision: u32::MAX,
            width: u64::MAX,
            height: u64::MAX,
            components: u64::MAX,
            codec: u32::MAX,
            reserved0: 0,
            tile_width: 0,
            tile_height: 0,
            tile_x_origin: 0,
            tile_y_origin: 0,
            tiles_x: 0,
            tiles_y: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PrepareOptionsV1 {
    abi_size: u32,
    flags: u32,
    backend_policy: u32,
    device_scratch_kind: u32,
    pinned_scratch_kind: u32,
    reserved0: u32,
    context: usize,
    stream: usize,
    max_compressed_bytes: u64,
    device_scratch_capacity_bytes: u64,
    pinned_scratch_capacity_bytes: u64,
    reserved: [u64; 4],
    pool: *const c_void,
    band_indexes: *const u32,
    band_index_count: usize,
}

#[repr(C, align(8))]
struct PrepareReceiptV1 {
    abi_size: u32,
    flags: u32,
    schema_version: u32,
    parser: u32,
    container: u32,
    metadata_authority: u32,
    codec: u32,
    backend_policy: u32,
    first_rejection: u32,
    fallback: u32,
    bytes: [u8; 192],
}

unsafe extern "C" {
    fn cugeo_raster_jpeg2000_source_open_v1(
        path: *const c_char,
        output: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_jpeg2000_source_close_v1(source: *mut *mut c_void, error: *mut CError) -> u32;
    fn cugeo_raster_jpeg2000_source_info_v1(
        source: *const c_void,
        info: *mut Jpeg2000InfoV1,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_jpeg2000_source_read_device_v1(
        source: *const c_void,
        window: *const c_void,
        destination: *const c_void,
        stream: usize,
        band_indexes: *const u32,
        band_index_count: usize,
        output: *mut *mut c_void,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_jpeg2000_source_release(source: *mut c_void);
    fn cugeo_raster_jpeg2000_prepare_device_v1(
        source: *const c_void,
        options: *const PrepareOptionsV1,
        device_resource: *const c_void,
        pinned_resource: *const c_void,
        output: *mut *mut c_void,
        receipt: *mut PrepareReceiptV1,
        error: *mut CError,
    ) -> u32;
}

#[test]
fn native_source_is_feature_independent_and_direct_symbols_are_stable_stubs() {
    assert_eq!(ABI_VERSION, 8);
    let path = CString::new("tests/data/jpeg2000/raw_u8_c1.j2k").unwrap();
    let mut source = 1usize as *mut c_void;
    let mut error = CError::new();
    let status =
        unsafe { cugeo_raster_jpeg2000_source_open_v1(path.as_ptr(), &mut source, &mut error) };
    assert_eq!(status, SUCCESS);
    assert!(!source.is_null());

    let mut info = Jpeg2000InfoV1::new();
    error = CError::new();
    let status = unsafe { cugeo_raster_jpeg2000_source_info_v1(source, &mut info, &mut error) };
    assert_eq!(status, SUCCESS);
    assert_eq!(
        info.abi_size as usize,
        std::mem::size_of::<Jpeg2000InfoV1>()
    );
    assert_eq!(
        (
            info.flags,
            info.container,
            info.metadata_authority,
            info.dtype,
            info.precision,
            info.width,
            info.height,
            info.components,
            info.codec,
        ),
        (0, 2, 0, 1, 8, 32, 24, 1, 1)
    );
    assert_eq!(
        (
            info.tile_width,
            info.tile_height,
            info.tile_x_origin,
            info.tile_y_origin,
            info.tiles_x,
            info.tiles_y,
        ),
        (32, 24, 0, 0, 1, 1)
    );

    let mut decode = 1usize as *mut c_void;
    error = CError::new();
    let status = unsafe {
        cugeo_raster_jpeg2000_source_read_device_v1(
            ptr::null(),
            ptr::null(),
            ptr::null(),
            3,
            ptr::null(),
            0,
            &mut decode,
            &mut error,
        )
    };
    assert_eq!(status, UNSUPPORTED);
    assert!(decode.is_null());
    assert_eq!(error.code, UNSUPPORTED);

    let options = PrepareOptionsV1 {
        abi_size: std::mem::size_of::<PrepareOptionsV1>() as u32,
        flags: 0,
        backend_policy: 2,
        device_scratch_kind: 0,
        pinned_scratch_kind: 0,
        reserved0: 0,
        context: 3,
        stream: 4,
        max_compressed_bytes: 1 << 20,
        device_scratch_capacity_bytes: 0,
        pinned_scratch_capacity_bytes: 0,
        reserved: [0; 4],
        pool: ptr::null(),
        band_indexes: ptr::null(),
        band_index_count: 0,
    };
    let mut prepared = 1usize as *mut c_void;
    let mut receipt = PrepareReceiptV1 {
        abi_size: std::mem::size_of::<PrepareReceiptV1>() as u32,
        flags: 0,
        schema_version: 0,
        parser: 0,
        container: 0,
        metadata_authority: 0,
        codec: 0,
        backend_policy: 0,
        first_rejection: 0,
        fallback: 0,
        bytes: [0; 192],
    };
    error = CError::new();
    let status = unsafe {
        cugeo_raster_jpeg2000_prepare_device_v1(
            source,
            &options,
            ptr::null(),
            ptr::null(),
            &mut prepared,
            &mut receipt,
            &mut error,
        )
    };
    assert_eq!(status, UNSUPPORTED);
    assert!(prepared.is_null());
    assert_eq!(receipt.backend_policy, 2);
    assert_eq!(receipt.first_rejection, 1);
    assert_eq!(receipt.fallback, 0);

    prepared = 1usize as *mut c_void;
    receipt = PrepareReceiptV1 {
        abi_size: std::mem::size_of::<PrepareReceiptV1>() as u32,
        flags: 0,
        schema_version: 0,
        parser: 0,
        container: 0,
        metadata_authority: 0,
        codec: 0,
        backend_policy: 0,
        first_rejection: 0,
        fallback: 0,
        bytes: [0; 192],
    };
    error = CError::new();
    let status = unsafe {
        cugeo_raster_jpeg2000_prepare_device_v1(
            source,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            &mut prepared,
            &mut receipt,
            &mut error,
        )
    };
    assert_ne!(status, SUCCESS);
    assert!(prepared.is_null());
    assert_eq!(receipt.first_rejection, 16);

    let mut invalid_options = options;
    invalid_options.reserved[0] = 1;
    prepared = 1usize as *mut c_void;
    receipt.first_rejection = 0;
    error = CError::new();
    let status = unsafe {
        cugeo_raster_jpeg2000_prepare_device_v1(
            source,
            &invalid_options,
            ptr::null(),
            ptr::null(),
            &mut prepared,
            &mut receipt,
            &mut error,
        )
    };
    assert_ne!(status, SUCCESS);
    assert!(prepared.is_null());
    assert_eq!(receipt.first_rejection, 16);

    error = CError::new();
    let status = unsafe { cugeo_raster_jpeg2000_source_close_v1(&mut source, &mut error) };
    assert_eq!(status, SUCCESS);
    assert!(source.is_null());

    unsafe { cugeo_raster_jpeg2000_source_release(ptr::null_mut()) };
}
