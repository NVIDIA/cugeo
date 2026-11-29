// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[repr(C)]
struct RawInfo {
    library_version: u32,
    cudart_version: u32,
    width: u32,
    height: u32,
    planes: u32,
    channels: u32,
    sample_type: u32,
    sample_format: u32,
    precision: u32,
    codec: [c_char; 64],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct NativeBatchRequest {
    source_x: usize,
    source_y: usize,
    source_width: usize,
    source_height: usize,
    destination: *mut c_void,
    destination_extent: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NativeModuleIdentity {
    runtime_version: u32,
    extension_version: u32,
    extension_api_version: u32,
    canonical_path: [c_char; 4096],
    sha256: [u8; 32],
}

extern "C" {
    fn cugeo_raster_nvimagecodec_probe_impl(
        path: *const c_char,
        extension_path: *const c_char,
        source_x: usize,
        source_y: usize,
        source_width: usize,
        source_height: usize,
        output: *mut RawInfo,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_decode_impl(
        path: *const c_char,
        extension_path: *const c_char,
        source_x: usize,
        source_y: usize,
        source_width: usize,
        source_height: usize,
        destination: *mut c_void,
        destination_extent: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        dtype: u32,
        stream: usize,
        output: *mut *mut c_void,
        processing_status: *mut u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_decode_query_impl(
        value: *mut c_void,
        complete: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_decode_wait_impl(value: *mut c_void) -> c_int;
    fn cugeo_raster_nvimagecodec_decode_close_impl(value: *mut c_void) -> c_int;
    fn cugeo_raster_nvimagecodec_decode_processing_status_impl(
        value: *mut c_void,
        processing_status: *mut u32,
        status_count: *mut usize,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_prepare_impl(
        path: *const c_char,
        extension_path: *const c_char,
        stream: usize,
        native_width: usize,
        native_height: usize,
        native_bands: usize,
        output: *mut *mut c_void,
        module_identity: *mut NativeModuleIdentity,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_prepared_decode_batch_impl(
        prepared: *mut c_void,
        requests: *const NativeBatchRequest,
        request_count: u32,
        output: *mut *mut c_void,
        support_statuses: *mut u32,
        support_statuses_observed: *mut c_int,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_batch_decode_query_impl(
        value: *mut c_void,
        complete: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_batch_decode_wait_impl(value: *mut c_void) -> c_int;
    fn cugeo_raster_nvimagecodec_batch_processing_statuses_impl(
        value: *mut c_void,
        processing_statuses: *mut u32,
        status_count: *mut usize,
    ) -> c_int;
    fn cugeo_raster_nvimagecodec_batch_decode_close_impl(value: *mut c_void) -> c_int;
    fn cugeo_raster_nvimagecodec_prepared_release_impl(value: *mut c_void);
}
