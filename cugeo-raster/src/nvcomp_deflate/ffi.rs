// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

extern "C" {
    fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int;
    fn cudaFreeHost(pointer: *mut c_void) -> c_int;
    fn cudaEventCreate(event: *mut *mut c_void) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    fn cudaEventSynchronize(event: *mut c_void) -> c_int;
    fn cudaEventQuery(event: *mut c_void) -> c_int;
    fn cudaEventElapsedTime(milliseconds: *mut f32, start: *mut c_void, end: *mut c_void) -> c_int;
    fn cugeo_raster_nvcomp_deflate_load_impl(message: *mut u8, capacity: usize) -> c_int;
    fn cugeo_raster_nvcomp_deflate_input_alignment_impl(alignment: *mut usize) -> c_int;
    fn cugeo_raster_nvcomp_deflate_temp_bytes_impl(
        decode_count: usize,
        max_chunk_bytes: usize,
        total_bytes: usize,
        temp_bytes: *mut usize,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_nvcomp_deflate_enqueue_impl(
        launch: *const NativeLaunch,
        temp: *mut c_void,
        temp_bytes: usize,
        stream: usize,
    ) -> c_int;
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TileDescriptor {
    output_offset: u64,
    decode_index: u32,
    host_code: u32,
    expected_bytes: u32,
    expected_adler: u32,
    row_samples: u32,
    rows: u32,
    predictor: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PieceDescriptor {
    tile: u32,
    request: u32,
    source_x: u32,
    source_y: u32,
    destination_x: u32,
    destination_y: u32,
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RequestDescriptor {
    sample_type: u32,
    reserved: u32,
    destination: u64,
    row_stride_bytes: u64,
    pixel_stride_bytes: u64,
    first_piece: u32,
    piece_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TileResult {
    code: u32,
    nvcomp_status: i32,
    actual_bytes: u64,
    computed_adler: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RequestResult {
    code: u32,
    failed_tile_count: u32,
    first_failed_tile: u32,
    first_failed_code: u32,
}

#[repr(C)]
struct NativeLaunch {
    host_upload: *const c_void,
    device_upload: *mut c_void,
    upload_bytes: usize,
    device_input_pointers: *const c_void,
    device_input_bytes: *const c_void,
    device_output_capacities: *const c_void,
    device_output_pointers: *const c_void,
    decode_count: usize,
    device_tiles: *const c_void,
    tile_count: usize,
    device_pieces: *const c_void,
    piece_count: usize,
    device_requests: *const c_void,
    request_count: usize,
    device_tile_arena: *mut c_void,
    device_actual_bytes: *mut c_void,
    device_statuses: *mut c_void,
    device_tile_results: *mut c_void,
    device_request_results: *mut c_void,
    host_tile_results: *mut c_void,
    host_request_results: *mut c_void,
    started: *mut c_void,
    finished: *mut c_void,
}
