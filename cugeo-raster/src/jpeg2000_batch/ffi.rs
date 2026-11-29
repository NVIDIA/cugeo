// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

extern "C" {
    fn cudaHostAlloc(pointer: *mut *mut c_void, bytes: usize, flags: u32) -> c_int;
    fn cudaFreeHost(pointer: *mut c_void) -> c_int;
    fn cugeo_raster_layout_cuda_malloc_impl(bytes: usize, pointer: *mut *mut c_void) -> c_int;
    fn cugeo_raster_layout_cuda_free_impl(pointer: *mut c_void) -> c_int;
    fn cugeo_raster_jpeg2000_batch_gather_enqueue_impl(
        params: *const NativeGatherParams,
        stream: usize,
        mapping_host: *const u32,
        mapping_device: *mut c_void,
        execution: *mut *mut c_void,
    ) -> c_int;
    fn cugeo_raster_jpeg2000_batch_gather_execution_wait_impl(execution: *mut c_void) -> c_int;
    fn cugeo_raster_jpeg2000_batch_gather_execution_query_impl(
        execution: *mut c_void,
        complete: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_jpeg2000_batch_gather_execution_release_impl(execution: *mut c_void) -> c_int;
}

#[repr(C)]
struct NativeGatherParams {
    tile_arena: *const c_void,
    destination: *mut c_void,
    tile_slots: *const u32,
    source_x: *const u32,
    source_y: *const u32,
    destination_requests: *const u32,
    request_count: usize,
    total_destination_requests: usize,
    chip_width: usize,
    chip_height: usize,
    source_bands: usize,
    output_bands: usize,
    band_map: *const u32,
    tile_width: usize,
    tile_height: usize,
    tile_slot_count: usize,
    tile_slot_stride: usize,
    tile_row_stride: usize,
    tile_pixel_stride: usize,
    tile_band_stride: usize,
    tile_arena_extent: usize,
    destination_batch_stride: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    destination_band_stride: usize,
    destination_extent: usize,
    dtype: u32,
    destination_layout: u32,
    destination_dtype: u32,
    reserved: [u32; 2],
}

const _: [(); 232] = [(); std::mem::size_of::<NativeGatherParams>()];
