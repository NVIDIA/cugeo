// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NativeAllocatorResourceStats {
    hard_capacity_bytes: u64,
    configured_pool_max_size_bytes: u64,
    record_capacity: u64,
    allocation_calls: u64,
    successful_allocations: u64,
    free_calls: u64,
    successful_frees: u64,
    requested_bytes: u64,
    freed_bytes: u64,
    current_bytes: u64,
    peak_bytes: u64,
    largest_request_bytes: u64,
    allocation_failures: u64,
    free_failures: u64,
    tracker_failures: u64,
    invalid_free_count: u64,
    pending_frees: u64,
    epoch_start_bytes: u64,
    epoch_allocation_calls: u64,
    epoch_free_calls: u64,
    epoch_requested_bytes: u64,
    epoch_peak_bytes: u64,
    epoch_failures: u64,
    epoch_tracker_failures: u64,
    pool_reserved_current: u64,
    pool_reserved_high: u64,
    pool_used_current: u64,
    pool_used_high: u64,
    pool_attribute_failures: u64,
    pool_max_size_enabled: u64,
    pool_max_size_exact_bytes: u64,
    location_kind: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NativeAllocatorStats {
    device: NativeAllocatorResourceStats,
    pinned: NativeAllocatorResourceStats,
    bounded: u64,
    context: u64,
    device_ordinal: u64,
    stream: u64,
    generation: u64,
    active_generation: u64,
    completion_snapshot: u64,
}

const NVTIFF_SCALAR_RECORD_BUDGET_EXCEEDED: c_int = 2003;
const NVTIFF_DECODER_WOULD_BLOCK: c_int = 2004;

extern "C" {
    #[cfg(test)]
    fn cugeo_raster_nvtiff_error_for_test_impl(
        status: c_int,
        raw_status: *mut c_int,
        error: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvtiff_scalar_record_bytes_impl(output: *mut usize) -> c_int;
    fn cugeo_raster_nvtiff_clear_caller_impl(handle: *mut c_void);
    fn cugeo_raster_nvtiff_rebind_impl(
        handle: *mut c_void,
        path: *const c_char,
        stream: usize,
        ifd_offset: usize,
        width: usize,
        height: usize,
        bands: usize,
        bits: *const u16,
        formats: *const u32,
        planar: u32,
        compression: u32,
        photometric: u32,
        error: *mut c_char,
        capacity: usize,
        raw_status: *mut c_int,
    ) -> c_int;

    fn cugeo_raster_nvtiff_prepare_bounded_impl(
        path: *const c_char,
        stream: usize,
        native_ifd_offset: usize,
        native_width: usize,
        native_height: usize,
        native_bands: usize,
        native_bits_per_sample: *const u16,
        native_sample_format: *const u32,
        native_planar_configuration: u32,
        native_compression: u32,
        native_photometric: u32,
        device_capacity: usize,
        pinned_capacity: usize,
        record_capacity: usize,
        output: *mut *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
        raw_status: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvtiff_prepare_resources_impl(
        path: *const c_char,
        stream: usize,
        native_ifd_offset: usize,
        native_width: usize,
        native_height: usize,
        native_bands: usize,
        native_bits_per_sample: *const u16,
        native_sample_format: *const u32,
        native_planar_configuration: u32,
        native_compression: u32,
        native_photometric: u32,
        device_resource: *mut c_void,
        pinned_resource: *mut c_void,
        output: *mut *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
        raw_status: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvtiff_prepared_decode_impl(
        prepared: *mut c_void,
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
        admitted_record_bytes: usize,
        output: *mut *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvtiff_prepared_decode_batch_impl(
        prepared: *mut c_void,
        requests: *const NativeBatchRequest,
        request_count: u32,
        output: *mut *mut c_void,
        raw_status: *mut c_int,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvtiff_prepared_allocator_stats_impl(
        prepared: *mut c_void,
        output: *mut NativeAllocatorStats,
    ) -> c_int;
    fn cugeo_raster_nvtiff_decode_allocator_stats_impl(
        decode: *mut c_void,
        output: *mut NativeAllocatorStats,
    ) -> c_int;
    #[cfg(test)]
    fn cugeo_raster_nvtiff_prepared_allocator_free_validation_impl(
        prepared: *mut c_void,
        pinned: c_int,
        output: *mut NativeAllocatorStats,
    ) -> c_int;
    #[cfg(test)]
    fn cugeo_raster_nvtiff_prepared_set_generation_for_test_impl(
        prepared: *mut c_void,
        next_generation: u64,
    ) -> c_int;
    #[cfg(test)]
    fn cugeo_raster_nvtiff_prepared_probe_ifd_offsets_for_test_impl(
        prepared: *mut c_void,
        ifd_offsets: *const usize,
        count: u32,
    ) -> c_int;
    fn cugeo_raster_nvtiff_prepared_release_impl(value: *mut c_void);
    fn cugeo_raster_nvtiff_decode_query_impl(value: *mut c_void, complete: *mut c_int) -> c_int;
    fn cugeo_raster_nvtiff_decode_wait_impl(value: *mut c_void) -> c_int;
    fn cugeo_raster_nvtiff_decode_close_impl(value: *mut c_void) -> c_int;
}
