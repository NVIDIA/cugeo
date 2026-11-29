// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const ORTHO_CUDA_ABI_VERSION: u32 = 2;
const ORTHO_RPC_VALUE_COUNT: usize = 92;
const ORTHO_DETAIL_FAILURE_COUNT: usize = 11;
const ORTHO_RPC_HAS_FOOTPRINT: u32 = 1;
const ORTHO_BOUNDS_HAS_VALID: u32 = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;

#[repr(C)]
struct GridParams {
    abi_size: u32,
    flags: u32,
    x: *mut f64,
    x_extent_bytes: usize,
    y: *mut f64,
    y_extent_bytes: usize,
    width: usize,
    height: usize,
    destination_x: usize,
    destination_y: usize,
    transform: [f64; 6],
}

#[repr(C)]
struct DemParams {
    abi_size: u32,
    flags: u32,
    dem: *const c_void,
    dem_extent_bytes: usize,
    dem_width: usize,
    dem_height: usize,
    dem_row_stride: usize,
    dem_pixel_stride: usize,
    validity: *const u8,
    validity_extent_bytes: usize,
    coordinate_x: *const f64,
    coordinate_x_extent_bytes: usize,
    coordinate_y: *const f64,
    coordinate_y_extent_bytes: usize,
    coordinate_status: *const u8,
    coordinate_status_extent_bytes: usize,
    height_out: *mut f64,
    height_out_extent_bytes: usize,
    detail_status: *mut u8,
    detail_status_extent_bytes: usize,
    count: usize,
    dem_origin_x: usize,
    dem_origin_y: usize,
    coordinate_to_dem_pixel: [f64; 6],
    has_nodata: u32,
    reserved: u32,
    nodata: f64,
    scale: f64,
    offset: f64,
}

#[repr(C)]
struct RpcParams {
    abi_size: u32,
    flags: u32,
    longitude_sample: *mut f64,
    longitude_sample_extent_bytes: usize,
    latitude_line: *mut f64,
    latitude_line_extent_bytes: usize,
    height: *const f64,
    height_extent_bytes: usize,
    terrain_status: *const u8,
    terrain_status_extent_bytes: usize,
    horizontal_status: *const u8,
    horizontal_status_extent_bytes: usize,
    detail_status: *mut u8,
    detail_status_extent_bytes: usize,
    public_status: *mut u8,
    public_status_extent_bytes: usize,
    count: usize,
    rpc: [f64; ORTHO_RPC_VALUE_COUNT],
    correction: [f64; 6],
    footprint_min_longitude: f64,
    footprint_min_latitude: f64,
    footprint_max_longitude: f64,
    footprint_max_latitude: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BoundsResult {
    abi_size: u32,
    flags: u32,
    valid_count: u64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    invalid_count: u64,
    detailed_status_counts: [u64; ORTHO_DETAIL_FAILURE_COUNT],
    reserved: u64,
}

#[repr(C)]
struct BoundsParams {
    abi_size: u32,
    flags: u32,
    x: *const f64,
    x_extent_bytes: usize,
    y: *const f64,
    y_extent_bytes: usize,
    detail_status: *mut u8,
    detail_status_extent_bytes: usize,
    public_status: *mut u8,
    public_status_extent_bytes: usize,
    source_width: usize,
    source_height: usize,
    interpolation: u32,
    reserved: u32,
    count: usize,
    scratch: *mut c_void,
    scratch_bytes: usize,
    result: *mut BoundsResult,
    result_extent_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SampleStatusResult {
    abi_size: u32,
    flags: u32,
    status_counts: [u64; 6],
    reserved: u64,
}

#[repr(C)]
struct SampleStatusParams {
    abi_size: u32,
    flags: u32,
    status: *const u8,
    status_extent_bytes: usize,
    count: usize,
    scratch: *mut c_void,
    scratch_bytes: usize,
    result: *mut SampleStatusResult,
    result_extent_bytes: usize,
}

/// Exact device scratch required for one geometry tile.
///
/// The base region is two fp64 coordinate arrays, one fp64 height array, and
/// one detailed-status byte (25 bytes per pixel). Alignment padding, the bounded
/// reduction workspace, and its fixed-size device result follow explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrthorectifyCudaScratchLayout {
    pub pixels: usize,
    pub x_offset: usize,
    pub y_offset: usize,
    pub heights_offset: usize,
    pub detailed_status_offset: usize,
    pub geometry_bytes: usize,
    pub reduction_offset: usize,
    pub reduction_bytes: usize,
    pub result_offset: usize,
    pub result_bytes: usize,
    pub bytes: usize,
    pub alignment: usize,
}

/// A caller-owned device DEM view, optionally rooted at a bounded full-grid ROI.
#[derive(Clone, Copy, Debug)]
pub struct OrthorectifyCudaTerrain {
    data: *const c_void,
    extent_bytes: usize,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
    dtype: TerrainDataType,
    validity: *const u8,
    validity_extent_bytes: usize,
    origin: (usize, usize),
}

/// Caller-owned device buffers for the final image-sampling phase.
#[derive(Clone, Copy, Debug)]
pub struct OrthorectifyCudaSampleIo {
    source: *const c_void,
    source_extent_bytes: usize,
    source_width: usize,
    source_height: usize,
    source_row_stride: usize,
    source_pixel_stride: usize,
    source_band_stride: usize,
    source_validity: *const u8,
    source_validity_extent_bytes: usize,
    destination: *mut c_void,
    destination_extent_bytes: usize,
    destination_width: usize,
    destination_height: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    destination_band_stride: usize,
    destination_validity: *mut u8,
    destination_validity_extent_bytes: usize,
    status: *mut u8,
    status_extent_bytes: usize,
}

/// Host-readable result materialized only after geometry completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrthorectifyCudaGeometryResult {
    pub tile: OrthorectifyTile,
    pub source_window: Option<PixelWindow>,
    pub eligible_pixels: u64,
    pub rejected_pixels: u64,
    /// Counts indexed by detailed status minus one (statuses 1 through 11).
    pub detailed_status_counts: [u64; ORTHO_DETAIL_FAILURE_COUNT],
    pub failures: OrthorectifyFailureCounts,
}

extern "C" {
    fn cugeo_raster_ortho_cuda_abi_version() -> u32;
    fn cugeo_raster_ortho_cuda_generate_grid(params: *const GridParams, stream: usize) -> c_int;
    fn cugeo_raster_ortho_cuda_sample_dem_i16(
        params: *const DemParams,
        interpolation: u32,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_ortho_cuda_sample_dem_i32(
        params: *const DemParams,
        interpolation: u32,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_ortho_cuda_sample_dem_f32(
        params: *const DemParams,
        interpolation: u32,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_ortho_cuda_sample_dem_f64(
        params: *const DemParams,
        interpolation: u32,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_ortho_cuda_evaluate_rpc00b(params: *const RpcParams, stream: usize) -> c_int;
    fn cugeo_raster_ortho_cuda_bounds_scratch_bytes(
        count: usize,
        scratch_bytes: *mut usize,
    ) -> c_int;
    fn cugeo_raster_ortho_cuda_reduce_bounds(params: *const BoundsParams, stream: usize) -> c_int;
    fn cugeo_raster_ortho_cuda_reduce_sample_status(
        params: *const SampleStatusParams,
        stream: usize,
    ) -> c_int;

    fn cudaMemcpyAsync(
        destination: *mut c_void,
        source: *const c_void,
        count: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
}
