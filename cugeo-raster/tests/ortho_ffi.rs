// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod common;

use common::rpc::identity_rpc_values;
use cugeo_raster::ABI_VERSION;
use std::ffi::{c_char, c_void};
use std::ptr;

const SUCCESS: u32 = 0;
const INVALID_ARGUMENT: u32 = 1;
const UNSUPPORTED: u32 = 2;
#[cfg(feature = "orthorect")]
const BUFFER_ERROR: u32 = 3;
#[cfg(not(all(feature = "cuda", feature = "orthorect")))]
const CUDA_UNAVAILABLE: u32 = 5;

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

    fn message(&self) -> String {
        String::from_utf8(
            self.message
                .iter()
                .map(|value| value.to_ne_bytes()[0])
                .take_while(|value| *value != 0)
                .collect(),
        )
        .unwrap()
    }
}

#[repr(C)]
struct RpcV1 {
    abi_size: u32,
    flags: u32,
    values: [f64; 92],
    reserved: [u64; 4],
}

#[repr(C)]
struct TerrainOptionsV1 {
    abi_size: u32,
    flags: u32,
    width: usize,
    height: usize,
    transform: [f64; 6],
    crs: *const c_char,
    interpolation: u32,
    dtype: u32,
    has_nodata: u32,
    units: u32,
    vertical_reference: u32,
    reserved0: u32,
    reserved1: u32,
    scale: f64,
    offset: f64,
    nodata: f64,
    reserved: [u64; 4],
}

#[repr(C)]
struct OrthoOptionsV1 {
    abi_size: u32,
    flags: u32,
    source_width: usize,
    source_height: usize,
    source_bands: usize,
    source_dtype: u32,
    interpolation: u32,
    destination_width: usize,
    destination_height: usize,
    destination_transform: [f64; 6],
    destination_crs: *const c_char,
    has_source_nodata: u32,
    source_nodata: f64,
    output_fill: f64,
    terrain_grid_directory: *const c_char,
    terrain_coordinate_epoch: f64,
    terrain_vertical_crs: *const c_char,
    has_terrain_coordinate_epoch: u32,
    reserved: [u64; 1],
}

#[repr(C)]
struct TerrainIoV1 {
    abi_size: u32,
    flags: u32,
    data: *mut c_void,
    extent_bytes: usize,
    origin_x: usize,
    origin_y: usize,
    width: usize,
    height: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    dtype: u32,
    reserved0: u32,
    validity: *const u8,
    validity_bytes: usize,
    reserved: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Raster {
    abi_size: u32,
    dtype: u32,
    data: *mut c_void,
    extent_bytes: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
}

#[repr(C)]
struct OrthoIoV1 {
    abi_size: u32,
    flags: u32,
    has_source: u32,
    reserved0: u32,
    source: Raster,
    source_origin_x: usize,
    source_origin_y: usize,
    destination: Raster,
    source_validity: *const u8,
    source_validity_bytes: usize,
    destination_validity: *mut u8,
    destination_validity_bytes: usize,
    status: *mut u8,
    status_bytes: usize,
    reserved: [u64; 4],
}

#[repr(C)]
struct OrthoResultV1 {
    abi_size: u32,
    flags: u32,
    tile_x: usize,
    tile_y: usize,
    tile_width: usize,
    tile_height: usize,
    has_source_window: u32,
    has_source_origin: u32,
    source_x: usize,
    source_y: usize,
    source_width: usize,
    source_height: usize,
    source_origin_x: usize,
    source_origin_y: usize,
    valid_pixels: u64,
    horizontal_coordinate_failures: u64,
    terrain_coordinate_failures: u64,
    terrain_coverage_failures: u64,
    terrain_nodata_failures: u64,
    terrain_vertical_failures: u64,
    sensor_footprint_failures: u64,
    sensor_numerical_failures: u64,
    source_coverage_failures: u64,
    source_nodata_failures: u64,
    reserved: [u64; 4],
}

enum Sensor {}
enum Terrain {}
enum Plan {}
enum FilePlan {}
enum FileExecution {}
#[cfg(all(feature = "orthorect", not(feature = "cuda")))]
enum Prepared {}
#[cfg(not(all(feature = "cuda", feature = "orthorect")))]
enum CudaExecution {}

#[repr(C)]
struct OrthoCudaFileArenaV1 {
    abi_size: u32,
    flags: u32,
    terrain: *mut c_void,
    terrain_extent_bytes: usize,
    scratch: *mut c_void,
    scratch_extent_bytes: usize,
    image: *mut c_void,
    image_extent_bytes: usize,
    image_row_stride_bytes: usize,
    image_pixel_stride_bytes: usize,
    image_band_stride_bytes: usize,
    status: *mut u8,
    status_extent_bytes: usize,
    validity: *mut u8,
    validity_extent_bytes: usize,
    reserved: [u64; 4],
}

unsafe extern "C" {
    fn cugeo_raster_sensor_model_create_rpc(
        options: *const RpcV1,
        correction: *const f64,
        output: *mut *mut Sensor,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_sensor_model_release(sensor: *mut Sensor);
    fn cugeo_raster_terrain_plan_create_raster(
        options: *const TerrainOptionsV1,
        output: *mut *mut Terrain,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_terrain_plan_release(terrain: *mut Terrain);
    fn cugeo_raster_orthorect_plan_create(
        sensor: *const Sensor,
        terrain: *const Terrain,
        options: *const OrthoOptionsV1,
        output: *mut *mut Plan,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_orthorect_plan_release(plan: *mut Plan);
    fn cugeo_raster_orthorect_file_execute_cuda(
        plan: *const FilePlan,
        context: usize,
        stream: usize,
        maximum_pixels: usize,
        arena: *const OrthoCudaFileArenaV1,
        output: *const c_void,
        cancellation: *const c_void,
        execution: *mut *mut FileExecution,
        error: *mut CError,
    ) -> u32;
    #[cfg(feature = "orthorect")]
    fn cugeo_raster_orthorect_host(
        plan: *const Plan,
        terrain: *const TerrainIoV1,
        io: *const OrthoIoV1,
        result: *mut OrthoResultV1,
        error: *mut CError,
    ) -> u32;
    #[cfg(all(feature = "orthorect", not(feature = "cuda")))]
    fn cugeo_raster_orthorect_prepare_cuda(
        plan: *const Plan,
        context: usize,
        maximum_pixels: usize,
        output: *mut *mut Prepared,
        error: *mut CError,
    ) -> u32;
    #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
    fn cugeo_raster_orthorect_cuda_result_transfer_bytes(
        bytes: *mut usize,
        error: *mut CError,
    ) -> u32;
    #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
    fn cugeo_raster_orthorect_execution_result(
        execution: *const CudaExecution,
        result: *mut OrthoResultV1,
        error: *mut CError,
    ) -> u32;
    #[cfg(not(all(feature = "cuda", feature = "orthorect")))]
    fn cugeo_raster_orthorect_execution_release(
        execution: *mut CudaExecution,
        error: *mut CError,
    ) -> u32;
}

fn identity_rpc_v1() -> RpcV1 {
    RpcV1 {
        abi_size: std::mem::size_of::<RpcV1>() as u32,
        flags: 0,
        values: identity_rpc_values(),
        reserved: [0; 4],
    }
}

fn terrain_options() -> TerrainOptionsV1 {
    TerrainOptionsV1 {
        abi_size: std::mem::size_of::<TerrainOptionsV1>() as u32,
        flags: 0,
        width: 3,
        height: 2,
        transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        crs: c"EPSG:4326".as_ptr(),
        interpolation: 1,
        dtype: 1,
        has_nodata: 0,
        units: 1,
        vertical_reference: 1,
        reserved0: 0,
        reserved1: 0,
        scale: 1.0,
        offset: 0.0,
        nodata: 0.0,
        reserved: [0; 4],
    }
}

fn ortho_options() -> OrthoOptionsV1 {
    OrthoOptionsV1 {
        abi_size: std::mem::size_of::<OrthoOptionsV1>() as u32,
        flags: 0,
        source_width: 3,
        source_height: 2,
        source_bands: 1,
        source_dtype: 1,
        interpolation: 1,
        destination_width: 3,
        destination_height: 2,
        destination_transform: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        destination_crs: c"EPSG:4326".as_ptr(),
        has_source_nodata: 0,
        source_nodata: 0.0,
        output_fill: 255.0,
        terrain_grid_directory: ptr::null(),
        terrain_coordinate_epoch: 0.0,
        terrain_vertical_crs: ptr::null(),
        has_terrain_coordinate_epoch: 0,
        reserved: [0; 1],
    }
}

unsafe fn create_owners() -> (*mut Sensor, *mut Terrain, *mut Plan) {
    let mut sensor = ptr::null_mut();
    let mut terrain = ptr::null_mut();
    let mut plan = ptr::null_mut();
    let mut error = CError::new();
    assert_eq!(
        cugeo_raster_sensor_model_create_rpc(
            &identity_rpc_v1(),
            ptr::null(),
            &mut sensor,
            &mut error
        ),
        SUCCESS,
        "{}",
        error.message()
    );
    assert_eq!(
        cugeo_raster_terrain_plan_create_raster(&terrain_options(), &mut terrain, &mut error),
        SUCCESS,
        "{}",
        error.message()
    );
    let expected = if cfg!(feature = "orthorect") {
        SUCCESS
    } else {
        UNSUPPORTED
    };
    assert_eq!(
        cugeo_raster_orthorect_plan_create(
            sensor,
            terrain,
            &ortho_options(),
            &mut plan,
            &mut error,
        ),
        expected,
        "{}",
        error.message()
    );
    (sensor, terrain, plan)
}

#[cfg(feature = "orthorect")]
fn raster(values: &mut [u8]) -> Raster {
    Raster {
        abi_size: std::mem::size_of::<Raster>() as u32,
        dtype: 1,
        data: values.as_mut_ptr().cast(),
        extent_bytes: values.len(),
        width: 3,
        height: 2,
        bands: 1,
        row_stride_bytes: 3,
        pixel_stride_bytes: 1,
        band_stride_bytes: 1,
    }
}

fn result() -> OrthoResultV1 {
    OrthoResultV1 {
        abi_size: std::mem::size_of::<OrthoResultV1>() as u32,
        flags: 0,
        tile_x: 0,
        tile_y: 0,
        tile_width: 0,
        tile_height: 0,
        has_source_window: 0,
        has_source_origin: 0,
        source_x: 0,
        source_y: 0,
        source_width: 0,
        source_height: 0,
        source_origin_x: 0,
        source_origin_y: 0,
        valid_pixels: 0,
        horizontal_coordinate_failures: 0,
        terrain_coordinate_failures: 0,
        terrain_coverage_failures: 0,
        terrain_nodata_failures: 0,
        terrain_vertical_failures: 0,
        sensor_footprint_failures: 0,
        sensor_numerical_failures: 0,
        source_coverage_failures: 0,
        source_nodata_failures: 0,
        reserved: [0; 4],
    }
}

#[cfg(not(all(feature = "cuda", feature = "orthorect")))]
#[test]
fn cuda_result_and_fallible_release_stubs_are_safe() {
    unsafe {
        let mut error = CError::new();
        let mut transfer_bytes = usize::MAX;
        assert_eq!(
            cugeo_raster_orthorect_cuda_result_transfer_bytes(&mut transfer_bytes, &mut error),
            CUDA_UNAVAILABLE
        );
        assert_eq!(transfer_bytes, 0);

        let fake = 1usize as *mut CudaExecution;
        let mut output = result();
        output.flags = 1;
        assert_eq!(
            cugeo_raster_orthorect_execution_result(fake, &mut output, &mut error),
            INVALID_ARGUMENT
        );
        output = result();
        assert_eq!(
            cugeo_raster_orthorect_execution_result(fake, &mut output, &mut error),
            CUDA_UNAVAILABLE
        );
        assert_eq!(output.valid_pixels, 0);
        assert_eq!(
            cugeo_raster_orthorect_execution_release(fake, &mut error),
            CUDA_UNAVAILABLE
        );
        assert_eq!(
            cugeo_raster_orthorect_execution_release(ptr::null_mut(), &mut error),
            SUCCESS
        );
    }
}

#[test]
fn v1_layouts_and_reserved_fields_are_frozen() {
    assert_eq!(ABI_VERSION, 8);
    assert_eq!(std::mem::size_of::<RpcV1>(), 776);
    assert_eq!(std::mem::size_of::<TerrainOptionsV1>(), 168);
    assert_eq!(std::mem::size_of::<OrthoOptionsV1>(), 176);
    assert_eq!(std::mem::size_of::<TerrainIoV1>(), 128);
    assert_eq!(std::mem::size_of::<OrthoIoV1>(), 256);
    assert_eq!(std::mem::size_of::<OrthoResultV1>(), 208);
    assert_eq!(std::mem::size_of::<OrthoCudaFileArenaV1>(), 144);

    unsafe {
        let mut invalid = terrain_options();
        invalid.reserved[2] = 1;
        let mut output = 1usize as *mut Terrain;
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_terrain_plan_create_raster(&invalid, &mut output, &mut error),
            INVALID_ARGUMENT
        );
        assert!(output.is_null());
        assert!(error.message().contains("reserved"));
    }
}

#[cfg(feature = "orthorect")]
#[test]
fn vertical_datum_fields_require_a_matching_terrain_declaration() {
    unsafe {
        let (sensor, terrain, plan) = create_owners();
        cugeo_raster_orthorect_plan_release(plan);
        let directory = c"/";
        let mut cases = Vec::new();
        let mut options = ortho_options();
        options.terrain_grid_directory = directory.as_ptr();
        cases.push((options, INVALID_ARGUMENT, "terrain_vertical_crs"));
        let mut options = ortho_options();
        options.has_terrain_coordinate_epoch = 2;
        cases.push((options, INVALID_ARGUMENT, "has_terrain_coordinate_epoch"));
        let mut options = ortho_options();
        options.terrain_vertical_crs = b"EPSG:4326+5703\0".as_ptr().cast();
        cases.push((options, INVALID_ARGUMENT, "terrain_grid_directory"));
        let mut options = ortho_options();
        options.terrain_vertical_crs = b"EPSG:4326+5703\0".as_ptr().cast();
        options.terrain_grid_directory = directory.as_ptr();
        cases.push((options, INVALID_ARGUMENT, "orthometric"));
        for (options, code, message) in cases {
            let mut output = ptr::null_mut();
            let mut error = CError::new();
            assert_eq!(
                cugeo_raster_orthorect_plan_create(
                    sensor,
                    terrain,
                    &options,
                    &mut output,
                    &mut error
                ),
                code,
                "{}",
                error.message()
            );
            assert!(output.is_null());
            assert!(error.message().contains(message), "{}", error.message());
        }
        cugeo_raster_terrain_plan_release(terrain);
        cugeo_raster_sensor_model_release(sensor);
    }
}

#[test]
fn cuda_file_execution_symbol_rejects_a_null_plan_without_creating_a_handle() {
    unsafe {
        let mut execution = 1usize as *mut FileExecution;
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_orthorect_file_execute_cuda(
                ptr::null(),
                0,
                0,
                0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                &mut execution,
                &mut error,
            ),
            INVALID_ARGUMENT
        );
        assert!(execution.is_null());
        assert!(error.message().contains("file plan is null"));
    }
}

#[test]
fn orthorect_feature_stub_is_safe_and_never_creates_a_handle() {
    if cfg!(feature = "orthorect") {
        return;
    }
    unsafe {
        let (sensor, terrain, plan) = create_owners();
        assert!(plan.is_null());
        cugeo_raster_orthorect_plan_release(plan);
        cugeo_raster_terrain_plan_release(terrain);
        cugeo_raster_sensor_model_release(sensor);
    }
}

#[cfg(feature = "orthorect")]
#[test]
fn host_full_image_and_extent_rejection_are_exact_and_non_mutating() {
    unsafe {
        let (sensor, terrain_owner, plan) = create_owners();
        let mut dem = [0i16; 6];
        let terrain = TerrainIoV1 {
            abi_size: std::mem::size_of::<TerrainIoV1>() as u32,
            flags: 0,
            data: dem.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(&dem),
            origin_x: 0,
            origin_y: 0,
            width: 3,
            height: 2,
            row_stride_bytes: 6,
            pixel_stride_bytes: 2,
            dtype: 1,
            reserved0: 0,
            validity: ptr::null(),
            validity_bytes: 0,
            reserved: [0; 4],
        };
        let mut source = [0u8, 1, 2, 3, 4, 5];
        let mut destination = [99u8; 6];
        let mut validity = [0u8; 1];
        let mut status = [77u8; 6];
        let mut io = OrthoIoV1 {
            abi_size: std::mem::size_of::<OrthoIoV1>() as u32,
            flags: 0,
            has_source: 1,
            reserved0: 0,
            source: raster(&mut source),
            source_origin_x: 0,
            source_origin_y: 0,
            destination: raster(&mut destination),
            source_validity: ptr::null(),
            source_validity_bytes: 0,
            destination_validity: validity.as_mut_ptr(),
            destination_validity_bytes: validity.len(),
            status: status.as_mut_ptr(),
            status_bytes: status.len(),
            reserved: [0; 4],
        };
        let mut result = result();
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_orthorect_host(plan, &terrain, &io, &mut result, &mut error),
            SUCCESS,
            "{}",
            error.message()
        );
        assert_eq!(destination, source);
        assert_eq!(status, [0; 6]);
        assert_eq!(validity[0] & 0x3f, 0x3f);
        assert_eq!(result.valid_pixels, 6);

        destination.fill(42);
        io.destination.extent_bytes -= 1;
        assert_eq!(
            cugeo_raster_orthorect_host(plan, &terrain, &io, &mut result, &mut error),
            BUFFER_ERROR
        );
        assert_eq!(destination, [42; 6]);
        assert!(!error.message().is_empty());

        #[cfg(not(feature = "cuda"))]
        {
            let mut prepared = 1usize as *mut Prepared;
            assert_eq!(
                cugeo_raster_orthorect_prepare_cuda(plan, 1, 6, &mut prepared, &mut error),
                CUDA_UNAVAILABLE
            );
            assert!(prepared.is_null());
        }

        cugeo_raster_orthorect_plan_release(plan);
        cugeo_raster_terrain_plan_release(terrain_owner);
        cugeo_raster_sensor_model_release(sensor);
    }
}

#[cfg(feature = "orthorect")]
#[test]
fn host_span_whose_end_overflows_the_address_space_is_a_buffer_error() {
    unsafe {
        let (sensor, terrain_owner, plan) = create_owners();
        let mut dem = [0i16; 6];
        let terrain = TerrainIoV1 {
            abi_size: std::mem::size_of::<TerrainIoV1>() as u32,
            flags: 0,
            data: dem.as_mut_ptr().cast(),
            extent_bytes: std::mem::size_of_val(&dem),
            origin_x: 0,
            origin_y: 0,
            width: 3,
            height: 2,
            row_stride_bytes: 6,
            pixel_stride_bytes: 2,
            dtype: 1,
            reserved0: 0,
            validity: ptr::null(),
            validity_bytes: 0,
            reserved: [0; 4],
        };
        let mut source = [0u8, 1, 2, 3, 4, 5];
        let mut destination = [99u8; 6];
        let mut status = [77u8; 6];
        let io = OrthoIoV1 {
            abi_size: std::mem::size_of::<OrthoIoV1>() as u32,
            flags: 0,
            has_source: 1,
            reserved0: 0,
            source: raster(&mut source),
            source_origin_x: 0,
            source_origin_y: 0,
            destination: raster(&mut destination),
            source_validity: ptr::null(),
            source_validity_bytes: 0,
            destination_validity: (usize::MAX - 3) as *mut u8,
            destination_validity_bytes: 16,
            status: status.as_mut_ptr(),
            status_bytes: status.len(),
            reserved: [0; 4],
        };
        let mut result = result();
        let mut error = CError::new();
        assert_eq!(
            cugeo_raster_orthorect_host(plan, &terrain, &io, &mut result, &mut error),
            BUFFER_ERROR,
            "{}",
            error.message()
        );
        assert_eq!(
            error.message(),
            "buffer error: destination validity address range overflows size_t"
        );
        assert_eq!(destination, [99; 6]);
        assert_eq!(status, [77; 6]);

        cugeo_raster_orthorect_plan_release(plan);
        cugeo_raster_terrain_plan_release(terrain_owner);
        cugeo_raster_sensor_model_release(sensor);
    }
}
