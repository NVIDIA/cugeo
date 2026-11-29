// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "cuda", feature = "orthorect"))]

//! Opt-in RTX coverage for the asynchronous orthorectification ownership path.
//!
//! The features lane of `tools/test-architecture.sh` only compiles this test. Run it explicitly on a
//! CUDA host with:
//! `cargo test --locked --features cuda,orthorect --test ortho_cuda_runtime -- --ignored --nocapture`

mod common;
mod ortho_sampling;
mod source_pixel_map;

use common::cuda_runtime::{
    check_driver, check_runtime, cuCtxSetCurrent, cudaMemcpyAsync, DeviceBuffer, PrimaryContext,
    Stream, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use common::rpc::identity_rpc;
use cugeo_raster::memory::Layout;
use cugeo_raster::{
    ComputeBackend, ComputeRoute, DataType, Interpolation, OrthorectifyCudaExecution,
    OrthorectifyCudaSampleIo, OrthorectifyCudaTerrain, OrthorectifyGrid, OrthorectifyOptions,
    OrthorectifyPixelStatus, OrthorectifyPlan, OrthorectifyTile, Raster, RasterMut,
    SensorModelHandle, TerrainDataType, TerrainGrid, TerrainOptions, TerrainPlan, TerrainView,
    WarpOptions,
};
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::Arc;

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
struct CComputeReceiptV1 {
    abi_size: u32,
    flags: u32,
    source_layout: u32,
    destination_layout: u32,
    route: u32,
    backend: u32,
    timing_boundary: u32,
    has_execution_time: u32,
    logical_bytes: u64,
    output_bytes: u64,
    copy_bytes: u64,
    layout_conversion_bytes: u64,
    allocation_count: u64,
    allocated_bytes: u64,
    host_to_device_transfer_bytes: u64,
    device_to_host_transfer_bytes: u64,
    device_to_device_transfer_bytes: u64,
    preparation_time_ns: u64,
    submission_time_ns: u64,
    execution_time_ns: u64,
    total_time_ns: u64,
    reserved: [u64; 4],
}

impl CComputeReceiptV1 {
    fn new() -> Self {
        let mut value: Self = unsafe { std::mem::zeroed() };
        value.abi_size = std::mem::size_of::<Self>() as u32;
        value
    }
}

// The production C handle is a transparent owner over the Rust execution.
// This matching test owner exercises the exported C query/wait functions
// without rebuilding the already-validated geometry fixture through C.
#[repr(transparent)]
struct CExecutionOwner(OrthorectifyCudaExecution);

extern "C" {
    fn cugeo_raster_orthorect_execution_query(
        execution: *mut c_void,
        complete: *mut c_int,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_orthorect_execution_wait(execution: *mut c_void, error: *mut CError) -> u32;
    fn cugeo_raster_orthorect_execution_compute_receipt_v1(
        execution: *const c_void,
        receipt: *mut CComputeReceiptV1,
        error: *mut CError,
    ) -> u32;
    fn cugeo_raster_orthorect_execution_release(execution: *mut c_void, error: *mut CError) -> u32;
}

fn projected_plan_with_bands(bands: usize, source_nodata: Option<f64>) -> Arc<OrthorectifyPlan> {
    const WEB_MERCATOR_METRES_PER_DEGREE: f64 = 111_319.490_793_273_58;
    const WEB_MERCATOR_Y_AT_HALF_DEGREE: f64 = 55_660.451_865_421_52;
    let transform = [
        0.0,
        WEB_MERCATOR_METRES_PER_DEGREE,
        0.0,
        WEB_MERCATOR_Y_AT_HALF_DEGREE - 0.5,
        0.0,
        1.0,
    ];
    let terrain = TerrainPlan::raster(
        TerrainGrid::new(5, 1, transform, "EPSG:3857").unwrap(),
        TerrainOptions {
            interpolation: Interpolation::Bilinear,
            dtype: TerrainDataType::F64,
            ..TerrainOptions::default()
        },
    )
    .unwrap();
    let options = OrthorectifyOptions::new(
        4,
        1,
        bands,
        DataType::U16,
        OrthorectifyGrid::new(5, 1, transform, "EPSG:3857").unwrap(),
        WarpOptions {
            nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
            invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
            interpolation: Interpolation::Nearest,
            source_nodata,
            output_fill: 65_535.0,
        },
    )
    .unwrap();
    Arc::new(
        OrthorectifyPlan::new(
            Arc::new(SensorModelHandle::rpc(identity_rpc())),
            Arc::new(terrain),
            options,
        )
        .unwrap(),
    )
}

fn projected_plan() -> Arc<OrthorectifyPlan> {
    projected_plan_with_bands(1, Some(30.0))
}

#[test]
#[ignore = "requires an RTX-class CUDA device and installed cugeo-proj runtime"]
fn rtx_geometry_sampling_lifetimes_and_validation_match_host() {
    let context = PrimaryContext::retain(0);
    let stream_a = Stream::non_blocking();
    let stream_b = Stream::non_blocking();
    let plan = projected_plan();
    let tile = OrthorectifyTile::new(0, 0, 5, 1).unwrap();
    let terrain_values = [0.0f64; 5];
    let source_values = [10u16, 20, 30, 40];

    let terrain_view = unsafe {
        TerrainView::from_raw(
            terrain_values.as_ptr().cast(),
            std::mem::size_of_val(&terrain_values),
            5,
            1,
            5 * std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            None,
        )
    }
    .unwrap();
    let host_geometry = plan.geometry_host(terrain_view, tile).unwrap();
    let mut host_destination = [0u16; 5];
    let mut host_validity = [0xa0u8];
    let mut host_status = [OrthorectifyPixelStatus::Valid; 5];
    let source_raster = unsafe {
        Raster::from_raw(
            source_values.as_ptr().cast(),
            std::mem::size_of_val(&source_values),
            4,
            1,
            1,
            4 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            DataType::U16,
        )
    }
    .unwrap();
    let destination_raster = unsafe {
        RasterMut::from_raw(
            host_destination.as_mut_ptr().cast(),
            std::mem::size_of_val(&host_destination),
            5,
            1,
            1,
            5 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            DataType::U16,
        )
    }
    .unwrap();
    let (host_receipt, host_compute_receipt) = plan
        .sample_host_with_compute_receipt(
            &host_geometry,
            Some(source_raster),
            Some((0, 0)),
            destination_raster,
            None,
            Some(&mut host_validity),
            &mut host_status,
        )
        .unwrap();
    assert_eq!(
        host_compute_receipt.source_layout,
        Some(Layout::SingleBandPacked)
    );
    assert_eq!(host_compute_receipt.route, ComputeRoute::SingleBand);
    assert_eq!(host_compute_receipt.layout_conversion_bytes, 0);
    assert_eq!(host_receipt.valid_pixels, 3);
    assert_eq!(host_receipt.failures.source_coverage, 1);
    assert_eq!(host_receipt.failures.source_nodata, 1);

    let prepared_a = plan.prepare_cuda(context.raw(), 5).unwrap();
    let prepared_b = plan.prepare_cuda(context.raw(), 5).unwrap();
    assert_eq!(prepared_a.maximum_pixels(), 5);
    assert_eq!(prepared_a.context(), context.raw());
    assert_eq!(
        prepared_a.coordinate_workspace_bytes_upper_bound().unwrap(),
        86
    );
    let layout = prepared_a.scratch_layout(tile).unwrap();
    assert_eq!(layout.geometry_bytes, 25 * 5);
    assert_eq!(layout.reduction_bytes, 144);
    assert_eq!(layout.result_bytes, 152);

    let terrain_device = DeviceBuffer::new(std::mem::size_of_val(&terrain_values));
    terrain_device.copy_from(&terrain_values);
    let terrain = unsafe {
        OrthorectifyCudaTerrain::from_raw(
            terrain_device.pointer,
            terrain_device.bytes,
            5,
            1,
            5 * std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            ptr::null(),
            0,
            (0, 0),
        )
    }
    .unwrap();
    let scratch_a = DeviceBuffer::new(layout.bytes);
    let status_a = DeviceBuffer::new(layout.pixels);
    status_a.zero();
    let scratch_b = DeviceBuffer::new(layout.bytes);
    let status_b = DeviceBuffer::new(layout.pixels);
    status_b.zero();

    let geometry_a = unsafe {
        prepared_a.enqueue_geometry(
            terrain,
            tile,
            scratch_a.pointer,
            scratch_a.bytes,
            status_a.pointer.cast(),
            status_a.bytes,
            stream_a.raw(),
        )
    }
    .unwrap();
    let geometry_b = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    assert!(unsafe {
        prepared_a.enqueue_geometry(
            terrain,
            tile,
            scratch_a.pointer,
            scratch_a.bytes,
            status_a.pointer.cast(),
            status_a.bytes,
            stream_a.raw(),
        )
    }
    .is_err());
    let _ = geometry_a.query().unwrap();
    geometry_a.wait().unwrap();
    assert!(geometry_a.query().unwrap());
    geometry_b.wait().unwrap();
    drop(geometry_b);

    let gpu_result = geometry_a.result().unwrap();
    assert_eq!(gpu_result.receipt(), host_geometry.receipt().clone());
    assert_eq!(gpu_result.failures.source_coverage, 1);
    assert_eq!(gpu_result.rejected_pixels, 1);
    assert_eq!(gpu_result.detailed_status_counts[10], 1);
    let mut gpu_detail = [0u8; 5];
    scratch_a.copy_to_offset(layout.detailed_status_offset, &mut gpu_detail);
    let host_detail = host_geometry
        .detailed_status()
        .iter()
        .map(|status| *status as u8)
        .collect::<Vec<_>>();
    assert_eq!(gpu_detail.as_slice(), host_detail.as_slice());

    let source_device = DeviceBuffer::new(std::mem::size_of_val(&source_values));
    source_device.copy_from(&source_values);
    let destination_device = DeviceBuffer::new(std::mem::size_of_val(&host_destination));
    let destination_validity_device = DeviceBuffer::new(1);
    destination_validity_device.copy_from(&[0xa0u8]);
    let make_sample_io = |status: &DeviceBuffer| unsafe {
        OrthorectifyCudaSampleIo::from_raw(
            source_device.pointer,
            source_device.bytes,
            4,
            1,
            4 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            ptr::null(),
            0,
            destination_device.pointer,
            destination_device.bytes,
            5,
            1,
            5 * std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            std::mem::size_of::<u16>(),
            destination_validity_device.pointer.cast(),
            destination_validity_device.bytes,
            status.pointer.cast(),
            status.bytes,
        )
    };
    let execution = geometry_a
        .sample(make_sample_io(&status_a), Some((0, 0)), stream_a.raw())
        .unwrap();
    assert_eq!(execution.compute_receipt().route, ComputeRoute::Generic);
    assert_eq!(
        execution.compute_receipt().backend,
        ComputeBackend::CudaGeneric
    );
    assert_eq!(execution.compute_receipt().layout_conversion_bytes, 0);
    assert_eq!(execution.compute_receipt().copy_bytes, 0);
    assert_eq!(
        execution.compute_receipt().device_to_host_transfer_bytes,
        0,
        "enqueue has not scheduled the on-demand result readback"
    );
    assert!(execution.compute_receipt().execution_time_ns.is_none());

    let c_execution = Box::into_raw(Box::new(CExecutionOwner(execution))).cast::<c_void>();
    let mut c_error = CError::new();
    let mut c_receipt = CComputeReceiptV1::new();
    assert_eq!(
        unsafe {
            cugeo_raster_orthorect_execution_compute_receipt_v1(
                c_execution,
                &mut c_receipt,
                &mut c_error,
            )
        },
        0
    );
    assert_eq!(c_receipt.device_to_host_transfer_bytes, 0);
    let mut c_complete = 0;
    assert_eq!(
        unsafe {
            cugeo_raster_orthorect_execution_query(c_execution, &mut c_complete, &mut c_error)
        },
        0
    );
    c_receipt = CComputeReceiptV1::new();
    assert_eq!(
        unsafe {
            cugeo_raster_orthorect_execution_compute_receipt_v1(
                c_execution,
                &mut c_receipt,
                &mut c_error,
            )
        },
        0
    );
    assert_eq!(
        c_receipt.device_to_host_transfer_bytes,
        if c_complete == 0 {
            0
        } else {
            cugeo_raster::OrthorectifyCudaExecution::result_transfer_bytes() as u64
        },
        "C query exposes a readback only when it completes the execution"
    );
    assert_eq!(
        unsafe { cugeo_raster_orthorect_execution_wait(c_execution, &mut c_error) },
        0
    );
    c_receipt = CComputeReceiptV1::new();
    assert_eq!(
        unsafe {
            cugeo_raster_orthorect_execution_compute_receipt_v1(
                c_execution,
                &mut c_receipt,
                &mut c_error,
            )
        },
        0
    );
    assert_eq!(
        c_receipt.device_to_host_transfer_bytes,
        cugeo_raster::OrthorectifyCudaExecution::result_transfer_bytes() as u64,
        "C wait exposes exactly one completed result readback"
    );
    let mut execution = unsafe { Box::from_raw(c_execution.cast::<CExecutionOwner>()) }.0;
    assert!(execution.query().unwrap());
    assert_eq!(execution.result().unwrap(), host_receipt);
    assert_eq!(
        execution.compute_receipt().device_to_host_transfer_bytes,
        cugeo_raster::OrthorectifyCudaExecution::result_transfer_bytes(),
        "wait schedules and completes exactly one result readback"
    );
    assert_eq!(
        cugeo_raster::OrthorectifyCudaExecution::result_transfer_bytes(),
        64
    );

    let mut gpu_destination = [0u16; 5];
    let mut gpu_validity = [0u8; 1];
    let mut gpu_status = [0u8; 5];
    destination_device.copy_to(&mut gpu_destination);
    destination_validity_device.copy_to(&mut gpu_validity);
    status_a.copy_to(&mut gpu_status);
    assert_eq!(gpu_destination, host_destination);
    assert_eq!(gpu_validity, host_validity);
    assert_eq!(
        gpu_status,
        host_status.map(|status| status as u8),
        "GPU public status must match the host result exactly"
    );

    let pending = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "clear context before pending geometry release",
    );
    assert!(pending.query().is_err());
    drop(pending);
    context.make_current();
    let after_release = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    after_release.wait().unwrap();
    drop(after_release);

    let release_geometry = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    release_geometry.wait().unwrap();
    let release_execution = release_geometry
        .sample(make_sample_io(&status_b), Some((0, 0)), stream_b.raw())
        .unwrap();
    let c_release_execution =
        Box::into_raw(Box::new(CExecutionOwner(release_execution))).cast::<c_void>();
    let mut receipt_before_release = CComputeReceiptV1::new();
    assert_eq!(
        unsafe {
            cugeo_raster_orthorect_execution_compute_receipt_v1(
                c_release_execution,
                &mut receipt_before_release,
                &mut c_error,
            )
        },
        0
    );
    assert_eq!(receipt_before_release.device_to_host_transfer_bytes, 0);
    assert_eq!(
        unsafe { cugeo_raster_orthorect_execution_release(c_release_execution, &mut c_error) },
        0
    );
    assert_eq!(
        receipt_before_release.device_to_host_transfer_bytes, 0,
        "C receipt followed by release drains without scheduling a result readback"
    );
    drop(release_geometry);

    let drop_geometry = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    drop_geometry.wait().unwrap();
    let drop_execution = drop_geometry
        .sample(make_sample_io(&status_b), Some((0, 0)), stream_b.raw())
        .unwrap();
    let receipt_before_drop = drop_execution.compute_receipt().clone();
    assert_eq!(receipt_before_drop.device_to_host_transfer_bytes, 0);
    drop(drop_execution);
    assert_eq!(
        receipt_before_drop.device_to_host_transfer_bytes, 0,
        "drop drains device work without scheduling the optional result readback"
    );
    drop(drop_geometry);

    let failed_release_geometry = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    failed_release_geometry.wait().unwrap();
    let mut failed_release_execution = failed_release_geometry
        .sample(make_sample_io(&status_b), Some((0, 0)), stream_b.raw())
        .unwrap();
    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "clear context before pending sample release",
    );
    assert!(failed_release_execution.close().is_err());
    assert_eq!(
        failed_release_execution
            .compute_receipt()
            .device_to_host_transfer_bytes,
        0
    );
    drop(failed_release_execution);
    context.make_current();
    drop(failed_release_geometry);
    let after_execution_release = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    after_execution_release.wait().unwrap();
    drop(after_execution_release);

    assert!(unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes - 1,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .is_err());
    assert!(unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            scratch_b.pointer.cast(),
            layout.pixels,
            stream_b.raw(),
        )
    }
    .is_err());
    for selected in 0usize..=2 {
        destination_validity_device.copy_from(&[0xa0u8]);
        let geometry = unsafe {
            prepared_b.enqueue_geometry(
                terrain,
                tile,
                scratch_b.pointer,
                scratch_b.bytes,
                status_b.pointer.cast(),
                status_b.bytes,
                selected,
            )
        }
        .unwrap();
        geometry.wait().unwrap();
        let mut execution = geometry
            .sample(make_sample_io(&status_b), Some((0, 0)), selected)
            .unwrap();
        execution.wait().unwrap();
        destination_device.copy_to(&mut gpu_destination);
        destination_validity_device.copy_to(&mut gpu_validity);
        status_b.copy_to(&mut gpu_status);
        assert_eq!(gpu_destination, [10, 20, 65_535, 40, 65_535]);
        assert_eq!(gpu_validity, [0xab]);
        assert_eq!(
            gpu_status,
            [
                OrthorectifyPixelStatus::Valid as u8,
                OrthorectifyPixelStatus::Valid as u8,
                OrthorectifyPixelStatus::SourceNodata as u8,
                OrthorectifyPixelStatus::Valid as u8,
                OrthorectifyPixelStatus::OutsideSource as u8,
            ]
        );
    }
    assert!(unsafe {
        OrthorectifyCudaTerrain::from_raw(
            terrain_device.pointer,
            terrain_device.bytes - 1,
            5,
            1,
            5 * std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            ptr::null(),
            0,
            (0, 0),
        )
    }
    .is_err());
    let undersized = plan.prepare_cuda(context.raw(), 4).unwrap();
    assert!(undersized.scratch_layout(tile).is_err());

    check_driver(
        unsafe { cuCtxSetCurrent(ptr::null_mut()) },
        "clear current CUDA context",
    );
    let wrong_context = unsafe {
        prepared_b.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    };
    context.make_current();
    assert!(wrong_context.is_err());

    let retained_plan = projected_plan();
    let plan_owner = Arc::downgrade(&retained_plan);
    let retained_prepared = retained_plan.prepare_cuda(context.raw(), 5).unwrap();
    let retained_pixels = [0xbeefu16; 5];
    let retained_status = [0xffu8; 5];
    let retained_validity = [0xe0u8];
    for (buffer, data, bytes) in [
        (
            &destination_device,
            retained_pixels.as_ptr().cast(),
            std::mem::size_of_val(&retained_pixels),
        ),
        (
            &status_b,
            retained_status.as_ptr().cast(),
            std::mem::size_of_val(&retained_status),
        ),
        (
            &destination_validity_device,
            retained_validity.as_ptr().cast(),
            std::mem::size_of_val(&retained_validity),
        ),
    ] {
        check_runtime(
            unsafe {
                cudaMemcpyAsync(
                    buffer.pointer,
                    data,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream_b.as_ptr(),
                )
            },
            "reset retained sample outputs",
        );
    }
    let retained_geometry = unsafe {
        retained_prepared.enqueue_geometry(
            terrain,
            tile,
            scratch_b.pointer,
            scratch_b.bytes,
            status_b.pointer.cast(),
            status_b.bytes,
            stream_b.raw(),
        )
    }
    .unwrap();
    retained_geometry.wait().unwrap();
    let mut retained_execution = retained_geometry
        .sample(make_sample_io(&status_b), Some((0, 0)), stream_b.raw())
        .unwrap();
    drop(retained_geometry);
    drop(retained_prepared);
    drop(retained_plan);
    assert!(plan_owner.upgrade().is_some());
    retained_execution.wait().unwrap();
    destination_device.copy_to(&mut gpu_destination);
    assert_eq!(gpu_destination, host_destination);
    status_b.copy_to(&mut gpu_status);
    assert_eq!(gpu_status, host_status.map(|status| status as u8));
    destination_validity_device.copy_to(&mut gpu_validity);
    assert_eq!(
        gpu_validity[0],
        (host_validity[0] & 0x1f) | (retained_validity[0] & !0x1f)
    );
    drop(retained_execution);
    assert!(plan_owner.upgrade().is_none());
}

#[test]
#[ignore = "requires an RTX-class CUDA device and installed cugeo-proj runtime"]
fn rtx_multiband_orthorect_receipts_cover_specialized_bip_and_generic_routes() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let plan = projected_plan_with_bands(3, None);
    let tile = OrthorectifyTile::new(0, 0, 5, 1).unwrap();
    let terrain_values = [0.0f64; 5];
    let terrain_view = unsafe {
        TerrainView::from_raw(
            terrain_values.as_ptr().cast(),
            std::mem::size_of_val(&terrain_values),
            5,
            1,
            5 * std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            None,
        )
    }
    .unwrap();
    let host_geometry = plan.geometry_host(terrain_view, tile).unwrap();
    assert_eq!(host_geometry.source_window().unwrap().width, 4);

    let prepared = plan.prepare_cuda(context.raw(), 5).unwrap();
    let layout = prepared.scratch_layout(tile).unwrap();
    let terrain_device = DeviceBuffer::new(std::mem::size_of_val(&terrain_values));
    terrain_device.copy_from(&terrain_values);
    let terrain = unsafe {
        OrthorectifyCudaTerrain::from_raw(
            terrain_device.pointer,
            terrain_device.bytes,
            5,
            1,
            5 * std::mem::size_of::<f64>(),
            std::mem::size_of::<f64>(),
            TerrainDataType::F64,
            ptr::null(),
            0,
            (0, 0),
        )
    }
    .unwrap();
    let scratch = DeviceBuffer::new(layout.bytes);
    let status_device = DeviceBuffer::new(layout.pixels);

    let cases = [
        (
            [32, 6, 2],
            Layout::PitchedBip,
            ComputeRoute::Bip,
            ComputeRoute::Bip,
        ),
        (
            [8, 2, 8],
            Layout::TightlyPackedBsq,
            ComputeRoute::Bsq,
            ComputeRoute::Generic,
        ),
        (
            [24, 2, 8],
            Layout::TightlyPackedBil,
            ComputeRoute::Generic,
            ComputeRoute::Generic,
        ),
        (
            [32, 8, 2],
            Layout::GeneralStrided,
            ComputeRoute::Generic,
            ComputeRoute::Generic,
        ),
    ];
    for ([source_row, source_pixel, source_band], source_layout, host_route, cuda_route) in cases {
        let source_extent = 3 * source_pixel + 2 * source_band + 2;
        let mut source_storage = vec![0xa5u8; source_extent];
        for column in 0..4 {
            for band in 0..3 {
                let value = (100 + column * 10 + band) as u16;
                let offset = column * source_pixel + band * source_band;
                source_storage[offset..offset + 2].copy_from_slice(&value.to_ne_bytes());
            }
        }
        let source = unsafe {
            Raster::from_raw(
                source_storage.as_ptr().cast(),
                source_storage.len(),
                4,
                1,
                3,
                source_row,
                source_pixel,
                source_band,
                DataType::U16,
            )
        }
        .unwrap();
        let mut host_destination = [0u16; 15];
        let host_destination_view = unsafe {
            RasterMut::from_raw(
                host_destination.as_mut_ptr().cast(),
                std::mem::size_of_val(&host_destination),
                5,
                1,
                3,
                30,
                6,
                2,
                DataType::U16,
            )
        }
        .unwrap();
        let mut host_status = [OrthorectifyPixelStatus::SensorFailure; 5];
        let (host_result, host_compute) = plan
            .sample_host_with_compute_receipt(
                &host_geometry,
                Some(source),
                Some((0, 0)),
                host_destination_view,
                None,
                None,
                &mut host_status,
            )
            .unwrap();
        assert_eq!(host_compute.source_layout, Some(source_layout));
        assert_eq!(host_compute.route, host_route);
        assert_eq!(host_compute.layout_conversion_bytes, 0);
        assert_eq!(host_compute.copy_bytes, 0);

        let source_device = DeviceBuffer::new(source_storage.len());
        source_device.copy_from(&source_storage);
        let destination_device = DeviceBuffer::new(std::mem::size_of_val(&host_destination));
        destination_device.zero();
        status_device.zero();
        let geometry = unsafe {
            prepared.enqueue_geometry(
                terrain,
                tile,
                scratch.pointer,
                scratch.bytes,
                status_device.pointer.cast(),
                status_device.bytes,
                stream.raw(),
            )
        }
        .unwrap();
        geometry.wait().unwrap();
        let io = unsafe {
            OrthorectifyCudaSampleIo::from_raw(
                source_device.pointer,
                source_device.bytes,
                4,
                1,
                source_row,
                source_pixel,
                source_band,
                ptr::null(),
                0,
                destination_device.pointer,
                destination_device.bytes,
                5,
                1,
                30,
                6,
                2,
                ptr::null_mut(),
                0,
                status_device.pointer.cast(),
                status_device.bytes,
            )
        };
        let mut execution = geometry.sample(io, Some((0, 0)), stream.raw()).unwrap();
        assert_eq!(
            execution.compute_receipt().source_layout,
            Some(source_layout)
        );
        assert_eq!(
            execution.compute_receipt().destination_layout,
            Layout::TightlyPackedBip
        );
        assert_eq!(execution.compute_receipt().route, cuda_route);
        assert_eq!(
            execution.compute_receipt().backend,
            if source_layout == Layout::PitchedBip {
                ComputeBackend::CudaBipSpecialized
            } else {
                ComputeBackend::CudaGeneric
            }
        );
        assert_eq!(execution.compute_receipt().layout_conversion_bytes, 0);
        assert_eq!(execution.compute_receipt().copy_bytes, 0);
        assert_eq!(
            execution.compute_receipt().device_to_device_transfer_bytes,
            0
        );
        execution.wait().unwrap();
        assert_eq!(execution.result().unwrap(), host_result);
        assert_eq!(
            execution.compute_receipt().device_to_host_transfer_bytes,
            OrthorectifyCudaExecution::result_transfer_bytes()
        );

        let mut gpu_destination = [0u16; 15];
        let mut gpu_status = [0u8; 5];
        destination_device.copy_to(&mut gpu_destination);
        status_device.copy_to(&mut gpu_status);
        assert_eq!(gpu_destination, host_destination);
        assert_eq!(gpu_status, host_status.map(|status| status as u8));
    }
}

mod bilinear_edges;

#[test]
#[ignore = "requires an approved CUDA GPU runtime"]
fn bilinear_image_edges_and_degenerate_sources_match_gdal() {
    use common::cuda_runtime::{check_runtime, cudaMemcpyAsync, CUDA_MEMCPY_HOST_TO_DEVICE};
    bilinear_edges::check_host((1, 1));
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let upload = |buffer: &DeviceBuffer, pointer: *const c_void, bytes: usize| unsafe {
        check_runtime(
            cudaMemcpyAsync(
                buffer.pointer,
                pointer,
                bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            ),
            "cudaMemcpyAsync",
        );
    };
    for case in bilinear_edges::CASES {
        let [sh, sw] = case.source_shape;
        let [dh, dw] = case.destination_shape;
        let count = dw * dh;
        let terrain_plan = TerrainPlan::raster(
            TerrainGrid::new(dw, dh, case.transform, "EPSG:4326").unwrap(),
            TerrainOptions {
                interpolation: Interpolation::Nearest,
                dtype: TerrainDataType::F64,
                ..TerrainOptions::default()
            },
        )
        .unwrap();
        let options = OrthorectifyOptions::new(
            sw,
            sh,
            1,
            DataType::F32,
            OrthorectifyGrid::new(dw, dh, case.transform, "EPSG:4326").unwrap(),
            WarpOptions {
                nodata_policy: cugeo_raster::warp::NodataPolicy::AnyBand,
                invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                interpolation: Interpolation::Bilinear,
                source_nodata: None,
                output_fill: -999.0,
            },
        )
        .unwrap();
        let plan = Arc::new(
            OrthorectifyPlan::new(
                Arc::new(SensorModelHandle::rpc(identity_rpc())),
                Arc::new(terrain_plan),
                options,
            )
            .unwrap(),
        );
        let prepared = plan.prepare_cuda(context.raw(), count).unwrap();
        let tile = OrthorectifyTile::new(0, 0, dw, dh).unwrap();
        let layout = prepared.scratch_layout(tile).unwrap();
        let terrain_values = vec![0f64; count];
        let terrain_device = DeviceBuffer::new(count * 8);
        upload(&terrain_device, terrain_values.as_ptr().cast(), count * 8);
        let terrain = unsafe {
            OrthorectifyCudaTerrain::from_raw(
                terrain_device.pointer,
                terrain_device.bytes,
                dw,
                dh,
                dw * 8,
                8,
                TerrainDataType::F64,
                ptr::null(),
                0,
                (0, 0),
            )
            .unwrap()
        };
        let scratch = DeviceBuffer::new(layout.bytes);
        let statuses = DeviceBuffer::new(count);
        let geometry = unsafe {
            prepared
                .enqueue_geometry(
                    terrain,
                    tile,
                    scratch.pointer,
                    scratch.bytes,
                    statuses.pointer.cast(),
                    statuses.bytes,
                    stream.raw(),
                )
                .unwrap()
        };
        geometry.wait().unwrap();
        let window = geometry.result().unwrap().source_window.unwrap();
        let source_values: Vec<f32> = (window.y..window.y + window.height)
            .flat_map(|row| {
                case.source[row * sw + window.x..row * sw + window.x + window.width]
                    .iter()
                    .copied()
            })
            .collect();
        let source = DeviceBuffer::new(source_values.len() * 4);
        upload(&source, source_values.as_ptr().cast(), source.bytes);
        let destination = DeviceBuffer::new(count * 4);
        let bitmap_values = vec![0xa5u8; count.div_ceil(8)];
        let bitmap = DeviceBuffer::new(bitmap_values.len());
        upload(&bitmap, bitmap_values.as_ptr().cast(), bitmap.bytes);
        let io = unsafe {
            OrthorectifyCudaSampleIo::from_raw(
                source.pointer,
                source.bytes,
                window.width,
                window.height,
                window.width * 4,
                4,
                4,
                ptr::null(),
                0,
                destination.pointer,
                destination.bytes,
                dw,
                dh,
                dw * 4,
                4,
                4,
                bitmap.pointer.cast(),
                bitmap.bytes,
                statuses.pointer.cast(),
                statuses.bytes,
            )
        };
        let mut execution = geometry
            .sample(io, Some((window.x, window.y)), stream.raw())
            .unwrap();
        execution.wait().unwrap();
        let mut values = vec![0f32; count];
        let mut status = vec![0xffu8; count];
        let mut validity = vec![0u8; bitmap.bytes];
        destination.copy_to(&mut values);
        statuses.copy_to(&mut status);
        bitmap.copy_to(&mut validity);
        assert_eq!(values, case.values, "{}", case.name);
        assert_eq!(status, case.status, "{}", case.name);
        for (index, expected) in case.status.iter().copied().enumerate() {
            assert_eq!(
                (validity[index / 8] >> (index % 8)) & 1,
                u8::from(expected == 0),
                "{} pixel {index}",
                case.name
            );
        }
    }
}

#[test]
#[ignore = "requires an approved CUDA GPU runtime"]
fn bilinear_image_nodata_matches_host_and_generated_gdal() {
    let context = PrimaryContext::retain(0);
    let stream = Stream::non_blocking();
    let upload = |buffer: &DeviceBuffer, data: *const c_void| unsafe {
        check_runtime(
            cudaMemcpyAsync(
                buffer.pointer,
                data,
                buffer.bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            ),
            "upload ortho oracle input",
        );
    };
    let mut compared = 0;
    for case in source_pixel_map::CASES
        .iter()
        .filter(|case| !case.empty && case.name.starts_with("hole/f/1/"))
    {
        for (index, mapped_status) in case.map_status.iter().copied().enumerate() {
            let x = f64::from_bits(case.x[index]);
            let y = f64::from_bits(case.y[index]);
            if mapped_status != 0
                || !x.is_finite()
                || !y.is_finite()
                || x < 0.
                || y < 0.
                || x >= case.width as f64
                || y >= case.height as f64
            {
                continue;
            }
            let host = ortho_sampling::check_host(case, index);
            let plan = ortho_sampling::plan(case, index);
            let prepared = plan.prepare_cuda(context.raw(), 1).unwrap();
            let tile = OrthorectifyTile::new(0, 0, 1, 1).unwrap();
            let layout = prepared.scratch_layout(tile).unwrap();
            let terrain_values = [0f64];
            let terrain_device = DeviceBuffer::new(8);
            upload(&terrain_device, terrain_values.as_ptr().cast());
            let terrain = unsafe {
                OrthorectifyCudaTerrain::from_raw(
                    terrain_device.pointer,
                    8,
                    1,
                    1,
                    8,
                    8,
                    TerrainDataType::F64,
                    ptr::null(),
                    0,
                    (0, 0),
                )
                .unwrap()
            };
            let scratch = DeviceBuffer::new(layout.bytes);
            let status = DeviceBuffer::new(1);
            let geometry = unsafe {
                prepared
                    .enqueue_geometry(
                        terrain,
                        tile,
                        scratch.pointer,
                        scratch.bytes,
                        status.pointer.cast(),
                        1,
                        stream.raw(),
                    )
                    .unwrap()
            };
            geometry.wait().unwrap();
            let window = geometry.result().unwrap().source_window.unwrap();
            let mut pixels = Vec::new();
            let mut mask = vec![0u8; (window.width * window.height).div_ceil(8)];
            for row in 0..window.height {
                for col in 0..window.width {
                    let original = (row + window.y) * case.width + col + window.x;
                    pixels.extend_from_slice(&case.source[original * 4..original * 4 + 4]);
                    let local = row * window.width + col;
                    if (case.mask[original / 8] >> (original % 8)) & 1 != 0 {
                        mask[local / 8] |= 1 << (local % 8);
                    }
                }
            }
            let source = DeviceBuffer::new(pixels.len());
            let source_mask = DeviceBuffer::new(mask.len());
            upload(&source, pixels.as_ptr().cast());
            upload(&source_mask, mask.as_ptr().cast());
            let output = DeviceBuffer::new(4);
            let validity = DeviceBuffer::new(1);
            let initial = [0xa5u8];
            upload(&validity, initial.as_ptr().cast());
            let io = unsafe {
                OrthorectifyCudaSampleIo::from_raw(
                    source.pointer,
                    source.bytes,
                    window.width,
                    window.height,
                    window.width * 4,
                    4,
                    4,
                    source_mask.pointer.cast(),
                    source_mask.bytes,
                    output.pointer,
                    4,
                    1,
                    1,
                    4,
                    4,
                    4,
                    validity.pointer.cast(),
                    1,
                    status.pointer.cast(),
                    1,
                )
            };
            let mut execution = geometry
                .sample(io, Some((window.x, window.y)), stream.raw())
                .unwrap();
            execution.wait().unwrap();
            let mut actual = [0u8; 4];
            let mut actual_status = [0u8];
            let mut actual_validity = [0u8];
            output.copy_to(&mut actual);
            status.copy_to(&mut actual_status);
            validity.copy_to(&mut actual_validity);
            ortho_sampling::check(case, index, &actual, actual_status[0], actual_validity[0]);
            assert_eq!(actual.as_slice(), host, "{} query {index}", case.name);
            compared += 1;
        }
    }
    assert!(compared > 0);
    eprintln!("host/CUDA RPC GDAL nodata controls: {compared}");
}
