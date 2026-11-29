// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-demand installed Rust surface with independently specified geometry/pixels.
#![cfg(feature = "cuda")]
use cugeo_raster::geolocation::{
    CoordinateView, Coordinates, CudaIo, CudaPlan, GeolocationGrid, Registration,
    RegistrationConvention,
};
use cugeo_raster::memory::{RasterView, RasterViewMut, Residency};
use cugeo_raster::warp::NodataPolicy;
use cugeo_raster::{
    Crs, CudaBipAllocation, CudaBipAllocationPlan, DataType, GeoGrid, Interpolation, WarpOptions,
};
use std::ffi::c_void;
extern "C" {
    fn cudaFree(pointer: *mut c_void) -> i32;
    fn cudaMemcpyAsync(
        destination: *mut c_void,
        source: *const c_void,
        bytes: usize,
        kind: i32,
        stream: *mut c_void,
    ) -> i32;
    fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
    fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
    fn cudaStreamDestroy(stream: *mut c_void) -> i32;
    fn cuCtxGetCurrent(context: *mut *mut c_void) -> i32;
}
fn context() -> usize {
    assert_eq!(unsafe { cudaFree(std::ptr::null_mut()) }, 0);
    let mut context = std::ptr::null_mut();
    assert_eq!(unsafe { cuCtxGetCurrent(&mut context) }, 0);
    assert!(!context.is_null());
    context as usize
}
fn allocation(context: usize, bytes: usize) -> CudaBipAllocation {
    CudaBipAllocationPlan::new(context, bytes, 1, 1, DataType::U8, 8, (bytes + 7) & !7)
        .unwrap()
        .allocate()
        .unwrap()
}
#[test]
#[ignore = "requires admitted CUDA runtime"]
fn registered_and_pair_sample_through_public_rust_owner() {
    let context = context();
    let crs = Crs::from_epsg(4326).unwrap();
    let x = [0f32, 1., 0., 1.];
    let y = [0f64, 0., 1., 1.];
    let x = CoordinateView::from_slice(&x, 2, 2, 8, 4).unwrap();
    let y = CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap();
    let explicit = unsafe {
        let mut s = std::ptr::null_mut();
        assert_eq!(cudaStreamCreateWithFlags(&mut s, 1), 0);
        s as usize
    };
    let values = [3f32, 5., 7., 11.];
    let mut comparisons = 0;
    for stream in [0, 1, 2, explicit] {
        for pair in [false, true] {
            let geometry = if pair {
                GeolocationGrid::from_pair(x, y, 2, 2, &crs).unwrap()
            } else {
                GeolocationGrid::new(
                    Coordinates::Dense { x, y },
                    2,
                    2,
                    &crs,
                    Registration::new([0.; 2], [1.; 2], RegistrationConvention::PixelCorner)
                        .unwrap(),
                    None,
                )
                .unwrap()
            };
            for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
                let plan = CudaPlan::new(
                    geometry,
                    GeoGrid::new(2, 2, [0.25, 1., 0., 0.25, 0., 1.]).unwrap(),
                    "EPSG:4326",
                    1,
                    DataType::F32,
                    WarpOptions {
                        interpolation,
                        nodata_policy: NodataPolicy::AllBands,
                        invalid_output_policy: cugeo_raster::warp::InvalidOutputPolicy::Fill,
                        source_nodata: None,
                        output_fill: 0.,
                    },
                    None,
                )
                .unwrap();
                let prepared = if pair {
                    plan.prepare_auto(context, 4, stream).unwrap()
                } else {
                    plan.prepare(context, 4, plan.minimum_workspace_bytes(4).unwrap(), stream)
                        .unwrap()
                };
                let source = allocation(context, 16);
                let destination = allocation(context, 16);
                let status = allocation(context, 4);
                assert_eq!(
                    unsafe {
                        cudaMemcpyAsync(
                            source.as_ptr().cast_mut().cast(),
                            values.as_ptr().cast(),
                            16,
                            1,
                            stream as *mut c_void,
                        )
                    },
                    0
                );
                let mut execution = unsafe {
                    prepared
                        .enqueue(
                            CudaIo {
                                source: RasterView::from_raw(
                                    source.as_ptr(),
                                    16,
                                    2,
                                    2,
                                    1,
                                    8,
                                    4,
                                    4,
                                    DataType::F32,
                                    Residency::CudaDevice,
                                )
                                .unwrap(),
                                destination: RasterViewMut::from_raw(
                                    destination.as_ptr().cast_mut(),
                                    16,
                                    2,
                                    2,
                                    1,
                                    8,
                                    4,
                                    4,
                                    DataType::F32,
                                    Residency::CudaDevice,
                                )
                                .unwrap(),
                                source_validity: std::ptr::null(),
                                source_validity_extent: 0,
                                destination_validity: std::ptr::null_mut(),
                                destination_validity_extent: 0,
                                status: status.as_ptr().cast_mut(),
                                status_extent: 4,
                                destination_origin: (0, 0),
                            },
                            stream,
                            &[],
                        )
                        .unwrap()
                };
                drop(prepared);
                drop(plan);
                execution.wait().unwrap();
                assert!(execution.receipt().unwrap().complete);
                execution.close().unwrap();
                let mut actual = [0f32; 4];
                let mut flags = [255u8; 4];
                assert_eq!(
                    unsafe {
                        cudaMemcpyAsync(
                            actual.as_mut_ptr().cast(),
                            destination.as_ptr().cast(),
                            16,
                            2,
                            stream as *mut c_void,
                        )
                    },
                    0
                );
                assert_eq!(
                    unsafe {
                        cudaMemcpyAsync(
                            flags.as_mut_ptr().cast(),
                            status.as_ptr().cast(),
                            4,
                            2,
                            stream as *mut c_void,
                        )
                    },
                    0
                );
                assert_eq!(unsafe { cudaStreamSynchronize(stream as *mut c_void) }, 0);
                let expected = if interpolation == Interpolation::Bilinear {
                    [4.625, 6.5, 8., 11.]
                } else {
                    values
                };
                assert_eq!(actual, expected);
                assert_eq!(flags, [0; 4]);
                comparisons += actual.len();
            }
        }
    }
    assert_eq!(unsafe { cudaStreamDestroy(explicit as *mut c_void) }, 0);
    assert!(comparisons > 0);
    println!("Public Rust independent image values: {comparisons}");
}
#[test]
#[ignore = "requires admitted CUDA runtime"]
fn public_geometry_suggestion_matches_pinned_gdal_grid() {
    let context = context();
    let crs = Crs::from_epsg(32631).unwrap();
    let x: Vec<f64> = (0..7)
        .flat_map(|_| (0..13).map(|c| 500000. + 20. * c as f64))
        .collect();
    let y: Vec<f32> = (0..7)
        .flat_map(|r| (0..13).map(move |_| 70. - 10. * r as f32))
        .collect();
    let geometry = GeolocationGrid::new(
        Coordinates::Dense {
            x: CoordinateView::from_slice(&x, 13, 7, 13 * 8, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 13, 7, 13 * 4, 4).unwrap(),
        },
        13,
        7,
        &crs,
        Registration::new([0.; 2], [1.; 2], RegistrationConvention::PixelCorner).unwrap(),
        None,
    )
    .unwrap();
    let (actual, receipt) = geometry
        .suggested_output_auto(
            "EPSG:32631",
            cugeo_raster::raster_grid::GridOverride::None,
            context,
            0,
            &[],
        )
        .unwrap();
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("data/geolocation_planning/cases.json")).unwrap();
    let expected = &cases
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "dense-13x7")
        .unwrap()["expected"]["suggestion"];
    assert_eq!((actual.width, actual.height), (14, 4));
    for (a, b) in actual
        .transform
        .iter()
        .zip(expected["transform"].as_array().unwrap())
    {
        let expected = f64::from_bits(
            u64::from_str_radix(b.as_str().unwrap(), 16)
                .unwrap()
                .swap_bytes(),
        );
        assert!((a - expected).abs() < 1e-10);
    }
    assert!(receipt["forward_rows"].as_u64().unwrap() > 0);
    assert!(receipt["inverse_rows"].as_u64().unwrap() > 0);
    println!("Public Rust pinned GDAL grid: 14x4, receipt {receipt}");
}
