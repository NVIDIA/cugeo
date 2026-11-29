// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier metadata admission tests. No CUDA runtime or coordinate solver.

use cugeo_raster::geolocation::{
    CoordinateSample, CoordinateType, CoordinateView, Coordinates, GeolocationGrid, Registration,
    RegistrationConvention::{PixelCenter, PixelCorner},
};
use cugeo_raster::memory::Residency;
use cugeo_raster::{Crs, Error};

fn registration() -> Registration {
    Registration::new([3.0, -7.0], [4.0, -0.5], PixelCenter).unwrap()
}

fn metadata_view(
    shape: [usize; 2],
    strides: [usize; 2],
    extent: usize,
    dtype: CoordinateType,
    residency: Residency,
) -> CoordinateView<'static> {
    // Address metadata only: no sample access or execution consumes this view.
    unsafe {
        CoordinateView::from_raw(
            4096usize as *const u8,
            extent,
            shape[1],
            shape[0],
            strides[0],
            strides[1],
            dtype,
            residency,
        )
        .unwrap()
    }
}

#[test]
fn separable_node_count_overflow_is_a_resource_limit() {
    let side = 1usize << (usize::BITS / 2);
    assert!((side as u128) * (side as u128) > usize::MAX as u128);
    let crs = Crs::from_epsg(4326).unwrap();
    for dtype in [CoordinateType::F32, CoordinateType::F64] {
        let s = dtype.size();
        let axis = metadata_view([1, side], [s, s], side * s, dtype, Residency::CudaDevice);
        assert!(matches!(
            GeolocationGrid::new(
                Coordinates::SeparableAxes { x: axis, y: axis },
                1,
                1,
                &crs,
                registration(),
                None
            ),
            Err(Error::ResourceLimit(_))
        ));
    }
}

#[test]
fn aliasing_dense_node_count_overflow_is_a_resource_limit() {
    let side = 1usize << (usize::BITS / 2);
    assert!((side as u128) * (side as u128) > usize::MAX as u128);
    let crs = Crs::from_epsg(4326).unwrap();
    for dtype in [CoordinateType::F32, CoordinateType::F64] {
        let s = dtype.size();
        let plane = metadata_view(
            [side, side],
            [s, s],
            (2 * side - 1) * s,
            dtype,
            Residency::CudaDevice,
        );
        assert!(matches!(
            GeolocationGrid::new(
                Coordinates::Dense { x: plane, y: plane },
                1,
                1,
                &crs,
                registration(),
                None
            ),
            Err(Error::ResourceLimit(_))
        ));
    }
}

#[test]
fn raw_nonhost_residency_dtype_shape_and_strides_are_preserved() {
    for residency in [Residency::PinnedHost, Residency::CudaDevice] {
        for dtype in [CoordinateType::F32, CoordinateType::F64] {
            let s = dtype.size();
            let view = metadata_view([2, 3], [10 * s, 2 * s], 15 * s, dtype, residency);
            assert_eq!(view.residency(), residency);
            assert_eq!(view.dtype(), dtype);
            assert_eq!(view.shape(), [2, 3]);
            assert_eq!(view.strides_bytes(), [10 * s, 2 * s]);
        }
    }
}

#[test]
fn strided_dense_and_separable_float_storage_is_borrowed() {
    fn check<T: CoordinateSample + Default + Copy>() {
        let data = [T::default(); 24];
        let size = T::COORDINATE_TYPE.size();
        let x = CoordinateView::from_slice(&data, 3, 2, 10 * size, 2 * size).unwrap();
        let y = CoordinateView::from_slice(&data[1..], 3, 2, 10 * size, 2 * size).unwrap();
        let crs = Crs::from_epsg(32631).unwrap();
        let dense = GeolocationGrid::new(
            Coordinates::Dense { x, y },
            31,
            17,
            &crs,
            registration(),
            Some(-9999.0),
        )
        .unwrap();
        assert_eq!(dense.source_shape(), [17, 31]);
        assert_eq!(dense.node_shape(), [2, 3]);
        assert_eq!(dense.crs(), &crs);
        assert_eq!(dense.registration(), registration());
        let Coordinates::Dense { x, y } = dense.coordinates() else {
            panic!("dense geometry required")
        };
        assert_eq!(x.as_ptr(), data.as_ptr().cast());
        assert_eq!(y.as_ptr(), data[1..].as_ptr().cast());
        assert_eq!(x.dtype(), T::COORDINATE_TYPE);
        assert_eq!(x.strides_bytes(), [10 * size, 2 * size]);
        assert_eq!(x.extent_bytes(), std::mem::size_of_val(&data));
        assert_eq!(x.residency(), Residency::Host);
        assert_eq!(dense.x_nodata(), Some(-9999.0));
        for ny in [1, 3, 5] {
            let y = CoordinateView::from_slice(&data, ny, 1, size, 3 * size).unwrap();
            let x = CoordinateView::from_slice(&data, 3, 1, size, 2 * size).unwrap();
            let axes = GeolocationGrid::new(
                Coordinates::SeparableAxes { x, y },
                1,
                1,
                &crs,
                registration(),
                None,
            )
            .unwrap();
            assert_eq!(axes.node_shape(), [ny, 3]);
            let Coordinates::SeparableAxes { x, y } = axes.coordinates() else {
                panic!("axes required")
            };
            assert_eq!(x.as_ptr(), data.as_ptr().cast());
            assert_eq!(y.as_ptr(), data.as_ptr().cast());
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn independent_enumerated_span_accepts_exact_extent_and_rejects_one_sample_short() {
    for (width, height, row, column) in [(3, 2, 10, 2), (2, 3, 1, 4), (3, 3, 1, 1), (1, 1, 8, 3)] {
        let last = (0..height)
            .flat_map(|r| (0..width).map(move |c| r * row + c * column))
            .max()
            .unwrap();
        let f32s = vec![0.0_f32; last + 1];
        let f64s = vec![0.0_f64; last + 1];
        assert!(CoordinateView::from_slice(&f32s, width, height, row * 4, column * 4).is_ok());
        assert!(matches!(
            CoordinateView::from_slice(&f32s[..last], width, height, row * 4, column * 4),
            Err(Error::Buffer(_))
        ));
        assert!(CoordinateView::from_slice(&f64s, width, height, row * 8, column * 8).is_ok());
        assert!(matches!(
            CoordinateView::from_slice(&f64s[..last], width, height, row * 8, column * 8),
            Err(Error::Buffer(_))
        ));
    }
}

#[test]
fn descriptor_address_checks_need_no_device_runtime() {
    for dtype in [CoordinateType::F32, CoordinateType::F64] {
        let s = dtype.size();
        // Numeric address metadata only: these are never bound as borrowed allocations.
        let validate = |address, extent, w, h, r, c| {
            CoordinateView::validate_descriptor(address as *const u8, extent, w, h, r, c, dtype)
        };
        assert!(validate(4096, 15 * s, 3, 2, 10 * s, 2 * s).is_ok());
        for (address, extent, w, h, r, c) in [
            (0, s, 1, 1, s, s),
            (4097, s, 1, 1, s, s),
            (4096, 15 * s - 1, 3, 2, 10 * s, 2 * s),
            (4096, s, 1, 1, 0, s),
            (4096, s, 1, 1, s, 0),
            (4096, s, 1, 1, s + 1, s),
            (4096, s, 1, 1, s, s + 1),
            (4096, usize::MAX, 1, 1, s, s),
            (usize::MAX - (s - 1), s, 1, 1, s, s),
            (4096, usize::MAX - 4096, usize::MAX, 2, s, s),
            (4096, usize::MAX - 4096, 2, 2, usize::MAX - (s - 1), s),
        ] {
            assert!(
                matches!(validate(address, extent, w, h, r, c), Err(Error::Buffer(_))),
                "{address} {extent} {w} {h} {r} {c}"
            );
        }
        for (w, h) in [(0, 1), (1, 0), (0, 0)] {
            assert!(matches!(
                validate(0, 0, w, h, s, s),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
}

#[test]
fn raw_host_and_mixed_coordinate_types_preserve_values_and_metadata() {
    let x = [f32::NAN, f32::INFINITY, -9999.0];
    let y = [-9999.0_f64, f64::NEG_INFINITY, 4.0];
    let x = unsafe {
        CoordinateView::from_raw(
            x.as_ptr().cast(),
            12,
            3,
            1,
            4,
            4,
            CoordinateType::F32,
            Residency::Host,
        )
        .unwrap()
    };
    let y = CoordinateView::from_slice(&y, 3, 1, 8, 8).unwrap();
    let crs = Crs::from_epsg(4326).unwrap();
    for nodata in [None, Some(-9999.0), Some(f64::NAN), Some(f64::INFINITY)] {
        let geometry = GeolocationGrid::new(
            Coordinates::Dense { x, y },
            3,
            1,
            &crs,
            registration(),
            nodata,
        )
        .unwrap();
        assert_eq!(geometry.node_shape(), [1, 3]);
        assert_eq!(
            geometry.x_nodata().map(f64::to_bits),
            nodata.map(f64::to_bits)
        );
        assert_eq!(geometry.crs(), &crs);
    }
}

#[test]
fn invalid_shapes_are_argument_errors_and_one_node_is_admitted() {
    let nodes = [1.0_f64; 6];
    let one = CoordinateView::from_slice(&nodes, 1, 1, 8, 8).unwrap();
    let row = CoordinateView::from_slice(&nodes, 3, 1, 24, 8).unwrap();
    let plane = CoordinateView::from_slice(&nodes, 3, 2, 24, 8).unwrap();
    let crs = Crs::from_epsg(4326).unwrap();
    let admit =
        |coordinates, w, h| GeolocationGrid::new(coordinates, w, h, &crs, registration(), None);
    for coordinates in [
        Coordinates::Dense { x: one, y: row },
        Coordinates::Dense { x: row, y: plane },
        Coordinates::SeparableAxes { x: plane, y: row },
        Coordinates::SeparableAxes { x: row, y: plane },
    ] {
        assert!(matches!(
            admit(coordinates, 3, 2),
            Err(Error::InvalidArgument(_))
        ));
    }
    for coordinates in [
        Coordinates::Dense { x: one, y: one },
        Coordinates::SeparableAxes { x: one, y: one },
    ] {
        assert_eq!(admit(coordinates, 1, 1).unwrap().node_shape(), [1, 1]);
        for (w, h) in [(0, 1), (1, 0), (0, 0)] {
            assert!(matches!(
                admit(coordinates, w, h),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
    let huge = CoordinateView::from_slice(&nodes, 1 << (usize::BITS / 2), 1, 8, 8);
    assert!(matches!(huge, Err(Error::Buffer(_))));
}

#[test]
fn corner_and_gdal_center_registration_follow_independent_axis_equations() {
    for steps in [[4.0, 0.5], [-4.0, -0.5], [0.25, -8.0]] {
        let corner = Registration::new([3.0, -7.0], steps, PixelCorner).unwrap();
        let center = Registration::new([3.0, -7.0], steps, PixelCenter).unwrap();
        assert_eq!(corner.offsets(), [3.0, -7.0]);
        assert_eq!(center.steps(), steps);
        assert_eq!(center.convention(), PixelCenter);
        assert_eq!(
            center.source_position(0, 0),
            [3.0 + steps[0] / 2.0, -7.0 + steps[1] / 2.0]
        );
        for (column, row) in [(0, 0), (2, 5), (7, 1)] {
            let expected = [3.0 + column as f64 * steps[0], -7.0 + row as f64 * steps[1]];
            assert_eq!(corner.source_position(column, row), expected);
            assert_eq!(
                center.source_position(column, row),
                [expected[0] + steps[0] / 2.0, expected[1] + steps[1] / 2.0]
            );
        }
    }
}

#[test]
fn registration_rejects_only_nonfinite_offsets_and_nonfinite_or_zero_steps() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for offsets in [[bad, 0.0], [0.0, bad]] {
            assert!(matches!(
                Registration::new(offsets, [1.0, 1.0], PixelCorner),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
    for bad in [0.0, -0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for steps in [[bad, 1.0], [1.0, bad]] {
            assert!(matches!(
                Registration::new([0.0; 2], steps, PixelCenter),
                Err(Error::InvalidArgument(_))
            ));
        }
    }
    assert!(Registration::new(
        [f64::MAX, -f64::MAX],
        [f64::from_bits(1), -f64::MAX],
        PixelCenter
    )
    .is_ok());
}
