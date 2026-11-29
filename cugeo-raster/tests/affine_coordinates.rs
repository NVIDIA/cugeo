// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier extent-free affine and exact-floor/coverage contract checks.

use cugeo_raster::raster_grid::AffineCoordinates;
use cugeo_raster::window::{
    exact_coordinate_window, floor_coordinate, RasterExtent, SamplingFootprint,
};
use cugeo_raster::Error;

#[test]
fn analytic_affine_and_inverse_without_extents() {
    let map = AffineCoordinates::new([10.0, 2.0, 1.0, 20.0, -1.0, 3.0]).unwrap();
    assert_eq!(map.coordinate(-3.0, 2.5).unwrap(), (6.5, 30.5));
    let (col, row) = map.inverse().unwrap().coordinate(6.5, 30.5).unwrap();
    assert!((col + 3.0).abs() < 1e-12 && (row - 2.5).abs() < 1e-12);
    let reflected = AffineCoordinates::new([8.0, -2.0, 0.5, -10.0, 0.25, 4.0]).unwrap();
    assert_eq!(reflected.coordinate(-2.0, 3.0).unwrap(), (13.5, 1.5));
}

#[test]
fn forward_and_inverse_admission_are_separate() {
    let tiny = AffineCoordinates::new([0.0, 1e-320, 0.0, 0.0, 0.0, 1.0]).unwrap();
    assert_eq!(tiny.coordinate(0.0, 2.0).unwrap(), (0.0, 2.0));
    assert!(matches!(tiny.inverse(), Err(Error::InvalidArgument(_))));
    for transform in [
        [0.0, 1.0, 2.0, 0.0, 2.0, 4.0],
        [0.0, 1.0, 1.0, 0.0, 1.0, 1.0 + f64::EPSILON],
        [0.0, f64::NAN, 0.0, 0.0, 0.0, 1.0],
        [f64::INFINITY, 1.0, 0.0, 0.0, 0.0, 1.0],
    ] {
        assert!(matches!(
            AffineCoordinates::new(transform),
            Err(Error::InvalidArgument(_))
        ));
    }
    let huge = AffineCoordinates::new([0.0, f64::MAX, 0.0, 0.0, 0.0, 1.0]).unwrap();
    assert!(matches!(
        huge.coordinate(2.0, 0.0),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        huge.coordinate(f64::NAN, 0.0),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn exact_floor_and_coverage_at_adjacent_integer_boundaries() {
    let extent = RasterExtent::new(4, 3).unwrap();
    for (value, expected) in [
        (-f64::from_bits(1), -1.0),
        (0.0, 0.0),
        (f64::from_bits(1), 0.0),
        (f64::from_bits(1.0f64.to_bits() - 1), 0.0),
        (1.0, 1.0),
        (f64::from_bits(1.0f64.to_bits() + 1), 1.0),
        (f64::from_bits((-1.0f64).to_bits() + 1), -2.0),
        (-1.0, -1.0),
        (f64::from_bits((-1.0f64).to_bits() - 1), -1.0),
        (4.0, 4.0),
        (1e30, 1e30),
    ] {
        assert_eq!(floor_coordinate(value), expected);
        for (x, y) in [(value, 1.0), (1.0, value)] {
            let window = exact_coordinate_window(x, y, extent, SamplingFootprint::Nearest).unwrap();
            let inside = (0.0..4.0).contains(&x) && (0.0..3.0).contains(&y);
            assert_eq!(window.is_some(), inside);
            if let Some(window) = window {
                let actual = if x == value { window.x } else { window.y };
                assert_eq!(actual, expected as usize);
                assert_eq!((window.width, window.height), (1, 1));
            }
        }
    }
}
