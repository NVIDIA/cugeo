// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier native Rust inverse, using independent affine equations.

use cugeo_raster::geolocation::{
    CoordinateType, CoordinateView, Coordinates, GeolocationGrid, InversePlan, Registration,
    RegistrationConvention::PixelCorner,
};
use cugeo_raster::memory::Residency;
use cugeo_raster::warp::{Interpolation, PixelStatus};
use cugeo_raster::{Crs, Error};

#[test]
fn native_mapping_shared_edge_limited_band_and_workspace_errors() {
    let crs = Crs::from_epsg(4326).unwrap();
    let x = [0_f64, 1., 2.];
    let y = [0_f32, 1.];
    let geometry = GeolocationGrid::new(
        Coordinates::SeparableAxes {
            x: CoordinateView::from_slice(&x, 3, 1, 24, 8).unwrap(),
            y: CoordinateView::from_slice(&y, 2, 1, 8, 4).unwrap(),
        },
        5,
        4,
        &crs,
        Registration::new([0.; 2], [1.; 2], PixelCorner).unwrap(),
        None,
    )
    .unwrap();
    for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
        let plan = InversePlan::new(geometry, interpolation).unwrap();
        let bytes = plan.workspace_bytes();
        assert!(bytes > 0);
        for budget in [0, bytes - 1] {
            assert!(matches!(
                plan.create_workspace(budget),
                Err(Error::ResourceLimit(_))
            ));
        }
        let mut workspace = plan.create_workspace(bytes).unwrap();
        // The exact affine inverse is (X,Y); cells extend only through X=3,Y=2.
        let queries = [
            [1., 0.5],
            [3., 2.],
            [3.5, 0.5],
            [1., 2.5],
            [f64::INFINITY, 0.],
        ];
        let mut mapped = [[-99.; 2]; 5];
        let mut status = [PixelStatus::SourceNodata; 5];
        plan.map_host(&queries, &mut mapped, &mut status, &mut workspace)
            .unwrap();
        assert_eq!(
            status,
            [
                PixelStatus::Valid,
                PixelStatus::Valid,
                PixelStatus::OutsideSource,
                PixelStatus::OutsideSource,
                PixelStatus::CoordinateFailure
            ]
        );
        assert_eq!(&mapped[..2], &queries[..2]);
        assert!(mapped[2..].iter().flatten().all(|v| v.is_nan()));
        let mut coordinates = [[-99.; 2]; 1];
        let mut statuses = [PixelStatus::SourceNodata];
        assert!(matches!(
            plan.map_host(&queries, &mut coordinates, &mut statuses, &mut workspace),
            Err(Error::Buffer(_))
        ));
        assert_eq!(coordinates, [[-99.; 2]]);
        assert_eq!(statuses, [PixelStatus::SourceNodata]);
        plan.map_host(&[], &mut [], &mut [], &mut workspace)
            .unwrap();
    }
}

#[test]
fn native_device_execution_rejects_before_any_coordinate_read() {
    let crs = Crs::from_epsg(4326).unwrap();
    let host = [0_f64; 4];
    let host = CoordinateView::from_slice(&host, 2, 2, 16, 8).unwrap();
    // Execution must reject this non-dereferenceable device address by residency.
    let device = unsafe {
        CoordinateView::from_raw(
            4096usize as *const u8,
            32,
            2,
            2,
            16,
            8,
            CoordinateType::F64,
            Residency::CudaDevice,
        )
        .unwrap()
    };
    for (x, y) in [(host, device), (device, host), (device, device)] {
        let geometry = GeolocationGrid::new(
            Coordinates::Dense { x, y },
            2,
            2,
            &crs,
            Registration::new([0.; 2], [1.; 2], PixelCorner).unwrap(),
            None,
        )
        .unwrap();
        assert!(matches!(
            InversePlan::new(geometry, Interpolation::Nearest),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn encoded_cell_continua_preserve_their_closed_domain() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("data/geolocation_encoded/cases.json")).unwrap();
    let decode = |value: &serde_json::Value| {
        f64::from_bits(u64::from_str_radix(value.as_str().unwrap(), 16).unwrap())
    };
    let crs = Crs::from_epsg(4326).unwrap();
    let mut compared = 0;
    for case in cases.as_array().unwrap() {
        let input = &case["input"];
        if input["form"] != "cell" || case["expected"]["exact"]["kind"] != "continuum" {
            continue;
        }
        let domain: Vec<_> = input["domain"]
            .as_array()
            .unwrap()
            .iter()
            .map(decode)
            .collect();
        if domain != [0., 1., 0., 1.] {
            continue;
        }
        let plane = |name: &str| -> Vec<f64> {
            let p = &input[name];
            p["bits"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| {
                    if p["dtype"] == "f32" {
                        f64::from(f32::from_bits(
                            u32::from_str_radix(value.as_str().unwrap(), 16).unwrap(),
                        ))
                    } else {
                        decode(value)
                    }
                })
                .collect()
        };
        let (x, y) = (plane("x"), plane("y"));
        // Exact Float32 promotion preserves the encoded polynomial. Closed
        // unit-image clipping makes the physical domain equal to the oracle's.
        let geometry = GeolocationGrid::new(
            Coordinates::Dense {
                x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
                y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
            },
            1,
            1,
            &crs,
            Registration::new([0.; 2], [1.; 2], PixelCorner).unwrap(),
            None,
        )
        .unwrap();
        let plan = InversePlan::new(geometry, Interpolation::Nearest).unwrap();
        let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
        let query = std::array::from_fn(|k| decode(&input["target"][k]));
        let mut coordinates = [[0.; 2]];
        let mut status = [PixelStatus::Valid];
        plan.map_host(&[query], &mut coordinates, &mut status, &mut workspace)
            .unwrap();
        assert_eq!(
            u64::from(status[0] as u32),
            case["expected"]["status_before_sampling"].as_u64().unwrap(),
            "{}",
            case["id"]
        );
        assert!(coordinates[0].iter().all(|v| v.is_nan()));
        compared += 1;
    }
    assert!(compared > 0, "empty native continuum population");
    println!("Native closed-domain encoded continuum comparisons: {compared}");
}
