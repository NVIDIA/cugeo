// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier public host mapping against generated input-derived root witnesses.
use cugeo_raster::geolocation::{
    CoordinateView, Coordinates, GeolocationGrid, InversePlan, Registration, RegistrationConvention,
};
use cugeo_raster::{Crs, Interpolation, PixelStatus};

#[test]
fn underflow_bounds_identity_and_registration_preserve_source_decisions() {
    let tiny = f64::from_bits(1);
    let cases = [
        (
            vec![0., tiny, 3., 4., 0., tiny, 3., 4.],
            vec![0., 0., 2., 2., 0., 0., 3., 3.],
            [0., 0.],
            [1., 1.],
            [3.5, 2.5],
            [2.5, 0.5],
        ),
        (
            vec![tiny, 1., 2., 0., 1., 2.],
            vec![0., 0., 0., 1., 1., 1.],
            [0., 0.],
            [1., 1.],
            [1., 0.5],
            [1., 0.5],
        ),
        (
            vec![0., 1., 0., 1.],
            vec![0., 0., 1., 1.],
            [1., 1.],
            [tiny, tiny],
            [0.25, 0.75],
            [1., 1.],
        ),
        (
            vec![tiny, 1., 0., 1.],
            vec![0., 0., 1., 1.],
            [0., 0.],
            [1., 1.],
            [0.5, 0.5],
            [0.5, 0.5],
        ),
        (
            vec![-tiny, 1., 0.5, 1.75],
            vec![tiny, 0., 1., 1.5],
            [0., 0.],
            [1., 1.],
            [0.8125, 0.625],
            [0.5, 0.5],
        ),
        (
            vec![0., 1., 0., 1.],
            vec![0., 0., 1., 1.],
            [1., 1.],
            [-tiny, -tiny],
            [0.25, 0.75],
            [1., 1.],
        ),
    ];
    let crs = Crs::from_epsg(32631).unwrap();
    let mut compared = 0;
    for (index, (x, y, offsets, steps, query, expected)) in cases.iter().enumerate() {
        let width = x.len() / 2;
        let geometry = GeolocationGrid::new(
            Coordinates::Dense {
                x: CoordinateView::from_slice(x, width, 2, width * 8, 8).unwrap(),
                y: CoordinateView::from_slice(y, width, 2, width * 8, 8).unwrap(),
            },
            width,
            2,
            &crs,
            Registration::new(*offsets, *steps, RegistrationConvention::PixelCorner).unwrap(),
            None,
        )
        .unwrap();
        for method in [Interpolation::Nearest, Interpolation::Bilinear] {
            let plan = InversePlan::new(geometry, method).unwrap();
            let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
            let mut output = [[f64::NAN; 2]];
            let mut status = [PixelStatus::CoordinateFailure];
            plan.map_host(&[*query], &mut output, &mut status, &mut workspace)
                .unwrap();
            assert_eq!(status, [PixelStatus::Valid], "scenario{index} {method:?}");
            for (k, (actual, expected)) in output[0].into_iter().zip(expected).enumerate() {
                if index < 2 {
                    assert_eq!(actual, *expected);
                } else {
                    assert!((actual - expected).abs() <= 2e-10);
                    assert_eq!(actual.floor(), if index == 2 { 1. } else { 0. });
                }
                if index == 4 && method == Interpolation::Bilinear && k == 0 {
                    assert!(actual > 0.5);
                }
                compared += 1;
            }
        }
    }
    assert!(compared > 0);
    println!("Independent underflow boundary/identity/registration comparisons={compared}");
}

#[test]
fn translated_fields_preserve_certified_source_points() {
    let cases: serde_json::Value =
        serde_json::from_str(include_str!("data/geolocation_execution/cases.json")).unwrap();
    let mut compared = 0;
    for case in cases.as_array().unwrap() {
        let (h, w) = (
            case["source_shape"][0].as_u64().unwrap() as usize,
            case["source_shape"][1].as_u64().unwrap() as usize,
        );
        let decode = |axis: &str| -> Vec<f64> {
            case[axis]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|r| r.as_array().unwrap())
                .map(|v| {
                    let s = v.as_str().unwrap();
                    let mut bytes = [0u8; 8];
                    for (i, b) in bytes.iter_mut().enumerate() {
                        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
                    }
                    f64::from_le_bytes(bytes)
                })
                .collect()
        };
        let x = decode("x");
        let y = decode("y");
        let crs = Crs::from_epsg(case["crs"].as_u64().unwrap() as u32).unwrap();
        for center in [false, true] {
            let steps = if center { [-1., 0.75] } else { [1., 1.] };
            let offsets = if center {
                [w as f64 + 0.5, -0.375]
            } else {
                [0., 0.]
            };
            let geometry = GeolocationGrid::new(
                Coordinates::Dense {
                    x: CoordinateView::from_slice(&x, w, h, w * 8, 8).unwrap(),
                    y: CoordinateView::from_slice(&y, w, h, w * 8, 8).unwrap(),
                },
                w,
                h,
                &crs,
                Registration::new(
                    offsets,
                    steps,
                    if center {
                        RegistrationConvention::PixelCenter
                    } else {
                        RegistrationConvention::PixelCorner
                    },
                )
                .unwrap(),
                None,
            )
            .unwrap();
            for method in [Interpolation::Nearest, Interpolation::Bilinear] {
                let plan = InversePlan::new(geometry, method).unwrap();
                let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
                for probe in case["probes"].as_array().unwrap() {
                    let query = [
                        probe["query"][0].as_f64().unwrap(),
                        probe["query"][1].as_f64().unwrap(),
                    ];
                    let mut output = [[f64::NAN; 2]];
                    let mut status = [PixelStatus::CoordinateFailure];
                    plan.map_host(&[query], &mut output, &mut status, &mut workspace)
                        .unwrap();
                    assert_eq!(
                        status,
                        [PixelStatus::Valid],
                        "{} center={center} {method:?} {query:?}",
                        case["name"]
                    );
                    for k in 0..2 {
                        let expected = offsets[k]
                            + steps[k]
                                * (probe["source"][k].as_f64().unwrap()
                                    + if center { 0.5 } else { 0. });
                        assert!(
                            (output[0][k] - expected).abs() <= 2e-10,
                            "{}: {:?} != {expected}",
                            case["name"],
                            output[0]
                        );
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 0);
    println!("independent translated host source-coordinate comparisons={compared}");
}
