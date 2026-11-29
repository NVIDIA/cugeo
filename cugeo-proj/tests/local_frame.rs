// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{RowStatus, Wgs84EnuAnchor, Wgs84EnuFrame};

fn frame(lon: f64, lat: f64, height: f64) -> Wgs84EnuFrame {
    Wgs84EnuFrame::prepare(Wgs84EnuAnchor {
        longitude_degrees: lon,
        latitude_degrees: lat,
        ellipsoidal_height_metres: height,
    })
    .unwrap()
}

#[test]
fn cardinal_positions_and_axes_are_exact() {
    let equator = frame(-0.0, 0.0, -100.0);
    assert!(equator.anchor.longitude_degrees.is_sign_negative());
    assert_eq!(equator.ecef_origin_metres, [6378037.0, 0.0, 0.0]);
    assert_eq!(
        equator.local_axis_ecef_rows,
        [0., 1., 0., 0., 0., 1., 1., 0., 0.]
    );
    assert_eq!(equator.to_enu([6378044.0, 2.0, -3.0]), Ok([2., -3., 7.]));
    assert_eq!(equator.to_ecef([2., -3., 7.]), Ok([6378044.0, 2.0, -3.0]));
    let pole = frame(90., 90., 0.);
    assert_eq!(
        pole.local_axis_ecef_rows,
        [-1., 0., 0., 0., -1., 0., 0., 0., 1.]
    );
    assert_eq!(pole.ecef_origin_metres[0], 0.);
    assert_eq!(pole.ecef_origin_metres[1], 0.);
    assert!((pole.ecef_origin_metres[2] - 6356752.314245179).abs() < 1e-9);
    let west = frame(-180., -90., 0.);
    assert_eq!(
        west.local_axis_ecef_rows,
        [0., -1., 0., -1., 0., 0., 0., 0., -1.]
    );
    assert_eq!(
        west.local_axis_ecef_rows,
        frame(180., -90., 0.).local_axis_ecef_rows
    );
}

#[test]
fn invalid_anchors_and_unrepresentable_arithmetic_have_typed_failures() {
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for anchor in [
            Wgs84EnuAnchor {
                longitude_degrees: v,
                latitude_degrees: 0.,
                ellipsoidal_height_metres: 0.,
            },
            Wgs84EnuAnchor {
                longitude_degrees: 0.,
                latitude_degrees: v,
                ellipsoidal_height_metres: 0.,
            },
            Wgs84EnuAnchor {
                longitude_degrees: 0.,
                latitude_degrees: 0.,
                ellipsoidal_height_metres: v,
            },
        ] {
            assert_eq!(Wgs84EnuFrame::prepare(anchor), Err(RowStatus::InvalidInput));
        }
    }
    for (lon, lat) in [
        (180.0001, 0.),
        (-180.0001, 0.),
        (0., 90.0001),
        (0., -90.0001),
    ] {
        assert_eq!(
            Wgs84EnuFrame::prepare(Wgs84EnuAnchor {
                longitude_degrees: lon,
                latitude_degrees: lat,
                ellipsoidal_height_metres: 0.,
            }),
            Err(RowStatus::InvalidInput)
        );
    }
    let huge = frame(0., 0., f64::MAX);
    for height in [-f64::MAX, f64::MAX] {
        for longitude in [-180., -90., -0.0, 0., 90., 180.] {
            for latitude in [-90., -0.0, 0., 90.] {
                assert!(frame(longitude, latitude, height)
                    .ecef_origin_metres
                    .iter()
                    .all(|value| value.is_finite()));
            }
        }
    }
    assert_eq!(
        huge.to_enu([-f64::MAX, 0., 0.]),
        Err(RowStatus::NumericalFailure)
    );
    assert_eq!(
        huge.to_ecef([0., 0., f64::MAX]),
        Err(RowStatus::NumericalFailure)
    );
    for input in [
        [f64::NAN, 0., 0.],
        [0., f64::INFINITY, 0.],
        [0., 0., f64::NEG_INFINITY],
    ] {
        assert_eq!(huge.to_enu(input), Err(RowStatus::InvalidInput));
        assert_eq!(huge.to_ecef(input), Err(RowStatus::InvalidInput));
    }
}
