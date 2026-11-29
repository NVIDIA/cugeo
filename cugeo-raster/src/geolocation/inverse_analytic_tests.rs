// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier public host inverses of independent bilinear input equations.

use super::{
    CoordinateView, Coordinates, GeolocationGrid, InversePlan, Registration, RegistrationConvention,
};
use crate::{Crs, Interpolation, PixelStatus};

pub(super) fn with_fields(mut check: impl FnMut(GeolocationGrid<'_>, &[[f64; 2]], &[[f64; 2]])) {
    let crs = Crs::from_epsg(32631).unwrap();
    for (width, height, reverse, a, b) in [
        (1001, 1001, true, 1.0, 1.0 / 1024.0),
        (19, 23, false, 3.0, -1.0 / 64.0),
        (31, 17, true, 0.5, 1.0 / 16.0),
    ] {
        let w = width as f64;
        let h = height as f64;
        let offset = if reverse { w } else { 0.0 };
        let step = if reverse { -w / 2.0 } else { w / 2.0 };
        let s = [offset + step * 0.5, offset + step * 1.5];
        let t = [h / 4.0, h * 3.0 / 4.0];
        let x = [s[0], s[1], s[0], s[1]];
        let y = [
            t[0] * (a + b * s[0]),
            t[0] * (a + b * s[1]),
            t[1] * (a + b * s[0]),
            t[1] * (a + b * s[1]),
        ];
        let grid = GeolocationGrid::new(
            Coordinates::Dense {
                x: CoordinateView::from_slice(&x, 2, 2, 16, 8).unwrap(),
                y: CoordinateView::from_slice(&y, 2, 2, 16, 8).unwrap(),
            },
            width,
            height,
            &crs,
            Registration::new(
                [offset, 0.0],
                [step, h / 2.0],
                RegistrationConvention::PixelCenter,
            )
            .unwrap(),
            None,
        )
        .unwrap();
        assert!(a > 0.0 && a + b * w > 0.0);
        let (queries, expected): (Vec<_>, Vec<_>) = if width == 1001 {
            (0..2)
                .flat_map(|row| {
                    (0..4).map(move |column| {
                        let q = [
                            0.75 + 249.75 * (column as f64 + 0.5),
                            187.75 + 625.5 * (row as f64 + 0.5),
                        ];
                        (q, [q[0], q[1] / (a + b * q[0])])
                    })
                })
                .unzip()
        } else {
            [
                [w / 8.0, h * 3.0 / 8.0],
                [w * 5.0 / 8.0, h * 7.0 / 8.0],
                [w / 2.0, h / 2.0],
                [-0.25, h / 2.0],
                [w + 0.25, h / 2.0],
                [w / 2.0, -0.25],
                [w / 2.0, h + 0.25],
            ]
            .into_iter()
            .map(|p| ([p[0], p[1] * (a + b * p[0])], p))
            .unzip()
        };
        check(grid, &queries, &expected);
    }
}

#[test]
fn registered_quadratic_branch_domain_exclusion() {
    let mut compared = 0;
    with_fields(|grid, queries, expected| {
        for interpolation in [Interpolation::Nearest, Interpolation::Bilinear] {
            let plan = InversePlan::new(grid, interpolation).unwrap();
            let mut workspace = plan.create_workspace(plan.workspace_bytes()).unwrap();
            let mut coordinates = vec![[f64::NAN; 2]; queries.len()];
            let mut statuses = vec![PixelStatus::CoordinateFailure; queries.len()];
            plan.map_host(queries, &mut coordinates, &mut statuses, &mut workspace)
                .unwrap();
            let [height, width] = grid.source_shape();
            for ((&actual, &status), &point) in coordinates.iter().zip(&statuses).zip(expected) {
                let inside = point[0] >= 0.0
                    && point[0] < width as f64
                    && point[1] >= 0.0
                    && point[1] < height as f64;
                assert_eq!(
                    status,
                    if inside {
                        PixelStatus::Valid
                    } else {
                        PixelStatus::OutsideSource
                    },
                    "{interpolation:?}: {point:?}"
                );
                if inside {
                    for axis in 0..2 {
                        assert!(
                            (actual[axis] - point[axis]).abs() <= 2e-10,
                            "source-pixel coordinate {axis}: {actual:?} vs {point:?}"
                        );
                    }
                } else {
                    assert!(actual.iter().all(|v| v.is_nan()));
                }
                compared += 1;
            }
        }
    });
    assert!(compared > 0);
    eprintln!("independent registered inverse queries compared: {compared}");
}
