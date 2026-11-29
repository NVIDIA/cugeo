// SPDX-FileCopyrightText: Copyright (c) 2000, Frank Warmerdam <warmerdam@pobox.com>
// SPDX-FileCopyrightText: Copyright (c) 2016, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2016, 2017 Thomas Knudsen/SDFE
// SPDX-FileCopyrightText: Copyright (c) 2018, Thomas Knudsen / SDFE
// SPDX-FileCopyrightText: Copyright (c) 2019, Even Rouault, <even.rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The step drivers and the Cartesian, geodetic and grid operations are adapted from
// PROJ's fwd.cpp, inv.cpp, cart.cpp, grids.cpp and 4D_api.cpp; see
// THIRD_PARTY_NOTICES.md.

//! A scalar evaluation of route steps that mirrors PROJ's step drivers. Tests
//! use it to check the lowering against PROJ and as the device reference.

use super::super::RowFailure;
use super::{
    adjust_longitude, GridGeometry, Route, RouteGrid, RouteStep, RouteStepKind, StepUnits,
};
use std::f64::consts::{FRAC_PI_2, PI};

type Row = std::result::Result<[f64; 3], RowFailure>;

/// Evaluate a route without projection steps; PROJ is the reference for
/// projection steps.
pub(crate) fn evaluate(route: &Route, input: [f64; 3]) -> Row {
    if let Some(region) = &route.region {
        if !region.contains(input[0], input[1]) {
            return Err(RowFailure::OutsideImplementationLimits);
        }
    }
    let mut coordinate = input;
    let mut saved = 0.0;
    for step in &route.steps {
        coordinate = match step.kind {
            RouteStepKind::Push => {
                saved = coordinate[2];
                coordinate
            }
            RouteStepKind::Pop => [coordinate[0], coordinate[1], saved],
            _ if step.inverse => inverse(route, step, coordinate)?,
            _ => forward(route, step, coordinate)?,
        };
    }
    if coordinate.iter().all(|value| value.is_finite()) {
        Ok(coordinate)
    } else {
        Err(RowFailure::Numerical { proj_error: 0 })
    }
}

fn forward(route: &Route, step: &RouteStep, mut c: [f64; 3]) -> Row {
    if !step.skip_prepare {
        if step.left == StepUnits::Radians {
            route.forward_preparation.radians(&mut c)?;
        } else if c.contains(&f64::INFINITY) {
            return Err(RowFailure::Numerical { proj_error: 0 });
        }
    } else if c[0] == f64::INFINITY {
        return Err(RowFailure::Numerical { proj_error: 0 });
    }
    c = operate(route, step, c, false)?;
    if c[0] == f64::INFINITY {
        return Err(RowFailure::Numerical { proj_error: 0 });
    }
    if !step.skip_finalize && step.right == StepUnits::Radians {
        c[2] = 1.0 * (c[2] + 0.0);
    }
    Ok(c)
}

fn inverse(route: &Route, step: &RouteStep, mut c: [f64; 3]) -> Row {
    if !step.skip_prepare {
        if c.contains(&f64::INFINITY) {
            return Err(RowFailure::OutsideOperationDomain);
        }
        if step.right == StepUnits::Radians {
            c[2] = 1.0 * c[2] - 0.0;
        }
    } else if c[0] == f64::INFINITY {
        return Err(RowFailure::Numerical { proj_error: 0 });
    }
    c = operate(route, step, c, true)?;
    if c[0] == f64::INFINITY {
        return Err(RowFailure::Numerical { proj_error: 0 });
    }
    if !step.skip_finalize && step.left == StepUnits::Radians {
        c[0] = (c[0] + 0.0) + 0.0;
        c[0] = adjust_longitude(c[0]);
    }
    Ok(c)
}

fn operate(route: &Route, step: &RouteStep, c: [f64; 3], inverse: bool) -> Row {
    Ok(match &step.kind {
        RouteStepKind::AxisSwap {
            count,
            source,
            sign,
        } => {
            let mut out = c;
            for axis in 0..*count {
                out[axis] = c[source[axis]] * sign[axis];
            }
            out
        }
        RouteStepKind::UnitConvert {
            xy_factor,
            z_factor,
        } => {
            if inverse {
                [c[0] / xy_factor, c[1] / xy_factor, c[2] / z_factor]
            } else {
                [c[0] * xy_factor, c[1] * xy_factor, c[2] * z_factor]
            }
        }
        RouteStepKind::VerticalGridShift {
            grids,
            multiplier,
            applies,
        } => {
            if !applies || grids.is_empty() {
                c
            } else {
                let grids: Vec<&RouteGrid> =
                    grids.iter().map(|index| &route.grids[*index]).collect();
                let value = grid_value(&grids, c[0], c[1], *multiplier)?;
                if inverse {
                    [c[0], c[1], c[2] - value]
                } else {
                    [c[0], c[1], c[2] + value]
                }
            }
        }
        RouteStepKind::Cartesian {
            semi_major_metres: a,
            eccentricity_squared: es,
            reciprocal_semi_major: ra,
            semi_minor_ratio: b_div_a,
            second_eccentricity_squared: e2s,
        } => {
            if inverse {
                geodetic(c, *a, *es, *ra, *b_div_a, *e2s)
            } else {
                cartesian(c, *a, *es)
            }
        }
        RouteStepKind::Push | RouteStepKind::Pop | RouteStepKind::Projection(_) => {
            unreachable!("evaluate runs stack steps and refuses projection steps")
        }
        RouteStepKind::Helmert {
            translation_metres: t,
            rotation: r,
            scale,
            translation_only,
            ..
        } => {
            if *translation_only {
                if inverse {
                    [c[0] - t[0], c[1] - t[1], c[2] - t[2]]
                } else {
                    [c[0] + t[0], c[1] + t[1], c[2] + t[2]]
                }
            } else if inverse {
                let [x, y, z] = [0, 1, 2].map(|axis| (c[axis] - t[axis]) / scale);
                [0, 1, 2].map(|axis| (r[0][axis] * x + r[1][axis] * y + r[2][axis] * z) + 0.0)
            } else {
                let [x, y, z] = c;
                [0, 1, 2].map(|axis| {
                    scale * (r[axis][0] * x + r[axis][1] * y + r[axis][2] * z) + t[axis]
                })
            }
        }
    })
}

fn normal_radius_of_curvature(a: f64, es: f64, sin_latitude: f64) -> f64 {
    if es == 0.0 {
        return a;
    }
    a / (1.0 - es * sin_latitude * sin_latitude).sqrt()
}

fn cartesian([longitude, latitude, height]: [f64; 3], a: f64, es: f64) -> [f64; 3] {
    let cos_latitude = latitude.cos();
    let sin_latitude = latitude.sin();
    let n = normal_radius_of_curvature(a, es, sin_latitude);
    [
        (n + height) * cos_latitude * longitude.cos(),
        (n + height) * cos_latitude * longitude.sin(),
        (n * (1.0 - es) + height) * sin_latitude,
    ]
}

fn geodetic([x, y, z]: [f64; 3], a: f64, es: f64, ra: f64, b_div_a: f64, e2s: f64) -> [f64; 3] {
    let x_div_a = x * ra;
    let y_div_a = y * ra;
    let z_div_a = z * ra;
    let p_div_a = (x_div_a * x_div_a + y_div_a * y_div_a).sqrt();
    let p_div_a_b_div_a = p_div_a * b_div_a;
    let norm = (z_div_a * z_div_a + p_div_a_b_div_a * p_div_a_b_div_a).sqrt();
    let (c, s) = if norm != 0.0 {
        let inverse_norm = 1.0 / norm;
        (p_div_a_b_div_a * inverse_norm, z_div_a * inverse_norm)
    } else {
        (1.0, 0.0)
    };
    let y_phi = z_div_a + e2s * b_div_a * s * s * s;
    let x_phi = p_div_a - es * c * c * c;
    let norm_phi = (y_phi * y_phi + x_phi * x_phi).sqrt();
    let (mut cos_latitude, mut sin_latitude) = if norm_phi != 0.0 {
        let inverse_norm_phi = 1.0 / norm_phi;
        (x_phi * inverse_norm_phi, y_phi * inverse_norm_phi)
    } else {
        (1.0, 0.0)
    };
    let latitude = if x_phi <= 0.0 {
        cos_latitude = 0.0;
        sin_latitude = if z >= 0.0 { 1.0 } else { -1.0 };
        if z >= 0.0 {
            FRAC_PI_2
        } else {
            -FRAC_PI_2
        }
    } else {
        (y_phi / x_phi).atan()
    };
    let longitude = y_div_a.atan2(x_div_a);
    let height = if cos_latitude < 1e-6 {
        let cos_squared = cos_latitude * cos_latitude;
        let sin_squared = sin_latitude * sin_latitude;
        let b_div_a_squared = b_div_a * b_div_a;
        let b_div_a_squared_sin_squared = b_div_a_squared * sin_squared;
        let radius = a
            * ((cos_squared + b_div_a_squared * b_div_a_squared_sin_squared)
                / (cos_squared + b_div_a_squared_sin_squared))
                .sqrt();
        z.abs() - radius
    } else {
        let n = normal_radius_of_curvature(a, es, sin_latitude);
        a * p_div_a / cos_latitude - n
    };
    [longitude, latitude, height]
}

fn contains(geometry: &GridGeometry, mut longitude: f64, latitude: f64) -> bool {
    if !(latitude >= geometry.south && latitude <= geometry.north) {
        return false;
    }
    if geometry.full_world_longitude {
        return true;
    }
    if longitude < geometry.west {
        longitude += 2.0 * PI;
    } else if longitude > geometry.east {
        longitude -= 2.0 * PI;
    }
    longitude >= geometry.west && longitude <= geometry.east
}

fn grid_value(
    grids: &[&RouteGrid],
    longitude: f64,
    latitude: f64,
    multiplier: f64,
) -> std::result::Result<f64, RowFailure> {
    if latitude.is_nan() || longitude.is_nan() {
        return Ok(f64::INFINITY);
    }
    let grid = grids
        .iter()
        .find(|grid| contains(&grid.geometry, longitude, latitude))
        .ok_or(RowFailure::OutsideGrid)?;
    let g = &grid.geometry;
    let width = f64::from(g.width);
    let mut x = (longitude - g.west) * g.inverse_resolution_x;
    if longitude < g.west {
        x = if g.full_world_longitude {
            ((x + width) % width + width) % width
        } else {
            (longitude + 2.0 * PI - g.west) * g.inverse_resolution_x
        };
    } else if longitude > g.east {
        x = if g.full_world_longitude {
            ((x + width) % width + width) % width
        } else {
            (longitude - 2.0 * PI - g.west) * g.inverse_resolution_x
        };
    }
    let mut y = (latitude - g.south) * g.inverse_resolution_y;
    let ix = x.floor().round() as i64;
    if !(ix >= 0 && ix < i64::from(g.width)) {
        return Err(RowFailure::OutsideGrid);
    }
    let iy = y.floor().round() as i64;
    x -= ix as f64;
    y -= iy as f64;
    let mut ix2 = ix + 1;
    if ix2 >= i64::from(g.width) {
        ix2 = if g.full_world_longitude {
            0
        } else {
            i64::from(g.width) - 1
        };
    }
    let iy2 = (iy + 1).min(i64::from(g.height) - 1);
    let samples = &grid.prepared.grid.subgrids[0].samples;
    let sample = |column: i64, row_from_bottom: i64| {
        let row = i64::from(g.height) - 1 - row_from_bottom;
        samples[(row * i64::from(g.width) + column) as usize]
    };
    let values = [
        sample(ix, iy),
        sample(ix2, iy),
        sample(ix, iy2),
        sample(ix2, iy2),
    ];
    let xy = x * y;
    let weights = [1.0 - x - y + xy, x - xy, y - xy, xy];
    let valid = values.map(|value| !(g.nodata == Some(value) || value.is_nan()));
    let mut result;
    if valid.iter().all(|valid| *valid) {
        result = f64::from(values[0]) * weights[0];
        for index in 1..4 {
            result += f64::from(values[index]) * weights[index];
        }
    } else if valid.iter().all(|valid| !valid) {
        return Err(RowFailure::GridNodata);
    } else {
        result = 0.0;
        let mut total = 0.0;
        if valid[0] {
            result = f64::from(values[0]) * weights[0];
            total = weights[0];
        }
        for index in 1..4 {
            if valid[index] {
                result += f64::from(values[index]) * weights[index];
                total += weights[index];
            }
        }
        result /= total;
    }
    Ok(result * multiplier)
}
