// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::stages::{Ellipsoid, OperationStage, OperationStageKind};
use super::super::{
    resolve, AreaOfInterest, EpochChoice, ResolutionRequest, ResourceDirectory, RowFailure,
};
use super::*;
use crate::proj::crs::preparation::Preparation;
use crate::test_directory::TemporaryDirectory;
use crate::test_grid::{GeographicGrid, NODATA};
use crate::{Buffer, BufferMut, RowStatus, ValidityMut};

const EGM96: &str = "us_nga_egm96_15.tif";
const EGM2008: &str = "us_nga_egm08_25.tif";

const REGIONAL: GeographicGrid = GeographicGrid {
    west: -2.0,
    north: 2.0,
    step: 1.0,
    columns: 5,
    rows: 5,
};

const GLOBAL: GeographicGrid = GeographicGrid {
    west: -180.0,
    north: 90.0,
    step: 30.0,
    columns: 13,
    rows: 7,
};

fn regional_value(longitude: f64, latitude: f64) -> f32 {
    if (longitude, latitude) == (1.0, -1.0) {
        return NODATA;
    }
    if longitude == 2.0 && latitude <= -1.0 {
        return NODATA;
    }
    (10.0 + 0.5 * longitude + 0.25 * latitude + 0.01 * longitude * latitude) as f32
}

fn global_value(longitude: f64, latitude: f64) -> f32 {
    (20.0 + 0.1 * longitude - 0.2 * latitude + 1e-3 * longitude * latitude) as f32
}

fn resolution(directory: &TemporaryDirectory, source: &str, target: &str) -> Resolution {
    resolution_at(directory, source, target, None, None)
}

fn resolution_at(
    directory: &TemporaryDirectory,
    source: &str,
    target: &str,
    area_of_interest: Option<AreaOfInterest>,
    epoch: Option<f64>,
) -> Resolution {
    let resources = ResourceDirectory::new(directory.path()).unwrap();
    resolve(&ResolutionRequest {
        preparation: None,
        source,
        target,
        area_of_interest,
        resources: Some(&resources),
        pin: None,
        epoch: epoch.map(|decimal_year| EpochChoice::Supplied { decimal_year }),
    })
    .unwrap()
}

fn next_up(value: f64) -> f64 {
    if value == 0.0 {
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    f64::from_bits(if value > 0.0 { bits + 1 } else { bits - 1 })
}

fn next_down(value: f64) -> f64 {
    -next_up(-value)
}

/// Longitude and latitude probes around every node and cell edge of `grid`,
/// beyond its coverage, and at adjacent representable values.
fn probes(grid: &GeographicGrid) -> Vec<(f64, f64)> {
    let mut longitudes = vec![];
    let mut latitudes = vec![];
    for column in 0..=grid.columns {
        let longitude = grid.west + f64::from(column) * grid.step - grid.step / 2.0;
        longitudes.extend([longitude, grid.west + f64::from(column) * grid.step]);
    }
    for row in 0..=grid.rows {
        let latitude = grid.north - f64::from(row) * grid.step + grid.step / 2.0;
        latitudes.extend([latitude, grid.north - f64::from(row) * grid.step]);
    }
    longitudes.extend([179.9, -179.9, 180.0, -180.0, 190.0, -190.0, 359.0, 540.0]);
    latitudes.extend([90.0, -90.0, 89.99, 95.0, -95.0]);
    let adjacent = |values: &mut Vec<f64>| {
        let base = values.clone();
        values.extend(
            base.iter()
                .flat_map(|value| [next_up(*value), next_down(*value)]),
        );
    };
    adjacent(&mut longitudes);
    adjacent(&mut latitudes);
    let mut points = Vec::new();
    for longitude in &longitudes {
        for latitude in &latitudes {
            points.push((*longitude, *latitude));
        }
    }
    points
}

/// Host rows of the selected operation alone, each failure its own cause:
/// without the alternatives that classify a row by PROJ's retry.
fn proj_rows(
    resolution: &Resolution,
    axis_order: AxisOrder,
    rows: &[[f64; 3]],
) -> Vec<std::result::Result<[f64; 3], RowFailure>> {
    let mut selected = resolution.clone();
    selected.alternatives = None;
    let mut transform = selected.prepare_host(axis_order, None).unwrap();
    let count = rows.len();
    let input: [Vec<f64>; 3] = [0, 1, 2].map(|axis| rows.iter().map(|row| row[axis]).collect());
    let mut values = [vec![0.0; count], vec![0.0; count], vec![0.0; count]];
    let mut status = vec![RowStatus::Ok; count];
    let mut failures = vec![None; count];
    let mut validity = vec![0; count.div_ceil(8)];
    {
        let [x, y, z] = &mut values;
        transform
            .transform(
                input.iter().map(|axis| Buffer::contiguous(axis)).collect(),
                vec![
                    BufferMut::contiguous(x),
                    BufferMut::contiguous(y),
                    BufferMut::contiguous(z),
                ],
                None,
                Some(ValidityMut::new(&mut validity, 0, count).unwrap()),
                &mut status,
                Some(&mut failures),
            )
            .unwrap();
    }
    (0..count)
        .map(|row| {
            assert_ne!(validity[row / 8] & (1 << (row % 8)), 0);
            match failures[row] {
                Some(failure) => {
                    assert_eq!(status[row], failure.status());
                    assert!(values.iter().all(|axis| axis[row].is_nan()));
                    Err(failure)
                }
                None => {
                    assert_eq!(status[row], RowStatus::Ok);
                    Ok([values[0][row], values[1][row], values[2][row]])
                }
            }
        })
        .collect()
}

/// The unit of the output ordinates that a comparison measures in metres.
#[derive(Clone, Copy)]
enum Output {
    Geographic,
    Cartesian,
}

const MAXIMUM_ERROR_METRES: f64 = 1e-6;
const METRES_PER_DEGREE: f64 = 6_378_137.0 * std::f64::consts::PI / 180.0;

/// Check a transformed row against the one-micrometre contract. Rows with
/// non-physical magnitudes, such as 1e308 m heights, test overflow
/// classification and are compared to a few units in the last place.
fn assert_within_contract(output: Output, row: &[f64; 3], expected: [f64; 3], actual: [f64; 3]) {
    let difference = [0, 1, 2].map(|axis| (actual[axis] - expected[axis]).abs());
    let error = match output {
        Output::Cartesian => difference[0].max(difference[1]).max(difference[2]),
        Output::Geographic => (difference[0] * METRES_PER_DEGREE)
            .max(difference[1] * METRES_PER_DEGREE)
            .max(difference[2]),
    };
    let magnitude = expected
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let allowed = MAXIMUM_ERROR_METRES.max(16.0 * f64::EPSILON * magnitude);
    assert!(
        error <= allowed,
        "{row:?}: PROJ {expected:?}, route {actual:?}, error {error:e} m"
    );
}

/// Compare the lowered route with PROJ and return the number of transformed
/// rows and the distinct failures.
fn assert_matches_proj(
    resolution: &Resolution,
    axis_order: AxisOrder,
    points: &[(f64, f64)],
) -> (usize, Vec<RowFailure>) {
    let rows: Vec<[f64; 3]> = points
        .iter()
        .map(|(longitude, latitude)| match axis_order {
            AxisOrder::AlwaysXy => [*longitude, *latitude, 100.0],
            AxisOrder::Native => [*latitude, *longitude, 100.0],
        })
        .collect();
    assert_rows_match_proj(resolution, axis_order, Output::Geographic, &rows)
}

fn assert_rows_match_proj(
    resolution: &Resolution,
    axis_order: AxisOrder,
    output: Output,
    rows: &[[f64; 3]],
) -> (usize, Vec<RowFailure>) {
    let route = resolution.prepare_route(axis_order, None).unwrap();
    let expected = proj_rows(resolution, axis_order, rows);
    let mut transformed = 0;
    let mut failures = Vec::new();
    for (row, expected) in rows.iter().zip(expected) {
        if let Err(failure) = expected {
            if !failures.contains(&failure) {
                failures.push(failure);
            }
        }
        let actual = reference::evaluate(&route, *row);
        match (&expected, &actual) {
            (Ok(expected), Ok(actual)) => {
                transformed += 1;
                assert_within_contract(output, row, *expected, *actual);
            }
            _ => assert_eq!(expected, actual, "{row:?}"),
        }
    }
    (transformed, failures)
}

#[test]
fn geoid_routes_lower_to_typed_steps() {
    let directory = TemporaryDirectory::new("route-lower");
    REGIONAL.write(&directory.path().join(EGM96), regional_value);
    let resolution = resolution(&directory, "EPSG:4326+5773", "EPSG:4979");
    let route = resolution.prepare_route(AxisOrder::Native, None).unwrap();
    let methods: Vec<&str> = route
        .steps
        .iter()
        .map(|step| match step.kind {
            RouteStepKind::AxisSwap { .. } => "axisswap",
            RouteStepKind::UnitConvert { .. } => "unitconvert",
            RouteStepKind::VerticalGridShift { .. } => "vgridshift",
            RouteStepKind::Cartesian { .. } => "cart",
            RouteStepKind::Helmert { .. } => "helmert",
            RouteStepKind::Push => "push",
            RouteStepKind::Pop => "pop",
            RouteStepKind::Projection(_) => "projection",
        })
        .collect();
    assert_eq!(
        methods,
        [
            "axisswap",
            "unitconvert",
            "vgridshift",
            "unitconvert",
            "axisswap"
        ]
    );
    assert_eq!(
        route.steps[0].kind,
        RouteStepKind::AxisSwap {
            count: 2,
            source: [1, 0, 2],
            sign: [1.0; 3],
        }
    );
    assert_eq!(
        route.steps[1].kind,
        RouteStepKind::UnitConvert {
            xy_factor: DEGREES_TO_RADIANS,
            z_factor: 1.0,
        }
    );
    assert_eq!(route.steps[1].right, StepUnits::Radians);
    assert_eq!(route.grids.len(), 1);
    assert_eq!(route.grids[0].prepared.name, EGM96);
    assert_eq!(route.grid_sample_bytes(), 5 * 5 * 4);
    let geometry = route.grids[0].geometry;
    assert_eq!(geometry.west, -2.0 * DEGREES_TO_RADIANS);
    assert_eq!(geometry.north, 2.0 * DEGREES_TO_RADIANS);
    assert!(!geometry.full_world_longitude);
    assert_eq!(geometry.nodata, Some(NODATA));

    let always_xy = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
    assert!(always_xy
        .steps
        .iter()
        .all(|step| !matches!(step.kind, RouteStepKind::AxisSwap { .. })));
}

#[test]
fn regional_routes_match_proj() {
    let directory = TemporaryDirectory::new("route-regional");
    REGIONAL.write(&directory.path().join(EGM96), regional_value);
    let points = probes(&REGIONAL);
    for (source, target) in [
        ("EPSG:4326+5773", "EPSG:4979"),
        ("EPSG:4979", "EPSG:4326+5773"),
    ] {
        let resolution = resolution(&directory, source, target);
        for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let (transformed, failures) = assert_matches_proj(&resolution, axis_order, &points);
            assert!(transformed > 100, "{source} -> {target}: {transformed}");
            for failure in [
                RowFailure::OutsideGrid,
                RowFailure::GridNodata,
                RowFailure::Numerical { proj_error: 0 },
            ] {
                assert!(
                    failures.contains(&failure),
                    "{source} -> {target}: {failures:?}"
                );
            }
        }
    }
}

#[test]
fn full_world_routes_match_proj_across_the_antimeridian_and_poles() {
    let directory = TemporaryDirectory::new("route-global");
    GLOBAL.write(&directory.path().join(EGM96), global_value);
    let points = probes(&GLOBAL);
    for (source, target) in [
        ("EPSG:4326+5773", "EPSG:4979"),
        ("EPSG:4979", "EPSG:4326+5773"),
    ] {
        let resolution = resolution(&directory, source, target);
        let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
        assert!(route.grids[0].geometry.full_world_longitude);
        let shift_is_inverse = route.steps.iter().any(|step| {
            step.inverse && matches!(step.kind, RouteStepKind::VerticalGridShift { .. })
        });
        let beyond_pole = if shift_is_inverse {
            RowFailure::OutsideGrid
        } else {
            RowFailure::OutsideOperationDomain
        };
        for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let (transformed, failures) = assert_matches_proj(&resolution, axis_order, &points);
            assert!(transformed > 100, "{source} -> {target}: {transformed}");
            assert_eq!(failures, [beyond_pole], "{source} -> {target}");
        }
    }
}

#[test]
fn two_grid_routes_match_proj_in_both_directions() {
    let directory = TemporaryDirectory::new("route-two-grid");
    GLOBAL.write(&directory.path().join(EGM96), global_value);
    REGIONAL.write(&directory.path().join(EGM2008), regional_value);
    let points = probes(&REGIONAL);
    for (source, target) in [
        ("EPSG:4326+5773", "EPSG:4326+3855"),
        ("EPSG:4326+3855", "EPSG:4326+5773"),
    ] {
        let resolution = resolution(&directory, source, target);
        let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
        let shifts: Vec<(bool, &str)> = route
            .steps
            .iter()
            .filter_map(|step| match &step.kind {
                RouteStepKind::VerticalGridShift { grids, .. } => {
                    Some((step.inverse, route.grids[grids[0]].prepared.name.as_str()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(shifts.len(), 2, "{source} -> {target}");
        let (transformed, _) = assert_matches_proj(&resolution, AxisOrder::AlwaysXy, &points);
        assert!(transformed > 100, "{source} -> {target}: {transformed}");
    }
}

#[test]
fn polar_preparation_matches_the_selected_runtime() {
    let budget = &Preparation::new(None, 0).unwrap();

    let directory = TemporaryDirectory::new("route-polar-preparation");
    GLOBAL.write(&directory.path().join(EGM96), global_value);
    REGIONAL.write(&directory.path().join(EGM2008), regional_value);
    let limit = (std::f64::consts::FRAC_PI_2 + 1e-12) / DEGREES_TO_RADIANS;
    let latitudes = [
        next_down(90.0),
        90.0,
        next_up(90.0),
        next_down(limit),
        limit,
        next_up(limit),
        90.0 + 1e-10,
        f64::MAX,
    ];
    let points: Vec<_> = [-195.0, 0.0, 195.0]
        .into_iter()
        .flat_map(|longitude| {
            latitudes
                .into_iter()
                .flat_map(move |latitude| [(longitude, latitude), (longitude, -latitude)])
        })
        .collect();
    for (source, target, output) in [
        ("EPSG:4979", "EPSG:4978", Output::Cartesian),
        ("EPSG:4326+5773", "EPSG:4979", Output::Geographic),
        ("EPSG:4979", "EPSG:4326+5773", Output::Geographic),
        ("EPSG:4326+3855", "EPSG:4979", Output::Geographic),
        ("EPSG:4979", "EPSG:4326+3855", Output::Geographic),
        ("EPSG:4326+5773", "EPSG:4326+3855", Output::Geographic),
        ("EPSG:4326+3855", "EPSG:4326+5773", Output::Geographic),
    ] {
        let resolution = resolution(&directory, source, target);
        for order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let rows: Vec<_> = points
                .iter()
                .flat_map(|&(longitude, latitude)| {
                    [100.0, f64::MAX].map(|height| match order {
                        AxisOrder::AlwaysXy => [longitude, latitude, height],
                        AxisOrder::Native => [latitude, longitude, height],
                    })
                })
                .collect();
            let resources = ResourceDirectory::new(directory.path()).unwrap();
            let context =
                super::super::factory::ResolutionContext::new(Some(&resources), budget).unwrap();
            let definition = match order {
                AxisOrder::AlwaysXy => &resolution.selected.always_xy_definition,
                AxisOrder::Native => &resolution.selected.definition,
            };
            let operation = context.create_operation(definition, budget).unwrap();
            for (row, host) in rows.iter().zip(proj_rows(&resolution, order, &rows)) {
                let [x, y, z] = *row;
                let expected = match context.transform(
                    &operation,
                    crate::Direction::Forward,
                    [x, y, z, f64::INFINITY],
                ) {
                    Ok([x, y, z, _]) if [x, y, z].iter().all(|value| value.is_finite()) => {
                        Ok([x, y, z])
                    }
                    Ok(_) => Err(RowFailure::Numerical { proj_error: 0 }),
                    Err(2049 | 2050) => Err(RowFailure::OutsideOperationDomain),
                    Err(2052) => Err(RowFailure::OutsideGrid),
                    Err(2053) => Err(RowFailure::GridNodata),
                    Err(proj_error) => Err(RowFailure::Numerical { proj_error }),
                };
                match (expected, host) {
                    (Ok(expected), Ok(host)) => assert_within_contract(output, row, expected, host),
                    (expected, host) => assert_eq!(expected, host, "{definition}: {row:?}"),
                }
            }
            assert_rows_match_proj(&resolution, order, output, &rows);
        }
    }
}

#[test]
fn unsupported_stages_fail_lowering_with_their_reason() {
    let directory = TemporaryDirectory::new("route-unsupported");
    let resolution = resolution_at(&directory, "EPSG:4979", "EPSG:4985", None, Some(2020.0));
    let error = resolution
        .prepare_route(AxisOrder::AlwaysXy, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("(cart) has no device form"), "{error}");
}

#[test]
fn two_grid_routes_flatten_to_one_grid_table_in_step_order() {
    let directory = TemporaryDirectory::new("route-wire");
    GLOBAL.write(&directory.path().join(EGM96), global_value);
    REGIONAL.write(&directory.path().join(EGM2008), regional_value);
    let resolution = resolution(&directory, "EPSG:4326+5773", "EPSG:4326+3855");
    let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
    let samples: Vec<*const f32> = (0..route.grids.len())
        .map(|index| (0x1000 * (index + 1)) as *const f32)
        .collect();
    let wire =
        super::super::device::route_wire(&route, &samples, &Preparation::new(None, 0).unwrap())
            .unwrap();
    let (steps, table) = (wire.steps, wire.grids);
    assert!(wire.projections.is_empty());
    assert_eq!(steps.len(), route.steps.len());
    assert_eq!(table.len(), 2);
    let mut next = 0;
    for (wire, step) in steps.iter().zip(&route.steps) {
        match &step.kind {
            RouteStepKind::VerticalGridShift {
                grids, multiplier, ..
            } => {
                assert_eq!(wire.kind, super::super::device::ROUTE_VERTICAL_GRID_SHIFT);
                let shift = unsafe { wire.parameters.vertical_grid_shift };
                assert_eq!(shift.grid_first as usize, next);
                assert_eq!(shift.grid_count as usize, grids.len());
                assert_eq!(shift.multiplier, *multiplier);
                assert_eq!(wire.flags & 1 != 0, step.inverse);
                for (offset, index) in grids.iter().enumerate() {
                    let entry = &table[next + offset];
                    let geometry = &route.grids[*index].geometry;
                    assert_eq!(entry.samples, samples[*index]);
                    assert_eq!(entry.west, geometry.west);
                    assert_eq!(entry.inverse_resolution_y, geometry.inverse_resolution_y);
                    assert_eq!(entry.width, geometry.width);
                }
                next += grids.len();
            }
            RouteStepKind::UnitConvert { xy_factor, .. } => {
                assert_eq!(wire.kind, super::super::device::ROUTE_UNIT_CONVERT);
                assert_eq!(
                    unsafe { wire.parameters.unit_convert }.xy_factor,
                    *xy_factor
                );
            }
            RouteStepKind::AxisSwap { .. } => {
                assert_eq!(wire.kind, super::super::device::ROUTE_AXIS_SWAP);
            }
            RouteStepKind::Cartesian { .. }
            | RouteStepKind::Helmert { .. }
            | RouteStepKind::Push
            | RouteStepKind::Pop
            | RouteStepKind::Projection(_) => {
                unreachable!("geoid routes have no Cartesian, stack or projection stage")
            }
        }
    }
    assert_eq!(next, table.len());
    assert!(super::super::device::route_wire(
        &route,
        &samples[..1],
        &Preparation::new(None, 0).unwrap()
    )
    .is_err());
}

const EXTREME_HEIGHTS: [f64; 6] = [-1e7, -200_000.0, 0.0, 9_000.0, 1e308, f64::MAX];

#[test]
fn geocentric_routes_match_proj() {
    let directory = TemporaryDirectory::new("route-geocentric");
    let points = probes(&GLOBAL);
    let forward = resolution(&directory, "EPSG:4979", "EPSG:4978");
    let inverse = resolution(&directory, "EPSG:4978", "EPSG:4979");
    let mut geocentric = vec![
        [0.0, 0.0, 0.0],
        [6378137.0, 0.0, 0.0],
        [0.0, 0.0, 6356752.314245179],
        [0.0, 0.0, -6356752.314245179],
        [1e-300, 0.0, 1e-300],
        [f64::MAX, 0.0, 0.0],
        [-f64::MAX, -f64::MAX, f64::MAX],
        [1e308, 1e308, 1e308],
    ];
    for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
        let rows: Vec<[f64; 3]> = points
            .iter()
            .enumerate()
            .map(|(index, (longitude, latitude))| {
                let height = EXTREME_HEIGHTS[index % EXTREME_HEIGHTS.len()];
                match axis_order {
                    AxisOrder::AlwaysXy => [*longitude, *latitude, height],
                    AxisOrder::Native => [*latitude, *longitude, height],
                }
            })
            .collect();
        let (transformed, failures) =
            assert_rows_match_proj(&forward, axis_order, Output::Cartesian, &rows);
        assert!(transformed > 1000, "{transformed}");
        assert!(
            failures.contains(&RowFailure::OutsideOperationDomain),
            "{failures:?}"
        );
        if axis_order == AxisOrder::AlwaysXy {
            geocentric.extend(
                proj_rows(&forward, axis_order, &rows)
                    .into_iter()
                    .filter_map(|row| row.ok()),
            );
        }
    }
    let (transformed, _) = assert_rows_match_proj(
        &inverse,
        AxisOrder::AlwaysXy,
        Output::Geographic,
        &geocentric,
    );
    assert!(transformed > 1000, "{transformed}");
}

const GEOID18: &str = "us_noaa_g2018u0.tif";

const FLORIDA: GeographicGrid = GeographicGrid {
    west: -82.0,
    north: 28.0,
    step: 0.25,
    columns: 13,
    rows: 13,
};

fn florida_value(longitude: f64, latitude: f64) -> f32 {
    if [-80.5, -80.25].contains(&longitude) && [26.25, 26.5].contains(&latitude) {
        return NODATA;
    }
    (-28.0 + 0.4 * (longitude + 80.0) - 0.3 * (latitude - 26.0)) as f32
}

const ACQUISITION_EPOCH: f64 = 2006.0429245276637;

#[test]
fn the_regional_frame_route_matches_proj() {
    let directory = TemporaryDirectory::new("route-frame");
    FLORIDA.write(&directory.path().join(GEOID18), florida_value);
    let area = AreaOfInterest::new(-83.0, 24.0, -78.0, 29.0).unwrap();
    let points = probes(&FLORIDA);
    for (source, target) in [
        ("EPSG:6318+5703", "EPSG:9754"),
        ("EPSG:9754", "EPSG:6318+5703"),
    ] {
        let resolution = resolution_at(
            &directory,
            source,
            target,
            Some(area),
            Some(ACQUISITION_EPOCH),
        );
        let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
        let methods: Vec<(&str, bool)> = route
            .steps
            .iter()
            .map(|step| {
                let method = match step.kind {
                    RouteStepKind::AxisSwap { .. } => "axisswap",
                    RouteStepKind::UnitConvert { .. } => "unitconvert",
                    RouteStepKind::VerticalGridShift { .. } => "vgridshift",
                    RouteStepKind::Cartesian { .. } => "cart",
                    RouteStepKind::Helmert { .. } => "helmert",
                    RouteStepKind::Push => "push",
                    RouteStepKind::Pop => "pop",
                    RouteStepKind::Projection(_) => "projection",
                };
                (method, step.inverse)
            })
            .collect();
        assert!(
            methods.contains(&("vgridshift", false)) || methods.contains(&("vgridshift", true)),
            "{source} -> {target}: {methods:?}"
        );
        let helmert = route
            .steps
            .iter()
            .find_map(|step| match &step.kind {
                RouteStepKind::Helmert {
                    observation_epoch,
                    translation_only,
                    ..
                } => Some((*observation_epoch, *translation_only)),
                _ => None,
            })
            .expect("the frame stage is lowered");
        assert_eq!(helmert, (ACQUISITION_EPOCH, false));
        assert_eq!(
            methods
                .iter()
                .filter(|(method, _)| *method == "cart")
                .count(),
            2,
            "{methods:?}"
        );
        for axis_order in [AxisOrder::AlwaysXy, AxisOrder::Native] {
            let rows: Vec<[f64; 3]> = points
                .iter()
                .enumerate()
                .map(|(index, (longitude, latitude))| {
                    let height = [0.0, 10.0, -30.0, 4000.0, 1e308, f64::MAX][index % 6];
                    match axis_order {
                        AxisOrder::AlwaysXy => [*longitude, *latitude, height],
                        AxisOrder::Native => [*latitude, *longitude, height],
                    }
                })
                .collect();
            let (transformed, failures) =
                assert_rows_match_proj(&resolution, axis_order, Output::Geographic, &rows);
            assert!(transformed > 500, "{source} -> {target}: {transformed}");
            for failure in [RowFailure::OutsideGrid, RowFailure::GridNodata] {
                assert!(
                    failures.contains(&failure),
                    "{source} -> {target}: {failures:?}"
                );
            }
        }
    }
}

#[test]
fn cartesian_stages_derive_proj_ellipsoid_quantities_and_reject_other_forms() {
    let stage = |ellipsoid| OperationStage {
        index: 3,
        inverse: false,
        method: "cart".into(),
        kind: OperationStageKind::Cartesian { ellipsoid },
    };
    let grs80 = stage(Ellipsoid::Named {
        name: "GRS80".into(),
    });
    let OperationStageKind::Cartesian { ellipsoid } = &grs80.kind else {
        unreachable!()
    };
    let step = cartesian(&grs80, ellipsoid, &Preparation::new(None, 0).unwrap()).unwrap();
    let RouteStepKind::Cartesian {
        semi_major_metres,
        eccentricity_squared,
        ..
    } = step.kind
    else {
        unreachable!()
    };
    assert_eq!(semi_major_metres, 6378137.0);
    let flattening = 1.0 / 298.257222101;
    assert_eq!(
        eccentricity_squared,
        2.0 * flattening - flattening * flattening
    );
    assert_eq!(
        (step.left, step.right),
        (StepUnits::Radians, StepUnits::Whatever)
    );
    for ellipsoid in [
        Ellipsoid::Named {
            name: "WGS72".into(),
        },
        Ellipsoid::SemiMinor {
            semi_major_metres: 6378137.0,
            semi_minor_metres: 6356752.0,
        },
        Ellipsoid::InverseFlattening {
            semi_major_metres: 6378137.0,
            inverse_flattening: 0.5,
        },
    ] {
        let unsupported = stage(ellipsoid.clone());
        let error = cartesian(
            &unsupported,
            &ellipsoid,
            &Preparation::new(None, 0).unwrap(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("stage 3 (cart) has no device form"),
            "{error}"
        );
    }
}

fn step_names(route: &Route) -> Vec<String> {
    route
        .steps
        .iter()
        .map(|step| match &step.kind {
            RouteStepKind::AxisSwap { .. } => "axisswap".to_string(),
            RouteStepKind::UnitConvert { .. } => "unitconvert".to_string(),
            RouteStepKind::VerticalGridShift { .. } => "vgridshift".to_string(),
            RouteStepKind::Cartesian { .. } if step.inverse => "inv cart".to_string(),
            RouteStepKind::Cartesian { .. } => "cart".to_string(),
            RouteStepKind::Helmert { .. } => "helmert".to_string(),
            RouteStepKind::Push => "push".to_string(),
            RouteStepKind::Pop => "pop".to_string(),
            RouteStepKind::Projection(projection) => {
                format!("{:?} {}", projection.direction, projection.profile)
            }
        })
        .collect()
}

#[test]
fn two_dimensional_srid_pairs_lower_to_typed_routes() {
    let directory = TemporaryDirectory::new("route-srid");
    let conterminous_states = AreaOfInterest::new(-125.0, 24.0, -66.0, 50.0).unwrap();
    for (source, target) in [("EPSG:4326", "EPSG:4269"), ("EPSG:4269", "EPSG:4326")] {
        let route = resolution_at(&directory, source, target, Some(conterminous_states), None)
            .prepare_route(AxisOrder::AlwaysXy, None)
            .unwrap();
        assert_eq!(route.dimensions, 2, "{source} -> {target}");
        assert!(step_names(&route).is_empty(), "{source} -> {target}");
    }
    for (source, target, expected) in [
        (
            "EPSG:4326",
            "EPSG:2263",
            vec![
                "unitconvert",
                "Forward epsg-32118-lcc-2sp-new-york-long-island",
                "unitconvert",
            ],
        ),
        (
            "EPSG:28992",
            "EPSG:4326",
            vec![
                "Inverse epsg-28992-amersfoort-projection-stage",
                "push",
                "cart",
                "helmert",
                "inv cart",
                "pop",
                "unitconvert",
            ],
        ),
        (
            "EPSG:28992",
            "EPSG:3857",
            vec![
                "Inverse epsg-28992-amersfoort-projection-stage",
                "push",
                "cart",
                "helmert",
                "inv cart",
                "pop",
                "Forward epsg-3857-web-mercator",
            ],
        ),
        (
            "EPSG:28355",
            "EPSG:7855",
            vec![
                "Inverse grs80-utm",
                "push",
                "cart",
                "helmert",
                "inv cart",
                "pop",
                "Forward grs80-utm",
            ],
        ),
    ] {
        let resolution = resolution(&directory, source, target);
        let route = resolution.prepare_route(AxisOrder::AlwaysXy, None).unwrap();
        assert_eq!(route.dimensions, 2, "{source} -> {target}");
        assert!(route.grids.is_empty(), "{source} -> {target}");
        assert_eq!(step_names(&route), expected, "{source} -> {target}");
    }
}

#[test]
fn a_us_survey_foot_conversion_divides_by_proj_s_exact_ratio() {
    let directory = TemporaryDirectory::new("route-us-ft");
    let route = resolution(&directory, "EPSG:4326", "EPSG:2263")
        .prepare_route(AxisOrder::AlwaysXy, None)
        .unwrap();
    let RouteStepKind::UnitConvert { xy_factor, .. } = route.steps[2].kind else {
        unreachable!("the last step converts metres to US survey feet")
    };
    assert_eq!(xy_factor, 1.0 / (1200.0 / 3937.0));
}

#[test]
fn the_height_stack_must_balance_with_one_saved_height() {
    let step = |kind| RouteStep {
        stage: 0,
        inverse: false,
        left: StepUnits::Whatever,
        right: StepUnits::Whatever,
        skip_prepare: true,
        skip_finalize: true,
        kind,
    };
    let push = || step(RouteStepKind::Push);
    let pop = || step(RouteStepKind::Pop);
    assert!(validate_stack(
        &[push(), pop(), push(), pop()],
        &Preparation::new(None, 0).unwrap()
    )
    .is_ok());
    for steps in [
        vec![push()],
        vec![pop()],
        vec![pop(), push()],
        vec![push(), push(), pop(), pop()],
    ] {
        let error = validate_stack(&steps, &Preparation::new(None, 0).unwrap())
            .unwrap_err()
            .to_string();
        assert!(error.contains("height"), "{error}");
    }
    let stage = |method: &str, inverse| OperationStage {
        index: 4,
        inverse,
        method: method.into(),
        kind: OperationStageKind::Noop,
    };
    assert_eq!(
        stack_step(
            &stage("push", true),
            &[3],
            true,
            &Preparation::new(None, 0).unwrap()
        )
        .unwrap()
        .kind,
        RouteStepKind::Pop
    );
    assert_eq!(
        stack_step(
            &stage("pop", true),
            &[3],
            false,
            &Preparation::new(None, 0).unwrap()
        )
        .unwrap()
        .kind,
        RouteStepKind::Push
    );
    let error = stack_step(
        &stage("push", false),
        &[1, 3],
        true,
        &Preparation::new(None, 0).unwrap(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("only the height (v_3)"), "{error}");
}

fn host_rows_2d(
    resolution: &Resolution,
    rows: &[(f64, f64)],
) -> Vec<std::result::Result<(f64, f64), RowFailure>> {
    let mut transform = resolution.prepare_host(AxisOrder::AlwaysXy, None).unwrap();
    assert_eq!(transform.dimensions(), 2);
    let x: Vec<f64> = rows.iter().map(|row| row.0).collect();
    let y: Vec<f64> = rows.iter().map(|row| row.1).collect();
    let (mut out_x, mut out_y) = (vec![0.0; rows.len()], vec![0.0; rows.len()]);
    let mut status = vec![RowStatus::Ok; rows.len()];
    let mut failures = vec![None; rows.len()];
    transform
        .transform(
            vec![Buffer::contiguous(&x), Buffer::contiguous(&y)],
            vec![
                BufferMut::contiguous(&mut out_x),
                BufferMut::contiguous(&mut out_y),
            ],
            None,
            None,
            &mut status,
            Some(&mut failures),
        )
        .unwrap();
    (0..rows.len())
        .map(|row| match failures[row] {
            Some(failure) => {
                assert!(out_x[row].is_nan() && out_y[row].is_nan());
                Err(failure)
            }
            None => Ok((out_x[row], out_y[row])),
        })
        .collect()
}

#[test]
fn host_routes_fail_rows_outside_a_projection_domain_as_the_device_does() {
    let directory = TemporaryDirectory::new("route-gate");
    let forward = resolution(&directory, "EPSG:4326", "EPSG:28992");
    let rows = host_rows_2d(
        &forward,
        &[(5.12, 52.09), (20.0, 52.09), (f64::NAN, 52.0), (5.12, 60.0)],
    );
    let (x, y) = rows[0].unwrap();
    assert!((x - 136_000.0).abs() < 2_000.0 && (y - 455_000.0).abs() < 2_000.0);
    // PROJ answers both; the device's declared bounds of the RD projection
    // refuse them as implementation limits.
    assert_eq!(
        rows[1..],
        [
            Err(RowFailure::OutsideImplementationLimits),
            Err(RowFailure::InvalidInput),
            Err(RowFailure::OutsideImplementationLimits),
        ]
    );

    let inverse = resolution(&directory, "EPSG:28992", "EPSG:4326");
    let rows = host_rows_2d(&inverse, &[(x, y), (3_000_000.0, 455_000.0)]);
    let (longitude, latitude) = rows[0].unwrap();
    // PROJ's round trip through the datum shift closes to about 0.2 mm, not to
    // rounding.
    assert!(
        (longitude - 5.12).abs() < 1e-8 && (latitude - 52.09).abs() < 1e-8,
        "{longitude} {latitude}"
    );
    assert_eq!(rows[1], Err(RowFailure::OutsideImplementationLimits));

    let utm = resolution(&directory, "EPSG:7855", "EPSG:28355");
    let rows = host_rows_2d(
        &utm,
        &[(320_000.0, 5_800_000.0), (5_000_000.0, 5_800_000.0)],
    );
    assert!(rows[0].is_ok());
    assert_eq!(rows[1], Err(RowFailure::OutsideImplementationLimits));
}

#[test]
fn a_two_dimensional_route_with_an_unregistered_projection_fails_preparation() {
    let directory = TemporaryDirectory::new("route-unregistered");
    let resolution = resolution(&directory, "EPSG:4326", "EPSG:27700");
    let error = resolution
        .prepare_host(AxisOrder::AlwaysXy, None)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("has no device form"), "{error}");
    let error = resolution
        .prepare_route(AxisOrder::AlwaysXy, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("has no device form"), "{error}");
}
