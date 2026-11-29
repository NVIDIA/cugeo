// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! On-demand CPU controls, generated from the immutable independent model.
#![allow(dead_code, unused_imports, unused_mut)]
#[path = "mod.rs"]
mod math;
include!(env!("CUGEO_HOST_GOLDENS"));

fn numbers(text: &str) -> Vec<f64> {
    text.split_whitespace()
        .map(|v| v.parse().unwrap())
        .collect()
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= tolerance,
            "{label}[{i}]: {a:.17e} != {e:.17e}, difference {:.17e}, tolerance {tolerance}",
            (a - e).abs()
        );
    }
}
fn close_flat<const N: usize>(
    actual: &[[f64; N]],
    expected: &[[f64; N]],
    tolerance: f64,
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label} count");
    for (a, e) in actual.iter().zip(expected) {
        close(a, e, tolerance, label);
    }
}
fn check_rows(actual: &[[f64; 12]], expected: &[[f64; 12]]) {
    assert_eq!(actual.len(), expected.len(), "sensor row count");
    for (a, e) in actual.iter().zip(expected) {
        close(&a[..3], &e[..3], 2e-7, "ITRF position metres");
        close(&a[3..], &e[3..], 3e-13, "detector to ITRF matrix");
    }
    let position = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (0..3).map(|i| (a[i] - e[i]).powi(2)).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max);
    let matrix = actual
        .iter()
        .zip(expected)
        .flat_map(|(a, e)| (3..12).map(move |i| (a[i] - e[i]).abs()))
        .fold(0.0_f64, f64::max);
    println!(
        "HOST_ROW_METRIC rows={} position_m={position:.17e} matrix={matrix:.17e}",
        actual.len()
    );
}
fn check_boundary_rows(actual: &[[f64; 12]], expected: &[[f64; 12]]) {
    assert_eq!(actual.len(), expected.len(), "boundary sensor row count");
    for (a, e) in actual.iter().zip(expected) {
        close(&a[..3], &e[..3], 2e-5, "boundary ITRF position metres");
        close(&a[3..], &e[3..], 3e-12, "boundary detector to ITRF matrix");
    }
    let position = actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (0..3).map(|i| (a[i] - e[i]).powi(2)).sum::<f64>().sqrt())
        .fold(0.0_f64, f64::max);
    let matrix = actual
        .iter()
        .zip(expected)
        .flat_map(|(a, e)| (3..12).map(move |i| (a[i] - e[i]).abs()))
        .fold(0.0_f64, f64::max);
    println!(
        "HOST_BOUNDARY_METRIC rows={} position_m={position:.17e} matrix={matrix:.17e}",
        actual.len()
    );
}
fn band_b02() -> Band {
    Band {
        name: "B02".into(),
        number: "2".into(),
        index: 1,
        resolution: 10.0,
        focal_plane: "VNIR".into(),
        tdi: true,
    }
}
fn reject<T: std::fmt::Debug>(result: math::Result<T>, kind: ErrorKind) {
    assert_eq!(result.unwrap_err().kind, kind);
}
#[test]
fn invalid_metadata() {
    for t in [
        "",
        "not-a-date",
        "2026-02-30T12:00:00Z",
        "2026-01-01T99:00:00Z",
        "2026-01-01T12:9:00Z",
        "2026-01-01T12:00:nanZ",
    ] {
        reject(
            math::time::parse_date(t, TimeScale::Utc),
            ErrorKind::InvalidInput,
        );
    }
    let (mut ds, _) = input_0();
    ds.attitudes[0].gps_time = None;
    reject(HostModel::build(ds, true), ErrorKind::InvalidInput);
    let (mut ds, _) = input_0();
    ds.orbit.swap(0, 1);
    reject(HostModel::build(ds, true), ErrorKind::InvalidInput);
    let (mut ds, _) = input_0();
    ds.orbit.truncate(1);
    reject(HostModel::build(ds, true), ErrorKind::InvalidInput);
    let (mut ds, _) = input_0();
    ds.attitudes[0].quaternion = [0.0; 4];
    reject(HostModel::build(ds, true), ErrorKind::InvalidInput);
    let (mut ds, _) = input_0();
    ds.line_period_ms = f64::NAN;
    reject(HostModel::build(ds, true), ErrorKind::InvalidInput);
    let (ds, mut g) = input_0();
    let model = HostModel::build(ds, true).unwrap();
    g.viewing.clear();
    reject(model.sensor(&g, &band_b02(), "04"), ErrorKind::InvalidInput);
}
#[test]
fn unsupported_semantics() {
    let (mut ds, _) = input_0();
    ds.sensing_start = "2016-12-31T23:59:00Z".into();
    ds.sensing_stop = "2017-01-01T00:00:00Z".into();
    reject(HostModel::build(ds, true), ErrorKind::UnsupportedMeaning);
    let (mut ds, _) = input_0();
    ds.image_refining_flag = Some("REFINED".into());
    ds.refined_corrections = vec![RefinedCorrection {
        spacecraft_position: [Some(vec![0.0]), Some(vec![0.0]), Some(vec![0.0])],
        msi_rotation: [None, None, None],
        msi_homothety_z: None,
        focal_plane_corrections: vec![],
    }];
    reject(HostModel::build(ds, true), ErrorKind::UnsupportedMeaning);
}
#[test]
fn time_and_ray_domains() {
    let (ds, g) = input_0();
    let model = HostModel::build(ds, true).unwrap();
    let sensor = model.sensor(&g, &band_b02(), "04").unwrap();
    reject(model.rows(&sensor, &[-1e7]), ErrorKind::OutOfTimeRange);
    reject(model.rows(&sensor, &[f64::MAX]), ErrorKind::OutOfTimeRange);
    reject(model.rows(&sensor, &[f64::NAN]), ErrorKind::InvalidInput);
    assert!(model.rows(&sensor, &[]).unwrap().is_empty());
    reject(
        math::directions(&[], &[0.0], &[[0.0; 12]]),
        ErrorKind::InvalidInput,
    );
    reject(
        math::footprint(&[[0.0, 0.0, 1.0]; 2], &[], &[[0.0; 12]]),
        ErrorKind::InvalidInput,
    );
    let row = [
        7000000.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
    ];
    reject(
        math::footprint(&[[0.0, 0.0, 1.0]; 2], &[0.0, 1.0], &[row]),
        ErrorKind::InvalidInput,
    );
    let pole = math::orientation::PoleTable::covering(0, -100.0, 100.0);
    reject(pole.interpolate((0.0, 0.0)), ErrorKind::OutOfTimeRange);
}
#[test]
fn duplicate_first_sample_contract() {
    let (ds, g) = input_0();
    let model = HostModel::build(ds.clone(), true).unwrap();
    let sensor = model.sensor(&g, &band_b02(), "04").unwrap();
    let reference = model.rows(&sensor, &[1000.0, 2000.0, 3000.0]).unwrap();
    let mut duplicated = ds;
    let mut orbit = duplicated.orbit[0].clone();
    orbit.position_mm = [0; 3];
    duplicated.orbit.insert(1, orbit);
    let mut attitude = duplicated.attitudes[0].clone();
    attitude.quaternion = [1.0, 0.0, 0.0, 0.0];
    duplicated.attitudes.insert(1, attitude);
    let model = HostModel::build(duplicated, true).unwrap();
    let sensor = model.sensor(&g, &band_b02(), "04").unwrap();
    assert_eq!(
        model.rows(&sensor, &[1000.0, 2000.0, 3000.0]).unwrap(),
        reference,
        "first duplicate sample must remain authoritative"
    );
}
#[test]
fn analytic_rotations_and_ellipsoid() {
    let q = math::rotation::axis_angle([0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
    close(
        &math::rotation::apply(q, [1.0, 0.0, 0.0]),
        &[0.0, 1.0, 0.0],
        5e-16,
        "quarter turn",
    );
    close(
        &math::ellipsoid::geodetic_to_ecef(0.0, 0.0, 100.0),
        &[6378237.0, 0.0, 0.0],
        0.0,
        "equatorial ECEF",
    );
    close(
        &math::ellipsoid::ecef_to_geodetic([6378237.0, 0.0, 0.0]),
        &[0.0, 0.0, 100.0],
        2e-9,
        "equatorial geodetic",
    );
    close(
        &[math::ellipsoid::offset_ellipsoid_entry(
            [7000000.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            0.0,
        )],
        &[621863.0],
        2e-9,
        "ellipsoid ray crossing",
    );
}
