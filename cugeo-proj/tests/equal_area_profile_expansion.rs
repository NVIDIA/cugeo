// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{Crs, Direction, Plan, RowStatus};

const WGS84: &str = "EPSG:4326";
const LCC_FOOT: &str = "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=ft +type=crs";
const OBLIQUE_LAEA: &str =
    "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs";

fn assert_ok(status: &[RowStatus], validity: &[bool]) {
    assert_eq!(status, [RowStatus::Ok]);
    assert_eq!(validity, [true]);
}

fn oblique_laea_first_rejected_outline_x() -> f64 {
    let a: f64 = 6_378_137.0;
    let flattening: f64 = 1.0 / 298.257_223_563;
    let es: f64 = flattening * (2.0 - flattening);
    let eccentricity = es.sqrt();
    let q = |sine: f64| {
        (1.0 - es)
            * (sine / (1.0 - es * sine * sine)
                - ((1.0 - eccentricity * sine) / (1.0 + eccentricity * sine)).ln()
                    / (2.0 * eccentricity))
    };
    let phi0 = 35.0_f64.to_radians();
    let qp = q(1.0);
    let rq = (0.5 * qp).sqrt();
    let beta0 = (q(phi0.sin()) / qp).asin();
    let m0 = phi0.cos() / (1.0 - es * phi0.sin().powi(2)).sqrt();
    let d = m0 / (rq * beta0.cos());
    let limit = 2.0 * rq;
    let radius = |x: f64| ((x / a) / d).abs();
    let mut boundary = a * d * limit;
    while radius(boundary) < limit {
        boundary = f64::from_bits(boundary.to_bits() + 1);
    }
    while radius(f64::from_bits(boundary.to_bits() - 1)) >= limit {
        boundary = f64::from_bits(boundary.to_bits() - 1);
    }
    boundary
}

#[test]
fn international_foot_lcc_preserves_external_units_and_internal_metre_offsets() {
    let forward = Plan::from_crs(WGS84, LCC_FOOT, None).unwrap();
    assert_eq!(forward.direction(), Direction::Forward);
    let explain: serde_json::Value = serde_json::from_str(&forward.explain_json()).unwrap();
    assert_eq!(
        explain["method_profile"],
        "custom-lcc-1sp-north-international-foot"
    );
    assert_eq!(
        explain["implementation_limits"]["parameters"]["x_unit_to_metre"],
        0.3048
    );
    assert_eq!(
        explain["selected_operation_stages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|stage| stage["projection"] == "unitconvert")
            .count(),
        2
    );

    let (x, y, status, validity) = forward.transform_slices(&[-90.0], &[35.0], None).unwrap();
    assert_ok(&status, &validity);
    assert!((x[0] - 1_000_000.0).abs() <= 1.0e-8);
    assert!((y[0] - 2_000_000.0).abs() <= 1.0e-8);

    let inverse = Plan::from_crs(LCC_FOOT, WGS84, None).unwrap();
    let (lon, lat, status, validity) = inverse.transform_slices(&x, &y, None).unwrap();
    assert_ok(&status, &validity);
    assert!((lon[0] + 90.0).abs() <= 1.0e-12);
    assert!((lat[0] - 35.0).abs() <= 1.0e-12);
}

#[test]
fn oblique_laea_has_exact_crs_binding_and_strict_antipode_status() {
    let forward = Plan::from_crs(WGS84, OBLIQUE_LAEA, None).unwrap();
    let explain: serde_json::Value = serde_json::from_str(&forward.explain_json()).unwrap();
    assert_eq!(explain["method_profile"], "custom-wgs84-oblique-laea");
    let (x, y, status, validity) = forward
        .transform_slices(&[10.0, -170.0], &[35.0, -35.0], None)
        .unwrap();
    assert_eq!(status, [RowStatus::Ok, RowStatus::OutOfDomain]);
    assert_eq!(validity, [true, true]);
    // The centre maps to the false origin under the one-micrometre contract;
    // PROJ builds differ in its last bits (y is near 1e-11 m on some builds).
    assert!(x[0].hypot(y[0]) <= 1.0e-6, "centre=({}, {})", x[0], y[0]);
    assert!(x[1].is_nan() && y[1].is_nan());

    let inverse = Plan::from_crs(OBLIQUE_LAEA, WGS84, None).unwrap();
    let (lon, lat, status, validity) = inverse.transform_slices(&[0.0], &[0.0], None).unwrap();
    assert_ok(&status, &validity);
    assert!((lon[0] - 10.0).abs() <= 1.0e-12);
    assert!((lat[0] - 35.0).abs() <= 1.0e-12);

    let boundary = oblique_laea_first_rejected_outline_x();
    let (lon, lat, status, validity) = inverse.transform_slices(&[boundary], &[0.0], None).unwrap();
    assert_eq!(status, [RowStatus::OutOfDomain]);
    assert_eq!(validity, [true]);
    assert!(lon[0].is_nan() && lat[0].is_nan());
}

#[test]
fn foot_lcc_and_oblique_laea_compose_with_units_absorbed() {
    let direct = Plan::from_crs(WGS84, OBLIQUE_LAEA, None).unwrap();
    let (expected_x, expected_y, status, validity) =
        direct.transform_slices(&[-90.0], &[35.0], None).unwrap();
    assert_ok(&status, &validity);

    let composed = Plan::from_crs(LCC_FOOT, OBLIQUE_LAEA, None).unwrap();
    assert_eq!(composed.direction(), Direction::Composition);
    assert_eq!(composed.cuda_stage_count(), 2);
    let (x, y, status, validity) = composed
        .transform_slices(&[1_000_000.0], &[2_000_000.0], None)
        .unwrap();
    assert_ok(&status, &validity);
    assert!((x[0] - expected_x[0]).abs() <= 1.0e-6);
    assert!((y[0] - expected_y[0]).abs() <= 1.0e-6);

    let reverse = Plan::from_crs(OBLIQUE_LAEA, LCC_FOOT, None).unwrap();
    assert_eq!(reverse.cuda_stage_count(), 2);
    let (x, y, status, validity) = reverse
        .transform_slices(&expected_x, &expected_y, None)
        .unwrap();
    assert_ok(&status, &validity);
    let laea_inverse = Plan::from_crs(OBLIQUE_LAEA, WGS84, None).unwrap();
    let (lon, lat, status, validity) = laea_inverse
        .transform_slices(&expected_x, &expected_y, None)
        .unwrap();
    assert_ok(&status, &validity);
    let foot_forward = Plan::from_crs(WGS84, LCC_FOOT, None).unwrap();
    let (oracle_x, oracle_y, status, validity) =
        foot_forward.transform_slices(&lon, &lat, None).unwrap();
    assert_ok(&status, &validity);
    assert!((x[0] - oracle_x[0]).abs() * 0.3048 <= 1.0e-6, "x={}", x[0]);
    assert!((y[0] - oracle_y[0]).abs() * 0.3048 <= 1.0e-6, "y={}", y[0]);
}

const METRE_EQUAL_AREA_EPSG: [u32; 3] = [6931, 6932, 6933];

#[test]
fn metre_equal_area_plan_metadata_reports_the_crs_metre_axes() {
    for epsg in METRE_EQUAL_AREA_EPSG {
        let projected = format!("EPSG:{epsg}");
        let crs: serde_json::Value = serde_json::from_str(
            &Crs::from_definition(&projected)
                .unwrap()
                .to_projjson()
                .unwrap(),
        )
        .unwrap();
        let axes = crs["coordinate_system"]["axis"].as_array().unwrap();
        assert_eq!(axes.len(), 2);
        assert!(
            axes.iter().all(|axis| axis["unit"] == "metre"),
            "{projected}"
        );
        let forward = Plan::from_crs(WGS84, &projected, None).unwrap();
        let explain: serde_json::Value = serde_json::from_str(&forward.explain_json()).unwrap();
        assert_eq!(explain["target_x_unit_to_metre"], 1.0, "{projected}");
        assert_eq!(explain["target_y_unit_to_metre"], 1.0, "{projected}");
    }
}

#[test]
fn metre_equal_area_projections_prepare_host_transforms_both_ways() {
    use cugeo_proj::{resolve, AxisOrder, ResolutionRequest};

    for epsg in METRE_EQUAL_AREA_EPSG {
        let projected = format!("EPSG:{epsg}");
        for (source, target) in [(WGS84, projected.as_str()), (projected.as_str(), WGS84)] {
            resolve(&ResolutionRequest {
                preparation: None,
                source,
                target,
                area_of_interest: None,
                resources: None,
                pin: None,
                epoch: None,
            })
            .unwrap()
            .prepare_host(AxisOrder::AlwaysXy, None)
            .unwrap_or_else(|error| panic!("{source} -> {target}: {error}"));
        }
    }
}
