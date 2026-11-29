// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{Direction, Plan, RowStatus};

const A: f64 = 6_378_137.0;

#[test]
fn composed_workers_survive_concurrent_calls_and_return_independent_central_meridian_values() {
    let plan = std::sync::Arc::new(Plan::from_crs("EPSG:3857", "EPSG:32631", None).unwrap());
    let callers: Vec<_> = (0..4)
        .map(|_| {
            let plan = plan.clone();
            std::thread::spawn(move || {
                let x = vec![A * 3.0_f64.to_radians(); 65_536];
                let y = vec![0.0; x.len()];
                let (east, north, status, valid) = plan.transform_slices(&x, &y, None).unwrap();
                assert_eq!(east.len(), x.len());
                assert_eq!(north.len(), x.len());
                assert_eq!(status, vec![RowStatus::Ok; x.len()]);
                assert_eq!(valid, vec![true; x.len()]);
                // Web Mercator's 3E equator point is UTM31's false origin.
                for (east, north) in east.into_iter().zip(north) {
                    assert!((east - 500_000.0).hypot(north) <= 1e-6);
                }
            })
        })
        .collect();
    for caller in callers {
        caller.join().unwrap();
    }
}

fn geographic_error_metres(actual: (f64, f64), expected: (f64, f64)) -> f64 {
    let dlon =
        ((actual.0 - expected.0 + 180.0).rem_euclid(360.0) - 180.0) * expected.1.to_radians().cos();
    A * dlon
        .to_radians()
        .hypot((actual.1 - expected.1).to_radians())
}

#[test]
fn crs_string_constructor_canonicalizes_registered_epsg_names() {
    let plan = Plan::from_crs(" epsg:32631 ", "EPSG:3857", None).unwrap();
    assert_eq!(plan.source_epsg(), 32631);
    assert_eq!(plan.target_epsg(), 3857);
    assert_eq!(plan.direction(), Direction::Composition);
    assert_eq!(plan.cuda_stage_count(), 2);
    let crs84 = cugeo_proj::Crs::from_definition("OGC:CRS84").unwrap();
    let latlon = cugeo_proj::Crs::from_definition("EPSG:4326").unwrap();
    assert!(!crs84.equals(&latlon).unwrap());
    let to_web = Plan::from_crs("OGC:CRS84", "EPSG:3857", None).unwrap();
    let longitudes: [f64; 3] = [3.0, -12.0, 120.0];
    let latitudes: [f64; 3] = [0.0, 40.0, -30.0];
    let (x, y, status, validity) = to_web
        .transform_slices(&longitudes, &latitudes, None)
        .unwrap();
    assert_eq!(status, [RowStatus::Ok; 3]);
    assert_eq!(validity, [true; 3]);
    for row in 0..longitudes.len() {
        let expected_x = A * longitudes[row].to_radians();
        let expected_y = A * latitudes[row].to_radians().tan().asinh();
        assert!((x[row] - expected_x).hypot(y[row] - expected_y) <= 1e-6);
    }
}

#[test]
fn utm_web_mercator_composes_through_wgs84_in_both_directions() {
    let web_x = A * 3.0_f64.to_radians();

    let to_web = Plan::from_epsg(32631, 3857, None).unwrap();
    let (x, y, status, validity) = to_web.transform_slices(&[500_000.0], &[0.0], None).unwrap();
    assert_eq!(status, [RowStatus::Ok]);
    assert_eq!(validity, [true]);
    assert!((x[0] - web_x).abs() <= 1e-6);
    assert_eq!(y[0], 0.0);

    let to_utm = Plan::from_epsg(3857, 32631, None).unwrap();
    let (x, y, status, validity) = to_utm.transform_slices(&[web_x], &[0.0], None).unwrap();
    assert_eq!(status, [RowStatus::Ok]);
    assert_eq!(validity, [true]);
    assert!((x[0] - 500_000.0).abs() <= 1e-6);
    assert_eq!(y[0], 0.0);

    let inverse = Plan::from_epsg(32631, 4326, None).unwrap();
    let (lon, lat, _, _) = inverse.transform_slices(&x, &y, None).unwrap();
    assert!(geographic_error_metres((lon[0], lat[0]), (3.0, 0.0)) <= 1e-6);
}

#[test]
fn composition_classifies_source_and_destination_domains() {
    let to_utm = Plan::from_epsg(3857, 32631, None).unwrap();
    let web_x_20_degrees = A * 20.0_f64.to_radians();
    let outside_web = f64::from_bits((std::f64::consts::PI * A).to_bits() + 1);
    let input_validity = [true, true, false];
    let (x, y, status, output_validity) = to_utm
        .transform_slices(
            &[web_x_20_degrees, outside_web, 0.0],
            &[0.0, 0.0, 0.0],
            Some(&input_validity),
        )
        .unwrap();
    assert_eq!(
        status,
        [RowStatus::Ok, RowStatus::OutOfDomain, RowStatus::NullInput]
    );
    assert_eq!(output_validity, [true, true, false]);
    assert!(x[0].is_finite());
    assert!(x[1..].iter().all(|value| value.is_nan()));
    assert!(y[0].is_finite());
    assert!(y[1..].iter().all(|value| value.is_nan()));
}

#[test]
fn explain_fingerprints_the_executable_projection_sequence() {
    let forward: serde_json::Value =
        serde_json::from_str(&Plan::from_epsg(32631, 3857, None).unwrap().explain_json()).unwrap();
    let reverse: serde_json::Value =
        serde_json::from_str(&Plan::from_epsg(3857, 32631, None).unwrap().explain_json()).unwrap();

    assert_eq!(forward["direction"], "composition");
    assert_eq!(forward["target_coordinate_kind"], "projected-linear");
    assert_eq!(forward["target_axis_order"], "x-y");
    assert_eq!(forward["target_x_unit_to_metre"], 1.0);
    assert_eq!(forward["target_y_unit_to_metre"], 1.0);
    assert_eq!(forward["stage_graph"].as_array().unwrap().len(), 4);
    assert_eq!(forward["stage_graph"][1]["kind"], "inverse-projection");
    assert_eq!(forward["stage_graph"][1]["method_profile"], "wgs84-utm");
    assert_eq!(forward["stage_graph"][2]["kind"], "forward-projection");
    assert_eq!(
        forward["stage_graph"][2]["method_profile"],
        "epsg-3857-web-mercator"
    );
    assert_eq!(forward["cuda_artifacts"].as_array().unwrap().len(), 2);
    assert!(forward["selected_operation_stages"]
        .as_array()
        .is_some_and(|stages| !stages.is_empty()));
    assert_ne!(
        forward["semantic_fingerprint"],
        reverse["semantic_fingerprint"]
    );
}
