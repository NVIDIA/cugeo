// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Merge-tier explicit helper profiles; numerical expectations come from runtime PROJ.
use cugeo_proj::{utm_forward, utm_inverse, Plan, RowStatus, UtmProfile};

#[path = "../src/test_directory.rs"]
mod test_directory;

type UtmHelper = fn(UtmProfile, f64, f64, u8, bool) -> Option<(f64, f64)>;

#[test]
fn qualification_record_identifies_the_selected_candidate_and_actual_reference() {
    let directory = test_directory::TemporaryDirectory::new("utm-qualifier");
    let record_path = directory.path().join("record.json");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_cugeo-proj-qualify"))
        .arg(&record_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let record: serde_json::Value =
        serde_json::from_slice(&std::fs::read(record_path).unwrap()).unwrap();
    let reference = Plan::from_epsg(4326, 32631, None).unwrap();
    assert_eq!(
        record["environment"]["proj"],
        reference.explain().proj_version
    );
    assert_eq!(
        record["numerics"]["candidate_profile"],
        serde_json::to_value(UtmProfile::current().expect("supported runtime UTM arithmetic"))
            .unwrap()
    );
    assert_eq!(
        record["implementation"]["argument_layout_version"],
        cugeo_proj::CUDA_ARGUMENT_LAYOUT_VERSION
    );
    assert_eq!(record["outcomes"]["result"], "pass");
    assert!(record["outcomes"]["rows"].as_u64().unwrap() > 0);
    let maximum = record["outcomes"]["maximum_horizontal_error_metres"]
        .as_f64()
        .unwrap();
    assert!(maximum.is_finite() && maximum <= 1e-6);
}

#[test]
fn caller_selects_pole_preparation_without_changing_the_runtime() {
    let _: UtmHelper = utm_forward;
    let _: UtmHelper = utm_inverse;
    let latitude = -90.0 - 0.5e-12 * 180.0 / std::f64::consts::PI;
    for south in [false, true] {
        let plan = Plan::from_epsg(4326, if south { 32731 } else { 32631 }, None).unwrap();
        let (x, y, status, _) = plan.transform_slices(&[3.0], &[-90.0], None).unwrap();
        assert_eq!(status, [RowStatus::Ok]);
        for profile in [UtmProfile::DoubleAngle, UtmProfile::AuxiliaryLatitude] {
            let candidate = utm_forward(profile, 3.0, latitude, 31, south)
                .expect("symmetric preparation admits the pole-tolerance neighbor");
            assert!((candidate.0 - x[0]).hypot(candidate.1 - y[0]) <= 1e-6);
        }
        assert!(utm_forward(
            UtmProfile::AuxiliaryLatitudeSouthPoleStrict,
            3.0,
            latitude,
            31,
            south
        )
        .is_none());
        let (_, _, status, _) = plan.transform_slices(&[3.0], &[latitude], None).unwrap();
        assert_eq!(
            utm_forward(
                UtmProfile::current().expect("supported runtime UTM arithmetic"),
                3.0,
                latitude,
                31,
                south
            )
            .is_some(),
            status[0] == RowStatus::Ok
        );
    }
}

#[test]
fn explicit_selected_profile_matches_reference_at_computational_neighbors() {
    let profile = UtmProfile::current().expect("supported runtime UTM arithmetic");
    for zone in [1, 17, 31, 60] {
        let centre = -183.0 + 6.0 * f64::from(zone);
        for south in [false, true] {
            let plan = Plan::from_epsg(
                4326,
                (if south { 32700 } else { 32600 }) + u32::from(zone),
                None,
            )
            .unwrap();
            let longitude = centre + (-95.99934978943976 + 177.0);
            for offset in [-1i64, 0, 1] {
                let longitude = f64::from_bits(longitude.to_bits().wrapping_add_signed(offset));
                let (x, y, status, _) = plan.transform_slices(&[longitude], &[0.1], None).unwrap();
                let candidate = utm_forward(profile, longitude, 0.1, zone, south);
                assert_eq!(
                    candidate.is_some(),
                    status[0] == RowStatus::Ok,
                    "runtime={} profile={profile:?} zone={zone} south={south} lon={longitude}",
                    plan.explain().proj_version
                );
                if let Some(candidate) = candidate {
                    assert!((candidate.0 - x[0]).hypot(candidate.1 - y[0]) <= 1e-6);
                }
            }
        }
    }
}

#[test]
fn selected_arithmetic_matches_runtime_at_wrapped_floating_neighbors() {
    let profile = UtmProfile::current().expect("supported runtime UTM arithmetic");
    for zone in [1_u8, 27, 31, 60] {
        for south in [false, true] {
            let epsg = (if south { 32700 } else { 32600 }) + u32::from(zone);
            let plan = Plan::from_epsg(4326, epsg, None).unwrap();
            for (longitude, latitude) in [
                (-445.32708444132663_f64, 2.266_369_722_720_316_f64),
                (-88.316_248_389_873_25, -1.7643638885297057),
            ] {
                let longitude = longitude + 6.0 * f64::from(zone - 1);
                for delta in [-1_i64, 0, 1] {
                    let x = f64::from_bits(longitude.to_bits().wrapping_add_signed(delta));
                    let y = f64::from_bits(latitude.to_bits().wrapping_add_signed(delta));
                    let (expected_x, expected_y, status, _) =
                        plan.transform_slices(&[x], &[y], None).unwrap();
                    let actual = utm_forward(profile, x, y, zone, south);
                    assert_eq!(actual.is_some(), status[0] == RowStatus::Ok);
                    if let Some((ax, ay)) = actual {
                        let metres = (ax - expected_x[0]).hypot(ay - expected_y[0]);
                        assert!(metres <= 1e-6, "runtime={} profile={profile:?} EPSG:{epsg} input={x},{y} error={metres}", plan.explain().proj_version);
                    }
                }
            }
        }
    }
}

#[test]
fn host_plan_execution_does_not_require_a_cuda_arithmetic_match() {
    for target in [32631, 32601] {
        let plan = Plan::from_epsg(4326, target, None).unwrap();
        let text = Plan::from_crs("EPSG:4326", &format!("EPSG:{target}"), None).unwrap();
        let coordinates = [-88.316_248_389_873_25, 3.0];
        let latitudes = [-1.764_363_888_529_705_7, 45.0];
        let expected = plan
            .transform_slices(&coordinates, &latitudes, None)
            .unwrap();
        let actual = text
            .transform_slices(&coordinates, &latitudes, None)
            .unwrap();
        assert_eq!(actual.2, expected.2);
        assert_eq!(actual.3, expected.3);
        for (actual, expected) in actual
            .0
            .iter()
            .chain(&actual.1)
            .zip(expected.0.iter().chain(&expected.1))
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn convergence_preserves_missing_capability_errors() {
    match UtmProfile::current() {
        Ok(_) => assert!(cugeo_proj::utm_convergence(3.0, 45.0, 31, false)
            .unwrap()
            .is_some()),
        Err(error) => assert_eq!(
            cugeo_proj::utm_convergence(3.0, 45.0, 31, false),
            Err(error)
        ),
    }
    assert_eq!(cugeo_proj::utm_convergence(3.0, 91.0, 31, false), Ok(None));
}
