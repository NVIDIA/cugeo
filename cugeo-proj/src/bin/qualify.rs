// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{
    utm_forward, utm_inverse, Plan, RowStatus, UtmProfile, CUDA_ARGUMENT_LAYOUT_VERSION, VERSION,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

// Upper bound for WGS84 meridional and prime-vertical radii of curvature.
const MAXIMUM_METRES_PER_RADIAN: f64 = 6_400_000.0;
const TOLERANCE_METRES: f64 = 1e-6;

fn canonical_longitude(lon: f64) -> f64 {
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped == -180.0 && lon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

fn horizontal_degrees_metres(expected: (f64, f64), actual: (f64, f64)) -> f64 {
    let dlon =
        ((actual.0 - expected.0 + 180.0).rem_euclid(360.0) - 180.0) * expected.1.to_radians().cos();
    MAXIMUM_METRES_PER_RADIAN * (dlon.to_radians()).hypot((actual.1 - expected.1).to_radians())
}

fn count(statuses: &[RowStatus], counts: &mut BTreeMap<&'static str, usize>) {
    for status in statuses {
        let key = match status {
            RowStatus::Ok => "OK",
            RowStatus::NullInput => "NULL_INPUT",
            RowStatus::InvalidInput => "INVALID_INPUT",
            RowStatus::OutOfDomain => "OUT_OF_DOMAIN",
            RowStatus::NumericalFailure => "NUMERICAL_FAILURE",
        };
        *counts.entry(key).or_default() += 1;
    }
}

fn main() {
    let profile = UtmProfile::current().expect("supported runtime UTM arithmetic");
    let output = env::args()
        .nth(1)
        .unwrap_or_else(|| ".local-evidence/cpu.json".into());
    let mut maximum_error = 0.0_f64;
    let mut rows = 0usize;
    let mut counts = BTreeMap::new();

    // Runtime PROJ is the reference for the explicitly selected series candidate.
    for south in [false, true] {
        for zone in 1..=60u32 {
            let epsg = if south { 32700 + zone } else { 32600 + zone };
            let forward = Plan::from_epsg(4326, epsg, None).expect("create forward plan");
            let inverse = Plan::from_epsg(epsg, 4326, None).expect("create inverse plan");
            let centre = -183.0 + 6.0 * f64::from(zone);
            let latitudes = if south {
                [
                    -80.0,
                    f64::from_bits((-80.0f64).to_bits() - 1),
                    -40.0,
                    -f64::MIN_POSITIVE,
                    -0.0,
                ]
            } else {
                [
                    0.0,
                    f64::MIN_POSITIVE,
                    40.0,
                    f64::from_bits(84.0f64.to_bits() - 1),
                    84.0,
                ]
            };
            for latitude in latitudes {
                for longitude in [centre - 3.0, centre, centre + 3.0] {
                    let longitude = canonical_longitude(longitude);
                    let candidate = utm_forward(profile, longitude, latitude, zone as u8, south)
                        .expect("candidate accepted generated point");
                    let (x, y, status, _) = forward
                        .transform_slices(&[longitude], &[latitude], None)
                        .unwrap();
                    assert_eq!(status, [RowStatus::Ok]);
                    maximum_error =
                        maximum_error.max((x[0] - candidate.0).hypot(y[0] - candidate.1));
                    count(&status, &mut counts);
                    rows += 1;

                    let (lon, lat, status, _) =
                        inverse.transform_slices(&[x[0]], &[y[0]], None).unwrap();
                    assert_eq!(status, [RowStatus::Ok]);
                    let candidate = utm_inverse(profile, x[0], y[0], zone as u8, south)
                        .expect("candidate accepted reference projected point");
                    maximum_error =
                        maximum_error.max(horizontal_degrees_metres((lon[0], lat[0]), candidate));
                    maximum_error = maximum_error.max(horizontal_degrees_metres(
                        (longitude, latitude),
                        (lon[0], lat[0]),
                    ));
                    count(&status, &mut counts);
                    rows += 1;
                }
            }
        }
    }

    // Equivalent antimeridian encodings at the declared representation limits.
    for (zone, longitudes) in [(1, [-180.0, 180.0, 540.0]), (60, [180.0, -180.0, -540.0])] {
        let plan = Plan::from_epsg(4326, 32600 + zone, None).unwrap();
        for longitude in longitudes {
            let (x, y, status, _) = plan.transform_slices(&[longitude], &[0.0], None).unwrap();
            assert_eq!(status, [RowStatus::Ok]);
            let candidate = utm_forward(profile, longitude, 0.0, zone as u8, false).unwrap();
            maximum_error = maximum_error.max((x[0] - candidate.0).hypot(y[0] - candidate.1));
            count(&status, &mut counts);
            rows += 1;
        }
    }

    // A launch-boundary-sized heterogeneous batch checks status precedence.
    let plan = Plan::from_epsg(4326, 32631, None).unwrap();
    let mut x = Vec::with_capacity(513);
    let mut y = Vec::with_capacity(513);
    let mut valid = Vec::with_capacity(513);
    let expected_cycle = [
        RowStatus::Ok,
        RowStatus::NullInput,
        RowStatus::InvalidInput,
        RowStatus::InvalidInput,
        RowStatus::OutOfDomain,
        RowStatus::OutOfDomain,
    ];
    for i in 0..513 {
        let (a, b, present) = match i % expected_cycle.len() {
            0 => (3.0, 0.0, true),
            1 => (3.0, 0.0, false),
            2 => (f64::NAN, 0.0, true),
            3 => (3.0, f64::INFINITY, true),
            4 => (f64::MAX, 0.0, true),
            _ => (3.0, 91.0, true),
        };
        x.push(a);
        y.push(b);
        valid.push(present);
    }
    let (out_x, out_y, status, output_validity) =
        plan.transform_slices(&x, &y, Some(&valid)).unwrap();
    for (i, actual) in status.iter().enumerate() {
        assert_eq!(*actual, expected_cycle[i % expected_cycle.len()]);
        assert_eq!(output_validity[i], valid[i]);
        if *actual != RowStatus::Ok {
            assert!(out_x[i].is_nan() && out_y[i].is_nan());
        }
    }
    count(&status, &mut counts);
    rows += status.len();

    // Full Cartesian non-finite matrix, plus both huge finite signs.
    let mut x = Vec::new();
    let mut y = Vec::new();
    for a in [3.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for b in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            x.push(a);
            y.push(b);
        }
    }
    x.extend([f64::MAX, -f64::MAX]);
    y.extend([f64::MAX, -f64::MAX]);
    let (out_x, out_y, status, _) = plan.transform_slices(&x, &y, None).unwrap();
    assert_eq!(status[0], RowStatus::Ok);
    assert!(status[1..16]
        .iter()
        .all(|value| *value == RowStatus::InvalidInput));
    assert!(status[16..]
        .iter()
        .all(|value| *value == RowStatus::OutOfDomain));
    for i in 1..status.len() {
        assert!(out_x[i].is_nan() && out_y[i].is_nan());
    }
    count(&status, &mut counts);
    rows += status.len();

    // Inverse origins and adjacent coordinates across the nominal equator.
    for south in [false, true] {
        let epsg = if south { 32731 } else { 32631 };
        let plan = Plan::from_epsg(epsg, 4326, None).unwrap();
        let origin_y = if south { 10_000_000.0 } else { 0.0 };
        let (lon, lat, status, _) = plan
            .transform_slices(&[500_000.0], &[origin_y], None)
            .unwrap();
        assert_eq!(status, [RowStatus::Ok]);
        maximum_error = maximum_error.max(horizontal_degrees_metres((3.0, 0.0), (lon[0], lat[0])));
        count(&status, &mut counts);
        rows += 1;
        let adjacent_y = if south {
            f64::from_bits(10_000_000.0f64.to_bits() + 1)
        } else {
            -f64::MIN_POSITIVE
        };
        let (lon, lat, status, _) = plan
            .transform_slices(&[500_000.0], &[adjacent_y], None)
            .unwrap();
        assert_eq!(status, [RowStatus::Ok]);
        let candidate = utm_inverse(profile, 500_000.0, adjacent_y, 31, south).unwrap();
        maximum_error = maximum_error.max(horizontal_degrees_metres((lon[0], lat[0]), candidate));
        count(&status, &mut counts);
        rows += 1;
    }

    let explain = plan.explain();
    let result = if maximum_error <= TOLERANCE_METRES {
        "pass"
    } else {
        "fail"
    };
    let record = json!({
      "schema_version": 1,
      "case": {"id":"utm-adversarial-cpu-v1","generator":"src/bin/qualify.rs","seed":0,"categories":["all-zones","both-directions","zone-corners","antimeridian","equator","latitude-limits","adjacent-floats","signed-zero","subnormal","non-finite","huge-finite","mixed-513","inverse-origin","inverse-equator-neighbors"]},
      "semantics": {"requested_crs":"EPSG:4326 <-> EPSG:32601-32660/EPSG:32701-32760","executed_operation":"per-record explicit WGS84/UTM plan","axis_policy":"always_xy","direction":"bidirectional","dimensions":2},
      "implementation": {"backend":"proj","artifact_id":"proj-9-host","source_digest":explain.semantic_registry_digest,"argument_layout_version":CUDA_ARGUMENT_LAYOUT_VERSION},
      "environment": {"os":fs::read_to_string("/etc/os-release").unwrap_or_default(),"arch":env::consts::ARCH,"proj":explain.proj_version,"proj_database":explain.proj_database_version,"package":VERSION,"cuda":"not exercised by this host check"},
      "numerics": {"storage":"float64","calculation":"float64","horizontal_tolerance_metres":TOLERANCE_METRES,"diagnostic_scale_metres":1e-9,"comparison":"PROJ-derived Poder/Engsager order-6 candidate against independent runtime PROJ","candidate_profile":profile},
      "outcomes": {"result":result,"rows":rows,"rows_by_status":counts,"maximum_horizontal_error_metres":maximum_error,"gpu":"untested"},
      "performance": {"measured":false},
      "provenance": {"implementation_source":"runtime PROJ host dependency compared with PROJ-derived Poder/Engsager order-6 helpers","fixture_source":"coordinates generated at runtime; no downloaded fixtures","references":["THIRD_PARTY_NOTICES.md"]}
    });
    let path = Path::new(&output);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    assert!(
        maximum_error <= TOLERANCE_METRES,
        "maximum error {maximum_error} exceeds one micrometre"
    );
    println!("wrote {output}; {rows} rows; max error {maximum_error:.3e} m");
}
