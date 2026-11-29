// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_proj::{Plan, RowStatus};

const WGS84_A_METRES: f64 = 6_378_137.0;
const WGS84_E_SQUARED: f64 = 0.006_694_379_990_141_316_5;
const ONE_MICROMETRE: f64 = 1e-6;
const WEB_MERCATOR_MAX_LATITUDE_DEGREES: f64 = 85.051_128_779_806_6;
const WORLD_MERCATOR_MAX_LATITUDE_DEGREES: f64 = 89.0;

#[derive(Clone, Copy)]
enum CylindricalMethod {
    WebMercator,
    WorldMercator,
    EquidistantCylindrical,
}

#[derive(Clone, Copy)]
struct Profile {
    epsg: u32,
    id: &'static str,
    method: CylindricalMethod,
    maximum_latitude_degrees: f64,
}

const PROFILES: [Profile; 3] = [
    Profile {
        epsg: 3857,
        id: "epsg-3857-web-mercator",
        method: CylindricalMethod::WebMercator,
        maximum_latitude_degrees: WEB_MERCATOR_MAX_LATITUDE_DEGREES,
    },
    Profile {
        epsg: 3395,
        id: "epsg-3395-world-mercator",
        method: CylindricalMethod::WorldMercator,
        maximum_latitude_degrees: WORLD_MERCATOR_MAX_LATITUDE_DEGREES,
    },
    Profile {
        epsg: 4087,
        id: "epsg-4087-world-equidistant-cylindrical",
        method: CylindricalMethod::EquidistantCylindrical,
        maximum_latitude_degrees: 90.0,
    },
];

fn analytic_forward(method: CylindricalMethod, longitude: f64, latitude: f64) -> (f64, f64) {
    let lambda = longitude.to_radians();
    let phi = latitude.to_radians();
    let x = WGS84_A_METRES * lambda;
    let y = match method {
        // EPSG method 1024: spherical development on the WGS84 semi-major axis.
        CylindricalMethod::WebMercator => WGS84_A_METRES * phi.tan().asinh(),
        // EPSG method 9804, variant A, with k0=1 and a WGS84 ellipsoid.
        CylindricalMethod::WorldMercator => {
            let eccentricity = WGS84_E_SQUARED.sqrt();
            WGS84_A_METRES * (phi.tan().asinh() - eccentricity * (eccentricity * phi.sin()).atanh())
        }
        // EPSG method 1028 with latitude of natural origin 0 degrees.
        CylindricalMethod::EquidistantCylindrical => {
            WGS84_A_METRES * independent_normalized_meridional_arc(phi)
        }
    };
    (x, y)
}

fn independent_normalized_meridional_arc(phi: f64) -> f64 {
    struct SimpsonInterval {
        lower: f64,
        upper: f64,
        lower_value: f64,
        midpoint_value: f64,
        upper_value: f64,
        whole: f64,
    }

    fn integrand(value: f64) -> f64 {
        let denominator = 1.0 - WGS84_E_SQUARED * value.sin().powi(2);
        (1.0 - WGS84_E_SQUARED) / denominator.powf(1.5)
    }
    fn adaptive_simpson(interval: SimpsonInterval, tolerance: f64, depth: u32) -> f64 {
        let midpoint = interval.lower + 0.5 * (interval.upper - interval.lower);
        let left_midpoint = interval.lower + 0.5 * (midpoint - interval.lower);
        let right_midpoint = midpoint + 0.5 * (interval.upper - midpoint);
        let left_midpoint_value = integrand(left_midpoint);
        let right_midpoint_value = integrand(right_midpoint);
        let left = (midpoint - interval.lower)
            * (interval.lower_value + 4.0 * left_midpoint_value + interval.midpoint_value)
            / 6.0;
        let right = (interval.upper - midpoint)
            * (interval.midpoint_value + 4.0 * right_midpoint_value + interval.upper_value)
            / 6.0;
        let correction = left + right - interval.whole;
        if depth == 0 || correction.abs() <= 15.0 * tolerance {
            return left + right + correction / 15.0;
        }
        adaptive_simpson(
            SimpsonInterval {
                lower: interval.lower,
                upper: midpoint,
                lower_value: interval.lower_value,
                midpoint_value: left_midpoint_value,
                upper_value: interval.midpoint_value,
                whole: left,
            },
            0.5 * tolerance,
            depth - 1,
        ) + adaptive_simpson(
            SimpsonInterval {
                lower: midpoint,
                upper: interval.upper,
                lower_value: interval.midpoint_value,
                midpoint_value: right_midpoint_value,
                upper_value: interval.upper_value,
                whole: right,
            },
            0.5 * tolerance,
            depth - 1,
        )
    }

    if phi == 0.0 {
        return phi;
    }
    let upper = phi.abs();
    let midpoint = 0.5 * upper;
    let lower_value = integrand(0.0);
    let midpoint_value = integrand(midpoint);
    let upper_value = integrand(upper);
    let whole = upper * (lower_value + 4.0 * midpoint_value + upper_value) / 6.0;
    phi.signum()
        * adaptive_simpson(
            SimpsonInterval {
                lower: 0.0,
                upper,
                lower_value,
                midpoint_value,
                upper_value,
                whole,
            },
            2.0e-16,
            24,
        )
}

fn projected_error_metres(actual: (f64, f64), expected: (f64, f64)) -> f64 {
    (actual.0 - expected.0).hypot(actual.1 - expected.1)
}

fn geographic_error_metres(actual: (f64, f64), expected: (f64, f64)) -> f64 {
    let longitude_delta =
        ((actual.0 - expected.0 + 180.0).rem_euclid(360.0) - 180.0) * expected.1.to_radians().cos();
    WGS84_A_METRES
        * longitude_delta
            .to_radians()
            .hypot((actual.1 - expected.1).to_radians())
}

fn next_above(value: f64) -> f64 {
    f64::from_bits(value.to_bits() + 1)
}

fn inverse_limits(profile: Profile) -> (f64, f64) {
    let half_world = std::f64::consts::PI * WGS84_A_METRES;
    let maximum_y = match profile.method {
        CylindricalMethod::WebMercator | CylindricalMethod::WorldMercator => {
            analytic_forward(profile.method, 0.0, profile.maximum_latitude_degrees).1
        }
        CylindricalMethod::EquidistantCylindrical => analytic_forward(profile.method, 0.0, 90.0).1,
    };
    (half_world, maximum_y)
}

#[test]
fn web_mercator_inverse_accepts_the_exact_symmetric_registry_boundary() {
    let profile = PROFILES[0];
    let maximum_y = analytic_forward(profile.method, 0.0, profile.maximum_latitude_degrees).1;
    assert_eq!(maximum_y, 20_037_508.342_789_248);

    let plan = Plan::from_epsg(profile.epsg, 4326, None).unwrap();
    let x = [0.0; 4];
    let y = [
        -maximum_y,
        maximum_y,
        f64::from_bits((-maximum_y).to_bits() + 1),
        f64::from_bits(maximum_y.to_bits() + 1),
    ];
    let (longitude, latitude, status, _) = plan.transform_slices(&x, &y, None).unwrap();
    assert_eq!(
        status,
        [
            RowStatus::Ok,
            RowStatus::Ok,
            RowStatus::OutOfDomain,
            RowStatus::OutOfDomain,
        ]
    );
    assert!(longitude[..2].iter().all(|value| value.is_finite()));
    assert!(latitude[..2].iter().all(|value| value.is_finite()));
    assert!(longitude[2..].iter().all(|value| value.is_nan()));
    assert!(latitude[2..].iter().all(|value| value.is_nan()));
}

#[test]
fn selected_proj_host_matches_independent_cylindrical_anchors() {
    let points = [
        (0.0, 0.0),
        (12.0, 45.0),
        (-77.0365, 38.8977),
        (179.5, -70.0),
    ];

    for profile in PROFILES {
        let plan = Plan::from_epsg(4326, profile.epsg, None).unwrap();
        if matches!(profile.method, CylindricalMethod::EquidistantCylindrical)
            && !proj_has_ellipsoidal_eqc(&plan)
        {
            continue;
        }
        for (longitude, latitude) in points {
            let (x, y, status, validity) = plan
                .transform_slices(&[longitude], &[latitude], None)
                .unwrap();
            assert_eq!(status, [RowStatus::Ok], "EPSG:{}", profile.epsg);
            assert_eq!(validity, [true], "EPSG:{}", profile.epsg);

            let expected = analytic_forward(profile.method, longitude, latitude);
            let error = projected_error_metres((x[0], y[0]), expected);
            assert!(
                error <= ONE_MICROMETRE,
                "EPSG:{} lon={longitude} lat={latitude} error={error} m",
                profile.epsg
            );
        }
    }
}

#[test]
fn natural_origins_are_exact_and_inverse_to_signed_zero_latitude() {
    for profile in PROFILES {
        let forward = Plan::from_epsg(4326, profile.epsg, None).unwrap();
        let (x, y, status, _) = forward.transform_slices(&[0.0], &[0.0], None).unwrap();
        assert_eq!(status, [RowStatus::Ok], "EPSG:{}", profile.epsg);
        assert_eq!((x[0], y[0]), (0.0, 0.0), "EPSG:{}", profile.epsg);

        let inverse = Plan::from_epsg(profile.epsg, 4326, None).unwrap();
        let (longitude, latitude, status, _) =
            inverse.transform_slices(&[0.0], &[-0.0], None).unwrap();
        assert_eq!(status, [RowStatus::Ok], "EPSG:{}", profile.epsg);
        assert_eq!(longitude[0], 0.0, "EPSG:{}", profile.epsg);
        assert_eq!(latitude[0], 0.0, "EPSG:{}", profile.epsg);
    }
}

#[test]
fn inverse_of_analytic_projected_points_is_within_one_micrometre_physically() {
    let points = [
        (0.0, 0.0),
        (12.0, 45.0),
        (-77.0365, 38.8977),
        (179.5, -70.0),
    ];

    for profile in PROFILES {
        let inverse = Plan::from_epsg(profile.epsg, 4326, None).unwrap();
        if matches!(profile.method, CylindricalMethod::EquidistantCylindrical)
            && !proj_has_ellipsoidal_eqc(&inverse)
        {
            continue;
        }
        for expected in points {
            let projected = analytic_forward(profile.method, expected.0, expected.1);
            let (longitude, latitude, status, validity) = inverse
                .transform_slices(&[projected.0], &[projected.1], None)
                .unwrap();
            assert_eq!(status, [RowStatus::Ok], "EPSG:{}", profile.epsg);
            assert_eq!(validity, [true], "EPSG:{}", profile.epsg);

            let error = geographic_error_metres((longitude[0], latitude[0]), expected);
            assert!(
                error <= ONE_MICROMETRE,
                "EPSG:{} lon={} lat={} error={error} m",
                profile.epsg,
                expected.0,
                expected.1
            );
        }
    }
}

fn proj_has_ellipsoidal_eqc(plan: &Plan) -> bool {
    let version = plan.explain().proj_version.split('.').collect::<Vec<_>>();
    version
        .first()
        .and_then(|value| value.parse::<u32>().ok())
        .zip(version.get(1).and_then(|value| value.parse::<u32>().ok()))
        .is_some_and(|(major, minor)| (major, minor) >= (9, 8))
}

#[test]
fn forward_boundaries_and_adjacent_values_have_explicit_statuses() {
    for profile in PROFILES {
        let plan = Plan::from_epsg(4326, profile.epsg, None).unwrap();
        let limit = profile.maximum_latitude_degrees;
        let above = next_above(limit);
        let below = -next_above(limit);
        let longitudes = [0.0; 7];
        let latitudes = [limit, -limit, above, below, f64::NAN, f64::INFINITY, 0.0];
        let input_validity = [true, true, true, true, true, true, false];
        let (x, y, status, output_validity) = plan
            .transform_slices(&longitudes, &latitudes, Some(&input_validity))
            .unwrap();

        assert_eq!(
            status,
            [
                RowStatus::Ok,
                RowStatus::Ok,
                RowStatus::OutOfDomain,
                RowStatus::OutOfDomain,
                RowStatus::InvalidInput,
                RowStatus::InvalidInput,
                RowStatus::NullInput,
            ],
            "EPSG:{}",
            profile.epsg
        );
        assert_eq!(
            output_validity,
            [true, true, true, true, true, true, false],
            "EPSG:{}",
            profile.epsg
        );
        assert!(x[..2].iter().all(|value| value.is_finite()));
        assert!(y[..2].iter().all(|value| value.is_finite()));
        assert!(x[2..].iter().all(|value| value.is_nan()));
        assert!(y[2..].iter().all(|value| value.is_nan()));
    }
}

#[test]
fn inverse_rectangles_reject_adjacent_and_non_finite_values() {
    for profile in PROFILES {
        let plan = Plan::from_epsg(profile.epsg, 4326, None).unwrap();
        let (maximum_x, maximum_y) = inverse_limits(profile);
        let outside_x = next_above(maximum_x);
        let outside_y = next_above(maximum_y);
        let x = [maximum_x, outside_x, 0.0, f64::NAN, 0.0, 0.0];
        let y = [maximum_y, 0.0, outside_y, 0.0, f64::NEG_INFINITY, 0.0];
        let input_validity = [true, true, true, true, true, false];
        let (longitude, latitude, status, output_validity) = plan
            .transform_slices(&x, &y, Some(&input_validity))
            .unwrap();

        assert_eq!(
            status,
            [
                RowStatus::Ok,
                RowStatus::OutOfDomain,
                RowStatus::OutOfDomain,
                RowStatus::InvalidInput,
                RowStatus::InvalidInput,
                RowStatus::NullInput,
            ],
            "EPSG:{}",
            profile.epsg
        );
        assert_eq!(
            output_validity,
            [true, true, true, true, true, false],
            "EPSG:{}",
            profile.epsg
        );
        assert!(longitude[0].is_finite() && latitude[0].is_finite());
        assert!(longitude[1..].iter().all(|value| value.is_nan()));
        assert!(latitude[1..].iter().all(|value| value.is_nan()));
    }
}

#[test]
fn explain_identifies_method_profile_and_immutable_stage_graph() {
    for profile in PROFILES {
        for (source, target, projection_kind) in [
            (4326, profile.epsg, "forward-projection"),
            (profile.epsg, 4326, "inverse-projection"),
        ] {
            let plan = Plan::from_epsg(source, target, None).unwrap();
            let explain: serde_json::Value = serde_json::from_str(&plan.explain_json()).unwrap();
            assert_eq!(explain["source_crs"], format!("EPSG:{source}"));
            assert_eq!(explain["target_crs"], format!("EPSG:{target}"));
            assert_eq!(explain["target_axis_order"], "x-y");
            if source == 4326 {
                assert_eq!(explain["target_coordinate_kind"], "projected-linear");
                assert_eq!(explain["target_x_unit_to_metre"], 1.0);
                assert_eq!(explain["target_y_unit_to_metre"], 1.0);
            } else {
                assert_eq!(explain["target_coordinate_kind"], "geographic-angular");
                assert!(explain["target_x_unit_to_metre"].is_null());
                assert!(explain["target_y_unit_to_metre"].is_null());
            }
            assert_eq!(explain["method_profile"], profile.id);
            assert_eq!(explain["host_backend"], "proj");
            assert_eq!(explain["network_enabled"], false);
            assert!(explain["selected_operation"]
                .as_str()
                .is_some_and(|value| !value.is_empty()));
            assert!(explain["operation_definition"]
                .as_str()
                .is_some_and(|value| !value.is_empty()));
            assert!(explain["proj_version"]
                .as_str()
                .is_some_and(|value| !value.is_empty()));

            let graph = explain["stage_graph"].as_array().unwrap();
            assert_eq!(graph.len(), 3);
            assert_eq!(graph[0]["kind"], "axis-unit-normalization");
            assert_eq!(graph[1]["kind"], projection_kind);
            assert_eq!(graph[1]["method_profile"], profile.id);
            assert_eq!(graph[2]["kind"], "output-unit-axis-normalization");
        }
    }
}
