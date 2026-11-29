// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::generated::cuda_argument_layouts::variant;
use crate::lowering::domain::{host_input_contains, precise_hypot};

fn stage(definition: &str, projection: &str, inverse: bool) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 2,
        inverse,
        projection: projection.into(),
        definition: definition.into(),
    }
}

fn indexed_stage(
    index: usize,
    definition: &str,
    projection: &str,
    inverse: bool,
) -> SelectedOperationStage {
    SelectedOperationStage {
        index,
        inverse,
        projection: projection.into(),
        definition: definition.into(),
    }
}

fn assert_profile_id(profile: &ProjectionProfile, expected: &str) {
    assert_eq!(profile.profile_id, expected);
    assert_eq!(
        profile
            .domain
            .get("profile")
            .and_then(|value| value.as_str()),
        Some(expected)
    );
}

#[test]
fn lowers_spherical_aea_and_ellipsoidal_cea_without_conflating_geometry() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let aea_profiles = [
        (
            "proj=aea lat_0=-40 lon_0=175 lat_1=-30 lat_2=-50 x_0=0 y_0=0 ellps=WGS84",
            "epsg-9191-niwa-albers",
            false,
            -1.0,
        ),
        (
            "proj=aea lat_0=23 lon_0=-96 lat_1=29.5 lat_2=45.5 x_0=0 y_0=0 ellps=WGS84",
            "custom-aea-ellipsoidal-north",
            false,
            1.0,
        ),
        (
            "proj=aea lat_0=23 lon_0=-96 lat_1=29.5 lat_2=45.5 x_0=0 y_0=0 R=6371007.180918474",
            "custom-aea-spherical-north",
            true,
            1.0,
        ),
        (
            "proj=aea lat_0=-23 lon_0=96 lat_1=-29.5 lat_2=-45.5 x_0=0 y_0=0 R=6371007.180918474",
            "custom-aea-spherical-south",
            true,
            -1.0,
        ),
    ];
    for (definition, profile_id, spherical, cone_sign) in aea_profiles {
        let aea =
            lower_supported_stage(&stage(definition, "aea", false), Direction::Forward, budget)
                .unwrap()
                .unwrap();
        assert_eq!(
            aea.cuda.as_ref().unwrap().parameters[slot::equal_area_aea::ECCENTRICITY] == 0.0,
            spherical
        );
        assert_profile_id(&aea, profile_id);
        assert_eq!(
            aea.cuda.as_ref().unwrap().parameters[slot::equal_area_aea::ECCENTRICITY_SQUARED]
                == 0.0,
            spherical
        );
        assert_eq!(
            aea.cuda.as_ref().unwrap().parameters[slot::equal_area_aea::CONE_CONSTANT].signum(),
            cone_sign
        );
    }

    for geometry in ["ellps=WGS84", "R=6371007.180918474"] {
        let definition = format!("proj=cea lat_ts=30 lon_0=0 x_0=0 y_0=0 {geometry}");
        let cea = lower_supported_stage(
            &stage(&definition, "cea", false),
            Direction::Forward,
            budget,
        )
        .unwrap()
        .unwrap();
        let profile_id = if geometry.starts_with('R') {
            "custom-spherical-cea-lat-ts-30"
        } else {
            "epsg-6933-ellipsoidal-cea"
        };
        assert_profile_id(&cea, profile_id);
        assert_eq!(
            cea.cuda.as_ref().unwrap().variant,
            if geometry.starts_with('R') {
                variant::cylindrical_equal_area_profile::GENERIC
            } else {
                variant::cylindrical_equal_area_profile::EPSG_6933
            }
        );
        assert_eq!(
            cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::ECCENTRICITY] == 0.0,
            geometry.starts_with('R')
        );
        assert!(
            cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::AUTHALIC_Q_AT_POLE] > 0.0
        );
        if geometry == "ellps=WGS84" {
            assert_eq!(
                cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::AUTHALIC_Q_AT_POLE],
                1.995_531_087_502_837_6
            );
            for (index, expected_bits) in [
                (
                    slot::equal_area_cea::INVERSE_X_MIN_METRES,
                    0xc170_901e_a71f_6188,
                ),
                (
                    slot::equal_area_cea::INVERSE_X_MAX_METRES,
                    0x4170_901e_a71f_6188,
                ),
                (
                    slot::equal_area_cea::INVERSE_Y_MIN_METRES,
                    0xc15c_0225_88bc_64f7,
                ),
                (
                    slot::equal_area_cea::INVERSE_Y_MAX_METRES,
                    0x415c_0225_88bc_64f7,
                ),
                (
                    slot::equal_area_cea::STANDARD_PARALLEL_SCALE,
                    0x3feb_bc6c_993a_546c,
                ),
            ] {
                assert_eq!(
                    cea.cuda.as_ref().unwrap().parameters[index].to_bits(),
                    expected_bits
                );
            }
        }
        assert!(
            cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::STANDARD_PARALLEL_SCALE]
                > 0.0
        );
        assert!(
            cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::INVERSE_X_MIN_METRES]
                < cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::INVERSE_X_MAX_METRES]
        );
        assert!(
            cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::INVERSE_Y_MIN_METRES]
                < cea.cuda.as_ref().unwrap().parameters[slot::equal_area_cea::INVERSE_Y_MAX_METRES]
        );
    }
}

#[test]
fn niwa_lowering_preserves_exact_cuda_specialization_constants() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let niwa = lower_supported_stage(
        &stage(
            "proj=aea lat_0=-40 lon_0=175 lat_1=-30 lat_2=-50 x_0=0 y_0=0 ellps=WGS84",
            "aea",
            false,
        ),
        Direction::Forward,
        budget,
    )
    .unwrap()
    .unwrap();
    assert_profile_id(&niwa, "epsg-9191-niwa-albers");
    assert_eq!(
        niwa.cuda.as_ref().unwrap().variant,
        variant::albers_equal_area_profile::NIWA
    );
    for (index, expected_bits) in [
        (
            slot::equal_area_aea::SEMI_MAJOR_METRES,
            0x4158_54a6_4000_0000,
        ),
        (slot::equal_area_aea::ECCENTRICITY, 0x3fb4_f21a_3cda_af9a),
        (
            slot::equal_area_aea::ECCENTRICITY_SQUARED,
            0x3f7b_6b90_f1fe_94f0,
        ),
        (
            slot::equal_area_aea::CENTRAL_MERIDIAN_RADIANS,
            0x4008_6f42_91ec_f2f4,
        ),
        (slot::equal_area_aea::CONE_CONSTANT, 0xbfe4_428a_15ce_5003),
        (
            slot::equal_area_aea::AUTHALIC_CONE_CONSTANT,
            0x3ff6_17f0_080b_39ed,
        ),
        (
            slot::equal_area_aea::NORMALIZED_ORIGIN_RADIUS,
            0xbff3_181d_abde_8d8e,
        ),
        (
            slot::equal_area_aea::AUTHALIC_Q_AT_POLE,
            0x3fff_edb2_016f_9db4,
        ),
    ] {
        assert_eq!(
            niwa.cuda.as_ref().unwrap().parameters[index].to_bits(),
            expected_bits
        );
    }
    assert_eq!(
        &niwa.cuda.as_ref().unwrap().parameters[slot::equal_area_aea::FORWARD_LONGITUDE_MIN_DEGREES
            ..=slot::equal_area_aea::FORWARD_LATITUDE_MAX_DEGREES],
        &[-180.0, 180.0, -60.0, -25.0]
    );
    assert_eq!(
        &niwa.cuda.as_ref().unwrap().parameters
            [slot::equal_area_aea::EXCLUDED_LONGITUDE_UPPER_DEGREES
                ..=slot::equal_area_aea::EXCLUDED_LONGITUDE_LOWER_DEGREES],
        &[-169.99, 155.0]
    );
}

#[test]
fn custom_ellipsoidal_aea_lowering_preserves_exact_inverse_constants() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let profile = lower_supported_stage(
        &stage(
            "inv proj=aea lat_0=23 lon_0=-96 lat_1=29.5 lat_2=45.5 x_0=0 y_0=0 ellps=WGS84",
            "aea",
            true,
        ),
        Direction::Inverse,
        budget,
    )
    .unwrap()
    .unwrap();
    assert_profile_id(&profile, "custom-aea-ellipsoidal-north");
    assert_eq!(
        profile.cuda.as_ref().unwrap().variant,
        variant::albers_equal_area_profile::CUSTOM_ELLIPSOIDAL_NORTH
    );
    for (index, expected_bits) in [
        (
            slot::equal_area_aea::SEMI_MAJOR_METRES,
            0x4158_54a6_4000_0000,
        ),
        (slot::equal_area_aea::ECCENTRICITY, 0x3fb4f21a3cdaaf9a),
        (
            slot::equal_area_aea::ECCENTRICITY_SQUARED,
            0x3f7b6b90f1fe94f0,
        ),
        (
            slot::equal_area_aea::CENTRAL_MERIDIAN_RADIANS,
            0xbffacee9f37bebd6,
        ),
        (slot::equal_area_aea::CONE_CONSTANT, 0x3fe34afabf79b977),
        (
            slot::equal_area_aea::AUTHALIC_CONE_CONSTANT,
            0x3ff5963fe5df2b67,
        ),
        (
            slot::equal_area_aea::NORMALIZED_ORIGIN_RADIUS,
            0x3ff8e84d3dfe341e,
        ),
        (slot::equal_area_aea::AUTHALIC_Q_AT_POLE, 0x3fffedb2016f9db4),
    ] {
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[index].to_bits(),
            expected_bits
        );
    }
    assert_eq!(
        &profile.cuda.as_ref().unwrap().parameters
            [slot::equal_area_aea::FORWARD_LONGITUDE_MIN_DEGREES
                ..=slot::equal_area_aea::FORWARD_LATITUDE_MAX_DEGREES],
        &[-130.0, -60.0, 10.0, 60.0]
    );
    assert_eq!(
        &profile.cuda.as_ref().unwrap().parameters
            [slot::equal_area_aea::EXCLUDED_LONGITUDE_UPPER_DEGREES
                ..=slot::equal_area_aea::EXCLUDED_LONGITUDE_LOWER_DEGREES],
        &[0.0, 0.0]
    );
}

#[test]
fn normalized_sphere_text_lowers_to_the_exact_registry_radius() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let definition =
        "proj=aea lat_0=23 lon_0=-96 lat_1=29.5 lat_2=45.5 x_0=0 y_0=0 R=6371007.18091847";
    let profile =
        lower_supported_stage(&stage(definition, "aea", false), Direction::Forward, budget)
            .unwrap()
            .unwrap();
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::equal_area_aea::SEMI_MAJOR_METRES],
        AUTHALIC_RADIUS
    );
    assert_eq!(
        profile.base_geographic_crs,
        "+proj=longlat +R=6371007.180918474 +type=crs"
    );
}

#[test]
fn lowers_all_laea_modes_from_exact_parameter_profiles() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let profiles = [
        (0, 0, 1, "custom-laea-equatorial"),
        (5, 20, 0, "epsg-10592-glance-africa-laea"),
        (
            35,
            10,
            variant::lambert_azimuthal_equal_area::CUSTOM_WGS84_OBLIQUE,
            "custom-wgs84-oblique-laea",
        ),
        (90, 0, 2, "epsg-6931-north-polar-laea"),
        (-90, 0, 3, "epsg-6932-south-polar-laea"),
    ];
    for (latitude, longitude, expected_mode, profile_id) in profiles {
        let definition =
            format!("proj=laea lat_0={latitude} lon_0={longitude} x_0=0 y_0=0 ellps=WGS84");
        let profile = lower_supported_stage(
            &stage(&definition, "laea", false),
            Direction::Forward,
            budget,
        )
        .unwrap()
        .unwrap();
        assert_eq!(profile.cuda.as_ref().unwrap().variant, expected_mode);
        assert_profile_id(&profile, profile_id);
        assert!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::equal_area_laea::NORMALIZED_AUTHALIC_RADIUS]
                > 0.0
        );
        assert!(
            profile.cuda.as_ref().unwrap().parameters[slot::equal_area_laea::AXIS_ADJUSTMENT] > 0.0
        );
    }
}

#[test]
fn binds_oblique_laea_to_its_exact_custom_crs() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let projection = indexed_stage(
        1,
        "proj=laea lat_0=35 lon_0=10 x_0=0 y_0=0 ellps=WGS84",
        "laea",
        false,
    );
    let geographic = CrsIdentity::from_epsg(4326, budget).unwrap();
    let exact = CrsIdentity::parse(CUSTOM_OBLIQUE_LAEA_CRS, budget).unwrap();
    let wrong = CrsIdentity::parse(
        "+proj=laea +lat_0=35 +lon_0=10 +x_0=0 +y_0=0 +datum=WGS84 +units=ft +type=crs",
        budget,
    )
    .unwrap();
    let profile = lower_stage(&projection, Direction::Forward, &geographic, &exact, budget)
        .unwrap()
        .unwrap();
    assert_profile_id(&profile, "custom-wgs84-oblique-laea");
    assert_eq!(
        profile.cuda.as_ref().unwrap().variant,
        variant::lambert_azimuthal_equal_area::CUSTOM_WGS84_OBLIQUE
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::equal_area_laea::FORWARD_LONGITUDE_MIN_DEGREES],
        -180.0
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::equal_area_laea::FORWARD_LATITUDE_MAX_DEGREES],
        90.0
    );
    assert!(matches!(
        lower_stage(&projection, Direction::Forward, &geographic, &wrong, budget),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn oblique_laea_rejects_forward_antipode_guard_and_strict_inverse_outline() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let forward = lower_supported_stage(
        &stage(
            "proj=laea lat_0=35 lon_0=10 x_0=0 y_0=0 ellps=WGS84",
            "laea",
            false,
        ),
        Direction::Forward,
        budget,
    )
    .unwrap()
    .unwrap();
    assert!(host_input_contains(&forward, 10.0, 35.0));
    assert!(!host_input_contains(&forward, -170.0, -35.0));
    assert!(!host_input_contains(
        &forward,
        f64::from_bits((-170.0_f64).to_bits() + 1),
        -35.0,
    ));
    assert!(host_input_contains(&forward, -170.0 + 1.0e-10, -35.0));

    let inverse = lower_supported_stage(
        &stage(
            "inv proj=laea lat_0=35 lon_0=10 x_0=0 y_0=0 ellps=WGS84",
            "laea",
            true,
        ),
        Direction::Inverse,
        budget,
    )
    .unwrap()
    .unwrap();
    let p = &inverse.cuda.as_ref().unwrap().parameters;
    let limit = 2.0 * p[slot::equal_area_laea::NORMALIZED_AUTHALIC_RADIUS];
    let raw_boundary = p[slot::equal_area_laea::SEMI_MAJOR_METRES]
        * p[slot::equal_area_laea::AXIS_ADJUSTMENT]
        * limit;
    let mut boundary = raw_boundary;
    while precise_hypot(
        (boundary / p[slot::equal_area_laea::SEMI_MAJOR_METRES])
            / p[slot::equal_area_laea::AXIS_ADJUSTMENT],
        0.0,
    ) < limit
    {
        boundary = f64::from_bits(boundary.to_bits() + 1);
    }
    while precise_hypot(
        (f64::from_bits(boundary.to_bits() - 1) / p[slot::equal_area_laea::SEMI_MAJOR_METRES])
            / p[slot::equal_area_laea::AXIS_ADJUSTMENT],
        0.0,
    ) >= limit
    {
        boundary = f64::from_bits(boundary.to_bits() - 1);
    }
    assert!(!host_input_contains(&inverse, boundary, 0.0));
    assert!(host_input_contains(
        &inverse,
        f64::from_bits(boundary.to_bits() - 1),
        0.0,
    ));
}

#[test]
fn rejects_unregistered_parameters_and_datum_semantics() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let unregistered = stage(
        "proj=aea lat_0=0 lon_0=0 lat_1=20 lat_2=40 x_0=0 y_0=0 ellps=WGS84",
        "aea",
        false,
    );
    assert!(matches!(
        lower_supported_stage(&unregistered, Direction::Forward, budget),
        Err(Error::Unsupported(_))
    ));
    let datum = stage(
        "proj=cea lat_ts=30 lon_0=0 x_0=0 y_0=0 datum=WGS84",
        "cea",
        false,
    );
    assert!(matches!(
        lower_supported_stage(&datum, Direction::Forward, budget),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn rejects_ambiguous_or_mismatched_direction() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let inverse = stage(
        "inv proj=cea lat_ts=30 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
        "cea",
        true,
    );
    assert!(matches!(
        lower_supported_stage(&inverse, Direction::Forward, budget),
        Err(Error::InvalidArgument(_))
    ));
    let inverse_profile = lower_supported_stage(&inverse, Direction::Inverse, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        inverse_profile.cuda.as_ref().unwrap().direction,
        Direction::Inverse as u32
    );
    let duplicate = stage(
        "proj=cea lat_ts=30 lon_0=0 lon_0=1 x_0=0 y_0=0 ellps=WGS84",
        "cea",
        false,
    );
    assert!(matches!(
        lower_supported_stage(&duplicate, Direction::Forward, budget),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn authoritative_epsg_pairs_lower_the_selected_proj_stage_both_ways() {
    let profiles = [
        (
            7755,
            "lcc",
            "epsg-7755-lcc-2sp-north",
            "cuda-c-conformal-fp64-v1",
        ),
        (
            3033,
            "lcc",
            "epsg-3033-lcc-2sp-south",
            "cuda-c-conformal-fp64-v1",
        ),
        (
            9191,
            "aea",
            "epsg-9191-niwa-albers",
            "cuda-c-equal-area-fp64-v1",
        ),
        (
            6933,
            "cea",
            "epsg-6933-ellipsoidal-cea",
            "cuda-c-equal-area-fp64-v1",
        ),
        (
            6931,
            "laea",
            "epsg-6931-north-polar-laea",
            "cuda-c-equal-area-fp64-v1",
        ),
        (
            6932,
            "laea",
            "epsg-6932-south-polar-laea",
            "cuda-c-equal-area-fp64-v1",
        ),
        (
            5041,
            "stere",
            "epsg-5041-ups-north",
            "cuda-c-conformal-fp64-v1",
        ),
        (
            5042,
            "stere",
            "epsg-5042-ups-south",
            "cuda-c-conformal-fp64-v1",
        ),
        (
            3413,
            "stere",
            "epsg-3413-polar-stereographic-b-north",
            "cuda-c-conformal-fp64-v1",
        ),
        (
            3031,
            "stere",
            "epsg-3031-polar-stereographic-b-south",
            "cuda-c-conformal-fp64-v1",
        ),
    ];
    for (epsg, projection, profile_id, artifact) in profiles {
        for (source, target, inverse) in [(4326, epsg, false), (epsg, 4326, true)] {
            let result = crate::Plan::from_epsg(source, target, None);
            if !crate::registry::profile(profile_id)
                .expect("catalogued lowering profile is registered")
                .is_native_executable()
            {
                let error = match result {
                    Err(error) => error,
                    Ok(_) => panic!("planned profile unexpectedly produced a native plan"),
                };
                assert!(error.to_string().contains("not executable"));
                continue;
            }
            let plan = result.unwrap_or_else(|error| {
                panic!("EPSG:{source} -> EPSG:{target} did not lower: {error}")
            });
            let explain = plan.explain();
            assert_eq!(explain.cuda_artifact, artifact);
            assert_eq!(explain.method_profile, profile_id);
            assert!(explain
                .selected_operation_stages
                .iter()
                .any(|stage| stage.projection == projection && stage.inverse == inverse));
        }
    }
}

#[test]
fn authalic_radius_flag_is_unsupported() {
    for (projection, parameters) in [("laea", "lat_0=90 lon_0=0"), ("cea", "lat_ts=30 lon_0=0")] {
        for (prefix, direction, inverse) in [
            ("", Direction::Forward, false),
            ("+inv ", Direction::Inverse, true),
        ] {
            let definition =
                format!("{prefix}+proj={projection} +R_A {parameters} +x_0=0 +y_0=0 +ellps=WGS84");
            let error = match lower_supported_stage(
                &stage(&definition, projection, inverse),
                direction,
                &Preparation::new(None, 0).unwrap(),
            ) {
                Err(error) => error,
                Ok(_) => panic!("authalic-radius stage unexpectedly lowered: {definition}"),
            };
            assert!(matches!(error, Error::Unsupported(_)));
            assert!(error.to_string().contains("R_A"));
        }
    }
}

#[test]
fn malformed_normalized_flags_remain_invalid() {
    for definition in [
        "proj=laea R_A malformed lat_0=90 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
        "proj=laea R_A R_A lat_0=90 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
        "proj=laea lat_0 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
        "proj=laea R_A lat_0=90 lat_0=0 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
    ] {
        assert!(
            matches!(
                lower_supported_stage(
                    &stage(definition, "laea", false),
                    Direction::Forward,
                    &Preparation::new(None, 0).unwrap()
                ),
                Err(Error::InvalidArgument(_))
            ),
            "{definition}"
        );
    }
}

#[test]
fn metre_projection_stages_report_unit_factors_of_one_in_both_directions() {
    let definitions = [
        ("proj=laea lat_0=90 lon_0=0 x_0=0 y_0=0 ellps=WGS84", "laea"),
        (
            "proj=laea lat_0=-90 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
            "laea",
        ),
        ("proj=laea lat_0=0 lon_0=0 x_0=0 y_0=0 ellps=WGS84", "laea"),
        (
            "proj=aea lat_0=23 lon_0=-96 lat_1=29.5 lat_2=45.5 x_0=0 y_0=0 ellps=WGS84",
            "aea",
        ),
        ("proj=cea lat_ts=30 lon_0=0 x_0=0 y_0=0 ellps=WGS84", "cea"),
        (
            "proj=lcc lat_0=33 lon_0=-96 lat_1=33 k=0.9999 x_0=200000 y_0=100000 ellps=WGS84",
            "lcc",
        ),
        (
            "proj=stere lat_0=90 lat_ts=70 lon_0=-45 x_0=0 y_0=0 ellps=WGS84",
            "stere",
        ),
    ];
    for (definition, projection) in definitions {
        for inverse in [false, true] {
            let definition = format!("{}{definition}", if inverse { "inv " } else { "" });
            let route = stage(&definition, projection, inverse);
            let profile = crate::lowering::lower_route_projection(
                &route,
                crate::proj::TransverseMercatorAlgorithm::Auto,
                &Preparation::new(None, 0).unwrap(),
            )
            .unwrap_or_else(|error| panic!("{definition}: {error}"));
            assert_eq!(profile.projected_unit_to_metre, [1.0, 1.0], "{definition}");
        }
    }
}
