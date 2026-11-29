// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::generated::cuda_argument_layouts::slot;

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
fn lowers_all_lcc_cones_and_preserves_explicit_method_profile() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let profiles = [
        ("proj=lcc lat_0=33 lon_0=-96 lat_1=33 k=0.9999 x_0=200000 y_0=100000 ellps=WGS84", "custom-lcc-1sp-north", 1.0, 1.0),
        ("proj=lcc lat_0=-33 lon_0=135 lat_1=-33 k=0.9999 x_0=200000 y_0=100000 ellps=WGS84", "custom-lcc-1sp-south", 1.0, -1.0),
        ("proj=lcc lat_0=24 lon_0=80 lat_1=12.472955 lat_2=35.1728044444444 x_0=4000000 y_0=4000000 ellps=WGS84", "epsg-7755-lcc-2sp-north", 2.0, 1.0),
        ("proj=lcc lat_0=-50 lon_0=70 lat_1=-68.5 lat_2=-74.5 x_0=6000000 y_0=6000000 ellps=WGS84", "epsg-3033-lcc-2sp-south", 2.0, -1.0),
    ];
    for (definition, profile_id, setup_profile, cone_sign) in profiles {
        let profile =
            lower_supported_stage(&stage(definition, "lcc", false), Direction::Forward, budget)
                .unwrap()
                .unwrap();
        assert_eq!(profile.method, Method::LambertConformalConic);
        assert_profile_id(&profile, profile_id);
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::CONE_CONSTANT].signum(),
            cone_sign
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::CONE_SCALE_CONSTANT]
                .signum(),
            cone_sign
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::SETUP_PROFILE],
            setup_profile
        );
    }
}

#[test]
fn binds_exact_international_foot_lcc_normalization_both_directions() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let projection_definition =
        "proj=lcc lat_1=35 lat_0=35 lon_0=-90 k_0=0.9999 x_0=304800 y_0=609600 ellps=WGS84";
    let projected = CrsIdentity::parse(CUSTOM_LCC_FOOT_CRS, budget).unwrap();
    let geographic = CrsIdentity::from_epsg(4326, budget).unwrap();
    for direction in [Direction::Forward, Direction::Inverse] {
        let inverse = direction == Direction::Inverse;
        let projection = indexed_stage(
            1,
            &format!(
                "{}{}",
                if inverse { "inv " } else { "" },
                projection_definition
            ),
            "lcc",
            inverse,
        );
        let linear = indexed_stage(
            if inverse { 0 } else { 2 },
            if inverse {
                "proj=unitconvert xy_in=ft xy_out=m"
            } else {
                "proj=unitconvert xy_in=m xy_out=ft"
            },
            "unitconvert",
            false,
        );
        let angular = indexed_stage(
            if inverse { 2 } else { 0 },
            if inverse {
                "proj=unitconvert xy_in=rad xy_out=deg"
            } else {
                "proj=unitconvert xy_in=deg xy_out=rad"
            },
            "unitconvert",
            false,
        );
        let selected = if inverse {
            vec![linear, projection.clone(), angular]
        } else {
            vec![angular, projection.clone(), linear]
        };
        let (source, target) = if inverse {
            (&projected, &geographic)
        } else {
            (&geographic, &projected)
        };
        let profile = lower_stage(&projection, direction, source, target, &selected, budget)
            .unwrap()
            .unwrap();
        assert_profile_id(&profile, "custom-lcc-1sp-north-international-foot");
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::FALSE_EASTING_METRES],
            304_800.0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::FALSE_NORTHING_METRES],
            609_600.0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::X_UNIT_TO_METRE],
            INTERNATIONAL_FOOT_TO_METRE
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_lcc::Y_UNIT_TO_METRE],
            INTERNATIONAL_FOOT_TO_METRE
        );
        assert_eq!(
            profile.projected_unit_to_metre,
            [INTERNATIONAL_FOOT_TO_METRE; 2]
        );
        assert_eq!(
            profile.domain["x_unit_to_metre"],
            INTERNATIONAL_FOOT_TO_METRE
        );
        assert_eq!(
            profile.domain["inverse_x_native_units"][1],
            INVERSE_LIMIT / INTERNATIONAL_FOOT_TO_METRE
        );
    }
}

#[test]
fn rejects_international_foot_lcc_without_exact_crs_and_conversion() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let projection = indexed_stage(
        1,
        "proj=lcc lat_1=35 lat_0=35 lon_0=-90 k_0=0.9999 x_0=304800 y_0=609600 ellps=WGS84",
        "lcc",
        false,
    );
    let geographic = CrsIdentity::from_epsg(4326, budget).unwrap();
    let foot = CrsIdentity::parse(CUSTOM_LCC_FOOT_CRS, budget).unwrap();
    let metre = CrsIdentity::parse(
        "+proj=lcc +lat_0=35 +lon_0=-90 +lat_1=35 +k_0=0.9999 +x_0=304800 +y_0=609600 +datum=WGS84 +units=m +type=crs",
     budget).unwrap();
    let angular = indexed_stage(
        0,
        "proj=unitconvert xy_in=deg xy_out=rad",
        "unitconvert",
        false,
    );
    let wrong = indexed_stage(
        2,
        "proj=unitconvert xy_in=m xy_out=us-ft",
        "unitconvert",
        false,
    );
    for (target, selected) in [
        (&metre, vec![angular.clone(), projection.clone()]),
        (&foot, vec![angular.clone(), projection.clone()]),
        (&foot, vec![angular.clone(), projection.clone(), wrong]),
    ] {
        assert!(matches!(
            lower_stage(
                &projection,
                Direction::Forward,
                &geographic,
                target,
                &selected,
                budget
            ),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn preserves_executable_polar_stereographic_variant_and_hemisphere() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let profiles = [
        (
            "proj=stere lat_0=90 lon_0=0 k=0.994 x_0=2000000 y_0=2000000 ellps=WGS84",
            "epsg-5041-ups-north",
            1.0,
            1.0,
        ),
        (
            "proj=stere lat_0=-90 lon_0=0 k=0.994 x_0=2000000 y_0=2000000 ellps=WGS84",
            "epsg-5042-ups-south",
            1.0,
            -1.0,
        ),
        (
            "proj=stere lat_0=90 lat_ts=70 lon_0=-45 x_0=0 y_0=0 ellps=WGS84",
            "epsg-3413-polar-stereographic-b-north",
            2.0,
            1.0,
        ),
        (
            "proj=stere lat_0=-90 lat_ts=-71 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
            "epsg-3031-polar-stereographic-b-south",
            2.0,
            -1.0,
        ),
    ];
    for (definition, profile_id, setup, sign) in profiles {
        let profile = lower_supported_stage(
            &stage(definition, "stere", false),
            Direction::Forward,
            budget,
        )
        .unwrap()
        .unwrap();
        assert_profile_id(&profile, profile_id);
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_polar::HEMISPHERE_SIGN],
            sign
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::conformal_polar::SETUP_PROFILE],
            setup
        );
    }
}

#[test]
fn rejects_proj_stere_substitution_for_variant_c() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    for definition in [
        "proj=stere lat_0=90 lat_ts=67 lon_0=-40 x_0=300000 y_0=200000 ellps=WGS84",
        "proj=stere lat_0=-90 lat_ts=-67 lon_0=140 x_0=300000 y_0=200000 ellps=WGS84",
    ] {
        let error = match lower_supported_stage(
            &stage(definition, "stere", false),
            Direction::Forward,
            budget,
        ) {
            Err(error) => error,
            Ok(_) => panic!("variant C must not lower through proj=stere"),
        };
        assert!(matches!(&error, Error::Unsupported(_)));
        assert!(error.to_string().contains("EPSG:9830"));
        assert!(error.to_string().contains("variant B"));
    }
}
