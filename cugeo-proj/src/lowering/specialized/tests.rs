// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::generated::cuda_argument_layouts::slot;

fn stage(projection: &str, definition: &str, inverse: bool) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 0,
        inverse,
        projection: projection.into(),
        definition: definition.into(),
    }
}

#[test]
fn lowers_hotine_a_and_normalized_hotine_b_without_inference() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let a = stage(
        "omerc",
        "proj=omerc no_uoff lat_0=45.3091666666667 lonc=-86 alpha=337.25556 gamma=337.25556 k=0.9996 x_0=2546731.496 y_0=-4354009.816 ellps=WGS84",
        false,
    );
    let a = lower_stage(&a, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(a.method, Method::ObliqueMercator);
    assert_eq!(a.profile_id, "custom-hotine-oblique-mercator-a-michigan");
    assert_eq!(
        a.cuda.as_ref().unwrap().parameters[slot::oblique_mercator::METHOD_VARIANT],
        0.0
    );
    assert_eq!(
        a.cuda.as_ref().unwrap().parameters[slot::oblique_mercator::U_OFFSET],
        0.0
    );

    let b = stage(
        "somerc",
        "proj=somerc lat_0=46.9524055555556 lon_0=7.43958333333333 k_0=1 x_0=2600000 y_0=1200000 ellps=WGS84",
        false,
    );
    let b = lower_stage(&b, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        b.cuda.as_ref().unwrap().parameters[slot::oblique_mercator::METHOD_VARIANT],
        1.0
    );
    assert_eq!(b.profile_id, "custom-hotine-oblique-mercator-b-swiss");
    assert!(
        b.cuda.as_ref().unwrap().parameters[slot::oblique_mercator::U_OFFSET] > 1.5,
        "unexpected variant-B u offset: {}",
        b.cuda.as_ref().unwrap().parameters[slot::oblique_mercator::U_OFFSET]
    );
}

#[test]
fn krovak_inverse_accepts_projected_points_inside_the_country() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    for (definition, prague) in [
        (
            "proj=krovak axis=swu lat_0=49.5 lon_0=24.8333333333333 alpha=30.2881397527778 k=0.9999 x_0=0 y_0=0 ellps=bessel",
            (1_043_898.7, 743_101.0),
        ),
        (
            "proj=krovak lat_0=49.5 lon_0=24.8333333333333 alpha=30.2881397527778 k=0.9999 x_0=0 y_0=0 ellps=bessel",
            (-743_101.0, -1_043_898.7),
        ),
    ] {
        let inverse = stage("krovak", &definition.replacen("proj=krovak", "proj=krovak inv", 1), true);
        let profile = lower_stage(&inverse, Direction::Inverse, budget).unwrap().unwrap();
        assert!(super::super::domain::host_input_contains(
            &profile, prague.0, prague.1
        ));
        assert!(!super::super::domain::host_input_contains(
            &profile, prague.1, prague.0
        ));
    }
}

#[test]
fn krovak_preserves_regular_and_north_oriented_axis_conventions() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let north = stage(
        "krovak",
        "proj=krovak lat_0=49.5 lon_0=24.8333333333333 alpha=30.2881397527778 k=0.9999 x_0=0 y_0=0 ellps=bessel",
        false,
    );
    let plan = lower_stage(&north, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        plan.cuda.as_ref().unwrap().parameters
            [slot::krovak::ORIENTATION..=slot::krovak::OFFSET_CONVENTION],
        [1.0, 1.0, 1.0, -1.0]
    );

    let regular = stage(
        "krovak",
        "proj=krovak axis=swu lat_0=49.5 lon_0=24.8333333333333 alpha=30.2881397527778 k=0.9999 x_0=0 y_0=0 ellps=bessel",
        false,
    );
    let plan = lower_stage(&regular, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(plan.profile_id, "epsg-5513-krovak-projection-stage");
    assert_eq!(
        plan.cuda.as_ref().unwrap().parameters
            [slot::krovak::ORIENTATION..=slot::krovak::OFFSET_CONVENTION],
        [0.0, -1.0, -1.0, -1.0]
    );
    assert_eq!(
        plan.cuda.as_ref().unwrap().parameters
            [slot::krovak::INVERSE_X_MIN_METRES..=slot::krovak::INVERSE_Y_MAX_METRES],
        [850_000.0, 1_400_000.0, 100_000.0, 1_000_000.0]
    );
}

#[test]
fn geostationary_default_sweep_is_y_and_x_is_explicit() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    for (definition, expected) in [
        (
            "proj=geos sweep=x lon_0=0 h=35785831 x_0=0 y_0=0 ellps=WGS84",
            0.0,
        ),
        ("proj=geos lon_0=0 h=35785831 x_0=0 y_0=0 ellps=WGS84", 1.0),
    ] {
        let stage = stage("geos", definition, false);
        let plan = lower_stage(&stage, Direction::Forward, budget)
            .unwrap()
            .unwrap();
        assert_eq!(
            plan.cuda.as_ref().unwrap().parameters[slot::geostationary::SWEEP_AXIS],
            expected
        );
        assert_eq!(
            plan.cuda.as_ref().unwrap().parameters
                [slot::geostationary::MINIMUM_UNIT_VECTOR_DISCRIMINANT],
            1.0e-4
        );
    }
}

#[test]
fn rejects_direction_mismatch_and_nearby_unregistered_profiles() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let inverse = stage(
        "geos",
        "inv proj=geos lon_0=0 h=35785831 x_0=0 y_0=0 ellps=WGS84",
        true,
    );
    assert!(lower_stage(&inverse, Direction::Forward, budget).is_err());

    let wrong_height = stage(
        "geos",
        "proj=geos lon_0=0 h=35786000 x_0=0 y_0=0 ellps=WGS84",
        false,
    );
    assert!(lower_stage(&wrong_height, Direction::Forward, budget).is_err());
}

#[test]
fn public_plan_uses_the_selected_proj_stage_for_specialized_profiles() {
    let profiles = [
        (
            "+proj=longlat +datum=WGS84 +type=crs",
            "+proj=omerc +lat_0=45.309166666666663 +lonc=-86 +alpha=337.25556 +gamma=337.25556 +k=0.9996 +x_0=2546731.496 +y_0=-4354009.816 +no_uoff +datum=WGS84 +units=m +type=crs",
            "custom-hotine-oblique-mercator-a-michigan",
        ),
        (
            "+proj=longlat +datum=WGS84 +type=crs",
            "+proj=omerc +lat_0=46.952405555555558 +lonc=7.439583333333333 +alpha=90 +gamma=90 +k=1 +x_0=2600000 +y_0=1200000 +datum=WGS84 +units=m +type=crs",
            "custom-hotine-oblique-mercator-b-swiss",
        ),
        (
            "EPSG:4156",
            "EPSG:5513",
            "epsg-5513-krovak-projection-stage",
        ),
        (
            "EPSG:4156",
            "EPSG:5514",
            "epsg-5514-krovak-north-oriented-projection-stage",
        ),
        (
            "+proj=longlat +datum=WGS84 +type=crs",
            "+proj=geos +lon_0=0 +h=35785831 +sweep=x +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
            "custom-geos-sweep-x",
        ),
        (
            "+proj=longlat +datum=WGS84 +type=crs",
            "+proj=geos +lon_0=0 +h=35785831 +sweep=y +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
            "custom-geos-sweep-y",
        ),
    ];
    for (source, target, expected_profile) in profiles {
        let plan_result = crate::Plan::from_crs(source, target, None);
        if !crate::registry::profile(expected_profile)
            .expect("catalogued lowering profile is registered")
            .is_native_executable()
        {
            let error = match plan_result {
                Err(error) => error,
                Ok(_) => panic!("planned profile unexpectedly produced a native plan"),
            };
            assert!(error.to_string().contains("not executable"));
            continue;
        }
        let plan = plan_result.unwrap();
        assert_eq!(plan.explain().method_profile, expected_profile);

        let inverse = crate::Plan::from_crs(target, source, None).unwrap();
        assert_eq!(inverse.explain().method_profile, expected_profile);
    }
}
