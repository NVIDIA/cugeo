// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::generated::cuda_argument_layouts::slot;
use crate::lowering::domain::host_input_contains;

fn public_plan_if_executable(source: &str, target: &str, profile_id: &str) -> Option<crate::Plan> {
    let result = crate::Plan::from_crs(source, target, None);
    if crate::registry::profile(profile_id)
        .expect("catalogued lowering profile is registered")
        .is_native_executable()
    {
        Some(result.unwrap())
    } else {
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("planned profile unexpectedly produced a native plan"),
        };
        assert!(error.to_string().contains("not executable"));
        None
    }
}

fn stage(projection: &str, inverse: bool, definition: &str) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 0,
        inverse,
        projection: projection.into(),
        definition: definition.into(),
    }
}

#[test]
fn lowers_wgs84_sterea_exact_selected_stage() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "sterea",
        false,
        "proj=sterea lat_0=52.1561605555556 lon_0=5.38763888888889 k=0.9999079 x_0=155000 y_0=463000 ellps=WGS84",
    );
    let profile = lower_stage(&selected, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(profile.method, Method::ObliqueStereographic);
    assert_eq!(
        profile.cuda.as_ref().unwrap().variant,
        ObliqueStereographicVariant::Wgs84 as u32
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::oblique_stereographic::ALGORITHM_VARIANT],
        0.0
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::oblique_stereographic::SEMI_MAJOR_METRES],
        WGS84_A
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::FORWARD_LONGITUDE_MIN_DEGREES],
        STEREA_LONGITUDE_MIN
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::FORWARD_LATITUDE_MAX_DEGREES],
        STEREA_LATITUDE_MAX
    );
    assert!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::MAXIMUM_PROJECTED_RADIUS_METRES]
            > 0.0
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::PROJECTED_RESIDUAL_BUDGET_METRES],
        PROJECTED_RESIDUAL_BUDGET_METRES
    );
    assert!(host_input_contains(
        &profile,
        STEREA_LONGITUDE_MIN,
        STEREA_LATITUDE_MAX
    ));
    assert!(!host_input_contains(
        &profile,
        f64::from_bits(STEREA_LONGITUDE_MIN.to_bits() - 1),
        STEREA_LATITUDE_MAX
    ));
}

#[test]
fn lowers_amersfoort_projection_stage_without_substituting_wgs84() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "sterea",
        true,
        "inv proj=sterea lat_0=52.1561605555556 lon_0=5.38763888888889 k=0.9999079 x_0=155000 y_0=463000 ellps=bessel",
    );
    let profile = lower_stage(&selected, Direction::Inverse, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        profile.cuda.as_ref().unwrap().variant,
        ObliqueStereographicVariant::Amersfoort as u32
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::oblique_stereographic::ALGORITHM_VARIANT],
        0.0
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::oblique_stereographic::SEMI_MAJOR_METRES],
        BESSEL_A
    );
    assert_ne!(
        profile.cuda.as_ref().unwrap().parameters[slot::oblique_stereographic::ECCENTRICITY],
        (WGS84_F * (2.0 - WGS84_F)).sqrt()
    );
    assert!(host_input_contains(
        &profile,
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::FALSE_EASTING_METRES]
            + profile.cuda.as_ref().unwrap().parameters
                [slot::oblique_stereographic::MAXIMUM_PROJECTED_RADIUS_METRES],
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::FALSE_NORTHING_METRES]
    ));
    assert!(!host_input_contains(
        &profile,
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::FALSE_EASTING_METRES]
            + profile.cuda.as_ref().unwrap().parameters
                [slot::oblique_stereographic::MAXIMUM_PROJECTED_RADIUS_METRES]
            + 1.0,
        profile.cuda.as_ref().unwrap().parameters
            [slot::oblique_stereographic::FALSE_NORTHING_METRES]
    ));
}

#[test]
fn omitted_wintri_lat1_uses_proj_zero_default() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "wintri",
        false,
        "proj=wintri lon_0=0 x_0=0 y_0=0 R=6371007.18091847",
    );
    let profile = lower_stage(&selected, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::winkel_tripel::RADIUS_METRES],
        WINTRI_RADIUS
    );
    assert_eq!(
        profile.base_geographic_crs,
        "+proj=longlat +R=6371007.180918474 +type=crs"
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::winkel_tripel::STANDARD_PARALLEL_RADIANS],
        0.0
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::winkel_tripel::COSINE_STANDARD_PARALLEL],
        1.0
    );
}

#[test]
fn explicit_conventional_wintri_is_preserved() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "wintri",
        false,
        "proj=wintri lon_0=0 lat_1=50.4597762521898 x_0=0 y_0=0 R=6371007.18091847",
    );
    let profile = lower_stage(&selected, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert!(close(
        profile.cuda.as_ref().unwrap().parameters[slot::winkel_tripel::STANDARD_PARALLEL_RADIANS],
        WINTRI_CONVENTIONAL_LATITUDE_DEGREES.to_radians(),
        1.0e-15
    ));
}

#[test]
fn lowers_wintri_inverse_with_the_same_immutable_profile() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "wintri",
        true,
        "inv proj=wintri lon_0=0 lat_1=0 x_0=0 y_0=0 R=6371007.18091847",
    );
    let profile = lower_stage(&selected, Direction::Inverse, budget)
        .unwrap()
        .unwrap();
    assert_eq!(profile.direction, Direction::Inverse);
    assert_eq!(profile.profile_id, "custom-winkel-tripel-lat1-zero");
    assert_eq!(
        profile.cuda.as_ref().unwrap().direction,
        Direction::Inverse as u32
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::winkel_tripel::PROJECTED_RESIDUAL_BUDGET_METRES],
        PROJECTED_RESIDUAL_BUDGET_METRES
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::winkel_tripel::GEOGRAPHIC_CORRECTION_BUDGET_METRES],
        GEOGRAPHIC_CORRECTION_BUDGET_METRES
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters
            [slot::winkel_tripel::MINIMUM_RELATIVE_DETERMINANT],
        WINTRI_MINIMUM_RELATIVE_DETERMINANT
    );
    assert_eq!(
        profile.cuda.as_ref().unwrap().parameters[slot::winkel_tripel::SERIES_ALPHA_SQUARED],
        WINTRI_SERIES_ALPHA_SQUARED
    );
}

#[test]
fn registry_solver_parameters_match_the_lowered_repair_contract() {
    for profile_id in [
        "custom-wgs84-oblique-stereographic",
        "epsg-28992-amersfoort-projection-stage",
        "custom-winkel-tripel-conventional",
        "custom-winkel-tripel-lat1-zero",
    ] {
        let profile = crate::registry::profile(profile_id).unwrap();
        let fixed = |id: &str| {
            let parameter = profile
                .parameters
                .iter()
                .find(|parameter| parameter.id == id)
                .unwrap();
            assert_eq!(parameter.presence, "fixed");
            parameter.value.as_ref().unwrap().as_f64().unwrap()
        };
        assert_eq!(
            fixed("projected_residual_budget"),
            PROJECTED_RESIDUAL_BUDGET_METRES
        );
        assert_eq!(
            fixed("geographic_correction_budget"),
            GEOGRAPHIC_CORRECTION_BUDGET_METRES
        );
        if profile_id.starts_with("custom-winkel") {
            assert_eq!(
                fixed("minimum_relative_determinant"),
                WINTRI_MINIMUM_RELATIVE_DETERMINANT
            );
            assert_eq!(fixed("series_alpha_squared"), WINTRI_SERIES_ALPHA_SQUARED);
        }
    }
}

#[test]
fn rejects_parameter_substitution_and_direction_mismatch() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let substituted = stage(
        "sterea",
        false,
        "proj=sterea lat_0=52.1561605555556 lon_0=5.38763888888889 k=1 x_0=155000 y_0=463000 ellps=WGS84",
    );
    assert!(lower_stage(&substituted, Direction::Forward, budget).is_err());

    let mismatch = stage(
        "sterea",
        true,
        "inv proj=sterea lat_0=52.1561605555556 lon_0=5.38763888888889 k=0.9999079 x_0=155000 y_0=463000 ellps=WGS84",
    );
    assert!(lower_stage(&mismatch, Direction::Forward, budget).is_err());
}

#[test]
fn public_plan_uses_normalized_sterea_stage_and_declared_domain() {
    let target = "+proj=sterea +lat_0=52.156160555555552 +lon_0=5.3876388888888895 +k=0.9999079 +x_0=155000 +y_0=463000 +datum=WGS84 +units=m +type=crs";
    let Some(plan) = public_plan_if_executable(
        "+proj=longlat +datum=WGS84 +type=crs",
        target,
        "custom-wgs84-oblique-stereographic",
    ) else {
        return;
    };
    assert_eq!(plan.method(), Method::ObliqueStereographic);
    assert_eq!(plan.direction(), Direction::Forward);
    let (x, y, status, _) = plan
        .transform_slices(
            &[STEREA_LONGITUDE_OF_ORIGIN_DEGREES, 0.0],
            &[STEREA_LATITUDE_OF_ORIGIN_DEGREES, 0.0],
            None,
        )
        .unwrap();
    assert_eq!(status[0], crate::RowStatus::Ok);
    assert!((x[0] - STEREA_FALSE_EASTING).abs() <= 1.0e-6);
    assert!((y[0] - STEREA_FALSE_NORTHING).abs() <= 1.0e-6);
    assert_eq!(status[1], crate::RowStatus::OutOfDomain);
}

#[test]
fn public_plans_preserve_both_wintri_profiles_in_both_directions() {
    let source = "+proj=longlat +R=6371007.180918474 +type=crs";
    for (profile_id, target) in [
        (
            "custom-winkel-tripel-conventional",
            "+proj=wintri +lat_1=50.4597762521898 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
        ),
        (
            "custom-winkel-tripel-lat1-zero",
            "+proj=wintri +lat_1=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
        ),
    ] {
        let Some(forward) = public_plan_if_executable(source, target, profile_id) else {
            continue;
        };
        let inverse = crate::Plan::from_crs(target, source, None).unwrap();
        assert_eq!(forward.method(), Method::WinkelTripel);
        assert_eq!(inverse.method(), Method::WinkelTripel);
        assert_eq!(forward.direction(), Direction::Forward);
        assert_eq!(inverse.direction(), Direction::Inverse);
        assert_eq!(forward.explain().method_profile, profile_id);
        assert_eq!(inverse.explain().method_profile, profile_id);

        let longitude = 37.25;
        let latitude = -24.5;
        let (x, y, forward_status, _) = forward
            .transform_slices(&[longitude], &[latitude], None)
            .unwrap();
        assert_eq!(forward_status, [crate::RowStatus::Ok]);
        let (actual_lon, actual_lat, inverse_status, _) =
            inverse.transform_slices(&x, &y, None).unwrap();
        assert_eq!(inverse_status, [crate::RowStatus::Ok]);
        let longitude_error =
            (actual_lon[0] - longitude).to_radians() * latitude.to_radians().cos();
        let latitude_error = (actual_lat[0] - latitude).to_radians();
        let error_metres = WINTRI_RADIUS * longitude_error.hypot(latitude_error);
        assert!(error_metres <= 1.0e-6, "{profile_id}: {error_metres} m");
    }
}

#[test]
fn amersfoort_profile_rejects_an_omitted_datum_stage() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "sterea",
        false,
        "proj=sterea lat_0=52.1561605555556 lon_0=5.38763888888889 k=0.9999079 x_0=155000 y_0=463000 ellps=bessel",
    );
    let profile = lower_stage(&selected, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    let source = CrsIdentity::from_epsg(4326, budget).unwrap();
    let custom_bessel = CrsIdentity::parse(
        "+proj=sterea +lat_0=52.156160555555552 +lon_0=5.3876388888888895 +k=0.9999079 +x_0=155000 +y_0=463000 +ellps=bessel +units=m +type=crs",
     budget).unwrap();
    let error = validate_operation_crs(&source, &custom_bessel, &[profile.clone()]).unwrap_err();
    assert!(error.to_string().contains("datum stage"));

    validate_operation_crs(
        &CrsIdentity::from_epsg(4289, budget).unwrap(),
        &CrsIdentity::from_epsg(28992, budget).unwrap(),
        &[profile],
    )
    .unwrap();

    let direct_result = crate::Plan::from_epsg(4289, 28992, None);
    if !crate::registry::profile("epsg-28992-amersfoort-projection-stage")
        .expect("catalogued lowering profile is registered")
        .is_native_executable()
    {
        let error = match direct_result {
            Err(error) => error,
            Ok(_) => panic!("planned profile unexpectedly produced a native plan"),
        };
        assert!(error.to_string().contains("not executable"));
        return;
    }
    let direct = direct_result.unwrap();
    assert_eq!(direct.method(), Method::ObliqueStereographic);
    assert_eq!(
        direct.explain().method_profile,
        "epsg-28992-amersfoort-projection-stage"
    );
}
