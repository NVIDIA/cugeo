// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::cuda_arguments::UtmVariant;
use crate::generated::cuda_argument_layouts::slot;
use crate::lowering::domain::host_input_contains;

const GENERAL_TM_VARIANT: u32 = UtmVariant::GeneralTmerc as u32;

fn stage(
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

fn angular(index: usize, inverse: bool) -> SelectedOperationStage {
    if inverse {
        stage(
            index,
            "proj=unitconvert xy_in=rad xy_out=deg",
            "unitconvert",
            false,
        )
    } else {
        stage(
            index,
            "proj=unitconvert xy_in=deg xy_out=rad",
            "unitconvert",
            false,
        )
    }
}

fn tmerc(spec: ProfileSpec, index: usize, inverse: bool) -> SelectedOperationStage {
    let inv = if inverse { "inv " } else { "" };
    stage(
        index,
        &format!(
            "{inv}proj=tmerc lat_0={} lon_0={} k={} x_0={} y_0={} ellps=WGS84",
            spec.latitude_origin_degrees,
            spec.longitude_origin_degrees,
            spec.scale,
            spec.false_easting_metres,
            spec.false_northing_metres
        ),
        "tmerc",
        inverse,
    )
}

fn context(spec: ProfileSpec, inverse: bool) -> Vec<SelectedOperationStage> {
    let tm = tmerc(
        spec,
        if inverse && spec.unit_to_metre != 1.0 {
            1
        } else if inverse {
            0
        } else {
            1
        },
        inverse,
    );
    if spec.unit_to_metre == 1.0 {
        if inverse {
            vec![tm, angular(1, true)]
        } else {
            vec![angular(0, false), tm]
        }
    } else {
        let unit = if spec.catalog == CatalogProfile::Epsg8035 {
            "us-ft"
        } else {
            "ft"
        };
        let linear = if inverse {
            stage(
                0,
                &format!("proj=unitconvert xy_in={unit} xy_out=m"),
                "unitconvert",
                false,
            )
        } else {
            stage(
                2,
                &format!("proj=unitconvert xy_in=m xy_out={unit}"),
                "unitconvert",
                false,
            )
        };
        if inverse {
            vec![linear, tm, angular(2, true)]
        } else {
            vec![angular(0, false), tm, linear]
        }
    }
}

fn identities(
    spec: ProfileSpec,
    direction: Direction,
    budget: &Preparation,
) -> (CrsIdentity<'_>, CrsIdentity<'_>) {
    let projected = match spec.catalog {
        CatalogProfile::Epsg7777 => CrsIdentity::from_epsg(7777, budget).unwrap(),
        CatalogProfile::Epsg8035 => CrsIdentity::from_epsg(8035, budget).unwrap(),
        CatalogProfile::CustomInternationalFoot => {
            CrsIdentity::parse(CUSTOM_FOOT_CRS, budget).unwrap()
        }
    };
    if direction == Direction::Forward {
        (CrsIdentity::from_epsg(4326, budget).unwrap(), projected)
    } else {
        (projected, CrsIdentity::from_epsg(4326, budget).unwrap())
    }
}

fn lower(spec: ProfileSpec, direction: Direction) -> ProjectionProfile {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let inverse = direction == Direction::Inverse;
    let stages = context(spec, inverse);
    let projection = stages
        .iter()
        .find(|stage| stage.projection == "tmerc")
        .unwrap();
    let (source, target) = identities(spec, direction, budget);
    lower_stage(projection, direction, &source, &target, &stages, budget)
        .unwrap()
        .unwrap()
}

fn adjacent_down(value: f64) -> f64 {
    debug_assert!(value.is_sign_positive() && value.is_finite());
    f64::from_bits(value.to_bits() - 1)
}

fn adjacent_up(value: f64) -> f64 {
    debug_assert!(value.is_sign_positive() && value.is_finite());
    f64::from_bits(value.to_bits() + 1)
}

#[test]
fn lowers_exact_epsg_7777_both_directions_with_prepared_coefficients() {
    for direction in [Direction::Forward, Direction::Inverse] {
        let profile = lower(EPSG_7777, direction);
        assert_eq!(profile.profile_id, EPSG_7777.id);
        assert_eq!(profile.cuda.as_ref().unwrap().method, Method::Utm as u32);
        assert_eq!(profile.cuda.as_ref().unwrap().variant, GENERAL_TM_VARIANT);
        assert_eq!(profile.cuda.as_ref().unwrap().direction, direction as u32);
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::X_UNIT_TO_METRE],
            1.0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::tmerc_general::CENTRAL_MERIDIAN_DEGREES],
            93.25
        );
        assert!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::tmerc_general::NORMALIZED_MERIDIAN_QUADRANT]
                > 0.0
        );
        assert!(profile.cuda.as_ref().unwrap().parameters
            [slot::tmerc_general::GAUSSIAN_TO_GEODETIC_0
                ..=slot::tmerc_general::SPHERICAL_TO_ELLIPSOIDAL_5]
            .iter()
            .all(|value| value.is_finite()));
    }
}

#[test]
fn absorbs_epsg_8035_us_survey_foot_both_directions() {
    for direction in [Direction::Forward, Direction::Inverse] {
        let profile = lower(EPSG_8035, direction);
        assert_eq!(profile.profile_id, EPSG_8035.id);
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::X_UNIT_TO_METRE],
            1200.0 / 3937.0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::Y_UNIT_TO_METRE],
            1200.0 / 3937.0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::FALSE_EASTING_METRES],
            500_000.000_101_6
        );
        assert!(close(
            profile.cuda.as_ref().unwrap().parameters
                [slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MIN_DEGREES],
            0.91
        ));
        assert!(close(
            profile.cuda.as_ref().unwrap().parameters
                [slot::tmerc_general::FORWARD_DELTA_LONGITUDE_MAX_DEGREES],
            3.01
        ));
    }
}

#[test]
fn absorbs_custom_international_foot_both_directions() {
    for direction in [Direction::Forward, Direction::Inverse] {
        let profile = lower(CUSTOM_FOOT, direction);
        assert_eq!(profile.profile_id, CUSTOM_FOOT.id);
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::X_UNIT_TO_METRE],
            0.3048
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::Y_UNIT_TO_METRE],
            0.3048
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::FALSE_EASTING_METRES],
            304_800.0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::tmerc_general::FALSE_NORTHING_METRES],
            304_800.0
        );
    }

    let forward_result = crate::Plan::from_crs("EPSG:4326", CUSTOM_FOOT_CRS, None);
    if !crate::registry::profile(CUSTOM_FOOT.id)
        .expect("catalogued lowering profile is registered")
        .is_native_executable()
    {
        let error = match forward_result {
            Err(error) => error,
            Ok(_) => panic!("planned profile unexpectedly produced a native plan"),
        };
        assert!(error.to_string().contains("not executable"));
        return;
    }
    let forward = forward_result.unwrap();
    let explain: serde_json::Value = serde_json::from_str(&forward.explain_json()).unwrap();
    assert_eq!(explain["method_profile"], CUSTOM_FOOT.id);
    assert_eq!(explain["cuda_artifact"], "cuda-c-tmerc-general-fp64-v1");
    assert_eq!(explain["target_coordinate_kind"], "projected-linear");
    assert_eq!(explain["target_x_unit_to_metre"], 0.3048);
    assert_eq!(explain["target_y_unit_to_metre"], 0.3048);
    let (x, y, status, validity) = forward.transform_slices(&[93.25], &[10.25], None).unwrap();
    assert_eq!(status, [crate::RowStatus::Ok]);
    assert_eq!(validity, [true]);
    assert!((x[0] - 1_000_000.0).abs() < 1e-8);
    assert!((y[0] - 1_000_000.0).abs() < 1e-8);

    let inverse = crate::Plan::from_crs(CUSTOM_FOOT_CRS, "EPSG:4326", None).unwrap();
    let (longitude, latitude, status, validity) = inverse.transform_slices(&x, &y, None).unwrap();
    assert_eq!(status, [crate::RowStatus::Ok]);
    assert_eq!(validity, [true]);
    assert!((longitude[0] - 93.25).abs() < 1e-11);
    assert!((latitude[0] - 10.25).abs() < 1e-11);
}

#[test]
fn rejects_missing_or_wrong_linear_unit_context() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let (source, target) = identities(EPSG_8035, Direction::Forward, budget);
    let mut stages = context(EPSG_8035, false);
    let projection = stages[1].clone();
    stages.pop();
    assert!(lower_stage(
        &projection,
        Direction::Forward,
        &source,
        &target,
        &stages,
        budget
    )
    .is_err());

    let mut stages = context(EPSG_8035, false);
    stages[2].definition = "proj=unitconvert xy_in=m xy_out=ft".into();
    assert!(lower_stage(
        &projection,
        Direction::Forward,
        &source,
        &target,
        &stages,
        budget
    )
    .is_err());
}

#[test]
fn exact_geographic_and_native_unit_edges_are_inclusive() {
    let forward = lower(EPSG_7777, Direction::Forward);
    assert!(host_input_contains(&forward, 92.15, 6.7));
    assert!(host_input_contains(&forward, 94.33, 13.73));
    assert!(!host_input_contains(&forward, adjacent_down(92.15), 6.7));
    assert!(!host_input_contains(&forward, adjacent_up(94.33), 13.73));

    let inverse = lower(EPSG_8035, Direction::Inverse);
    let x0 = EPSG_8035.inverse_x_bounds.0;
    let x1 = EPSG_8035.inverse_x_bounds.1;
    let y0 = EPSG_8035.inverse_y_bounds.0;
    let y1 = EPSG_8035.inverse_y_bounds.1;
    assert!(host_input_contains(&inverse, x0, y0));
    assert!(host_input_contains(&inverse, x1, y1));
    assert!(!host_input_contains(&inverse, adjacent_down(x0), y0));
    assert!(!host_input_contains(&inverse, adjacent_up(x1), y1));
}

/// `approx` follows PROJ's `pj_param` boolean and wins over `algo` and the
/// context default (`param.cpp` and `tmerc.cpp` of PROJ 9.8.1).
#[test]
fn approx_reads_as_a_proj_boolean_before_algo_and_the_context_default() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    use TransverseMercatorAlgorithm::{EvendenSnyder, PoderEngsager};
    use TransverseMercatorOrigin::{ContextDefault, Stage};
    let select = |parameters: &str| {
        TransverseMercatorSelection::of_stage(
            &stage(
                2,
                &format!("proj=utm zone=31 ellps=WGS84 {parameters}"),
                "utm",
                false,
            ),
            PoderEngsager,
            budget,
        )
    };
    for (parameters, effective, origin) in [
        ("", PoderEngsager, ContextDefault),
        ("approx", EvendenSnyder, Stage),
        ("approx=", EvendenSnyder, Stage),
        ("approx=true", EvendenSnyder, Stage),
        ("approx=T", EvendenSnyder, Stage),
        ("approx=t", EvendenSnyder, Stage),
        ("approx=true algo=poder_engsager", EvendenSnyder, Stage),
        ("algo=poder_engsager approx", EvendenSnyder, Stage),
        ("approx=false", PoderEngsager, ContextDefault),
        ("approx=F", PoderEngsager, ContextDefault),
        ("approx=false algo=evenden_snyder", EvendenSnyder, Stage),
        ("approx=f algo=poder_engsager", PoderEngsager, Stage),
    ] {
        let selection = select(parameters).unwrap();
        assert_eq!(
            (selection.effective, selection.origin),
            (effective, origin),
            "{parameters:?}"
        );
    }
    for parameters in ["approx=yes", "approx=1", "approx=0", "approx=x"] {
        match select(parameters) {
            Err(Error::Unsupported(message)) => {
                assert!(message.starts_with("missing capability: "), "{message}");
                assert!(message.contains("approx"), "{message}");
            }
            other => panic!("{parameters:?}: expected unsupported, got {other:?}"),
        }
    }
}

#[test]
fn grs80_utm_registry_states_the_lowered_cuda_northing_bound() {
    let limits = crate::registry::profile(GRS80_UTM_PROFILE_ID)
        .and_then(|profile| profile.implementation_limits.as_ref())
        .expect("GRS80 UTM implementation limits");
    let bound = [
        -GRS80_UTM_MAXIMUM_FORWARD_NORTHING_METRES,
        GRS80_UTM_MAXIMUM_FORWARD_NORTHING_METRES,
    ];
    assert_eq!(
        limits
            .forward
            .as_ref()
            .and_then(|forward| forward.northing_metres),
        Some(bound)
    );
    assert!(limits.inverse.is_none());
    for direction in [Direction::Forward, Direction::Inverse] {
        let budget = &Preparation::new(None, 0).unwrap();
        let profile = lower_grs80_utm(55, true, direction, budget).unwrap();
        assert_eq!(
            profile.domain["forward_northing_metres"],
            serde_json::json!(bound)
        );
    }
}
