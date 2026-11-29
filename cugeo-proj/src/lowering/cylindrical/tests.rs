// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::generated::cuda_argument_layouts::slot;

const EQC_CRS: &str = "+proj=eqc +lat_ts=30 +lat_0=0 +lon_0=15 +x_0=200000 +y_0=-100000 +datum=WGS84 +units=m +type=crs";

fn stage(projection: &str, definition: &str, inverse: bool) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 1,
        inverse,
        projection: projection.to_string(),
        definition: definition.to_string(),
    }
}

#[test]
fn lowers_exact_mercator_b_both_directions() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let definition = "proj=merc lat_ts=-41 lon_0=100 x_0=0 y_0=0 ellps=WGS84";
    for (inverse, direction) in [(false, Direction::Forward), (true, Direction::Inverse)] {
        let definition = if inverse {
            format!("inv {definition}")
        } else {
            definition.to_string()
        };
        let profile = lower_stage(&stage("merc", &definition, inverse), direction, budget)
            .unwrap()
            .unwrap();
        assert_eq!(profile.profile_id, MERCATOR_B_PROFILE_ID);
        assert_eq!(
            profile.cuda.as_ref().unwrap().variant,
            CylindricalProfile::MercatorVariantB as u32
        );
        assert_eq!(profile.base_geographic_crs, "EPSG:4326");
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::CENTRAL_MERIDIAN_RADIANS],
            MERCATOR_B_LON_0.to_radians()
        );
        assert!(profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::SCALE_FACTOR] > 0.0);
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::INVERSE_SCALE_FACTOR],
            1.0 / profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::SCALE_FACTOR]
        );
    }
}

#[test]
fn lowers_exact_nonzero_eqc_both_directions() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let definition = "proj=eqc lat_ts=30 lat_0=0 lon_0=15 x_0=200000 y_0=-100000 ellps=WGS84";
    for (inverse, direction) in [(false, Direction::Forward), (true, Direction::Inverse)] {
        let definition = if inverse {
            format!("inv {definition}")
        } else {
            definition.to_string()
        };
        let profile = lower_stage(&stage("eqc", &definition, inverse), direction, budget)
            .unwrap()
            .unwrap();
        assert_eq!(profile.profile_id, EQC_PROFILE_ID);
        assert_eq!(
            profile.cuda.as_ref().unwrap().variant,
            CylindricalProfile::Generic as u32
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::FALSE_EASTING_METRES],
            EQC_X_0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::FALSE_NORTHING_METRES],
            EQC_Y_0
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::COSINE_STANDARD_PARALLEL],
            EQC_LAT_TS.to_radians().cos()
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::ECCENTRICITY],
            (WGS84_F * (2.0 - WGS84_F)).sqrt()
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::INVERSE_SCALE_FACTOR],
            1.0 / profile.cuda.as_ref().unwrap().parameters[slot::cylindrical::SCALE_FACTOR]
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::cylindrical::INVERSE_EASTING_MIN_METRES],
            EQC_INVERSE_X_MIN
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::cylindrical::INVERSE_EASTING_MAX_METRES],
            EQC_INVERSE_X_MAX
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::cylindrical::INVERSE_NORTHING_MIN_METRES],
            -10_101_965.729_312_722
        );
        assert_eq!(
            profile.cuda.as_ref().unwrap().parameters
                [slot::cylindrical::INVERSE_NORTHING_MAX_METRES],
            9_901_965.729_312_722
        );
    }
}

#[test]
fn rejects_nearby_uncatalogued_cylindrical_setups() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let mercator_a = stage(
        "merc",
        "proj=merc lon_0=0 k=1 x_0=0 y_0=0 ellps=WGS84",
        false,
    );
    assert!(lower_stage(&mercator_a, Direction::Forward, budget).is_err());

    let nearby_eqc = stage(
        "eqc",
        "proj=eqc lat_ts=31 lat_0=0 lon_0=15 x_0=200000 y_0=-100000 ellps=WGS84",
        false,
    );
    assert!(lower_stage(&nearby_eqc, Direction::Forward, budget).is_err());
}

#[test]
fn public_plans_preserve_exact_profile_identity_and_selected_stage() {
    for (source, target, profile_id, method) in [
        (
            "EPSG:4326",
            "EPSG:3994",
            MERCATOR_B_PROFILE_ID,
            Method::Mercator,
        ),
        (
            "EPSG:4326",
            EQC_CRS,
            EQC_PROFILE_ID,
            Method::EquidistantCylindrical,
        ),
    ] {
        for (from, to, direction) in [
            (source, target, Direction::Forward),
            (target, source, Direction::Inverse),
        ] {
            let result = crate::Plan::from_crs(from, to, None);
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
            let plan = result.unwrap();
            assert_eq!(plan.method(), method);
            assert_eq!(plan.direction(), direction);
            assert_eq!(plan.explain().method_profile, profile_id);
            assert_eq!(plan.cuda_stage_count(), 1);
            assert_eq!(plan.explain().selected_operation_stages.len(), 2);

            let (input_x, input_y, expected_x, expected_y) = match (method, direction) {
                (Method::Mercator, Direction::Forward) => (100.0, 0.0, 0.0, 0.0),
                (Method::Mercator, Direction::Inverse) => (0.0, 0.0, 100.0, 0.0),
                (Method::EquidistantCylindrical, Direction::Forward) => {
                    (15.0, 0.0, EQC_X_0, EQC_Y_0)
                }
                (Method::EquidistantCylindrical, Direction::Inverse) => {
                    (EQC_X_0, EQC_Y_0, 15.0, 0.0)
                }
                _ => unreachable!(),
            };
            let (x, y, status, validity) =
                plan.transform_slices(&[input_x], &[input_y], None).unwrap();
            assert_eq!(status, vec![crate::RowStatus::Ok]);
            assert_eq!(validity, vec![true]);
            assert!((x[0] - expected_x).abs() <= 1.0e-9);
            assert!((y[0] - expected_y).abs() <= 1.0e-9);
        }
    }
}
