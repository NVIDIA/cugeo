// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::world::AUTHALIC_SPHERE_RADIUS;
use super::*;
use crate::generated::cuda_argument_layouts::slot;

fn stage(projection: &str, definition: &str, inverse: bool) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 1,
        inverse,
        projection: projection.to_string(),
        definition: definition.to_string(),
    }
}

#[test]
fn lowers_spherical_and_wgs84_sinusoidal() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let sphere = stage(
        "sinu",
        "proj=sinu lon_0=0 x_0=0 y_0=0 R=6371007.18091847",
        false,
    );
    let sphere = lower_stage(&sphere, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(sphere.profile_id, "custom-sinusoidal-authalic-sphere");
    assert_eq!(
        sphere.cuda.as_ref().unwrap().parameters[slot::sinusoidal::SEMI_MAJOR_METRES],
        AUTHALIC_SPHERE_RADIUS
    );
    assert_eq!(
        sphere.base_geographic_crs,
        "+proj=longlat +R=6371007.180918474 +type=crs"
    );
    assert_eq!(
        &sphere.cuda.as_ref().unwrap().parameters[slot::sinusoidal::MERIDIONAL_COEFFICIENT_0
            ..=slot::sinusoidal::MERIDIONAL_COEFFICIENT_7],
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );

    let ellipsoid = stage("sinu", "proj=sinu lon_0=0 x_0=0 y_0=0 ellps=WGS84", false);
    let ellipsoid = lower_stage(&ellipsoid, Direction::Forward, budget)
        .unwrap()
        .unwrap();
    assert_eq!(ellipsoid.profile_id, "custom-sinusoidal-wgs84");
    assert!(
        ellipsoid.cuda.as_ref().unwrap().parameters[slot::sinusoidal::ECCENTRICITY_SQUARED] > 0.0
    );
    assert!(
        ellipsoid.cuda.as_ref().unwrap().parameters[slot::sinusoidal::MERIDIONAL_COEFFICIENT_0]
            < 1.0
    );
    assert_eq!(
        ellipsoid.cuda.as_ref().unwrap().parameters[slot::sinusoidal::NORMALIZED_MERIDIONAL_POLE],
        ellipsoid.cuda.as_ref().unwrap().parameters[slot::sinusoidal::MERIDIONAL_COEFFICIENT_0]
            * std::f64::consts::FRAC_PI_2
    );
}

#[test]
fn inverse_flag_must_match_direction() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "robin",
        "inv proj=robin lon_0=0 x_0=0 y_0=0 R=6371007.18091847",
        true,
    );
    assert!(lower_stage(&selected, Direction::Forward, budget).is_err());
    assert!(lower_stage(&selected, Direction::Inverse, budget)
        .unwrap()
        .is_some());
}
