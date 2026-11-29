// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::generated::cuda_argument_layouts::variant;

fn stage(projection: &str, definition: &str, inverse: bool) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 1,
        inverse,
        projection: projection.to_string(),
        definition: definition.to_string(),
    }
}

#[test]
fn lowers_all_equal_earth_central_meridians() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    for (lon0, profile_id) in [
        ("0", "epsg-8857-equal-earth-greenwich"),
        ("-90", "epsg-8858-equal-earth-americas"),
        ("150", "epsg-8859-equal-earth-asia-pacific"),
    ] {
        let definition = format!("proj=eqearth lon_0={lon0} x_0=0 y_0=0 ellps=WGS84");
        let lowered = lower_stage(
            &stage("eqearth", &definition, false),
            Direction::Forward,
            budget,
        )
        .unwrap()
        .unwrap();
        assert_eq!(lowered.method, Method::EqualEarth);
        assert_eq!(lowered.profile_id, profile_id);
        assert!(lowered.cuda.as_ref().unwrap().parameters[slot::world::AUTHALIC_Q_AT_POLE] > 0.0);
        assert!(
            lowered.cuda.as_ref().unwrap().parameters[slot::world::AUTHALIC_RADIUS_RATIO] > 0.0
        );
    }
}

#[test]
fn lowers_each_catalogued_spherical_world_profile() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    for (projection, method, profile_id) in [
        ("moll", Method::Mollweide, "custom-moll-authalic-sphere"),
        ("eck4", Method::EckertIv, "custom-eck4-authalic-sphere"),
        ("eck6", Method::EckertVi, "custom-eck6-authalic-sphere"),
        ("robin", Method::Robinson, "custom-robin-authalic-sphere"),
        (
            "natearth",
            Method::NaturalEarth,
            "custom-natearth-authalic-sphere",
        ),
    ] {
        let definition = format!("proj={projection} lon_0=0 x_0=0 y_0=0 R=6371007.18091847");
        let lower = if projection == "robin" {
            super::super::sinu_robin::lower_stage
        } else {
            lower_stage
        };
        let lowered = lower(
            &stage(projection, &definition, false),
            Direction::Forward,
            budget,
        )
        .unwrap()
        .unwrap();
        assert_eq!(lowered.method, method);
        assert_eq!(lowered.profile_id, profile_id);
        assert_eq!(
            lowered.cuda.as_ref().unwrap().variant,
            if method == Method::Mollweide {
                variant::mollweide_profile::REGISTERED_AUTHALIC_SPHERE
            } else {
                variant::mollweide_profile::GENERIC
            }
        );
    }
}

#[test]
fn returns_none_for_a_projection_outside_the_world_family() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage("utm", "proj=utm zone=31 ellps=WGS84", false);
    assert!(lower_stage(&selected, Direction::Forward, budget)
        .unwrap()
        .is_none());
}

#[test]
fn catalogued_crs_text_survives_proj_normalization_in_both_directions() {
    let radius = "6371007.180918474";
    let mut profiles = Vec::new();
    for projection in ["ortho", "gnom", "aeqd"] {
        for (lat0, lon0, mode) in [
            (0, 0, "equatorial"),
            (25, -90, "oblique"),
            (90, 0, "north-polar"),
            (-90, 0, "south-polar"),
        ] {
            profiles.push((
                format!(
                    "+proj={projection} +lat_0={lat0} +lon_0={lon0} +x_0=0 +y_0=0 +R={radius} +units=m +type=crs"
                ),
                match projection {
                    "ortho" => Method::Orthographic,
                    "gnom" => Method::Gnomonic,
                    "aeqd" => Method::AzimuthalEquidistant,
                    _ => unreachable!(),
                },
                format!("custom-{projection}-{mode}-authalic-sphere"),
            ));
        }
    }
    profiles.extend([
        (
            "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs".to_string(),
            Method::Sinusoidal,
            "custom-sinusoidal-wgs84".to_string(),
        ),
        (
            format!("+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R={radius} +units=m +type=crs"),
            Method::Sinusoidal,
            "custom-sinusoidal-authalic-sphere".to_string(),
        ),
        (
            "EPSG:8857".to_string(),
            Method::EqualEarth,
            "epsg-8857-equal-earth-greenwich".to_string(),
        ),
        (
            "EPSG:8858".to_string(),
            Method::EqualEarth,
            "epsg-8858-equal-earth-americas".to_string(),
        ),
        (
            "EPSG:8859".to_string(),
            Method::EqualEarth,
            "epsg-8859-equal-earth-asia-pacific".to_string(),
        ),
    ]);
    for (projection, method, profile_id) in [
        ("moll", Method::Mollweide, "custom-moll-authalic-sphere"),
        ("eck4", Method::EckertIv, "custom-eck4-authalic-sphere"),
        ("eck6", Method::EckertVi, "custom-eck6-authalic-sphere"),
        ("robin", Method::Robinson, "custom-robin-authalic-sphere"),
        (
            "natearth",
            Method::NaturalEarth,
            "custom-natearth-authalic-sphere",
        ),
    ] {
        profiles.push((
            format!("+proj={projection} +lon_0=0 +x_0=0 +y_0=0 +R={radius} +units=m +type=crs"),
            method,
            profile_id.to_string(),
        ));
    }

    for (projected, method, profile_id) in profiles {
        let geographic = if projected.contains("+R=") {
            format!("+proj=longlat +R={radius} +type=crs")
        } else {
            "EPSG:4326".to_string()
        };
        let forward_result = crate::Plan::from_crs(&geographic, &projected, None);
        if !crate::registry::profile(&profile_id)
            .expect("catalogued lowering profile is registered")
            .is_native_executable()
        {
            let error = match forward_result {
                Err(error) => error,
                Ok(_) => panic!("planned profile unexpectedly produced a native plan"),
            };
            assert!(error.to_string().contains("not executable"));
            continue;
        }
        let forward = forward_result.unwrap();
        assert_eq!(forward.method(), method, "forward {projected}");
        assert_eq!(forward.explain().method_profile, profile_id);
        assert_eq!(forward.direction(), Direction::Forward);
        assert_eq!(forward.cuda_stage_count(), 1);

        let inverse = crate::Plan::from_crs(&projected, &geographic, None).unwrap();
        assert_eq!(inverse.method(), method, "inverse {projected}");
        assert_eq!(inverse.explain().method_profile, profile_id);
        assert_eq!(inverse.direction(), Direction::Inverse);
        assert_eq!(inverse.cuda_stage_count(), 1);
    }
}
