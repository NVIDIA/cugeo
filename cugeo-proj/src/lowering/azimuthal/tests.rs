// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::super::world::AUTHALIC_SPHERE_RADIUS;
use super::*;
use crate::generated::cuda_argument_layouts::{slot, variant};

fn stage(projection: &str, definition: &str, inverse: bool) -> SelectedOperationStage {
    SelectedOperationStage {
        index: 1,
        inverse,
        projection: projection.to_string(),
        definition: definition.to_string(),
    }
}

#[test]
fn lowers_all_spherical_azimuthal_origin_modes() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    for projection in ["ortho", "gnom", "aeqd"] {
        let expected_conditioning = match projection {
            "ortho" => (
                ORTHOGRAPHIC_FORWARD_MIN_COS_C,
                ORTHOGRAPHIC_INVERSE_MIN_COS_PHI_SQUARED,
                ORTHOGRAPHIC_INVERSE_MAX_RHO,
            ),
            "gnom" => (
                GNOMONIC_FORWARD_MIN_COS_C,
                GNOMONIC_INVERSE_MIN_COS_PHI_SQUARED,
                GNOMONIC_INVERSE_MAX_RHO,
            ),
            "aeqd" => (
                AEQD_FORWARD_MIN_COS_C,
                AEQD_INVERSE_MIN_COS_PHI_SQUARED,
                AEQD_INVERSE_MAX_RHO,
            ),
            _ => unreachable!(),
        };
        for (lat0, lon0, mode) in [
            ("0", "0", "equatorial"),
            ("25", "-90", "oblique"),
            ("90", "0", "north-polar"),
            ("-90", "0", "south-polar"),
        ] {
            for (direction, inverse) in [(Direction::Forward, false), (Direction::Inverse, true)] {
                let inverse_token = if inverse { "inv " } else { "" };
                let definition = format!(
                    "{inverse_token}proj={projection} lat_0={lat0} lon_0={lon0} x_0=0 y_0=0 R=6371007.18091847"
                );
                let lowered =
                    lower_stage(&stage(projection, &definition, inverse), direction, budget)
                        .unwrap()
                        .unwrap();
                let radius = AUTHALIC_SPHERE_RADIUS;
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters[slot::azimuthal::RADIUS_METRES],
                    radius
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::ECCENTRICITY_SQUARED],
                    0.0
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters[slot::azimuthal::INVERSE_RADIUS],
                    1.0 / radius
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::FORWARD_MINIMUM_COSINE_C],
                    expected_conditioning.0
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::INVERSE_MINIMUM_COSINE_LATITUDE_SQUARED],
                    expected_conditioning.1
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::INVERSE_MAXIMUM_NORMALIZED_RADIUS],
                    expected_conditioning.2
                );
                let inverse_limit = radius * expected_conditioning.2;
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::INVERSE_X_MIN_METRES],
                    -inverse_limit
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::INVERSE_X_MAX_METRES],
                    inverse_limit
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::INVERSE_Y_MIN_METRES],
                    -inverse_limit
                );
                assert_eq!(
                    lowered.cuda.as_ref().unwrap().parameters
                        [slot::azimuthal::INVERSE_Y_MAX_METRES],
                    inverse_limit
                );
                // The prepared rectangle is closed at the exact qualified
                // radius; its immediately adjacent outer double is beyond it.
                let adjacent_outside = f64::from_bits(inverse_limit.to_bits() + 1);
                assert!(
                    adjacent_outside
                        > lowered.cuda.as_ref().unwrap().parameters
                            [slot::azimuthal::INVERSE_X_MAX_METRES]
                );
                assert_eq!(
                    lowered.profile_id,
                    format!("custom-{projection}-{mode}-authalic-sphere")
                );
                let expected_variant = match (projection, mode) {
                    ("aeqd", "equatorial") => {
                        variant::azimuthal_equidistant_profile::EQUATORIAL_AUTHALIC_SPHERE
                    }
                    ("aeqd", "oblique") => {
                        variant::azimuthal_equidistant_profile::OBLIQUE_AUTHALIC_SPHERE
                    }
                    ("aeqd", "north-polar") => {
                        variant::azimuthal_equidistant_profile::NORTH_POLAR_AUTHALIC_SPHERE
                    }
                    ("aeqd", "south-polar") => {
                        variant::azimuthal_equidistant_profile::SOUTH_POLAR_AUTHALIC_SPHERE
                    }
                    _ => variant::azimuthal_equidistant_profile::GENERIC,
                };
                assert_eq!(lowered.cuda.as_ref().unwrap().variant, expected_variant);
            }
        }
    }
}

#[test]
fn rejects_uncatalogued_azimuthal_ellipsoid() {
    let budget = &crate::proj::crs::preparation::Preparation::new(None, 0).unwrap();

    let selected = stage(
        "ortho",
        "proj=ortho lat_0=0 lon_0=0 x_0=0 y_0=0 ellps=WGS84",
        false,
    );
    assert!(lower_stage(&selected, Direction::Forward, budget).is_err());
}
