// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_geocentric_operation(operation: &GeocentricOperation) -> Result<(), String> {
    if operation.name != "WGS 84 geographic/geocentric conversion" || operation.profiles.len() != 4
    {
        return Err(
            "coordinate operation geocentric-conversion must contain its exact WGS 84 3D, geographic height-zero, Web Mercator height-zero, and UTM 31N height-zero profiles"
                .into(),
        );
    }
    validate_selection_contract("geocentric-conversion", &operation.selection)?;
    let expected_status = if operation
        .profiles
        .iter()
        .all(|profile| profile.status == CoordinateStatus::Qualified)
    {
        CoordinateStatus::Qualified
    } else {
        CoordinateStatus::Implemented
    };
    if operation.status != expected_status {
        return Err("geocentric-conversion family has inconsistent status".into());
    }
    let expected_forward = GeographicInputBounds {
        longitude_degrees: vec![[-180.0, 180.0]],
        latitude_degrees: [-90.0, 90.0],
        height_metres: [-200000.0, 200000.0],
        epoch_decimal_years: None,
    };
    let expected_inverse = Some(GeocentricInputBounds {
        x_metres: [-6578137.0, 6578137.0],
        y_metres: [-6578137.0, 6578137.0],
        z_metres: [-6556752.314245179, 6556752.314245179],
        radius_metres: [6156752.314245179, 6578137.0],
        recovered_height_metres: [-200000.0, 200000.0],
    });
    for profile in &operation.profiles {
        validate_coordinate_common(
            &profile.id,
            profile.status,
            &profile.row_statuses,
            &profile.numerical_budget,
            &profile.fallback,
            &profile.implementation,
        )?;
        let common_invalid = profile.scope != CoordinateScope::Supported
            || profile.target != "EPSG:4978"
            || profile.axis_semantics.forward_output
                != [
                    "geocentric X metres",
                    "geocentric Y metres",
                    "geocentric Z metres",
                ]
            || profile.ellipsoid.name != "WGS 84"
            || profile.ellipsoid.semi_major_metres != 6378137.0
            || profile.ellipsoid.inverse_flattening != 298.257223563
            || profile.implementation_limits.bounds.endpoints != "inclusive"
            || profile.storage_dtype != "float64"
            || profile.calculation_precision != "float64"
            || profile.implementation.id != "cuda-c-geocentric-fp64-v1"
            || profile.implementation.artifact_manifest
                != "artifacts/cuda/geocentric_manifest.json"
            || profile.qualification_cases.is_empty();
        let profile_invalid = match profile.id.as_str() {
            "epsg-4979-to-epsg-4978" => {
                profile.source != "EPSG:4979"
                    || profile.method != "EPSG:9602"
                    || profile.operation
                        != "Conversion from WGS 84 (geog3D) to WGS 84 (geocentric)"
                    || profile.dimensions != [3]
                    || profile.directions
                        != [CoordinateDirection::Forward, CoordinateDirection::Inverse]
                    || profile.axis_semantics.forward_input
                        != [
                            "longitude degrees",
                            "latitude degrees",
                            "ellipsoidal height metres",
                        ]
                    || profile.pipelines.forward
                        != "proj=pipeline step proj=unitconvert xy_in=deg z_in=m xy_out=rad z_out=m step proj=cart ellps=WGS84"
                    || profile.pipelines.inverse.as_deref()
                        != Some("proj=pipeline step inv proj=cart ellps=WGS84 step proj=unitconvert xy_in=rad z_in=m xy_out=deg z_out=m")
                    || profile.implementation_limits.bounds.forward_input
                        != GeocentricForwardInputBounds::Geographic(expected_forward.clone())
                    || profile.implementation_limits.bounds.inverse_input != expected_inverse
                    || !profile.implementation.components.is_empty()
            }
            "epsg-4326-height-zero-to-epsg-4978" => {
                profile.source != "EPSG:4326 plus explicit ellipsoidal height 0 metres"
                    || profile.method != "EPSG:9602"
                    || profile.operation
                        != "Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)"
                    || profile.dimensions != [2]
                    || profile.directions != [CoordinateDirection::Forward]
                    || profile.axis_semantics.forward_input
                        != ["longitude degrees", "latitude degrees"]
                    || profile.pipelines.forward
                        != "proj=pipeline step proj=unitconvert xy_in=deg xy_out=rad step proj=cart ellps=WGS84"
                    || profile.pipelines.inverse.is_some()
                    || profile.implementation_limits.bounds.forward_input
                        != GeocentricForwardInputBounds::Geographic(GeographicInputBounds {
                            longitude_degrees: vec![[-180.0, 180.0]],
                            latitude_degrees: [-90.0, 90.0],
                            height_metres: [0.0, 0.0],
                            epoch_decimal_years: None,
                        })
                    || profile.implementation_limits.bounds.inverse_input.is_some()
                    || !profile.implementation.components.is_empty()
            }
            "epsg-3857-height-zero-to-epsg-4978" => {
                profile.source != "EPSG:3857 plus explicit ellipsoidal height 0 metres"
                    || profile.method != "INVERSE(EPSG):1024 + EPSG:9602"
                    || profile.operation
                        != "Inverse of Popular Visualisation Pseudo-Mercator + Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)"
                    || profile.dimensions != [2]
                    || profile.directions != [CoordinateDirection::Forward]
                    || profile.axis_semantics.forward_input
                        != ["easting metres", "northing metres"]
                    || profile.pipelines.forward
                        != "proj=pipeline step inv proj=webmerc lat_0=0 lon_0=0 x_0=0 y_0=0 ellps=WGS84 step proj=cart ellps=WGS84"
                    || profile.pipelines.inverse.is_some()
                    || profile.implementation_limits.bounds.forward_input
                        != GeocentricForwardInputBounds::Projected(GeocentricProjectedBounds {
                            x_metres: Some([-20037508.342789244, 20037508.342789244]),
                            y_metres: Some([-20037508.342789248, 20037508.342789248]),
                            height_metres: [0.0, 0.0],
                            recovered_longitude_degrees: None,
                            recovered_latitude_degrees: None,
                        })
                    || profile.implementation_limits.bounds.inverse_input.is_some()
                    || profile.implementation.components
                        != [
                            "cuda-c-cylindrical-fp64-v1",
                            "cuda-c-geocentric-fp64-v1",
                        ]
            }
            "epsg-32631-height-zero-to-epsg-4978" => {
                profile.source != "EPSG:32631 plus explicit ellipsoidal height 0 metres"
                    || profile.method != "INVERSE(EPSG):9807 + EPSG:9602"
                    || profile.operation
                        != "Inverse of UTM zone 31N + Conversion from WGS 84 (geog2D) to WGS 84 (geocentric)"
                    || profile.dimensions != [2]
                    || profile.directions != [CoordinateDirection::Forward]
                    || profile.axis_semantics.forward_input
                        != ["easting metres", "northing metres"]
                    || profile.pipelines.forward
                        != "proj=pipeline step inv proj=utm zone=31 ellps=WGS84 step proj=cart ellps=WGS84"
                    || profile.pipelines.inverse.is_some()
                    || profile.implementation_limits.bounds.forward_input
                        != GeocentricForwardInputBounds::Projected(GeocentricProjectedBounds {
                            x_metres: None,
                            y_metres: None,
                            height_metres: [0.0, 0.0],
                            recovered_longitude_degrees: None,
                            recovered_latitude_degrees: None,
                        })
                    || profile.implementation_limits.bounds.inverse_input.is_some()
                    || profile.implementation.components
                        != [
                            "cuda-c-poder-engsager6-v2",
                            "cuda-c-geocentric-fp64-v1",
                        ]
            }
            _ => true,
        };
        if common_invalid || profile_invalid {
            return Err("geocentric profile has an invalid exact execution contract".into());
        }
        match &profile.implementation_limits.bounds.forward_input {
            GeocentricForwardInputBounds::Geographic(domain) => {
                validate_geographic_domain(&profile.id, "forward input", domain)?;
            }
            GeocentricForwardInputBounds::Projected(domain) => {
                for (label, bounds) in [
                    ("forward x", domain.x_metres),
                    ("forward y", domain.y_metres),
                    ("forward height", Some(domain.height_metres)),
                ] {
                    if let Some(bounds) = bounds {
                        validate_bounds(&profile.id, label, bounds)?;
                    }
                }
                if domain.recovered_longitude_degrees.is_some()
                    != domain.recovered_latitude_degrees.is_some()
                {
                    return Err(format!(
                        "coordinate profile {} must define both recovered geographic guards",
                        profile.id
                    ));
                }
                if let Some(longitudes) = &domain.recovered_longitude_degrees {
                    if longitudes.is_empty() {
                        return Err(format!(
                            "coordinate profile {} has no recovered longitude intervals",
                            profile.id
                        ));
                    }
                    for bounds in longitudes {
                        validate_bounds(&profile.id, "recovered longitude", *bounds)?;
                        if bounds[0] < -360.0 || bounds[1] > 360.0 {
                            return Err(format!(
                                "coordinate profile {} has out-of-range recovered longitude bounds",
                                profile.id
                            ));
                        }
                    }
                    let latitude = domain
                        .recovered_latitude_degrees
                        .expect("paired recovered latitude guard");
                    validate_bounds(&profile.id, "recovered latitude", latitude)?;
                    if latitude[0] < -90.0 || latitude[1] > 90.0 {
                        return Err(format!(
                            "coordinate profile {} has out-of-range recovered latitude bounds",
                            profile.id
                        ));
                    }
                }
            }
        }
        if let Some(inverse) = &profile.implementation_limits.bounds.inverse_input {
            for (label, bounds) in [
                ("inverse x", inverse.x_metres),
                ("inverse y", inverse.y_metres),
                ("inverse z", inverse.z_metres),
                ("inverse radius", inverse.radius_metres),
                ("inverse recovered height", inverse.recovered_height_metres),
            ] {
                validate_bounds(&profile.id, label, bounds)?;
            }
        }
    }
    Ok(())
}
