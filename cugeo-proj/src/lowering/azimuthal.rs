// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering of the spherical azimuthal projections: orthographic, gnomonic
//! and azimuthal equidistant.

use super::stage_parameters::StageParameters;
use super::world::{
    full_domain, number, parse_parameters, profile, require_keys, require_sphere, require_zero,
    unsupported_setup, validate_direction, FULL_LATITUDE_MAX, FULL_LATITUDE_MIN,
    FULL_LONGITUDE_MAX, FULL_LONGITUDE_MIN,
};
use crate::cuda_arguments::{AzimuthalParameters, AzimuthalProfile};
use crate::lowering::ProjectionProfile;
use crate::operation::Method;
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::Result;

// Qualified spherical-azimuthal conditioning. These values are part of the
// CUDA layout-v2 ABI and must remain synchronized with azimuthal.cu.
const ORTHOGRAPHIC_FORWARD_MIN_COS_C: f64 = -1.0e-10;
const ORTHOGRAPHIC_INVERSE_MIN_COS_PHI_SQUARED: f64 = 3.046_171_104_809_260_7e-6;
const ORTHOGRAPHIC_INVERSE_MAX_RHO: f64 = 0.999_999_75;
const GNOMONIC_FORWARD_MIN_COS_C: f64 = 0.099_833_416_646_828_15; // sin(0.1 radians)
const GNOMONIC_INVERSE_MIN_COS_PHI_SQUARED: f64 = 6.853_876_286_603_653e-6;
const GNOMONIC_INVERSE_MAX_RHO: f64 = 9.966_644_423_259_238; // cot(0.1 radians)
const AEQD_FORWARD_MIN_COS_C: f64 = -0.996_801_706_302_619_4; // -cos(0.08 radians)
const AEQD_INVERSE_MIN_COS_PHI_SQUARED: f64 = 9.869_571_931_435_075e-6;
const AEQD_INVERSE_MAX_RHO: f64 = 3.061_592_653_589_793; // pi - 0.08 radians

/// Lower one normalized PROJ `ortho`, `gnom` or `aeqd` stage to its
/// catalogued authalic-sphere profile. Other projection names return `None`.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    let method = match stage.projection.as_str() {
        "ortho" => Method::Orthographic,
        "gnom" => Method::Gnomonic,
        "aeqd" => Method::AzimuthalEquidistant,
        _ => return Ok(None),
    };

    validate_direction(stage, direction, budget)?;
    let parameters = parse_parameters(stage, budget)?;
    lower_azimuthal(stage, &parameters, method, direction, budget).map(Some)
}

fn lower_azimuthal(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    method: Method,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    require_keys(
        stage,
        parameters,
        &["proj", "lat_0", "lon_0", "x_0", "y_0", "R"],
        budget,
    )?;
    let radius = require_sphere(stage, parameters, budget)?;
    require_zero(stage, parameters, "x_0", budget)?;
    require_zero(stage, parameters, "y_0", budget)?;

    let lat0 = number(stage, parameters, "lat_0", budget)?;
    let lon0 = number(stage, parameters, "lon_0", budget)?;
    let (sin_phi0, cos_phi0, mode) = match (lat0, lon0) {
        (0.0, 0.0) => (0.0, 1.0, "equatorial"),
        (25.0, -90.0) => {
            let (sin_phi0, cos_phi0) = 25.0_f64.to_radians().sin_cos();
            (sin_phi0, cos_phi0, "oblique")
        }
        (90.0, 0.0) => (1.0, 0.0, "north-polar"),
        (-90.0, 0.0) => (-1.0, 0.0, "south-polar"),
        _ => {
            return Err(unsupported_setup(
                stage,
                "supported spherical azimuthal origins are (lat_0,lon_0)=(0,0), (25,-90), (90,0), and (-90,0)",
             budget));
        }
    };

    let (forward_min_cos_c, inverse_min_cos_phi_squared, inverse_max_rho, predicate) = match method
    {
        Method::Orthographic => (
            ORTHOGRAPHIC_FORWARD_MIN_COS_C,
            ORTHOGRAPHIC_INVERSE_MIN_COS_PHI_SQUARED,
            ORTHOGRAPHIC_INVERSE_MAX_RHO,
            "cos(c)>=-1e-10; inverse rho<=0.99999975*R; inverse |cos(phi)|>=sin(0.1deg)",
        ),
        Method::Gnomonic => (
            GNOMONIC_FORWARD_MIN_COS_C,
            GNOMONIC_INVERSE_MIN_COS_PHI_SQUARED,
            GNOMONIC_INVERSE_MAX_RHO,
            "cos(c)>=sin(0.1rad); inverse rho<=cot(0.1rad)*R; inverse |cos(phi)|>=sin(0.15deg)",
        ),
        Method::AzimuthalEquidistant => (
            AEQD_FORWARD_MIN_COS_C,
            AEQD_INVERSE_MIN_COS_PHI_SQUARED,
            AEQD_INVERSE_MAX_RHO,
            "cos(c)>=-cos(0.08rad); inverse rho<=(pi-0.08rad)*R; inverse |cos(phi)|>=sin(0.18deg)",
        ),
        _ => unreachable!("azimuthal lowering received another method"),
    };
    let inverse_limit = radius * inverse_max_rho;
    let cuda = AzimuthalParameters {
        method,
        profile: match (method, mode) {
            (Method::AzimuthalEquidistant, "equatorial") => AzimuthalProfile::AeqdEquatorial,
            (Method::AzimuthalEquidistant, "oblique") => AzimuthalProfile::AeqdOblique,
            (Method::AzimuthalEquidistant, "north-polar") => AzimuthalProfile::AeqdNorthPolar,
            (Method::AzimuthalEquidistant, "south-polar") => AzimuthalProfile::AeqdSouthPolar,
            _ => AzimuthalProfile::Generic,
        },
        radius_metres: radius,
        sine_origin_latitude: sin_phi0,
        cosine_origin_latitude: cos_phi0,
        central_meridian_radians: lon0.to_radians(),
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        domain: full_domain(
            (-inverse_limit, inverse_limit),
            (-inverse_limit, inverse_limit),
        ),
        eccentricity_squared: 0.0,
        inverse_radius: 1.0 / radius,
        forward_minimum_cosine_c: forward_min_cos_c,
        inverse_minimum_cosine_latitude_squared: inverse_min_cos_phi_squared,
        inverse_maximum_normalized_radius: inverse_max_rho,
    }
    .pack(direction)?;
    let family = match method {
        Method::Orthographic => "ortho",
        Method::Gnomonic => "gnom",
        Method::AzimuthalEquidistant => "aeqd",
        _ => unreachable!(),
    };
    let profile_id = budget.format(format_args!("custom-{family}-{mode}-authalic-sphere"))?;
    profile(
        &profile_id,
        method,
        direction,
        cuda,
        budget.object([
            (
                "longitude_degrees",
                budget.array([
                    budget.value(&(FULL_LONGITUDE_MIN))?,
                    budget.value(&(FULL_LONGITUDE_MAX))?,
                ])?,
            ),
            (
                "latitude_degrees",
                budget.array([
                    budget.value(&(FULL_LATITUDE_MIN))?,
                    budget.value(&(FULL_LATITUDE_MAX))?,
                ])?,
            ),
            ("latitude_of_origin_degrees", budget.value(&(lat0))?),
            ("longitude_of_origin_degrees", budget.value(&(lon0))?),
            ("sphere_radius_metres", budget.value(&(radius))?),
            ("method_predicate", budget.value(&(predicate))?),
            ("forward_min_cos_c", budget.value(&(forward_min_cos_c))?),
            (
                "inverse_min_cos_phi_squared",
                budget.value(&(inverse_min_cos_phi_squared))?,
            ),
            (
                "inverse_max_normalized_rho",
                budget.value(&(inverse_max_rho))?,
            ),
            (
                "inverse_center_tolerance_normalized",
                budget.value(&(1.0e-14))?,
            ),
            (
                "inverse_easting_metres",
                budget.array([
                    budget.value(&(-inverse_limit))?,
                    budget.value(&(inverse_limit))?,
                ])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([
                    budget.value(&(-inverse_limit))?,
                    budget.value(&(inverse_limit))?,
                ])?,
            ),
        ])?,
        budget,
    )
}

#[cfg(test)]
mod tests;
