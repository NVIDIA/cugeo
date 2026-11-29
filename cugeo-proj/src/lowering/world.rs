// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering of the spherical and WGS84 world projections: Equal Earth,
//! Mollweide, Eckert IV, Eckert VI and Natural Earth.
//!
//! The azimuthal, Sinusoidal and Robinson lowerings share this module's stage
//! parameters, catalogued sphere, domain and profile shape.

use super::stage_parameters::{Fault, InverseToken, StageParameters, Syntax};
use crate::cuda_arguments::{DomainBounds, WorldParameters, WorldProfile};
use crate::generated::cuda_argument_layouts::slot;
use crate::lowering::ProjectionProfile;
use crate::operation::{CudaPlanWire, Method};
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};

pub(super) const AUTHALIC_SPHERE_RADIUS: f64 = 6_371_007.180_918_474;
pub(super) const WGS84_A: f64 = 6_378_137.0;
pub(super) const WGS84_F: f64 = 1.0 / 298.257_223_563;
pub(super) const FULL_LONGITUDE_MIN: f64 = -180.0;
pub(super) const FULL_LONGITUDE_MAX: f64 = 180.0;
pub(super) const FULL_LATITUDE_MIN: f64 = -90.0;
pub(super) const FULL_LATITUDE_MAX: f64 = 90.0;

const EQUAL_EARTH_A1: f64 = 1.340_264;
const EQUAL_EARTH_A2: f64 = -0.081_106;
const EQUAL_EARTH_A3: f64 = 0.000_893;
const EQUAL_EARTH_A4: f64 = 0.003_796;
const ECKERT4_X: f64 = 0.422_238_200_315_771_2;
const ECKERT4_Y: f64 = 1.326_500_428_177_002_3;
const ECKERT6_X: f64 = 0.441_012_771_724_551_5;
const ECKERT6_Y: f64 = 0.882_025_543_449_103;

/// Lower one normalized PROJ `eqearth`, `moll`, `eck4`, `eck6` or `natearth`
/// stage to its catalogued profile. Other projection names return `None`.
///
/// The caller owns stage ordering and passes the direction implied by that
/// ordering. This lowering accepts only the concrete profiles recorded in the
/// native profile catalog; it does not broaden support to every setup which
/// happens to use the same PROJ projection token.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    let method = match stage.projection.as_str() {
        "eqearth" => Method::EqualEarth,
        "moll" => Method::Mollweide,
        "eck4" => Method::EckertIv,
        "eck6" => Method::EckertVi,
        "natearth" => Method::NaturalEarth,
        _ => return Ok(None),
    };

    validate_direction(stage, direction, budget)?;
    let parameters = parse_parameters(stage, budget)?;
    lower_world(stage, &parameters, method, direction, budget).map(Some)
}

fn lower_world(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    method: Method,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    require_zero(stage, parameters, "x_0", budget)?;
    require_zero(stage, parameters, "y_0", budget)?;
    let lam0_degrees = number(stage, parameters, "lon_0", budget)?;

    let (a, e, es, qp, rqda, x_limit, y_limit, setup) = if method == Method::EqualEarth {
        require_keys(
            stage,
            parameters,
            &["proj", "lon_0", "x_0", "y_0", "ellps"],
            budget,
        )?;
        if parameters.value("ellps") != Some("WGS84") {
            return Err(unsupported_setup(
                stage,
                "Equal Earth requires the WGS84 ellipsoid",
                budget,
            ));
        }
        if !matches!(lam0_degrees, 0.0 | -90.0 | 150.0) {
            return Err(unsupported_setup(
                stage,
                "Equal Earth supports the EPSG:8857, EPSG:8858, and EPSG:8859 central meridians (0, -90, and 150 degrees)",
             budget));
        }
        let es = WGS84_F * (2.0 - WGS84_F);
        let e = es.sqrt();
        let qp = 1.0 + (1.0 - es) * e.atanh() / e;
        let rqda = (0.5 * qp).sqrt();
        let theta = std::f64::consts::PI / 3.0;
        let y_limit = rqda * equal_earth_polynomial(theta);
        let x_limit = std::f64::consts::PI * rqda * (2.0 / 3.0_f64.sqrt()) / EQUAL_EARTH_A1;
        (WGS84_A, e, es, qp, rqda, x_limit, y_limit, "WGS84-authalic")
    } else {
        require_keys(
            stage,
            parameters,
            &["proj", "lon_0", "x_0", "y_0", "R"],
            budget,
        )?;
        let radius = require_sphere(stage, parameters, budget)?;
        if lam0_degrees != 0.0 {
            return Err(unsupported_setup(
                stage,
                "the catalogued spherical world profile requires lon_0=0",
                budget,
            ));
        }
        let (x_limit, y_limit) = spherical_world_limits(method);
        (
            radius,
            0.0,
            0.0,
            2.0,
            1.0,
            x_limit,
            y_limit,
            "explicit-authalic-sphere",
        )
    };

    let cuda = WorldParameters {
        method,
        profile: if method == Method::Mollweide {
            WorldProfile::RegisteredMollweide
        } else {
            WorldProfile::Generic
        },
        semi_major_or_radius_metres: a,
        eccentricity: e,
        eccentricity_squared: es,
        authalic_q_at_pole: qp,
        authalic_radius_ratio: rqda,
        central_meridian_radians: lam0_degrees.to_radians(),
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        domain: full_domain((-a * x_limit, a * x_limit), (-a * y_limit, a * y_limit)),
    }
    .pack(direction)?;

    let profile_id = match method {
        Method::EqualEarth => match lam0_degrees {
            0.0 => "epsg-8857-equal-earth-greenwich",
            -90.0 => "epsg-8858-equal-earth-americas",
            150.0 => "epsg-8859-equal-earth-asia-pacific",
            _ => unreachable!("Equal Earth central meridian was validated"),
        },
        Method::Mollweide => "custom-moll-authalic-sphere",
        Method::EckertIv => "custom-eck4-authalic-sphere",
        Method::EckertVi => "custom-eck6-authalic-sphere",
        Method::NaturalEarth => "custom-natearth-authalic-sphere",
        _ => unreachable!("world lowering received another method"),
    };
    profile(
        profile_id,
        method,
        direction,
        cuda,
        budget.object([
            ("setup", budget.value(&(setup))?),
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
            ("central_meridian_degrees", budget.value(&(lam0_degrees))?),
            (
                "inverse_easting_metres",
                budget.array([
                    budget.value(&(-a * x_limit))?,
                    budget.value(&(a * x_limit))?,
                ])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([
                    budget.value(&(-a * y_limit))?,
                    budget.value(&(a * y_limit))?,
                ])?,
            ),
            (
                "inverse_predicate",
                budget.value(&("exact method outline"))?,
            ),
        ])?,
        budget,
    )
}

pub(super) fn profile(
    profile_id: &str,
    method: Method,
    direction: Direction,
    cuda: CudaPlanWire,
    domain: serde_json::Value,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    Ok(ProjectionProfile {
        profile_id: budget.string(profile_id)?,
        base_geographic_crs: if method == Method::EqualEarth
            || (method == Method::Sinusoidal
                && cuda.parameters[slot::sinusoidal::ECCENTRICITY_SQUARED] != 0.0)
        {
            budget.string("EPSG:4326")?
        } else {
            budget.format(format_args!(
                "+proj=longlat +R={} +type=crs",
                cuda.parameters[slot::world::SEMI_MAJOR_OR_RADIUS_METRES]
            ))?
        },
        method,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [1.0, 1.0],
        domain,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

pub(super) fn full_domain(projected_x: (f64, f64), projected_y: (f64, f64)) -> DomainBounds {
    DomainBounds {
        longitude_degrees: (FULL_LONGITUDE_MIN, FULL_LONGITUDE_MAX),
        latitude_degrees: (FULL_LATITUDE_MIN, FULL_LATITUDE_MAX),
        projected_x,
        projected_y,
    }
}

pub(super) fn validate_direction(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<()> {
    if direction == Direction::Composition {
        return Err(budget.error(Error::Unsupported, format_args!(
            "selected PROJ projection stage {} cannot be lowered with composition as its stage direction",
            stage.index
        )));
    }
    let expected_inverse = direction == Direction::Inverse;
    if stage.inverse != expected_inverse {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} has inverse={}, but native lowering requested {:?}",
                stage.definition, stage.inverse, direction
            ),
        ));
    }
    Ok(())
}

pub(super) fn parse_parameters<'a>(
    stage: &'a SelectedOperationStage,
    budget: &'a Preparation,
) -> Result<StageParameters<'a>> {
    const SYNTAX: Syntax = Syntax {
        strip_every_plus: false,
        ignored: &[],
        inverse: InverseToken::UniqueFlag,
        flags: false,
        reject_empty_values: true,
    };
    let parameters = StageParameters::parse(
        &stage.definition,
        SYNTAX,
        |fault| match fault {
            Fault::RepeatedInverse => unsupported_setup(stage, "duplicate inv flag", budget),
            Fault::Bare { token, .. } => unsupported_setup(
                stage,
                format_args!("unsupported bare token {token:?}"),
                budget,
            ),
            Fault::EmptyValue { key } => unsupported_setup(
                stage,
                format_args!("empty value for parameter {key}"),
                budget,
            ),
            Fault::Duplicate { key } => {
                unsupported_setup(stage, format_args!("duplicate parameter {key}"), budget)
            }
        },
        budget,
    )?;
    if parameters.inverse() != stage.inverse {
        return Err(unsupported_setup(
            stage,
            "the normalized inv flag does not match selected stage metadata",
            budget,
        ));
    }
    if parameters.value("proj") != Some(stage.projection.as_str()) {
        return Err(unsupported_setup(
            stage,
            "the normalized proj parameter does not match selected stage metadata",
            budget,
        ));
    }
    Ok(parameters)
}

pub(super) fn require_keys(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    expected: &[&str],
    budget: &Preparation,
) -> Result<()> {
    let actual = budget.collect(parameters.keys())?;
    let mut expected = budget.collect(expected.iter().copied())?;
    expected.sort_unstable();
    if actual != expected {
        return Err(unsupported_setup(
            stage,
            format_args!(
                "expected exactly parameters {}, found {}",
                crate::proj::crs::preparation::Joined(&expected, ", "),
                crate::proj::crs::preparation::Joined(&actual, ", ")
            ),
            budget,
        ));
    }
    Ok(())
}

pub(super) fn number(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    key: &str,
    budget: &Preparation,
) -> Result<f64> {
    let value = parameters
        .value(key)
        .ok_or_else(|| unsupported_setup(stage, format_args!("missing parameter {key}"), budget))?;
    let parsed = value.parse::<f64>().map_err(|_| {
        unsupported_setup(
            stage,
            format_args!("parameter {key} is not a finite number"),
            budget,
        )
    })?;
    if !parsed.is_finite() {
        return Err(unsupported_setup(
            stage,
            format_args!("parameter {key} is not a finite number"),
            budget,
        ));
    }
    Ok(parsed)
}

pub(super) fn require_zero(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    key: &str,
    budget: &Preparation,
) -> Result<()> {
    if number(stage, parameters, key, budget)? != 0.0 {
        return Err(unsupported_setup(
            stage,
            format_args!("the catalogued profile requires {key}=0"),
            budget,
        ));
    }
    Ok(())
}

pub(super) fn require_sphere(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    budget: &Preparation,
) -> Result<f64> {
    let radius = number(stage, parameters, "R", budget)?;
    // PROJ's normalized operation string prints 15 significant digits, four
    // nanometres below the authored radius. Accept that serialization loss,
    // then restore the exact registry constant in the immutable CUDA block.
    if (radius - AUTHALIC_SPHERE_RADIUS).abs() > 1.0e-8 {
        return Err(unsupported_setup(
            stage,
            format_args!("the catalogued spherical profile requires R={AUTHALIC_SPHERE_RADIUS}"),
            budget,
        ));
    }
    Ok(AUTHALIC_SPHERE_RADIUS)
}

pub(super) fn unsupported_setup(
    stage: &SelectedOperationStage,
    reason: impl std::fmt::Display,
    budget: &Preparation,
) -> Error {
    budget.error(
        Error::Unsupported,
        format_args!(
            "unsupported native domain setup in selected PROJ stage {:?}: {reason}",
            stage.definition
        ),
    )
}

fn equal_earth_polynomial(theta: f64) -> f64 {
    let theta2 = theta * theta;
    let theta6 = theta2 * theta2 * theta2;
    theta
        * (EQUAL_EARTH_A1
            + EQUAL_EARTH_A2 * theta2
            + theta6 * (EQUAL_EARTH_A3 + EQUAL_EARTH_A4 * theta2))
}

fn spherical_world_limits(method: Method) -> (f64, f64) {
    match method {
        Method::Mollweide => (2.0 * 2.0_f64.sqrt(), 2.0_f64.sqrt()),
        Method::EckertIv => (2.0 * std::f64::consts::PI * ECKERT4_X, ECKERT4_Y),
        Method::EckertVi => (
            2.0 * std::f64::consts::PI * ECKERT6_X,
            ECKERT6_Y * std::f64::consts::FRAC_PI_2,
        ),
        Method::NaturalEarth => (
            std::f64::consts::PI * natural_x_scale(0.0),
            natural_y(std::f64::consts::FRAC_PI_2),
        ),
        _ => unreachable!("spherical world limits received another method"),
    }
}

fn natural_x_scale(phi: f64) -> f64 {
    let phi2 = phi * phi;
    let phi4 = phi2 * phi2;
    0.8707
        + phi2 * (-0.131_979 + phi2 * (-0.013_791 + phi4 * phi2 * (0.003_971 + phi2 * -0.001_529)))
}

fn natural_y(phi: f64) -> f64 {
    let phi2 = phi * phi;
    let phi4 = phi2 * phi2;
    phi * (1.007_226
        + phi2 * (0.015_085 + phi4 * (-0.044_475 + phi2 * (0.028_874 + phi2 * -0.005_916))))
}

#[cfg(test)]
mod tests;
