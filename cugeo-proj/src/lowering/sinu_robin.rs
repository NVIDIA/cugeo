// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lowering of the Sinusoidal and Robinson projections.

use super::stage_parameters::StageParameters;
use super::world::{
    full_domain, parse_parameters, profile, require_keys, require_sphere, require_zero,
    unsupported_setup, validate_direction, FULL_LATITUDE_MAX, FULL_LATITUDE_MIN,
    FULL_LONGITUDE_MAX, FULL_LONGITUDE_MIN, WGS84_A, WGS84_F,
};
use crate::cuda_arguments::{RobinsonParameters, SinusoidalParameters};
use crate::lowering::ProjectionProfile;
use crate::operation::Method;
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::Result;

const ROBINSON_FX: f64 = 0.8487;
const ROBINSON_FY: f64 = 1.3523;

/// Lower one normalized PROJ `sinu` or `robin` stage to its catalogued
/// profile. Other projection names return `None`.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    if !matches!(stage.projection.as_str(), "sinu" | "robin") {
        return Ok(None);
    }

    validate_direction(stage, direction, budget)?;
    let parameters = parse_parameters(stage, budget)?;
    let profile = match stage.projection.as_str() {
        "sinu" => lower_sinusoidal(stage, &parameters, direction, budget)?,
        "robin" => lower_robinson(stage, &parameters, direction, budget)?,
        _ => unreachable!(),
    };
    Ok(Some(profile))
}

fn lower_robinson(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    require_keys(
        stage,
        parameters,
        &["proj", "lon_0", "x_0", "y_0", "R"],
        budget,
    )?;
    let radius = require_sphere(stage, parameters, budget)?;
    require_zero(stage, parameters, "lon_0", budget)?;
    require_zero(stage, parameters, "x_0", budget)?;
    require_zero(stage, parameters, "y_0", budget)?;

    let x_limit = radius * ROBINSON_FX * std::f64::consts::PI;
    let y_limit = radius * ROBINSON_FY;
    let cuda = RobinsonParameters {
        radius_metres: radius,
        central_meridian_radians: 0.0,
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        domain: full_domain((-x_limit, x_limit), (-y_limit, y_limit)),
    }
    .pack(direction)?;

    profile(
        "custom-robin-authalic-sphere",
        Method::Robinson,
        direction,
        cuda,
        budget.object([
            ("setup", budget.value(&("explicit-authalic-sphere"))?),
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
            (
                "inverse_easting_metres",
                budget.array([budget.value(&(-x_limit))?, budget.value(&(x_limit))?])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([budget.value(&(-y_limit))?, budget.value(&(y_limit))?])?,
            ),
            (
                "inverse_predicate",
                budget.value(&("exact Robinson table outline"))?,
            ),
        ])?,
        budget,
    )
}

fn lower_sinusoidal(
    stage: &SelectedOperationStage,
    parameters: &StageParameters,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    require_zero(stage, parameters, "lon_0", budget)?;
    require_zero(stage, parameters, "x_0", budget)?;
    require_zero(stage, parameters, "y_0", budget)?;

    let (a, es, setup) = match (parameters.value("R"), parameters.value("ellps")) {
        (Some(_), None) => {
            require_keys(
                stage,
                parameters,
                &["proj", "lon_0", "x_0", "y_0", "R"],
                budget,
            )?;
            let radius = require_sphere(stage, parameters, budget)?;
            (radius, 0.0, "explicit-authalic-sphere")
        }
        (None, Some("WGS84")) => {
            require_keys(
                stage,
                parameters,
                &["proj", "lon_0", "x_0", "y_0", "ellps"],
                budget,
            )?;
            (WGS84_A, WGS84_F * (2.0 - WGS84_F), "WGS84-ellipsoid")
        }
        _ => {
            return Err(unsupported_setup(
                stage,
                "Sinusoidal requires either the explicit catalogued authalic sphere or ellps=WGS84",
                budget,
            ));
        }
    };

    let coefficients = meridional_coefficients(es);
    let meridional_pole = coefficients[0] * std::f64::consts::FRAC_PI_2;
    let cuda = SinusoidalParameters {
        semi_major_metres: a,
        eccentricity_squared: es,
        meridional_coefficients: coefficients,
        normalized_meridional_pole: meridional_pole,
        central_meridian_radians: 0.0,
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        domain: full_domain(
            (-std::f64::consts::PI * a, std::f64::consts::PI * a),
            (-a * meridional_pole, a * meridional_pole),
        ),
    }
    .pack(direction)?;

    profile(
        if es == 0.0 {
            "custom-sinusoidal-authalic-sphere"
        } else {
            "custom-sinusoidal-wgs84"
        },
        Method::Sinusoidal,
        direction,
        cuda,
        budget.object([("setup", budget.value(&(setup))?),
("longitude_degrees", budget.array([budget.value(&(FULL_LONGITUDE_MIN))?,
budget.value(&(FULL_LONGITUDE_MAX))?])?),
("latitude_degrees", budget.array([budget.value(&(FULL_LATITUDE_MIN))?,
budget.value(&(FULL_LATITUDE_MAX))?])?),
("inverse_easting_metres", budget.array([budget.value(&(-std::f64::consts::PI * a))?,
budget.value(&(std::f64::consts::PI * a))?])?),
("inverse_northing_metres", budget.array([budget.value(&(-a * meridional_pole))?,
budget.value(&(a * meridional_pole))?])?),
("inverse_predicate", budget.value(&("latitude-dependent sinusoidal outline; at a pole only central-meridian easting is unique"))?)])?,
     budget)
}

fn meridional_coefficients(es: f64) -> [f64; 8] {
    let mut binomial = [0.0; 8];
    binomial[0] = 1.0;
    let mut previous = 1.0;
    for (order, slot) in binomial.iter_mut().enumerate().skip(1) {
        *slot = previous * (2 * order + 1) as f64 / (2 * order) as f64;
        previous = *slot;
    }

    let mut coefficients = [0.0; 8];
    for (harmonic, slot) in coefficients.iter_mut().enumerate() {
        let mut coefficient = if harmonic == 0 { 1.0 } else { 0.0 };
        let mut es_power = 1.0;
        for order in 1..=7 {
            es_power *= es;
            let mut term = binomial[order] * sine_power_fourier(order, harmonic)
                - binomial[order - 1] * sine_power_fourier(order - 1, harmonic);
            if harmonic != 0 {
                term /= (2 * harmonic) as f64;
            }
            coefficient += term * es_power;
        }
        *slot = coefficient;
    }
    coefficients
}

fn sine_power_fourier(power: usize, harmonic: usize) -> f64 {
    if harmonic > power {
        return 0.0;
    }
    let denominator = (4_u64.pow(power as u32)) as f64;
    if harmonic == 0 {
        combination(2 * power, power) as f64 / denominator
    } else {
        let sign = if harmonic % 2 == 0 { 1.0 } else { -1.0 };
        2.0 * sign * combination(2 * power, power - harmonic) as f64 / denominator
    }
}

fn combination(n: usize, k: usize) -> u64 {
    let k = k.min(n - k);
    (0..k).fold(1_u64, |value, index| {
        value * (n - index) as u64 / (index + 1) as u64
    })
}

#[cfg(test)]
mod tests;
