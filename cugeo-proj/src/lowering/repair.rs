// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::stage_parameters::{Fault, InverseToken, StageParameters, Syntax};
use crate::cuda_arguments::{
    DomainBounds, ObliqueStereographicParameters, ObliqueStereographicVariant,
    WinkelTripelParameters, WinkelTripelVariant,
};
use crate::lowering::{CrsIdentity, ProjectionProfile};
use crate::operation::Method;
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const BESSEL_A: f64 = 6_377_397.155;
const BESSEL_INVERSE_F: f64 = 299.152_812_8;

const STEREA_LATITUDE_OF_ORIGIN_DEGREES: f64 = 52.156_160_555_555_55;
const STEREA_LONGITUDE_OF_ORIGIN_DEGREES: f64 = 5.387_638_888_888_889_5;
const STEREA_SCALE: f64 = 0.999_907_9;
const STEREA_FALSE_EASTING: f64 = 155_000.0;
const STEREA_FALSE_NORTHING: f64 = 463_000.0;
const STEREA_LONGITUDE_MIN: f64 = 3.2;
const STEREA_LONGITUDE_MAX: f64 = 7.22;
const STEREA_LATITUDE_MIN: f64 = 50.75;
const STEREA_LATITUDE_MAX: f64 = 53.7;

const WINTRI_RADIUS: f64 = 6_371_007.180_918_474;
const WINTRI_CONVENTIONAL_LATITUDE_DEGREES: f64 = 50.459_776_252_189_805;

// These are internal solver allocations within the public one-micrometre
// horizontal error budget. They are part of the CUDA artifact contract.
const PROJECTED_RESIDUAL_BUDGET_METRES: f64 = 1.25e-7;
const GEOGRAPHIC_CORRECTION_BUDGET_METRES: f64 = 2.5e-7;
const WINTRI_MINIMUM_RELATIVE_DETERMINANT: f64 = 1.0e-14;
const WINTRI_SERIES_ALPHA_SQUARED: f64 = 1.0e-4;

/// Lowers a selected repair PROJ stage, returning `None` for other families.
///
/// The caller remains responsible for selecting the stage from the exact host
/// PROJ operation and for rejecting datum/grid stages around it. This function
/// validates every projection parameter that can change the two catalogued
/// Sterea profiles or the two catalogued Winkel Tripel profiles.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    match stage.projection.as_str() {
        "sterea" => lower_sterea(stage, direction, budget).map(Some),
        "wintri" => lower_wintri(stage, direction, budget).map(Some),
        _ => Ok(None),
    }
}

/// Evaluates the method-specific rectangular prefilter and Sterea radius.
///
/// `None` lets the caller continue with another family's domain handler. The
/// Winkel inverse outline is intentionally left to its residual-checked device
/// solve if that direction is qualified in the future.
/// Prevents the Amersfoort/Bessel projection stage from being mistaken for a
/// complete WGS84 operation when PROJ reports only a ballpark datum offset.
pub(crate) fn validate_operation_crs(
    source: &CrsIdentity,
    target: &CrsIdentity,
    profiles: &[ProjectionProfile],
) -> Result<()> {
    let uses_amersfoort_sterea = profiles.iter().any(|profile| {
        profile.method == Method::ObliqueStereographic
            && profile.profile_id == "epsg-28992-amersfoort-projection-stage"
    });
    if !uses_amersfoort_sterea {
        return Ok(());
    }
    let is_direct_amersfoort_pair = profiles.len() == 1
        && ((source.matches_xy("EPSG:4289")? && target.matches_xy("EPSG:28992")?)
            || (source.matches_xy("EPSG:28992")? && target.matches_xy("EPSG:4289")?));
    if !is_direct_amersfoort_pair {
        return Err(Error::Unsupported(
            "Amersfoort/Bessel sterea is supported only as the EPSG:4289 <-> EPSG:28992 projection stage; a WGS84 composition requires an explicit qualified datum stage"
                .into(),
        ));
    }
    Ok(())
}

fn lower_sterea(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    validate_direction(stage, direction, budget)?;
    let tokens = StageTokens::parse(stage, budget)?;
    tokens.reject_unknown(&[
        "proj", "lat_0", "lon_0", "k", "k_0", "x_0", "y_0", "ellps", "inv",
    ])?;

    let latitude_of_origin = tokens.required_f64("lat_0")?;
    let longitude_of_origin = tokens.required_f64("lon_0")?;
    let scale = tokens.required_alias_f64("k", "k_0")?;
    let false_easting = tokens.required_f64("x_0")?;
    let false_northing = tokens.required_f64("y_0")?;
    require_profile_value(
        "sterea lat_0",
        latitude_of_origin,
        STEREA_LATITUDE_OF_ORIGIN_DEGREES,
        1.0e-12,
        budget,
    )?;
    require_profile_value(
        "sterea lon_0",
        longitude_of_origin,
        STEREA_LONGITUDE_OF_ORIGIN_DEGREES,
        1.0e-12,
        budget,
    )?;
    require_profile_value("sterea k", scale, STEREA_SCALE, 1.0e-15, budget)?;
    require_profile_value(
        "sterea x_0",
        false_easting,
        STEREA_FALSE_EASTING,
        0.0,
        budget,
    )?;
    require_profile_value(
        "sterea y_0",
        false_northing,
        STEREA_FALSE_NORTHING,
        0.0,
        budget,
    )?;

    let ellipsoid = tokens.required("ellps")?;
    let (a, flattening, profile_id) = if ellipsoid.eq_ignore_ascii_case("WGS84") {
        (WGS84_A, WGS84_F, "custom-wgs84-oblique-stereographic")
    } else if ellipsoid.eq_ignore_ascii_case("bessel") {
        (
            BESSEL_A,
            1.0 / BESSEL_INVERSE_F,
            "epsg-28992-amersfoort-projection-stage",
        )
    } else {
        return Err(budget.error(Error::Unsupported, format_args!(
            "selected sterea ellipsoid {ellipsoid:?} is outside the catalogued WGS84 and Amersfoort/Bessel profiles"
        )));
    };

    let eccentricity = (flattening * (2.0 - flattening)).sqrt();
    let phi0 = latitude_of_origin.to_radians();
    let lambda0 = longitude_of_origin.to_radians();
    let sin_phi0 = phi0.sin();
    let cos_phi0 = phi0.cos();
    let eccentric_sine = eccentricity * sin_phi0;
    let eccentricity_squared = eccentricity * eccentricity;
    let gauss_radius =
        (1.0 - eccentricity_squared).sqrt() / (1.0 - eccentric_sine * eccentric_sine);
    let gauss_multiplier =
        (1.0 + eccentricity_squared * cos_phi0.powi(4) / (1.0 - eccentricity_squared)).sqrt();
    let chi0 = (sin_phi0 / gauss_multiplier).asin();
    let psi0 = phi0.tan().asinh() - eccentricity * eccentric_sine.atanh();
    let log_k = chi0.tan().asinh() - gauss_multiplier * psi0;
    let (sin_chi0, cos_chi0) = chi0.sin_cos();

    let radius_setup = StereaRadiusSetup {
        semi_major_metres: a,
        eccentricity,
        scale_factor: scale,
        central_meridian_radians: lambda0,
        gauss_multiplier,
        twice_normalized_gauss_radius: 2.0 * gauss_radius,
        log_origin_constant: log_k,
        sine_conformal_origin: sin_chi0,
        cosine_conformal_origin: cos_chi0,
    };
    let maximum_projected_radius =
        sterea_maximum_projected_radius(radius_setup) + PROJECTED_RESIDUAL_BUDGET_METRES;
    let inverse_x = (
        false_easting - maximum_projected_radius,
        false_easting + maximum_projected_radius,
    );
    let inverse_y = (
        false_northing - maximum_projected_radius,
        false_northing + maximum_projected_radius,
    );
    let cuda = ObliqueStereographicParameters {
        semi_major_metres: a,
        eccentricity,
        scale_factor: scale,
        central_meridian_radians: lambda0,
        false_easting_metres: false_easting,
        false_northing_metres: false_northing,
        gauss_multiplier,
        inverse_gauss_multiplier: 1.0 / gauss_multiplier,
        normalized_gauss_radius: gauss_radius,
        twice_normalized_gauss_radius: 2.0 * gauss_radius,
        log_origin_constant: log_k,
        sine_conformal_origin: sin_chi0,
        cosine_conformal_origin: cos_chi0,
        domain: DomainBounds {
            longitude_degrees: (STEREA_LONGITUDE_MIN, STEREA_LONGITUDE_MAX),
            latitude_degrees: (STEREA_LATITUDE_MIN, STEREA_LATITUDE_MAX),
            projected_x: inverse_x,
            projected_y: inverse_y,
        },
        maximum_projected_radius_metres: maximum_projected_radius,
        projected_residual_budget_metres: PROJECTED_RESIDUAL_BUDGET_METRES,
        geographic_correction_budget_metres: GEOGRAPHIC_CORRECTION_BUDGET_METRES,
        variant: if profile_id.contains("amersfoort") {
            ObliqueStereographicVariant::Amersfoort
        } else {
            ObliqueStereographicVariant::Wgs84
        },
    }
    .pack(direction)?;

    let domain = budget.object([
        ("profile", budget.value(&(profile_id))?),
        (
            "longitude_degrees",
            budget.array([
                budget.value(&(STEREA_LONGITUDE_MIN))?,
                budget.value(&(STEREA_LONGITUDE_MAX))?,
            ])?,
        ),
        (
            "latitude_degrees",
            budget.array([
                budget.value(&(STEREA_LATITUDE_MIN))?,
                budget.value(&(STEREA_LATITUDE_MAX))?,
            ])?,
        ),
        (
            "inverse_easting_metres",
            budget.array([budget.value(&(inverse_x.0))?, budget.value(&(inverse_x.1))?])?,
        ),
        (
            "inverse_northing_metres",
            budget.array([budget.value(&(inverse_y.0))?, budget.value(&(inverse_y.1))?])?,
        ),
        (
            "maximum_projected_radius_metres",
            budget.value(&(maximum_projected_radius))?,
        ),
        (
            "projected_residual_budget_metres",
            budget.value(&(PROJECTED_RESIDUAL_BUDGET_METRES))?,
        ),
        (
            "geographic_correction_budget_metres",
            budget.value(&(GEOGRAPHIC_CORRECTION_BUDGET_METRES))?,
        ),
    ])?;
    Ok(ProjectionProfile {
        profile_id: budget.string(profile_id)?,
        base_geographic_crs: if profile_id.contains("amersfoort") {
            budget.string("EPSG:4289")?
        } else {
            budget.string("EPSG:4326")?
        },
        method: Method::ObliqueStereographic,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [1.0, 1.0],
        domain,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

fn lower_wintri(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    validate_direction(stage, direction, budget)?;
    let tokens = StageTokens::parse(stage, budget)?;
    tokens.reject_unknown(&["proj", "lat_1", "lon_0", "x_0", "y_0", "R", "inv"])?;

    // PROJ defaults an omitted lat_1 to zero. The conventional
    // acos(2/pi) parallel is accepted only when the selected operation says so
    // explicitly.
    let standard_parallel = tokens.optional_f64("lat_1")?.unwrap_or(0.0);
    let central_meridian = tokens.optional_f64("lon_0")?.unwrap_or(0.0);
    let false_easting = tokens.optional_f64("x_0")?.unwrap_or(0.0);
    let false_northing = tokens.optional_f64("y_0")?.unwrap_or(0.0);
    let serialized_radius = tokens.required_f64("R")?;
    require_profile_value("wintri R", serialized_radius, WINTRI_RADIUS, 1.0e-7, budget)?;
    // PROJ rounds this radius in normalized stage text. The accepted text is
    // only the selection proof; the prepared block retains the exact fixed
    // value from the registry.
    let radius = WINTRI_RADIUS;
    require_profile_value("wintri lon_0", central_meridian, 0.0, 0.0, budget)?;
    require_profile_value("wintri x_0", false_easting, 0.0, 0.0, budget)?;
    require_profile_value("wintri y_0", false_northing, 0.0, 0.0, budget)?;
    let profile_id = if close(
        standard_parallel,
        WINTRI_CONVENTIONAL_LATITUDE_DEGREES,
        1.0e-12,
    ) {
        "custom-winkel-tripel-conventional"
    } else if standard_parallel == 0.0 {
        "custom-winkel-tripel-lat1-zero"
    } else {
        return Err(budget.error(Error::Unsupported, format_args!(
            "selected wintri lat_1 {standard_parallel} is outside the catalogued zero and conventional profiles"
        )));
    };

    let lat1 = standard_parallel.to_radians();
    let cos_lat1 = lat1.cos();
    let maximum_x = radius * std::f64::consts::PI * (1.0 + cos_lat1) * 0.5;
    let maximum_y = radius * std::f64::consts::FRAC_PI_2;
    let inverse_x = (
        false_easting - maximum_x - PROJECTED_RESIDUAL_BUDGET_METRES,
        false_easting + maximum_x + PROJECTED_RESIDUAL_BUDGET_METRES,
    );
    let inverse_y = (
        false_northing - maximum_y - PROJECTED_RESIDUAL_BUDGET_METRES,
        false_northing + maximum_y + PROJECTED_RESIDUAL_BUDGET_METRES,
    );
    let cuda = WinkelTripelParameters {
        radius_metres: radius,
        standard_parallel_radians: lat1,
        cosine_standard_parallel: cos_lat1,
        central_meridian_radians: central_meridian.to_radians(),
        false_easting_metres: false_easting,
        false_northing_metres: false_northing,
        domain: DomainBounds {
            longitude_degrees: (-180.0, 180.0),
            latitude_degrees: (-90.0, 90.0),
            projected_x: inverse_x,
            projected_y: inverse_y,
        },
        projected_residual_budget_metres: PROJECTED_RESIDUAL_BUDGET_METRES,
        geographic_correction_budget_metres: GEOGRAPHIC_CORRECTION_BUDGET_METRES,
        minimum_relative_determinant: WINTRI_MINIMUM_RELATIVE_DETERMINANT,
        series_alpha_squared: WINTRI_SERIES_ALPHA_SQUARED,
        variant: WinkelTripelVariant::SphericalAnalyticJacobian,
    }
    .pack(direction)?;

    let domain = budget.object([
        ("profile", budget.value(&(profile_id))?),
        (
            "longitude_representation_degrees",
            budget.array([budget.value(&(-180.0))?, budget.value(&(180.0))?])?,
        ),
        (
            "latitude_degrees",
            budget.array([budget.value(&(-90.0))?, budget.value(&(90.0))?])?,
        ),
        (
            "inverse_easting_metres",
            budget.array([budget.value(&(inverse_x.0))?, budget.value(&(inverse_x.1))?])?,
        ),
        (
            "inverse_northing_metres",
            budget.array([budget.value(&(inverse_y.0))?, budget.value(&(inverse_y.1))?])?,
        ),
        (
            "inverse_exact_domain",
            budget.value(&("selected forward outline"))?,
        ),
        (
            "projected_residual_budget_metres",
            budget.value(&(PROJECTED_RESIDUAL_BUDGET_METRES))?,
        ),
        (
            "geographic_correction_budget_metres",
            budget.value(&(GEOGRAPHIC_CORRECTION_BUDGET_METRES))?,
        ),
    ])?;
    Ok(ProjectionProfile {
        profile_id: budget.string(profile_id)?,
        base_geographic_crs: budget.format(format_args!("+proj=longlat +R={radius} +type=crs"))?,
        method: Method::WinkelTripel,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [1.0, 1.0],
        domain,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

fn validate_direction(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<()> {
    if direction == Direction::Composition {
        return Err(Error::InvalidArgument(
            "a lowered CUDA stage must have a forward or inverse direction".into(),
        ));
    }
    let expected_inverse = direction == Direction::Inverse;
    if stage.inverse != expected_inverse {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} does not match requested {:?} direction",
                stage.definition, direction
            ),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct StereaRadiusSetup {
    semi_major_metres: f64,
    eccentricity: f64,
    scale_factor: f64,
    central_meridian_radians: f64,
    gauss_multiplier: f64,
    twice_normalized_gauss_radius: f64,
    log_origin_constant: f64,
    sine_conformal_origin: f64,
    cosine_conformal_origin: f64,
}

fn sterea_maximum_projected_radius(setup: StereaRadiusSetup) -> f64 {
    let mut maximum: f64 = 0.0;
    for longitude in [STEREA_LONGITUDE_MIN, STEREA_LONGITUDE_MAX] {
        for latitude in [STEREA_LATITUDE_MIN, STEREA_LATITUDE_MAX] {
            let phi = latitude.to_radians();
            let delta = longitude.to_radians() - setup.central_meridian_radians;
            let q = setup.log_origin_constant
                + setup.gauss_multiplier
                    * (phi.tan().asinh()
                        - setup.eccentricity * (setup.eccentricity * phi.sin()).atanh());
            let chi = q.tanh().asin();
            let lambda = setup.gauss_multiplier * delta;
            let denominator = 1.0
                + setup.sine_conformal_origin * chi.sin()
                + setup.cosine_conformal_origin * chi.cos() * lambda.cos();
            let scale =
                setup.semi_major_metres * setup.scale_factor * setup.twice_normalized_gauss_radius
                    / denominator;
            let dx = scale * chi.cos() * lambda.sin();
            let dy = scale
                * (setup.cosine_conformal_origin * chi.sin()
                    - setup.sine_conformal_origin * chi.cos() * lambda.cos());
            maximum = maximum.max(dx.hypot(dy));
        }
    }
    maximum
}

fn require_profile_value(
    name: &str,
    value: f64,
    expected: f64,
    tolerance: f64,
    budget: &Preparation,
) -> Result<()> {
    if !close(value, expected, tolerance) {
        return Err(budget.error(
            Error::Unsupported,
            format_args!("selected {name}={value} does not match catalogued value {expected}"),
        ));
    }
    Ok(())
}

fn close(value: f64, expected: f64, tolerance: f64) -> bool {
    value.is_finite() && (value - expected).abs() <= tolerance
}

struct StageTokens<'a> {
    parameters: StageParameters<'a>,
}

impl<'a> StageTokens<'a> {
    fn parse(stage: &'a SelectedOperationStage, budget: &'a Preparation) -> Result<Self> {
        const SYNTAX: Syntax = Syntax {
            strip_every_plus: false,
            ignored: &[],
            inverse: InverseToken::Key,
            flags: false,
            reject_empty_values: false,
        };
        let parameters = StageParameters::parse(
            &stage.definition,
            SYNTAX,
            |fault| match fault {
                Fault::Bare { raw, .. } => budget.error(
                    Error::Unsupported,
                    format_args!(
                        "unrecognized token {raw:?} in selected PROJ stage {:?}",
                        stage.definition
                    ),
                ),
                Fault::Duplicate { key } => budget.error(
                    Error::Unsupported,
                    format_args!("selected projection stage repeats parameter {key}"),
                ),
                Fault::RepeatedInverse | Fault::EmptyValue { .. } => {
                    unreachable!("this syntax keeps inv as a key and accepts empty values")
                }
            },
            budget,
        )?;
        let parsed_projection = parameters.value("proj").ok_or_else(|| {
            budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} has no proj parameter",
                    stage.definition
                ),
            )
        })?;
        if parsed_projection != stage.projection {
            return Err(budget.error(Error::Unsupported, format_args!(
                "selected stage projection {:?} disagrees with its definition proj={parsed_projection}",
                stage.projection
            )));
        }
        if parameters.contains("inv") != stage.inverse {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected stage inverse flag disagrees with its definition {:?}",
                    stage.definition
                ),
            ));
        }
        Ok(Self { parameters })
    }

    fn reject_unknown(&self, allowed: &[&str]) -> Result<()> {
        let budget = self.parameters.preparation();

        for key in self.parameters.keys() {
            if !allowed.contains(&key) {
                return Err(budget.error(Error::Unsupported, format_args!(
                    "selected projection parameter {key:?} is not part of the catalogued native profile"
                )));
            }
        }
        Ok(())
    }

    fn required(&self, key: &str) -> Result<&str> {
        let budget = self.parameters.preparation();

        self.parameters.value(key).ok_or_else(|| {
            budget.error(
                Error::Unsupported,
                format_args!("selected projection stage is missing required parameter {key}"),
            )
        })
    }

    fn required_f64(&self, key: &str) -> Result<f64> {
        let budget = self.parameters.preparation();

        self.optional_f64(key)?.ok_or_else(|| {
            budget.error(
                Error::Unsupported,
                format_args!("selected projection stage is missing required parameter {key}"),
            )
        })
    }

    fn required_alias_f64(&self, first: &str, second: &str) -> Result<f64> {
        let budget = self.parameters.preparation();

        match (self.parameters.value(first), self.parameters.value(second)) {
            (Some(_), Some(_)) => Err(budget.error(
                Error::Unsupported,
                format_args!("selected projection stage supplies both {first} and {second}"),
            )),
            (Some(value), None) | (None, Some(value)) => parse_finite(first, value, budget),
            (None, None) => Err(budget.error(
                Error::Unsupported,
                format_args!("selected projection stage is missing required parameter {first}"),
            )),
        }
    }

    fn optional_f64(&self, key: &str) -> Result<Option<f64>> {
        let budget = self.parameters.preparation();

        self.parameters
            .value(key)
            .map(|value| parse_finite(key, value, budget))
            .transpose()
    }
}

fn parse_finite(key: &str, value: &str, budget: &Preparation) -> Result<f64> {
    let parsed = value.parse::<f64>().map_err(|_| {
        budget.error(
            Error::Unsupported,
            format_args!("selected projection parameter {key}={value:?} is not numeric"),
        )
    })?;
    if !parsed.is_finite() {
        return Err(budget.error(
            Error::Unsupported,
            format_args!("selected projection parameter {key} must be finite"),
        ));
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests;
