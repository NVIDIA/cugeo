// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::stage_parameters::{Fault, InverseToken, StageParameters, Syntax};

use crate::cuda_arguments::{
    DomainBounds, GeostationaryParameters, GeostationarySweep, KrovakOrientation, KrovakParameters,
    ObliqueMercatorParameters, ObliqueMercatorVariant as OmercVariant,
};
use crate::lowering::ProjectionProfile;
use crate::operation::{CudaPlanWire, Method};
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const GEOS_HEIGHT: f64 = 35_785_831.0;
// This is the fp64 representation guard used by the inspected native CUDA
// baseline. It is deliberately a plan constant so qualification can tighten
// the conditioned inverse domain without changing the row kernel ABI.
// Independent dense visible-disk and boundary validation establishes this
// unit-vector discriminant as the closest inverse band that retains the
// one-micrometre fp64 agreement contract on both sweep variants.
const GEOS_MINIMUM_UNIT_DISCRIMINANT: f64 = 1.0e-4;

const KROVAK_A: f64 = 6_377_397.155;
const KROVAK_E: f64 = 0.081_696_831_215_255_84;
const KROVAK_B: f64 = 1.000_597_498_371_541_3;
const KROVAK_K: f64 = 1.003_419_163_966_570_6;
const KROVAK_N: f64 = 0.979_924_704_620_829_9;
const KROVAK_R0_NORM: f64 = 0.203_537_426_488_329_54;
const KROVAK_TAN_HALF_P: f64 = 9.931_008_767_325_91;
const KROVAK_SIN_ALPHA_C: f64 = 0.504_348_889_813_645_8;
const KROVAK_COS_ALPHA_C: f64 = 0.863_499_969_509_983_9;
const KROVAK_LAMBDA_0: f64 = 0.433_423_430_911_925_14;

/// Lower one exact normalized PROJ projection stage from the specialized catalog.
///
/// `None` means the stage belongs to another family. A recognized family with
/// parameters, variant, datum, or axis semantics outside the registered
/// profile is an error; lowering never silently substitutes a nearby profile.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    if !matches!(
        stage.projection.as_str(),
        "omerc" | "somerc" | "krovak" | "geos"
    ) {
        return Ok(None);
    }
    if direction == Direction::Composition {
        return Err(Error::Unsupported(
            "a single CUDA projection stage cannot have composition direction".into(),
        ));
    }
    if stage.inverse != (direction == Direction::Inverse) {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} does not match requested {direction:?} direction",
                stage.definition
            ),
        ));
    }

    let tokens = StageTokens::parse(stage, budget)?;
    if tokens.has_flag("inv") != stage.inverse {
        return Err(tokens.unsupported("the normalized inv flag disagrees with stage metadata"));
    }
    let profile = match stage.projection.as_str() {
        "omerc" | "somerc" => lower_oblique_mercator(&tokens, direction, budget)?,
        "krovak" => lower_krovak(&tokens, direction, budget)?,
        "geos" => lower_geostationary(&tokens, direction, budget)?,
        _ => unreachable!("recognized specialized projection"),
    };
    Ok(Some(profile))
}

fn lower_oblique_mercator(
    tokens: &StageTokens,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    tokens.require_only(&[
        "proj", "inv", "step", "no_uoff", "lat_0", "lonc", "lon_0", "alpha", "gamma", "k", "k_0",
        "x_0", "y_0", "ellps",
    ])?;
    tokens.require_text("ellps", "WGS84")?;

    let variant = if tokens.projection == "omerc" && tokens.has_flag("no_uoff") {
        tokens.require_absent("lon_0")?;
        tokens.require_absent("k_0")?;
        tokens.require_number("lat_0", 45.309_166_666_666_7)?;
        tokens.require_number("lonc", -86.0)?;
        tokens.require_number("alpha", 337.255_56)?;
        tokens.require_number("gamma", 337.255_56)?;
        tokens.require_number("k", 0.999_6)?;
        tokens.require_number("x_0", 2_546_731.496)?;
        tokens.require_number("y_0", -4_354_009.816)?;
        OmercVariant::A
    } else if tokens.projection == "somerc" && !tokens.has("no_uoff") {
        // PROJ 9 normalizes the catalog's alpha=gamma=90 variant-B Omerc
        // conversion to its exactly equivalent somerc operator. Accept only
        // that complete normalized scalar set; no generic somerc profile is
        // represented by this artifact.
        tokens.require_absent("lonc")?;
        tokens.require_absent("alpha")?;
        tokens.require_absent("gamma")?;
        tokens.require_absent("k")?;
        tokens.require_number("lat_0", 46.952_405_555_555_6)?;
        tokens.require_number("lon_0", 7.439_583_333_333_33)?;
        tokens.require_number("k_0", 1.0)?;
        tokens.require_number("x_0", 2_600_000.0)?;
        tokens.require_number("y_0", 1_200_000.0)?;
        OmercVariant::B
    } else if tokens.projection == "omerc" && !tokens.has("no_uoff") {
        // Keep compatibility with PROJ versions that retain the original
        // operator instead of spelling the selected stage as somerc.
        tokens.require_absent("lon_0")?;
        tokens.require_absent("k_0")?;
        tokens.require_number("lat_0", 46.952_405_555_555_6)?;
        tokens.require_number("lonc", 7.439_583_333_333_33)?;
        tokens.require_number("alpha", 90.0)?;
        tokens.require_number("gamma", 90.0)?;
        tokens.require_number("k", 1.0)?;
        tokens.require_number("x_0", 2_600_000.0)?;
        tokens.require_number("y_0", 1_200_000.0)?;
        OmercVariant::B
    } else {
        return Err(tokens.unsupported(
            "Hotine Oblique Mercator stage is not the registered variant A or B profile",
        ));
    };

    let (lat_c_degrees, lon_c_degrees, alpha_degrees, gamma_degrees, k0, x0, y0) = match variant {
        OmercVariant::A => (
            tokens.number("lat_0")?,
            tokens.number("lonc")?,
            tokens.number("alpha")?,
            tokens.number("gamma")?,
            tokens.number("k")?,
            tokens.number("x_0")?,
            tokens.number("y_0")?,
        ),
        OmercVariant::B => (
            tokens.number("lat_0")?,
            tokens.number_or("lonc", "lon_0")?,
            tokens.number_or_default("alpha", 90.0)?,
            tokens.number_or_default("gamma", 90.0)?,
            tokens.number_or("k", "k_0")?,
            tokens.number("x_0")?,
            tokens.number("y_0")?,
        ),
    };

    let f = WGS84_F;
    let eccentricity_squared = f * (2.0 - f);
    let eccentricity = eccentricity_squared.sqrt();
    let phi_c = lat_c_degrees.to_radians();
    let lambda_c = lon_c_degrees.to_radians();
    let alpha = alpha_degrees.to_radians();
    let gamma = gamma_degrees.to_radians();
    let (sin_phi_c, cos_phi_c) = phi_c.sin_cos();
    let one_minus_es = 1.0 - eccentricity_squared;
    let b = (1.0 + eccentricity_squared * cos_phi_c.powi(4) / one_minus_es).sqrt();
    let centre_denominator = 1.0 - eccentricity_squared * sin_phi_c * sin_phi_c;
    let a_norm = b * k0 * one_minus_es.sqrt() / centre_denominator;
    let e_sin_c = eccentricity * sin_phi_c;
    let t_c = (std::f64::consts::FRAC_PI_4 - 0.5 * phi_c).tan()
        * ((1.0 + e_sin_c) / (1.0 - e_sin_c)).powf(0.5 * eccentricity);
    let mut d = b * one_minus_es.sqrt() / (cos_phi_c * centre_denominator.sqrt());
    let mut d_squared = d * d;
    if d_squared < 1.0 {
        d = 1.0;
        d_squared = 1.0;
    }
    let latitude_sign = if phi_c >= 0.0 { 1.0 } else { -1.0 };
    let f_snyder = d + latitude_sign * (d_squared - 1.0).sqrt();
    let h = f_snyder * t_c.powf(b);
    let g = 0.5 * (f_snyder - 1.0 / f_snyder);
    // The alpha=90 variant lands on the inverse-trig endpoint within a few
    // setup-time ulps. Clamp only after matching that exact registered input.
    let gamma_0 = (alpha.sin() / d).clamp(-1.0, 1.0).asin();
    let lambda_0 = lambda_c - (g * gamma_0.tan()).clamp(-1.0, 1.0).asin() / b;
    let u_offset = match variant {
        OmercVariant::A => 0.0,
        OmercVariant::B if alpha.cos().abs() < 1.0e-12 => {
            latitude_sign * a_norm * (lambda_c - lambda_0)
        }
        OmercVariant::B => {
            latitude_sign * (a_norm / b) * (d_squared - 1.0).sqrt().atan2(alpha.cos())
        }
    };

    let (lon_min, lon_max, lat_min, lat_max, x_min, x_max, y_min, y_max) = match variant {
        OmercVariant::A => (
            -90.42, -82.13, 41.69, 48.32, 100_000.0, 850_000.0, 100_000.0, 900_000.0,
        ),
        OmercVariant::B => (
            5.96,
            10.49,
            45.82,
            47.81,
            2_450_000.0,
            2_870_000.0,
            1_040_000.0,
            1_340_000.0,
        ),
    };

    let cuda = ObliqueMercatorParameters {
        semi_major_metres: WGS84_A,
        eccentricity,
        b,
        normalized_a: a_norm,
        h,
        sine_gamma_zero: gamma_0.sin(),
        cosine_gamma_zero: gamma_0.cos(),
        sine_gamma_c: gamma.sin(),
        cosine_gamma_c: gamma.cos(),
        u_offset,
        adjusted_central_meridian_radians: lambda_0,
        false_easting_metres: x0,
        false_northing_metres: y0,
        variant,
        azimuth_initial_line_radians: alpha,
        rectified_grid_angle_radians: gamma,
        domain: DomainBounds {
            longitude_degrees: (lon_min, lon_max),
            latitude_degrees: (lat_min, lat_max),
            projected_x: (x_min, x_max),
            projected_y: (y_min, y_max),
        },
    }
    .pack(direction)?;
    profile(
        match variant {
            OmercVariant::A => "custom-hotine-oblique-mercator-a-michigan",
            OmercVariant::B => "custom-hotine-oblique-mercator-b-swiss",
        },
        Method::ObliqueMercator,
        direction,
        cuda,
        budget.object([
            ("variant", budget.value(&(variant.name()))?),
            (
                "longitude_degrees",
                budget.array([budget.value(&(lon_min))?, budget.value(&(lon_max))?])?,
            ),
            (
                "latitude_degrees",
                budget.array([budget.value(&(lat_min))?, budget.value(&(lat_max))?])?,
            ),
            (
                "inverse_easting_metres",
                budget.array([budget.value(&(x_min))?, budget.value(&(x_max))?])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([budget.value(&(y_min))?, budget.value(&(y_max))?])?,
            ),
        ])?,
        budget,
    )
}

fn lower_krovak(
    tokens: &StageTokens,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    tokens.require_only(&[
        "proj", "inv", "step", "axis", "lat_0", "lon_0", "alpha", "k", "x_0", "y_0", "ellps",
    ])?;
    tokens.require_text("ellps", "bessel")?;
    tokens.require_number("lat_0", 49.5)?;
    tokens.require_number("lon_0", 24.833_333_333_333_3)?;
    tokens.require_number("alpha", 30.288_139_752_777_8)?;
    tokens.require_number("k", 0.999_9)?;
    tokens.require_number("x_0", 0.0)?;
    tokens.require_number("y_0", 0.0)?;

    let regular = match tokens.optional_text("axis")? {
        Some("swu") => true,
        None => false,
        Some(_) => return Err(tokens.unsupported("unsupported Krovak projected-axis convention")),
    };
    let (profile_id, axis_sign, x_min, x_max, y_min, y_max) = if regular {
        (
            "epsg-5513-krovak-projection-stage",
            -1.0,
            850_000.0,
            1_400_000.0,
            100_000.0,
            1_000_000.0,
        )
    } else {
        (
            "epsg-5514-krovak-north-oriented-projection-stage",
            1.0,
            -1_000_000.0,
            -100_000.0,
            -1_400_000.0,
            -850_000.0,
        )
    };

    // These constants reproduce PROJ's historical Krovak/Bessel setup. They
    // intentionally do not use the modern Bessel flattening derivation, which
    // consumes essentially the entire one-micrometre error budget.
    let cuda = KrovakParameters {
        semi_major_metres: KROVAK_A,
        eccentricity: KROVAK_E,
        b: KROVAK_B,
        scale_factor: KROVAK_K,
        cone_constant: KROVAK_N,
        normalized_origin_radius: KROVAK_R0_NORM,
        tangent_half_p: KROVAK_TAN_HALF_P,
        sine_alpha_c: KROVAK_SIN_ALPHA_C,
        cosine_alpha_c: KROVAK_COS_ALPHA_C,
        central_meridian_radians: KROVAK_LAMBDA_0,
        x_offset_metres: -0.0,
        y_offset_metres: -0.0,
        orientation: if regular {
            KrovakOrientation::Regular
        } else {
            KrovakOrientation::NorthOriented
        },
        easting_axis_sign: axis_sign,
        northing_axis_sign: axis_sign,
        offset_convention: -1.0,
        domain: DomainBounds {
            longitude_degrees: (12.09, 22.56),
            latitude_degrees: (47.73, 51.06),
            projected_x: (x_min, x_max),
            projected_y: (y_min, y_max),
        },
    }
    .pack(direction)?;
    profile(
        profile_id,
        Method::Krovak,
        direction,
        cuda,
        budget.object([
            (
                "orientation",
                budget.value(&(if regular { "regular" } else { "north-oriented" }))?,
            ),
            ("geographic_datum", budget.value(&("EPSG:4156"))?),
            (
                "longitude_degrees",
                budget.array([budget.value(&(12.09))?, budget.value(&(22.56))?])?,
            ),
            (
                "latitude_degrees",
                budget.array([budget.value(&(47.73))?, budget.value(&(51.06))?])?,
            ),
            (
                "inverse_first_ordinate_metres",
                budget.array([budget.value(&(x_min))?, budget.value(&(x_max))?])?,
            ),
            (
                "inverse_second_ordinate_metres",
                budget.array([budget.value(&(y_min))?, budget.value(&(y_max))?])?,
            ),
        ])?,
        budget,
    )
}

fn lower_geostationary(
    tokens: &StageTokens,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    tokens.require_only(&[
        "proj", "inv", "step", "sweep", "lon_0", "h", "x_0", "y_0", "ellps",
    ])?;
    tokens.require_text("ellps", "WGS84")?;
    tokens.require_number("lon_0", 0.0)?;
    tokens.require_number("h", GEOS_HEIGHT)?;
    tokens.require_number("x_0", 0.0)?;
    tokens.require_number("y_0", 0.0)?;
    let sweep = match tokens.optional_text("sweep")? {
        Some("x") => GeostationarySweep::X,
        Some("y") | None => GeostationarySweep::Y,
        Some(_) => return Err(tokens.unsupported("geostationary sweep must be x or y")),
    };

    let polar_radius = WGS84_A * (1.0 - WGS84_F);
    let scan_limit = GEOS_HEIGHT * std::f64::consts::FRAC_PI_2;
    let cuda = GeostationaryParameters {
        semi_major_metres: WGS84_A,
        satellite_height_metres: GEOS_HEIGHT,
        satellite_distance_metres: GEOS_HEIGHT + WGS84_A,
        equatorial_radius_squared: WGS84_A * WGS84_A,
        polar_radius_squared: polar_radius * polar_radius,
        central_meridian_radians: 0.0,
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        sweep,
        minimum_unit_vector_discriminant: GEOS_MINIMUM_UNIT_DISCRIMINANT,
        domain: DomainBounds {
            longitude_degrees: (-180.0, 180.0),
            latitude_degrees: (-90.0, 90.0),
            projected_x: (-scan_limit, scan_limit),
            projected_y: (-scan_limit, scan_limit),
        },
    }
    .pack(direction)?;
    let sweep_name = if sweep == GeostationarySweep::X {
        "x"
    } else {
        "y"
    };
    profile(
        if sweep == GeostationarySweep::X {
            "custom-geos-sweep-x"
        } else {
            "custom-geos-sweep-y"
        },
        Method::Geostationary,
        direction,
        cuda,
        budget.object([
            ("sweep", budget.value(&(sweep_name))?),
            (
                "longitude_degrees",
                budget.array([budget.value(&(-180.0))?, budget.value(&(180.0))?])?,
            ),
            (
                "latitude_degrees",
                budget.array([budget.value(&(-90.0))?, budget.value(&(90.0))?])?,
            ),
            ("forward_predicate", budget.value(&("H*vx-a^2 >= 0"))?),
            (
                "inverse_unit_vector_discriminant_minimum",
                budget.value(&(GEOS_MINIMUM_UNIT_DISCRIMINANT))?,
            ),
            (
                "inverse_easting_metres",
                budget.array([budget.value(&(-scan_limit))?, budget.value(&(scan_limit))?])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([budget.value(&(-scan_limit))?, budget.value(&(scan_limit))?])?,
            ),
        ])?,
        budget,
    )
}

fn profile(
    profile_id: &str,
    method: Method,
    direction: Direction,
    cuda: CudaPlanWire,
    mut domain: serde_json::Value,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    budget.insert(
        domain
            .as_object_mut()
            .expect("specialized profile domains are JSON objects"),
        "profile",
        budget.text(profile_id)?,
    )?;
    Ok(ProjectionProfile {
        profile_id: budget.string(profile_id)?,
        base_geographic_crs: if method == Method::Krovak {
            budget.string("EPSG:4156")?
        } else {
            budget.string("EPSG:4326")?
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

impl OmercVariant {
    fn name(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
        }
    }
}

struct StageTokens<'a> {
    projection: &'a str,
    parameters: StageParameters<'a>,
    definition: &'a str,
}

impl<'a> StageTokens<'a> {
    fn parse(stage: &'a SelectedOperationStage, budget: &'a Preparation) -> Result<Self> {
        const SYNTAX: Syntax = Syntax {
            strip_every_plus: true,
            ignored: &[""],
            inverse: InverseToken::Plain,
            flags: true,
            reject_empty_values: false,
        };
        let parameters = StageParameters::parse(
            &stage.definition,
            SYNTAX,
            |fault| match fault {
                Fault::Duplicate { key } => budget.error(
                    Error::Unsupported,
                    format_args!(
                        "selected PROJ stage {:?} repeats token {key:?}",
                        stage.definition
                    ),
                ),
                Fault::Bare { .. } | Fault::RepeatedInverse | Fault::EmptyValue { .. } => {
                    unreachable!("this syntax keeps bare tokens as flags and accepts empty values")
                }
            },
            budget,
        )?;
        let projection = parameters.value("proj").ok_or_else(|| {
            budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} has no proj token",
                    stage.definition
                ),
            )
        })?;
        if projection != stage.projection {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage projection {:?} disagrees with definition {:?}",
                    stage.projection, stage.definition
                ),
            ));
        }
        Ok(Self {
            projection,
            parameters,
            definition: &stage.definition,
        })
    }

    fn require_only(&self, allowed: &[&str]) -> Result<()> {
        if let Some(key) = self.parameters.keys().find(|key| !allowed.contains(key)) {
            return Err(self.unsupported(format_args!("unsupported PROJ token {key:?}")));
        }
        Ok(())
    }

    fn has(&self, key: &str) -> bool {
        self.parameters.contains(key)
    }

    fn has_flag(&self, key: &str) -> bool {
        self.parameters.entry(key) == Some(None)
    }

    fn require_absent(&self, key: &str) -> Result<()> {
        if self.has(key) {
            Err(self.unsupported(format_args!("unexpected PROJ token {key:?}")))
        } else {
            Ok(())
        }
    }

    fn optional_text(&self, key: &str) -> Result<Option<&'a str>> {
        match self.parameters.entry(key) {
            None => Ok(None),
            Some(Some(value)) => Ok(Some(value)),
            Some(None) => {
                Err(self.unsupported(format_args!("PROJ token {key:?} requires a value")))
            }
        }
    }

    fn require_text(&self, key: &str, expected: &str) -> Result<()> {
        match self.optional_text(key)? {
            Some(actual) if actual == expected => Ok(()),
            Some(actual) => Err(self.unsupported(format_args!(
                "PROJ token {key:?} is {actual:?}, expected {expected:?}"
            ))),
            None => Err(self.unsupported(format_args!("required PROJ token {key:?} is absent"))),
        }
    }

    fn number(&self, key: &str) -> Result<f64> {
        let value = self.optional_text(key)?.ok_or_else(|| {
            self.unsupported(format_args!(
                "required numeric PROJ token {key:?} is absent"
            ))
        })?;
        let parsed = value.parse::<f64>().map_err(|_| {
            self.unsupported(format_args!("PROJ token {key:?} is not a finite number"))
        })?;
        if parsed.is_finite() {
            Ok(parsed)
        } else {
            Err(self.unsupported(format_args!("PROJ token {key:?} is not finite")))
        }
    }

    fn number_or(&self, first: &str, second: &str) -> Result<f64> {
        match (self.has(first), self.has(second)) {
            (true, false) => self.number(first),
            (false, true) => self.number(second),
            _ => Err(self.unsupported(format_args!(
                "exactly one of PROJ tokens {first:?} and {second:?} is required"
            ))),
        }
    }

    fn number_or_default(&self, key: &str, default: f64) -> Result<f64> {
        if self.has(key) {
            self.number(key)
        } else {
            Ok(default)
        }
    }

    fn require_number(&self, key: &str, expected: f64) -> Result<()> {
        let actual = self.number(key)?;
        // PROJ's normalized pipeline is decimal text, so allow its final few
        // printed bits while keeping fixed integer-valued parameters exact at
        // their meaningful scale.
        let tolerance = 16.0 * f64::EPSILON * expected.abs().max(1.0);
        if (actual - expected).abs() <= tolerance {
            Ok(())
        } else {
            Err(self.unsupported(format_args!(
                "PROJ token {key:?} is {actual:?}, expected {expected:?}"
            )))
        }
    }

    fn unsupported(&self, reason: impl std::fmt::Display) -> Error {
        let budget = self.parameters.preparation();

        budget.error(
            Error::Unsupported,
            format_args!(
                "{reason}; selected specialized stage was {:?}",
                self.definition
            ),
        )
    }
}

#[cfg(test)]
mod tests;
