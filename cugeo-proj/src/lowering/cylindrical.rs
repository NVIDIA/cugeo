// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::stage_parameters::{Fault, InverseToken, StageParameters, Syntax};
use crate::cuda_arguments::{CylindricalParameters, CylindricalProfile};
use crate::lowering::common::WGS84_NORMALIZED_MERIDIONAL_POLE;
use crate::lowering::ProjectionProfile;
use crate::operation::Method;
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::{Error, Result};

const WGS84_A: f64 = 6_378_137.0;
const WGS84_F: f64 = 1.0 / 298.257_223_563;
const LONGITUDE_MIN: f64 = -180.0;
const LONGITUDE_MAX: f64 = 180.0;

const MERCATOR_B_PROFILE_ID: &str = "epsg-3994-mercator-variant-b";
const MERCATOR_B_LAT_TS: f64 = -41.0;
const MERCATOR_B_LON_0: f64 = 100.0;
const MERCATOR_LATITUDE_MIN: f64 = -89.0;
const MERCATOR_LATITUDE_MAX: f64 = 89.0;

const EQC_PROFILE_ID: &str = "custom-eqc-lat-ts-30";
const EQC_LAT_TS: f64 = 30.0;
const EQC_LON_0: f64 = 15.0;
const EQC_X_0: f64 = 200_000.0;
const EQC_Y_0: f64 = -100_000.0;
const EQC_LATITUDE_MIN: f64 = -90.0;
const EQC_LATITUDE_MAX: f64 = 90.0;
const EQC_INVERSE_X_MIN: f64 = -17_167_530.445_161_37;
const EQC_INVERSE_X_MAX: f64 = 17_567_530.445_161_37;

/// Lower the two cylindrical profiles added after the original fixed-EPSG
/// cylindrical path. Other projection tokens are left for the later family modules.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    match stage.projection.as_str() {
        "merc" => lower_mercator_b(stage, direction, budget).map(Some),
        "eqc" => lower_eqc_lat_ts_30(stage, direction, budget).map(Some),
        _ => Ok(None),
    }
}

fn lower_mercator_b(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    validate_direction(stage, direction, budget)?;
    let parameters = CylindricalStage::parse(stage, budget)?;
    parameters.require_exact_keys(stage, &["proj", "lat_ts", "lon_0", "x_0", "y_0", "ellps"])?;
    parameters.require_text(stage, "ellps", "WGS84")?;
    parameters.require_number(stage, "lat_ts", MERCATOR_B_LAT_TS)?;
    parameters.require_number(stage, "lon_0", MERCATOR_B_LON_0)?;
    parameters.require_number(stage, "x_0", 0.0)?;
    parameters.require_number(stage, "y_0", 0.0)?;

    let es = WGS84_F * (2.0 - WGS84_F);
    let e = es.sqrt();
    let phi_ts = MERCATOR_B_LAT_TS.to_radians();
    let sin_phi_ts = phi_ts.sin();
    let k0 = phi_ts.cos() / (1.0 - es * sin_phi_ts * sin_phi_ts).sqrt();
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(unsupported_setup(
            stage,
            "derived Mercator variant B scale factor is not finite and positive",
            budget,
        ));
    }

    let x_limit = WGS84_A * k0 * std::f64::consts::PI;
    let y_min = WGS84_A * k0 * mercator_isometric_latitude(MERCATOR_LATITUDE_MIN, e);
    let y_max = WGS84_A * k0 * mercator_isometric_latitude(MERCATOR_LATITUDE_MAX, e);
    let mut cuda_parameters = common_parameters(Method::Mercator);
    cuda_parameters.profile = CylindricalProfile::MercatorVariantB;
    cuda_parameters.eccentricity = e;
    cuda_parameters.scale_factor = k0;
    cuda_parameters.central_meridian_radians = MERCATOR_B_LON_0.to_radians();
    cuda_parameters.forward_latitude_degrees = (MERCATOR_LATITUDE_MIN, MERCATOR_LATITUDE_MAX);
    cuda_parameters.inverse_easting_metres = (-x_limit, x_limit);
    cuda_parameters.inverse_northing_metres = (y_min, y_max);
    cuda_parameters.inverse_scale_factor = 1.0 / k0;
    let cuda = cuda_parameters.pack(direction)?;

    Ok(ProjectionProfile {
        profile_id: budget.string(MERCATOR_B_PROFILE_ID)?,
        base_geographic_crs: budget.string("EPSG:4326")?,
        method: Method::Mercator,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [1.0, 1.0],
        domain: budget.object([
            ("profile", budget.value(&(MERCATOR_B_PROFILE_ID))?),
            (
                "axis_units",
                budget.value(&("longitude-latitude degrees <-> easting-northing metres"))?,
            ),
            (
                "longitude_representation_degrees",
                budget.array([
                    budget.value(&(LONGITUDE_MIN))?,
                    budget.value(&(LONGITUDE_MAX))?,
                ])?,
            ),
            (
                "latitude_degrees",
                budget.array([
                    budget.value(&(MERCATOR_LATITUDE_MIN))?,
                    budget.value(&(MERCATOR_LATITUDE_MAX))?,
                ])?,
            ),
            (
                "inverse_easting_metres",
                budget.array([budget.value(&(-x_limit))?, budget.value(&(x_limit))?])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([budget.value(&(y_min))?, budget.value(&(y_max))?])?,
            ),
            ("variant", budget.value(&("EPSG:9805-B"))?),
            (
                "standard_parallel_degrees",
                budget.value(&(MERCATOR_B_LAT_TS))?,
            ),
            (
                "central_meridian_degrees",
                budget.value(&(MERCATOR_B_LON_0))?,
            ),
        ])?,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

fn lower_eqc_lat_ts_30(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    validate_direction(stage, direction, budget)?;
    let parameters = CylindricalStage::parse(stage, budget)?;
    parameters.require_exact_keys(
        stage,
        &["proj", "lat_ts", "lat_0", "lon_0", "x_0", "y_0", "ellps"],
    )?;
    parameters.require_text(stage, "ellps", "WGS84")?;
    parameters.require_number(stage, "lat_ts", EQC_LAT_TS)?;
    parameters.require_number(stage, "lat_0", 0.0)?;
    parameters.require_number(stage, "lon_0", EQC_LON_0)?;
    parameters.require_number(stage, "x_0", EQC_X_0)?;
    parameters.require_number(stage, "y_0", EQC_Y_0)?;

    let phi_ts = EQC_LAT_TS.to_radians();
    let cos_lat_ts = phi_ts.cos();
    if !cos_lat_ts.is_finite() || cos_lat_ts <= 0.0 {
        return Err(unsupported_setup(
            stage,
            "derived EQC cosine of standard parallel is not finite and positive",
            budget,
        ));
    }
    let es = WGS84_F * (2.0 - WGS84_F);
    let e = es.sqrt();
    let longitude_scale = cos_lat_ts / (1.0 - es * phi_ts.sin().powi(2)).sqrt();
    if !longitude_scale.is_finite() || longitude_scale <= 0.0 {
        return Err(unsupported_setup(
            stage,
            "derived EQC normalized parallel radius is not finite and positive",
            budget,
        ));
    }
    let y_extent = WGS84_A * WGS84_NORMALIZED_MERIDIONAL_POLE;
    let y_min = EQC_Y_0 - y_extent;
    let y_max = EQC_Y_0 + y_extent;
    let mut cuda_parameters = common_parameters(Method::EquidistantCylindrical);
    cuda_parameters.eccentricity = e;
    cuda_parameters.scale_factor = longitude_scale;
    cuda_parameters.central_meridian_radians = EQC_LON_0.to_radians();
    cuda_parameters.false_easting_metres = EQC_X_0;
    cuda_parameters.false_northing_metres = EQC_Y_0;
    cuda_parameters.cosine_standard_parallel = cos_lat_ts;
    cuda_parameters.forward_latitude_degrees = (EQC_LATITUDE_MIN, EQC_LATITUDE_MAX);
    cuda_parameters.inverse_easting_metres = (EQC_INVERSE_X_MIN, EQC_INVERSE_X_MAX);
    cuda_parameters.inverse_northing_metres = (y_min, y_max);
    cuda_parameters.inverse_scale_factor = 1.0 / longitude_scale;
    let cuda = cuda_parameters.pack(direction)?;

    Ok(ProjectionProfile {
        profile_id: budget.string(EQC_PROFILE_ID)?,
        base_geographic_crs: budget.string("EPSG:4326")?,
        method: Method::EquidistantCylindrical,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [1.0, 1.0],
        domain: budget.object([
            ("profile", budget.value(&(EQC_PROFILE_ID))?),
            (
                "axis_units",
                budget.value(&("longitude-latitude degrees <-> easting-northing metres"))?,
            ),
            (
                "longitude_representation_degrees",
                budget.array([
                    budget.value(&(LONGITUDE_MIN))?,
                    budget.value(&(LONGITUDE_MAX))?,
                ])?,
            ),
            (
                "latitude_degrees",
                budget.array([
                    budget.value(&(EQC_LATITUDE_MIN))?,
                    budget.value(&(EQC_LATITUDE_MAX))?,
                ])?,
            ),
            (
                "inverse_easting_metres",
                budget.array([
                    budget.value(&(EQC_INVERSE_X_MIN))?,
                    budget.value(&(EQC_INVERSE_X_MAX))?,
                ])?,
            ),
            (
                "inverse_northing_metres",
                budget.array([budget.value(&(y_min))?, budget.value(&(y_max))?])?,
            ),
            ("standard_parallel_degrees", budget.value(&(EQC_LAT_TS))?),
            ("central_meridian_degrees", budget.value(&(EQC_LON_0))?),
            ("false_easting_metres", budget.value(&(EQC_X_0))?),
            ("false_northing_metres", budget.value(&(EQC_Y_0))?),
        ])?,
        cuda: Some(cuda),
        transverse_mercator: None,
    })
}

fn common_parameters(method: Method) -> CylindricalParameters {
    CylindricalParameters {
        method,
        profile: CylindricalProfile::Generic,
        semi_major_metres: WGS84_A,
        eccentricity: 0.0,
        scale_factor: 1.0,
        central_meridian_radians: 0.0,
        false_easting_metres: 0.0,
        false_northing_metres: 0.0,
        cosine_standard_parallel: 1.0,
        forward_longitude_degrees: (LONGITUDE_MIN, LONGITUDE_MAX),
        forward_latitude_degrees: (0.0, 0.0),
        inverse_easting_metres: (0.0, 0.0),
        inverse_northing_metres: (0.0, 0.0),
        inverse_semi_major: 1.0 / WGS84_A,
        inverse_scale_factor: 1.0,
    }
}

fn mercator_isometric_latitude(latitude_degrees: f64, eccentricity: f64) -> f64 {
    let phi = latitude_degrees.to_radians();
    phi.tan().asinh() - eccentricity * (eccentricity * phi.sin()).atanh()
}

fn validate_direction(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<()> {
    if direction == Direction::Composition {
        return Err(unsupported_setup(
            stage,
            "a projection stage cannot use composition as its stage direction",
            budget,
        ));
    }
    if stage.inverse != (direction == Direction::Inverse) {
        return Err(unsupported_setup(
            stage,
            "normalized inv flag does not match the requested native stage direction",
            budget,
        ));
    }
    Ok(())
}

struct CylindricalStage<'a> {
    parameters: StageParameters<'a>,
}

impl<'a> CylindricalStage<'a> {
    fn parse(stage: &'a SelectedOperationStage, budget: &'a Preparation) -> Result<Self> {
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
                Fault::EmptyValue { key } | Fault::Duplicate { key } => unsupported_setup(
                    stage,
                    format_args!("empty or duplicate parameter {key}"),
                    budget,
                ),
            },
            budget,
        )?;
        if parameters.inverse() != stage.inverse {
            return Err(unsupported_setup(
                stage,
                "normalized inv flag disagrees with selected stage metadata",
                budget,
            ));
        }
        if parameters.value("proj") != Some(stage.projection.as_str()) {
            return Err(unsupported_setup(
                stage,
                "normalized proj parameter disagrees with selected stage metadata",
                budget,
            ));
        }
        Ok(Self { parameters })
    }

    fn require_exact_keys(&self, stage: &SelectedOperationStage, expected: &[&str]) -> Result<()> {
        let budget = self.parameters.preparation();

        let actual = budget.collect(self.parameters.keys())?;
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

    fn require_text(
        &self,
        stage: &SelectedOperationStage,
        key: &str,
        expected: &str,
    ) -> Result<()> {
        let budget = self.parameters.preparation();

        if self.parameters.value(key) != Some(expected) {
            return Err(unsupported_setup(
                stage,
                format_args!("requires {key}={expected}"),
                budget,
            ));
        }
        Ok(())
    }

    fn require_number(
        &self,
        stage: &SelectedOperationStage,
        key: &str,
        expected: f64,
    ) -> Result<()> {
        let budget = self.parameters.preparation();

        let text = self.parameters.value(key).ok_or_else(|| {
            unsupported_setup(stage, format_args!("missing parameter {key}"), budget)
        })?;
        let value = text.parse::<f64>().map_err(|_| {
            unsupported_setup(
                stage,
                format_args!("parameter {key} is not numeric"),
                budget,
            )
        })?;
        if !value.is_finite() || value != expected {
            return Err(unsupported_setup(
                stage,
                format_args!("requires {key}={expected}"),
                budget,
            ));
        }
        Ok(())
    }
}

fn unsupported_setup(
    stage: &SelectedOperationStage,
    reason: impl std::fmt::Display,
    budget: &Preparation,
) -> Error {
    budget.error(
        Error::Unsupported,
        format_args!(
            "unsupported extended cylindrical setup in selected PROJ stage {:?}: {reason}",
            stage.definition
        ),
    )
}

#[cfg(test)]
mod tests;
