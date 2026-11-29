// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::stage_parameters::{Fault, InverseToken, StageParameters, Syntax};

use crate::cuda_arguments::GeneralTmercParameters;
use crate::lowering::{CrsIdentity, ProjectionProfile};
use crate::operation::Method;
use crate::plan::{Direction, SelectedOperationStage};
use crate::proj::crs::preparation::Preparation;
use crate::proj::TransverseMercatorAlgorithm;
use crate::{Error, Result};
use serde::Serialize;

const WGS84_A: f64 = 6_378_137.0;
pub(crate) const WGS84_F: f64 = 1.0 / 298.257_223_563;
const GRS80_F: f64 = 1.0 / 298.257_222_101;
pub(crate) const UTM_SCALE: f64 = 0.9996;
pub(crate) const GRS80_UTM_PROFILE_ID: &str = "grs80-utm";
const INTERNATIONAL_FOOT_TO_METRE: f64 = 0.3048;
const US_SURVEY_FOOT_TO_METRE: f64 = 1200.0 / 3937.0;
const ENG_SAGER_CE_LIMIT: f64 = 2.623_395_162_778;

const CUSTOM_FOOT_CRS: &str =
    "+proj=tmerc +lat_0=10.25 +lon_0=93.25 +k=0.9999428 +x_0=304800 +y_0=304800 +datum=WGS84 +units=ft +type=crs";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CatalogProfile {
    Epsg7777,
    Epsg8035,
    CustomInternationalFoot,
}

#[derive(Clone, Copy)]
struct ProfileSpec {
    catalog: CatalogProfile,
    id: &'static str,
    latitude_origin_degrees: f64,
    longitude_origin_degrees: f64,
    scale: f64,
    false_easting_metres: f64,
    false_northing_metres: f64,
    unit_to_metre: f64,
    longitude_bounds: (f64, f64),
    latitude_bounds: (f64, f64),
    inverse_x_bounds: (f64, f64),
    inverse_y_bounds: (f64, f64),
}

const EPSG_7777: ProfileSpec = ProfileSpec {
    catalog: CatalogProfile::Epsg7777,
    id: "epsg-7777-andaman-nicobar-tmerc",
    latitude_origin_degrees: 10.25,
    longitude_origin_degrees: 93.25,
    scale: 0.999_942_8,
    false_easting_metres: 1_000_000.0,
    false_northing_metres: 1_000_000.0,
    unit_to_metre: 1.0,
    longitude_bounds: (92.15, 94.33),
    latitude_bounds: (6.7, 13.73),
    inverse_x_bounds: (878_378.922_076_019_9, 1_119_409.526_711_348_7),
    inverse_y_bounds: (607_396.941_378_653_4, 1_385_215.454_688_533),
};

const EPSG_8035: ProfileSpec = ProfileSpec {
    catalog: CatalogProfile::Epsg8035,
    id: "epsg-8035-st-croix-usft-tmerc",
    latitude_origin_degrees: 0.0,
    longitude_origin_degrees: -63.0,
    scale: 0.9996,
    // PROJ normalizes the EPSG false easting from 1,640,416.667 ftUS.
    false_easting_metres: 500_000.000_101_6,
    false_northing_metres: 0.0,
    unit_to_metre: US_SURVEY_FOOT_TO_METRE,
    longitude_bounds: (-62.09, -59.99),
    latitude_bounds: (9.83, 12.34),
    // Independent PROJ image of the full EPSG area perimeter in native US
    // survey feet, expanded outward by one binary64 step.
    inverse_x_bounds: (1_965_021.312_217_710_5, 2_723_736.422_389_329),
    inverse_y_bounds: (3_565_452.466_319_769_6, 4_481_584.569_853_096),
};

const CUSTOM_FOOT: ProfileSpec = ProfileSpec {
    catalog: CatalogProfile::CustomInternationalFoot,
    id: "custom-andaman-international-foot-tmerc",
    latitude_origin_degrees: 10.25,
    longitude_origin_degrees: 93.25,
    scale: 0.999_942_8,
    false_easting_metres: 304_800.0,
    false_northing_metres: 304_800.0,
    unit_to_metre: INTERNATIONAL_FOOT_TO_METRE,
    longitude_bounds: (92.15, 94.33),
    latitude_bounds: (6.7, 13.73),
    inverse_x_bounds: (600_980.715_472_506_6, 1_391_763.539_079_226_8),
    inverse_y_bounds: (-288_067.777_629_089_5, 2_263_830.231_917_758),
};

/// Lower one exact catalogued general Transverse Mercator stage.
///
/// The full selected stage list is required because PROJ expresses external
/// foot units as adjacent `unitconvert` stages. The CUDA runtime currently
/// launches projection stages only, so this lowerer absorbs the exact linear
/// factor into parameters 7 and 8 after verifying its position and direction.
/// `None` means the projection belongs to another family.
pub(crate) fn lower_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    source: &CrsIdentity,
    target: &CrsIdentity,
    selected: &[SelectedOperationStage],
    budget: &Preparation,
) -> Result<Option<ProjectionProfile>> {
    if stage.projection != "tmerc" {
        return Ok(None);
    }
    if direction == Direction::Composition {
        return Err(Error::Unsupported(
            "a single general Transverse Mercator stage cannot have composition direction".into(),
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

    let spec = selected_catalog_profile(source, target, direction)?;
    let tokens = StageTokens::parse(stage, budget)?;
    tokens.require_flag("inv", stage.inverse)?;
    validate_projection_stage(&tokens, spec)?;
    validate_normalization_context(stage, direction, selected, spec, budget)?;

    let latitude_origin_radians = spec.latitude_origin_degrees.to_radians();
    let coefficients = tmerc_coefficients(WGS84_F, spec.scale, latitude_origin_radians);
    let forward_delta_longitude_degrees = (
        spec.longitude_bounds.0 - spec.longitude_origin_degrees,
        spec.longitude_bounds.1 - spec.longitude_origin_degrees,
    );
    let cuda = GeneralTmercParameters {
        semi_major_metres: WGS84_A,
        flattening: WGS84_F,
        scale_factor: spec.scale,
        central_meridian_radians: spec.longitude_origin_degrees.to_radians(),
        latitude_origin_radians,
        false_easting_metres: spec.false_easting_metres,
        false_northing_metres: spec.false_northing_metres,
        x_unit_to_metre: spec.unit_to_metre,
        y_unit_to_metre: spec.unit_to_metre,
        forward_longitude_degrees: spec.longitude_bounds,
        forward_latitude_degrees: spec.latitude_bounds,
        inverse_x: spec.inverse_x_bounds,
        inverse_y: spec.inverse_y_bounds,
        normalized_meridian_quadrant: coefficients.qn,
        normalized_origin_northing: coefficients.zb,
        gaussian_to_geodetic: coefficients.cgb,
        geodetic_to_gaussian: coefficients.cbg,
        ellipsoidal_to_spherical: coefficients.utg,
        spherical_to_ellipsoidal: coefficients.gtu,
        forward_delta_longitude_degrees,
        normalized_easting_limit: ENG_SAGER_CE_LIMIT,
        central_meridian_degrees: spec.longitude_origin_degrees,
        origin_meridian: coefficients.origin_meridian,
    }
    .pack(direction)?;

    let domain = budget.object([
        ("profile", budget.value(&(spec.id))?),
        (
            "longitude_representation_degrees",
            budget.array([
                budget.value(&(spec.longitude_bounds.0))?,
                budget.value(&(spec.longitude_bounds.1))?,
            ])?,
        ),
        (
            "zone_delta_degrees",
            budget.array([
                budget.value(&(forward_delta_longitude_degrees.0))?,
                budget.value(&(forward_delta_longitude_degrees.1))?,
            ])?,
        ),
        (
            "latitude_degrees",
            budget.array([
                budget.value(&(spec.latitude_bounds.0))?,
                budget.value(&(spec.latitude_bounds.1))?,
            ])?,
        ),
        (
            "inverse_x_native_units",
            budget.array([
                budget.value(&(spec.inverse_x_bounds.0))?,
                budget.value(&(spec.inverse_x_bounds.1))?,
            ])?,
        ),
        (
            "inverse_y_native_units",
            budget.array([
                budget.value(&(spec.inverse_y_bounds.0))?,
                budget.value(&(spec.inverse_y_bounds.1))?,
            ])?,
        ),
        ("x_unit_to_metre", budget.value(&(spec.unit_to_metre))?),
        ("y_unit_to_metre", budget.value(&(spec.unit_to_metre))?),
        (
            "normalized_easting_limit",
            budget.value(&(ENG_SAGER_CE_LIMIT))?,
        ),
    ])?;
    Ok(Some(ProjectionProfile {
        profile_id: budget.string(spec.id)?,
        base_geographic_crs: budget.string("EPSG:4326")?,
        method: Method::Utm,
        direction,
        zone: 0,
        south: false,
        projected_unit_to_metre: [spec.unit_to_metre, spec.unit_to_metre],
        domain,
        cuda: Some(cuda),
        transverse_mercator: None,
    }))
}

/// The closed bound on the magnitude of a CUDA GRS80 UTM forward northing,
/// metres. Beyond it a one-ulp difference in the reference's host sine or
/// cosine can move the result by more than the 1e-6 metre contract.
pub(crate) const GRS80_UTM_MAXIMUM_FORWARD_NORTHING_METRES: f64 = 1e8;

/// Lower one zone of UTM on the GRS80 ellipsoid to the fixed-zone UTM kernel.
///
/// Like fixed WGS84 UTM, a row follows PROJ's forward preparation, longitude
/// normalization and Poder/Engsager easting test in either direction, in any
/// zone and hemisphere. The one implementation limit is the CUDA forward
/// northing bound [`GRS80_UTM_MAXIMUM_FORWARD_NORTHING_METRES`].
pub(crate) fn lower_grs80_utm(
    zone: u8,
    south: bool,
    direction: Direction,
    budget: &Preparation,
) -> Result<ProjectionProfile> {
    if !(1..=60).contains(&zone) || direction == Direction::Composition {
        return Err(budget.error(
            Error::InvalidArgument,
            format_args!(
                "GRS80 UTM zone {zone} with direction {direction:?} has no single-stage profile"
            ),
        ));
    }
    let domain = budget.object([
        ("profile", budget.value(&GRS80_UTM_PROFILE_ID)?),
        (
            "forward_northing_metres",
            budget.array([
                budget.value(&-GRS80_UTM_MAXIMUM_FORWARD_NORTHING_METRES)?,
                budget.value(&GRS80_UTM_MAXIMUM_FORWARD_NORTHING_METRES)?,
            ])?,
        ),
    ])?;
    Ok(ProjectionProfile {
        profile_id: budget.string(GRS80_UTM_PROFILE_ID)?,
        base_geographic_crs: budget.string("EPSG:4269")?,
        method: Method::Utm,
        direction,
        zone,
        south,
        projected_unit_to_metre: [1.0, 1.0],
        domain,
        cuda: Some(crate::cuda_arguments::pack_grs80_zone(
            zone, south, direction,
        )?),
        transverse_mercator: None,
    })
}

/// The zone, hemisphere, and ellipsoid of a PROJ `utm` stage.
pub(crate) struct UtmStage {
    pub zone: u8,
    pub south: bool,
    pub ellipsoid: String,
}

/// Read a PROJ `utm` stage. Only `zone`, `south`, `ellps`, `algo`, and
/// `approx` are accepted; `TransverseMercatorSelection::of_stage` reads the
/// last two.
pub(crate) fn parse_utm_stage(
    stage: &SelectedOperationStage,
    direction: Direction,
    budget: &Preparation,
) -> Result<UtmStage> {
    if stage.inverse != (direction == Direction::Inverse) || direction == Direction::Composition {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} does not match requested {direction:?} direction",
                stage.definition
            ),
        ));
    }
    let tokens = StageTokens::parse(stage, budget)?;
    tokens.require_only(&["proj", "inv", "zone", "south", "ellps", "algo", "approx"])?;
    tokens.require_text("proj", "utm")?;
    tokens.require_flag("inv", stage.inverse)?;
    let zone = tokens.number("zone")?;
    if zone.fract() != 0.0 || !(1.0..=60.0).contains(&zone) {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} has UTM zone {zone} outside 1..=60",
                stage.definition
            ),
        ));
    }
    let south = match tokens.parameters.entry("south") {
        None => false,
        Some(None) => true,
        Some(Some(_)) => {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} gives south a value",
                    stage.definition
                ),
            ))
        }
    };
    let ellipsoid = budget.string(tokens.parameters.value("ellps").ok_or_else(|| {
        budget.error(
            Error::Unsupported,
            format_args!(
                "selected PROJ stage {:?} must name its ellipsoid with ellps",
                stage.definition
            ),
        )
    })?)?;
    Ok(UtmStage {
        zone: zone as u8,
        south,
        ellipsoid,
    })
}

/// Where a Transverse Mercator stage's algorithm comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TransverseMercatorOrigin {
    /// The stage's `approx` or `algo` parameter.
    Stage,
    /// The PROJ context's `tmerc_default_algo`.
    ContextDefault,
}

/// The algorithm PROJ runs for one `tmerc` or `utm` stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TransverseMercatorSelection {
    /// The algorithm the stage or the context names.
    pub requested: TransverseMercatorAlgorithm,
    pub origin: TransverseMercatorOrigin,
    /// The algorithm PROJ runs. A requested `auto` runs Poder/Engsager when
    /// the latitude of origin is not 0, the scale factor differs from 1 by
    /// more than 0.01, or the eccentricity squared exceeds 0.1.
    pub effective: TransverseMercatorAlgorithm,
}

impl TransverseMercatorSelection {
    /// PROJ's choice for an ellipsoidal stage, as `tmerc.cpp` makes it:
    /// <https://github.com/OSGeo/PROJ/blob/9.8.1/src/projections/tmerc.cpp>
    pub(crate) fn new(
        explicit: Option<TransverseMercatorAlgorithm>,
        context_default: TransverseMercatorAlgorithm,
        latitude_origin_radians: f64,
        scale: f64,
        flattening: f64,
    ) -> Self {
        let (requested, origin) = match explicit {
            Some(algorithm) => (algorithm, TransverseMercatorOrigin::Stage),
            None => (context_default, TransverseMercatorOrigin::ContextDefault),
        };
        let eccentricity_squared = flattening * (2.0 - flattening);
        let effective = if requested == TransverseMercatorAlgorithm::Auto
            && (eccentricity_squared > 0.1
                || latitude_origin_radians != 0.0
                || (scale - 1.0).abs() > 0.01)
        {
            TransverseMercatorAlgorithm::PoderEngsager
        } else {
            requested
        };
        Self {
            requested,
            origin,
            effective,
        }
    }

    /// The selection of a lowered `tmerc` or `utm` stage, whose tokens the
    /// family lowerer has validated.
    pub(crate) fn of_stage(
        stage: &SelectedOperationStage,
        context_default: TransverseMercatorAlgorithm,
        budget: &Preparation,
    ) -> Result<Self> {
        let tokens = StageTokens::parse(stage, budget)?;
        let explicit = if approximate(stage, &tokens)? {
            Some(TransverseMercatorAlgorithm::EvendenSnyder)
        } else {
            match tokens.parameters.entry("algo") {
                None => None,
                Some(value) => Some(
                    value
                        .and_then(TransverseMercatorAlgorithm::from_name)
                        .ok_or_else(|| {
                            budget.error(Error::Unsupported, format_args!(
                                "selected PROJ stage {:?} names an unknown Transverse Mercator algorithm",
                                stage.definition
                            ))
                        })?,
                ),
            }
        };
        let flattening = match tokens.parameters.value("ellps") {
            Some("WGS84") => WGS84_F,
            Some("GRS80") => GRS80_F,
            _ => {
                return Err(budget.error(
                    Error::Unsupported,
                    format_args!(
                        "selected PROJ stage {:?} has no WGS84 or GRS80 ellipsoid",
                        stage.definition
                    ),
                ))
            }
        };
        let (latitude_origin_degrees, scale) = match stage.projection.as_str() {
            "utm" => (0.0, UTM_SCALE),
            _ => (
                tokens.number_or("lat_0", 0.0)?,
                if tokens.parameters.contains("k_0") {
                    tokens.number("k_0")?
                } else {
                    tokens.number_or("k", 1.0)?
                },
            ),
        };
        Ok(Self::new(
            explicit,
            context_default,
            latitude_origin_degrees.to_radians(),
            scale,
            flattening,
        ))
    }

    /// `self` when a native implementation computes the effective
    /// algorithm. Every native Transverse Mercator implementation is
    /// Poder/Engsager, so another effective algorithm is a missing
    /// capability: `Error::Unsupported` naming `what`.
    pub(crate) fn require_native(
        self,
        what: impl std::fmt::Display,
        budget: &Preparation,
    ) -> Result<Self> {
        if self.effective == TransverseMercatorAlgorithm::PoderEngsager {
            return Ok(self);
        }
        let origin = match self.origin {
            TransverseMercatorOrigin::Stage => "the stage",
            TransverseMercatorOrigin::ContextDefault => "the PROJ context default",
        };
        Err(budget.error(Error::Unsupported, format_args!(
            "missing capability: {what} runs Transverse Mercator algorithm {}, from {origin}; native Transverse Mercator implements poder_engsager only",
            self.effective.name()
        )))
    }
}

/// The stage's `approx` as PROJ's boolean `pj_param("bapprox")` reads it:
/// absent is false; no value, an empty value, or a value starting with `t`
/// or `T` is true; a value starting with `f` or `F` is false. Any other value
/// is `Error::Unsupported` as a missing capability.
/// <https://github.com/OSGeo/PROJ/blob/9.8.1/src/param.cpp>
fn approximate(stage: &SelectedOperationStage, tokens: &StageTokens) -> Result<bool> {
    let budget = tokens.parameters.preparation();

    match tokens.parameters.entry("approx") {
        None => Ok(false),
        Some(None) => Ok(true),
        Some(Some(value)) => match value.chars().next() {
            None | Some('t' | 'T') => Ok(true),
            Some('f' | 'F') => Ok(false),
            Some(_) => Err(budget.error(Error::Unsupported, format_args!(
                "missing capability: selected PROJ stage {:?} gives approx the value {value:?}, which is not a PROJ boolean",
                stage.definition
            ))),
        },
    }
}

fn selected_catalog_profile(
    source: &CrsIdentity,
    target: &CrsIdentity,
    direction: Direction,
) -> Result<ProfileSpec> {
    let budget = source.preparation();

    let (geographic, projected) = match direction {
        Direction::Forward => (source, target),
        Direction::Inverse => (target, source),
        Direction::Composition => unreachable!(),
    };
    if !geographic.matches_xy("EPSG:4326")? {
        return Err(budget.error(Error::Unsupported, format_args!(
            "general Transverse Mercator catalog requires EPSG:4326 on the geographic side, got {:?}",
            geographic.canonical
        )));
    }
    if projected.matches_xy("EPSG:7777")? {
        Ok(EPSG_7777)
    } else if projected.matches_xy("EPSG:8035")? {
        Ok(EPSG_8035)
    } else if projected.matches_xy(CUSTOM_FOOT_CRS)? {
        Ok(CUSTOM_FOOT)
    } else {
        Err(budget.error(
            Error::Unsupported,
            format_args!(
            "custom CRS {:?} is not the registered international-foot Transverse Mercator profile",
            projected.canonical
        ),
        ))
    }
}

fn validate_projection_stage(tokens: &StageTokens, spec: ProfileSpec) -> Result<()> {
    tokens.require_only(&[
        "proj", "inv", "lat_0", "lon_0", "k", "k_0", "x_0", "y_0", "ellps", "algo", "approx",
    ])?;
    tokens.require_text("proj", "tmerc")?;
    tokens.require_text("ellps", "WGS84")?;
    tokens.require_number("lat_0", spec.latitude_origin_degrees)?;
    tokens.require_number("lon_0", spec.longitude_origin_degrees)?;
    tokens.require_number_one_of("k", "k_0", spec.scale)?;
    tokens.require_number("x_0", spec.false_easting_metres)?;
    tokens.require_number("y_0", spec.false_northing_metres)?;
    Ok(())
}

fn validate_normalization_context(
    projection: &SelectedOperationStage,
    direction: Direction,
    selected: &[SelectedOperationStage],
    spec: ProfileSpec,
    budget: &Preparation,
) -> Result<()> {
    let stages = budget.collect(selected.iter().filter(|stage| stage.projection != "noop"))?;
    let position = stages
        .iter()
        .position(|candidate| candidate.index == projection.index)
        .ok_or_else(|| {
            Error::InvalidArgument(
                "general Transverse Mercator stage is absent from its selected-operation context"
                    .into(),
            )
        })?;

    let (angular_position, angular_in, angular_out) = match direction {
        Direction::Forward => (position.checked_sub(1), "deg", "rad"),
        Direction::Inverse => (position.checked_add(1), "rad", "deg"),
        Direction::Composition => unreachable!(),
    };
    let angular = angular_position
        .and_then(|index| stages.get(index))
        .ok_or_else(|| {
            unsupported_context(spec, "missing adjacent angular unit conversion", budget)
        })?;
    require_unitconvert(angular, angular_in, angular_out, budget)?;

    let expected_linear_unit = match spec.catalog {
        CatalogProfile::Epsg7777 => None,
        CatalogProfile::Epsg8035 => Some("us-ft"),
        CatalogProfile::CustomInternationalFoot => Some("ft"),
    };
    if let Some(unit) = expected_linear_unit {
        let (linear_position, linear_in, linear_out) = match direction {
            Direction::Forward => (position + 1, "m", unit),
            Direction::Inverse => (
                position.checked_sub(1).ok_or_else(|| {
                    unsupported_context(spec, "missing linear unit conversion", budget)
                })?,
                unit,
                "m",
            ),
            Direction::Composition => unreachable!(),
        };
        let linear = stages.get(linear_position).ok_or_else(|| {
            unsupported_context(spec, "missing adjacent linear unit conversion", budget)
        })?;
        require_unitconvert(linear, linear_in, linear_out, budget)?;
    }

    let expected_count = if expected_linear_unit.is_some() { 3 } else { 2 };
    if stages.len() != expected_count {
        return Err(unsupported_context(
            spec,
            "selected operation contains an unabsorbed stage",
            budget,
        ));
    }
    Ok(())
}

fn require_unitconvert(
    stage: &SelectedOperationStage,
    input: &str,
    output: &str,
    budget: &Preparation,
) -> Result<()> {
    if stage.projection != "unitconvert" {
        return Err(budget.error(
            Error::Unsupported,
            format_args!(
                "expected adjacent proj=unitconvert, got {:?}",
                stage.definition
            ),
        ));
    }
    let tokens = StageTokens::parse(stage, budget)?;
    tokens.require_only(&["proj", "xy_in", "xy_out"])?;
    tokens.require_text("proj", "unitconvert")?;
    tokens.require_text("xy_in", input)?;
    tokens.require_text("xy_out", output)
}

fn unsupported_context(
    spec: ProfileSpec,
    reason: impl std::fmt::Display,
    budget: &Preparation,
) -> Error {
    budget.error(
        Error::Unsupported,
        format_args!(
            "selected operation for {} cannot absorb normalization: {reason}",
            spec.id
        ),
    )
}

pub(super) struct StageTokens<'a> {
    parameters: StageParameters<'a>,
    definition: &'a str,
}

impl<'a> StageTokens<'a> {
    pub(super) fn parse(
        stage: &'a SelectedOperationStage,
        budget: &'a Preparation,
    ) -> Result<Self> {
        const SYNTAX: Syntax = Syntax {
            strip_every_plus: false,
            ignored: &["step"],
            inverse: InverseToken::Plain,
            flags: true,
            reject_empty_values: false,
        };
        let parameters = StageParameters::parse(
            &stage.definition,
            SYNTAX,
            |fault| match fault {
                Fault::Duplicate { key } => budget.error(
                    Error::InvalidArgument,
                    format_args!(
                        "selected PROJ stage has duplicate token {key:?}: {:?}",
                        stage.definition
                    ),
                ),
                Fault::Bare { .. } | Fault::RepeatedInverse | Fault::EmptyValue { .. } => {
                    unreachable!("this syntax keeps bare tokens as flags and accepts empty values")
                }
            },
            budget,
        )?;
        Ok(Self {
            parameters,
            definition: &stage.definition,
        })
    }

    pub(super) fn require_only(&self, allowed: &[&str]) -> Result<()> {
        let budget = self.parameters.preparation();

        if let Some(key) = self.parameters.keys().find(|key| !allowed.contains(key)) {
            return Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "unsupported token {key:?} in selected PROJ stage {:?}",
                    self.definition
                ),
            ));
        }
        Ok(())
    }

    pub(super) fn require_text(&self, key: &str, expected: &str) -> Result<()> {
        let budget = self.parameters.preparation();

        match self.parameters.value(key) {
            Some(actual) if actual == expected => Ok(()),
            _ => Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} requires {key}={expected}",
                    self.definition
                ),
            )),
        }
    }

    pub(super) fn require_flag(&self, key: &str, expected: bool) -> Result<()> {
        let budget = self.parameters.preparation();

        let present = self.parameters.entry(key) == Some(None);
        if present == expected {
            Ok(())
        } else {
            Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} has inconsistent {key} flag",
                    self.definition
                ),
            ))
        }
    }

    pub(super) fn number(&self, key: &str) -> Result<f64> {
        let budget = self.parameters.preparation();

        self.parameters
            .value(key)
            .ok_or_else(|| {
                budget.error(
                    Error::Unsupported,
                    format_args!("selected PROJ stage {:?} is missing {key}", self.definition),
                )
            })?
            .parse::<f64>()
            .map_err(|_| {
                budget.error(
                    Error::InvalidArgument,
                    format_args!(
                        "selected PROJ stage {:?} has a non-numeric {key}",
                        self.definition
                    ),
                )
            })
    }

    fn number_or(&self, key: &str, default: f64) -> Result<f64> {
        if self.parameters.contains(key) {
            self.number(key)
        } else {
            Ok(default)
        }
    }

    pub(super) fn require_number(&self, key: &str, expected: f64) -> Result<()> {
        let budget = self.parameters.preparation();

        let actual = self.number(key)?;
        if close(actual, expected) {
            Ok(())
        } else {
            Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} has {key}={actual}, expected {expected}",
                    self.definition
                ),
            ))
        }
    }

    fn require_number_one_of(&self, first: &str, second: &str, expected: f64) -> Result<()> {
        let budget = self.parameters.preparation();

        match (
            self.parameters.contains(first),
            self.parameters.contains(second),
        ) {
            (true, false) => self.require_number(first, expected),
            (false, true) => self.require_number(second, expected),
            _ => Err(budget.error(
                Error::Unsupported,
                format_args!(
                    "selected PROJ stage {:?} must contain exactly one of {first} or {second}",
                    self.definition
                ),
            )),
        }
    }
}

fn close(actual: f64, expected: f64) -> bool {
    actual.is_finite() && (actual - expected).abs() <= 64.0 * f64::EPSILON * expected.abs().max(1.0)
}

#[derive(Clone, Copy)]
struct TmercCoefficients {
    qn: f64,
    zb: f64,
    origin_meridian: f64,
    cgb: [f64; 6],
    cbg: [f64; 6],
    utg: [f64; 6],
    gtu: [f64; 6],
}

fn polynomial(n: f64, coefficients: &[f64]) -> f64 {
    coefficients
        .iter()
        .rev()
        .copied()
        .reduce(|accumulator, coefficient| coefficient + n * accumulator)
        .expect("each TM polynomial has at least one coefficient")
}

/// Poder/Engsager order-six coefficients that map conformal (Gaussian)
/// latitude to geodetic latitude, as PROJ's `tmerc` computes them from the
/// third flattening of an ellipsoid with `flattening`. A sphere (0) yields
/// zeros, which make the map the identity.
pub(crate) fn gaussian_to_geodetic_coefficients(flattening: f64) -> [f64; 6] {
    let n = flattening / (2.0 - flattening);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;
    [
        n * polynomial(
            n,
            &[
                2.0,
                -2.0 / 3.0,
                -2.0,
                116.0 / 45.0,
                26.0 / 45.0,
                -2854.0 / 675.0,
            ],
        ),
        n2 * polynomial(
            n,
            &[
                7.0 / 3.0,
                -8.0 / 5.0,
                -227.0 / 45.0,
                2704.0 / 315.0,
                2323.0 / 945.0,
            ],
        ),
        n3 * polynomial(
            n,
            &[
                56.0 / 15.0,
                -136.0 / 35.0,
                -1262.0 / 105.0,
                73814.0 / 2835.0,
            ],
        ),
        n4 * polynomial(n, &[4279.0 / 630.0, -332.0 / 35.0, -399572.0 / 14175.0]),
        n5 * polynomial(n, &[4174.0 / 315.0, -144838.0 / 6237.0]),
        n6 * (601676.0 / 22275.0),
    ]
}

fn tmerc_coefficients(flattening: f64, scale: f64, phi0: f64) -> TmercCoefficients {
    let n = flattening / (2.0 - flattening);
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;
    let qn = scale / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);
    let cgb = gaussian_to_geodetic_coefficients(flattening);
    let cbg = [
        n * polynomial(
            n,
            &[
                -2.0,
                2.0 / 3.0,
                4.0 / 3.0,
                -82.0 / 45.0,
                32.0 / 45.0,
                4642.0 / 4725.0,
            ],
        ),
        n2 * polynomial(
            n,
            &[
                5.0 / 3.0,
                -16.0 / 15.0,
                -13.0 / 9.0,
                904.0 / 315.0,
                -1522.0 / 945.0,
            ],
        ),
        n3 * polynomial(
            n,
            &[-26.0 / 15.0, 34.0 / 21.0, 8.0 / 5.0, -12686.0 / 2835.0],
        ),
        n4 * polynomial(n, &[1237.0 / 630.0, -12.0 / 5.0, -24832.0 / 14175.0]),
        n5 * polynomial(n, &[-734.0 / 315.0, 109598.0 / 31185.0]),
        n6 * (444337.0 / 155925.0),
    ];
    let utg = [
        n * polynomial(
            n,
            &[
                -0.5,
                2.0 / 3.0,
                -37.0 / 96.0,
                1.0 / 360.0,
                81.0 / 512.0,
                -96199.0 / 604800.0,
            ],
        ),
        n2 * polynomial(
            n,
            &[
                -1.0 / 48.0,
                -1.0 / 15.0,
                437.0 / 1440.0,
                -46.0 / 105.0,
                1118711.0 / 3870720.0,
            ],
        ),
        n3 * polynomial(
            n,
            &[
                -17.0 / 480.0,
                37.0 / 840.0,
                209.0 / 4480.0,
                -5569.0 / 90720.0,
            ],
        ),
        n4 * polynomial(n, &[-4397.0 / 161280.0, 11.0 / 504.0, 830251.0 / 7257600.0]),
        n5 * polynomial(n, &[-4583.0 / 161280.0, 108847.0 / 3991680.0]),
        n6 * (-20648693.0 / 638668800.0),
    ];
    let gtu = [
        n * polynomial(
            n,
            &[
                0.5,
                -2.0 / 3.0,
                5.0 / 16.0,
                41.0 / 180.0,
                -127.0 / 288.0,
                7891.0 / 37800.0,
            ],
        ),
        n2 * polynomial(
            n,
            &[
                13.0 / 48.0,
                -3.0 / 5.0,
                557.0 / 1440.0,
                281.0 / 630.0,
                -1983433.0 / 1935360.0,
            ],
        ),
        n3 * polynomial(
            n,
            &[
                61.0 / 240.0,
                -103.0 / 140.0,
                15061.0 / 26880.0,
                167603.0 / 181440.0,
            ],
        ),
        n4 * polynomial(
            n,
            &[49561.0 / 161280.0, -179.0 / 168.0, 6601661.0 / 7257600.0],
        ),
        n5 * polynomial(n, &[34729.0 / 80640.0, -3418889.0 / 1995840.0]),
        n6 * (212378941.0 / 319334400.0),
    ];
    let gaussian_origin = gatg(&cbg, phi0);
    let origin_meridian = gaussian_origin + clenshaw_real(&gtu, 2.0 * gaussian_origin);
    TmercCoefficients {
        qn,
        zb: -qn * origin_meridian,
        origin_meridian,
        cgb,
        cbg,
        utg,
        gtu,
    }
}

fn gatg(coefficients: &[f64; 6], angle: f64) -> f64 {
    let recurrence = 2.0 * (2.0 * angle).cos();
    let mut previous_previous = 0.0;
    let mut previous = coefficients[5];
    for coefficient in coefficients[..5].iter().rev().copied() {
        let current = -previous_previous + recurrence * previous + coefficient;
        previous_previous = previous;
        previous = current;
    }
    angle + previous * (2.0 * angle).sin()
}

fn clenshaw_real(coefficients: &[f64; 6], argument: f64) -> f64 {
    let recurrence = 2.0 * argument.cos();
    let mut previous_previous = 0.0;
    let mut previous = coefficients[5];
    for coefficient in coefficients[..5].iter().rev().copied() {
        let current = -previous_previous + recurrence * previous + coefficient;
        previous_previous = previous;
        previous = current;
    }
    argument.sin() * previous
}

#[cfg(test)]
mod tests;
