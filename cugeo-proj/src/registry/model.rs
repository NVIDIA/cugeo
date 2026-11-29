// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};

pub const TARGET_PROJECTION_FAMILIES: [&str; 24] = [
    "tmerc", "webmerc", "merc", "eqc", "lcc", "aea", "cea", "laea", "stere", "ortho", "gnom",
    "aeqd", "sinu", "eqearth", "moll", "eck4", "eck6", "robin", "natearth", "omerc", "krovak",
    "geos", "sterea", "wintri",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Registry {
    pub schema_version: u32,
    pub semantic_schema: String,
    pub coordinate_contract: CoordinateContract,
    pub target_families: Vec<String>,
    pub coordinate_operations: Vec<CoordinateOperation>,
    pub utm_convergence: UtmConvergenceContract,
    pub operations: Vec<Operation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UtmConvergenceContract {
    pub status: String,
    pub oracle: String,
    pub input_units: String,
    pub output_units: String,
    pub output_range: [f64; 2],
    pub zones: [u32; 2],
    pub longitude: [f64; 2],
    pub latitude: [f64; 2],
    pub maximum_absolute_error_degrees: f64,
    pub row_statuses: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "family", deny_unknown_fields)]
pub enum CoordinateOperation {
    #[serde(rename = "helmert")]
    Helmert(HelmertOperation),
    #[serde(rename = "geocentric-conversion")]
    GeocentricConversion(GeocentricOperation),
    #[serde(rename = "frame-composition")]
    FrameComposition(FrameOperation),
}

impl CoordinateOperation {
    pub fn family(&self) -> &'static str {
        match self {
            Self::Helmert(_) => "helmert",
            Self::GeocentricConversion(_) => "geocentric-conversion",
            Self::FrameComposition(_) => "frame-composition",
        }
    }

    pub fn profile_ids(&self) -> Vec<&str> {
        match self {
            Self::Helmert(operation) => operation
                .profiles
                .iter()
                .map(|profile| profile.id.as_str())
                .collect(),
            Self::GeocentricConversion(operation) => operation
                .profiles
                .iter()
                .map(|profile| profile.id.as_str())
                .collect(),
            Self::FrameComposition(operation) => operation
                .profiles
                .iter()
                .map(|profile| profile.id.as_str())
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelmertOperation {
    pub name: String,
    pub status: CoordinateStatus,
    pub selection: CoordinateSelectionContract,
    pub profiles: Vec<HelmertProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameOperation {
    pub name: String,
    pub status: CoordinateStatus,
    pub selection: CoordinateSelectionContract,
    pub profiles: Vec<FrameProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricOperation {
    pub name: String,
    pub status: CoordinateStatus,
    pub selection: CoordinateSelectionContract,
    pub profiles: Vec<GeocentricProfile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateSelectionContract {
    pub crs_promotion: String,
    pub always_xy: bool,
    pub allow_ballpark: bool,
    pub allow_network: bool,
    pub retained_explain_fields: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordinateStatus {
    #[serde(rename = "implemented")]
    Implemented,
    #[serde(rename = "qualified")]
    Qualified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordinateScope {
    #[serde(rename = "supported")]
    Supported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CoordinateDirection {
    #[serde(rename = "forward")]
    Forward,
    #[serde(rename = "inverse")]
    Inverse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EpochMode {
    #[serde(rename = "static")]
    Static,
    #[serde(rename = "fixed")]
    Fixed,
    #[serde(rename = "per-row")]
    PerRow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HelmertConvention {
    #[serde(rename = "position-vector")]
    PositionVector,
    #[serde(rename = "coordinate-frame")]
    CoordinateFrame,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CoordinateNumericalStatus {
    #[serde(rename = "implemented-unqualified")]
    ImplementedUnqualified,
    #[serde(rename = "qualified")]
    Qualified,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateNumericalBudget {
    pub status: CoordinateNumericalStatus,
    pub maximum_horizontal_error_metres: f64,
    pub maximum_vertical_error_metres: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateImplementation {
    pub id: String,
    pub backend: String,
    pub status: CoordinateNumericalStatus,
    pub artifact_manifest: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qualification_lanes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qualification_records: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelmertImplementationBounds {
    pub endpoints: String,
    pub forward_input: GeographicInputBounds,
    pub inverse_input: GeographicInputBounds,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_absolute_epoch_delta_years: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeographicInputBounds {
    pub longitude_degrees: Vec<[f64; 2]>,
    pub latitude_degrees: [f64; 2],
    pub height_metres: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch_decimal_years: Option<[f64; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricAxisSemantics {
    pub forward_input: Vec<String>,
    pub forward_output: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricEllipsoid {
    pub name: String,
    pub semi_major_metres: f64,
    pub inverse_flattening: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricPipelines {
    pub forward: String,
    pub inverse: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricInputBounds {
    pub x_metres: [f64; 2],
    pub y_metres: [f64; 2],
    pub z_metres: [f64; 2],
    pub radius_metres: [f64; 2],
    pub recovered_height_metres: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GeocentricForwardInputBounds {
    Geographic(GeographicInputBounds),
    Projected(GeocentricProjectedBounds),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricProjectedBounds {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_metres: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_metres: Option<[f64; 2]>,
    pub height_metres: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovered_longitude_degrees: Option<Vec<[f64; 2]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovered_latitude_degrees: Option<[f64; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricImplementationBounds {
    pub endpoints: String,
    pub forward_input: GeocentricForwardInputBounds,
    pub inverse_input: Option<GeocentricInputBounds>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeocentricProfile {
    pub id: String,
    pub status: CoordinateStatus,
    pub scope: CoordinateScope,
    pub source: String,
    pub target: String,
    pub operation: String,
    pub method: String,
    pub dimensions: Vec<u32>,
    pub directions: Vec<CoordinateDirection>,
    pub axis_semantics: GeocentricAxisSemantics,
    pub ellipsoid: GeocentricEllipsoid,
    pub pipelines: GeocentricPipelines,
    pub implementation_limits: CoordinateImplementationLimits<GeocentricImplementationBounds>,
    pub storage_dtype: String,
    pub calculation_precision: String,
    pub row_statuses: Vec<String>,
    pub numerical_budget: CoordinateNumericalBudget,
    pub fallback: String,
    pub implementation: CoordinateImplementation,
    pub qualification_cases: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelmertProfile {
    pub id: String,
    pub status: CoordinateStatus,
    pub scope: CoordinateScope,
    pub source: String,
    pub target: String,
    pub operation: String,
    pub method: String,
    pub selected_raw_method: String,
    pub convention: HelmertConvention,
    pub epoch_modes: Vec<EpochMode>,
    pub dimensions: Vec<u32>,
    pub pipeline: String,
    pub implementation_limits: CoordinateImplementationLimits<HelmertImplementationBounds>,
    pub directions: Vec<CoordinateDirection>,
    pub axis_semantics: Vec<String>,
    pub storage_dtype: String,
    pub calculation_precision: String,
    pub row_statuses: Vec<String>,
    pub numerical_budget: CoordinateNumericalBudget,
    pub fallback: String,
    pub implementation: CoordinateImplementation,
    pub qualification_cases: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectedInputBounds {
    pub x_metres: [f64; 2],
    pub y_metres: [f64; 2],
    pub height_metres: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameImplementationBounds {
    pub endpoints: String,
    pub forward_input: ProjectedInputBounds,
    pub inverse_input: ProjectedInputBounds,
    pub inverse_input_is_forward_image_envelope: bool,
    pub rectangle_membership_guaranteed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameStage {
    pub kind: String,
    pub operation: String,
    pub method: String,
    pub direction: CoordinateDirection,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FramePipelines {
    pub forward: Vec<FrameStage>,
    pub inverse: Vec<FrameStage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameProfile {
    pub id: String,
    pub status: CoordinateStatus,
    pub scope: CoordinateScope,
    pub source: String,
    pub target: String,
    pub dimensions: Vec<u32>,
    pub directions: Vec<CoordinateDirection>,
    pub axis_semantics: Vec<String>,
    pub storage_dtype: String,
    pub calculation_precision: String,
    pub selected_operation: String,
    pub pipelines: FramePipelines,
    pub row_statuses: Vec<String>,
    pub numerical_budget: CoordinateNumericalBudget,
    pub fallback: String,
    pub implementation: CoordinateImplementation,
    pub qualification_cases: Vec<String>,
    pub implementation_limits: CoordinateImplementationLimits<FrameImplementationBounds>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Operation {
    pub family: String,
    pub name: String,
    pub status: String,
    pub method: Method,
    pub profiles: Vec<Profile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Method {
    pub authority_ids: Vec<String>,
    pub proj_aliases: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UserCoordinateConvention {
    pub ordinates: String,
    pub angular_unit: String,
    pub axis_policy: String,
    pub interpretation: String,
    pub datum_equivalence_claimed: bool,
}

fn deserialize_optional_object<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    Option::<serde_json::Map<String, serde_json::Value>>::deserialize(deserializer)?
        .map(|fields| {
            serde_json::from_value(serde_json::Value::Object(fields))
                .map_err(serde::de::Error::custom)
        })
        .transpose()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_identifiers: Option<Vec<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_object"
    )]
    pub user_coordinate_convention: Option<UserCoordinateConvention>,
    pub status: String,
    pub scope: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_cuda_proj_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported_reason: Option<UnsupportedReason>,
    pub geometry: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Targets>,
    pub directions: Vec<String>,
    pub axis_policy: String,
    pub dimensions: u32,
    pub storage_dtype: String,
    pub calculation_precision: String,
    pub parameters: Vec<ParameterRule>,
    pub forbidden_parameters: Vec<String>,
    pub axis_semantics: ProjectionAxisSemantics,
    pub setup_validity: serde_json::Value,
    #[serde(deserialize_with = "deserialize_optional_object")]
    pub implementation_limits: Option<ImplementationLimits>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_sample_bounds: Option<GeographicLimits>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub area_of_use: Option<AreaOfUse>,
    pub row_statuses: Vec<String>,
    pub numerical_budget: ProjectionNumericalBudget,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_contract: Option<String>,
    pub oracle_corpora: Vec<String>,
    pub stages: Vec<String>,
    pub implementations: Vec<Implementation>,
    pub qualification_cases: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnsupportedReason {
    pub category: String,
    pub code: String,
    pub fallback: String,
    pub operation_selection: String,
    pub reason: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProjectionAxisSemantics {
    Directions {
        geographic: String,
        projected: String,
        projected_axis_directions: [String; 2],
    },
    Signs {
        geographic: String,
        projected: String,
        signs: String,
    },
    LegacySigns {
        geographic_input: String,
        projected_output: String,
        signs: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeographicLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude_degrees: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude_north_degrees: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude_south_degrees: Option<[f64; 2]>,
    pub longitude_representation_degrees: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone_delta_degrees: Option<[f64; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LongitudeDomain {
    Range([f64; 2]),
    Union(LongitudeUnion),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImplementationLimits {
    pub reference_equivalence: ReferenceEquivalence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geographic: Option<GeographicLimits>,
    /// The direction's additional bounds; `None` when it has none. At least
    /// one direction has bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forward: Option<ProjectionLimits>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inverse: Option<ProjectionLimits>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionLimits {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub antipode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub apex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budgets: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centre: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centre_max_normalized_rho: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub central_meridian_degrees: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conditioning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub datum: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub easting_metres: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guard: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude_degrees: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latitude_recovery_degrees: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude_degrees: Option<LongitudeDomain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub longitude_representation_degrees: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_normalized_rho: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum_projected_radius: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_cos_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum_cos_latitude_squared: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalized_easting_guard: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub northing_metres: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opposite_pole: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_rule: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radial_boundary_evaluation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recovered_latitude_predicate: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_to_metre: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_vector_discriminant_minimum: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_native_units: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_native_units: Option<[f64; 2]>,
}

impl GeographicLimits {
    pub(crate) fn validate(&self, profile_id: &str) -> Result<(), String> {
        validate_projection_bounds(
            profile_id,
            "implementation longitude representation",
            self.longitude_representation_degrees,
        )?;
        for (label, bounds) in [
            ("implementation zone delta", self.zone_delta_degrees),
            ("implementation latitude", self.latitude_degrees),
            ("implementation north latitude", self.latitude_north_degrees),
            ("implementation south latitude", self.latitude_south_degrees),
        ] {
            if let Some(bounds) = bounds {
                validate_projection_bounds(profile_id, label, bounds)?;
            }
        }
        Ok(())
    }
}

impl LongitudeDomain {
    fn validate(&self, profile_id: &str, label: &str) -> Result<(), String> {
        match self {
            Self::Range(bounds) => validate_projection_bounds(profile_id, label, *bounds),
            Self::Union(LongitudeUnion { union }) => {
                if union.is_empty() {
                    return Err(format!("profile {profile_id} has empty {label} union"));
                }
                for bounds in union {
                    validate_projection_bounds(profile_id, label, *bounds)?;
                }
                Ok(())
            }
        }
    }
}

impl ImplementationLimits {
    pub(crate) fn validate(&self, profile_id: &str) -> Result<(), String> {
        if let Some(geographic) = &self.geographic {
            geographic.validate(profile_id)?;
        }
        if self.forward.is_none() && self.inverse.is_none() {
            return Err(format!(
                "profile {profile_id} has implementation limits in neither direction"
            ));
        }
        for (direction, limits) in [("forward", &self.forward), ("inverse", &self.inverse)] {
            if let Some(limits) = limits {
                limits.validate(profile_id, direction)?;
            }
        }
        Ok(())
    }
}

impl ProjectionLimits {
    fn validate(&self, profile_id: &str, direction: &str) -> Result<(), String> {
        if *self == Self::default() {
            return Err(format!(
                "profile {profile_id} has empty {direction} implementation limits"
            ));
        }
        for (label, bounds) in [
            ("easting", self.easting_metres),
            ("latitude", self.latitude_degrees),
            ("latitude recovery", self.latitude_recovery_degrees),
            (
                "longitude representation",
                self.longitude_representation_degrees,
            ),
            ("northing", self.northing_metres),
            ("X native units", self.x_native_units),
            ("Y native units", self.y_native_units),
        ] {
            if let Some(bounds) = bounds {
                validate_projection_bounds(profile_id, &format!("{direction} {label}"), bounds)?;
            }
        }
        if let Some(domain) = &self.longitude_degrees {
            domain.validate(profile_id, &format!("{direction} longitude"))?;
        }
        for (label, value) in [
            (
                "centre maximum normalized rho",
                self.centre_max_normalized_rho,
            ),
            ("central meridian", self.central_meridian_degrees),
            ("maximum normalized rho", self.maximum_normalized_rho),
            ("minimum cos C", self.minimum_cos_c),
            (
                "minimum cosine latitude squared",
                self.minimum_cos_latitude_squared,
            ),
            ("unit to metre", self.unit_to_metre),
            (
                "unit vector discriminant minimum",
                self.unit_vector_discriminant_minimum,
            ),
        ] {
            if value.is_some_and(|value| !value.is_finite()) {
                return Err(format!(
                    "profile {profile_id} has non-finite {direction} {label}"
                ));
            }
        }
        if self.unit_to_metre.is_some_and(|value| value <= 0.0) {
            return Err(format!(
                "profile {profile_id} has non-positive {direction} unit to metre"
            ));
        }
        Ok(())
    }
}

fn validate_projection_bounds(
    profile_id: &str,
    label: &str,
    bounds: [f64; 2],
) -> Result<(), String> {
    if !bounds[0].is_finite() || !bounds[1].is_finite() || bounds[0] > bounds[1] {
        return Err(format!(
            "profile {profile_id} has non-finite or unordered {label} bounds"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterRule {
    pub id: String,
    pub presence: String,
    pub unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_range: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Targets {
    pub north: String,
    /// Absent when the source datum has no registered southern zones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub south: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Implementation {
    pub id: String,
    pub backend: String,
    pub status: String,
    pub directions: Vec<String>,
    pub setup_predicate: String,
    pub qualification_lanes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact_manifest: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub qualification_records: Vec<String>,
}

impl Profile {
    pub(crate) fn is_native_executable(&self) -> bool {
        self.scope == "supported" && matches!(self.status.as_str(), "implemented" | "qualified")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionNumericalBudget {
    pub target_horizontal_metres: f64,
    pub status: ProjectionQualificationStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProjectionQualificationStatus {
    ImplementedUnqualified,
    Qualified,
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AreaOfUse {
    pub longitude_degrees: LongitudeDomain,
    pub latitude_degrees: [f64; 2],
}

impl AreaOfUse {
    pub(crate) fn validate(&self, id: &str) -> Result<(), String> {
        self.longitude_degrees
            .validate(id, "area of use longitude")?;
        validate_projection_bounds(id, "area of use latitude", self.latitude_degrees)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReferenceEquivalence {
    NotEstablished,
}

/// Reference acceptance includes the selected algorithm's normalization, boundary tolerances and errors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ComputationalDomainAuthority {
    SelectedRuntimeProjAlgorithm,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MetadataRole {
    MetadataOnly,
    EvidenceOnly,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ExecutionSelection {
    ExplicitNoFallbackOrZoneSwitch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FailureStatus {
    InvalidInput,
    OutOfDomain,
    NumericalFailure,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailureSemantics {
    pub nonfinite_input: FailureStatus,
    pub computational_domain: FailureStatus,
    pub numerical_inability: FailureStatus,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateContract {
    pub computational_domain_authority: ComputationalDomainAuthority,
    pub normalization_and_boundary_tolerance: ComputationalDomainAuthority,
    pub area_of_use: MetadataRole,
    pub validation_coverage: MetadataRole,
    pub maximum_horizontal_error_metres: f64,
    pub failure_semantics: FailureSemantics,
    pub execution_selection: ExecutionSelection,
}

impl CoordinateContract {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.area_of_use != MetadataRole::MetadataOnly
            || self.validation_coverage != MetadataRole::EvidenceOnly
            || self.maximum_horizontal_error_metres != 1e-6
            || self.failure_semantics.nonfinite_input != FailureStatus::InvalidInput
            || self.failure_semantics.computational_domain != FailureStatus::OutOfDomain
            || self.failure_semantics.numerical_inability != FailureStatus::NumericalFailure
        {
            return Err("invalid coordinate acceptance, failure or numerical contract".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LongitudeUnion {
    pub union: Vec<[f64; 2]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoordinateImplementationLimits<T> {
    pub reference_equivalence: ReferenceEquivalence,
    pub bounds: T,
}
pub const REFERENCE_ALGORITHM_PROFILE_ID: &str = "wgs84-utm";
