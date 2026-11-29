// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::collections::BTreeSet;

impl Registry {
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 4 || self.semantic_schema != "cugeo.proj.operation.v4" {
            return Err("registry must use cugeo.proj.operation.v4 schema version 4".into());
        }

        self.coordinate_contract.validate()?;
        let convergence = &self.utm_convergence;
        if convergence.status != "implemented"
            || convergence.oracle != "runtime PROJ proj_factors"
            || convergence.input_units != "longitude/latitude degrees"
            || convergence.output_units != "degrees"
            || convergence.output_range != [-180.0, 180.0]
            || convergence.zones != [1, 60]
            || convergence.longitude != [-180.0, 180.0]
            || convergence.latitude != [-80.0, 84.0]
            || convergence.maximum_absolute_error_degrees != 1e-7
            || convergence.row_statuses != ["OK", "INVALID_INPUT", "OUT_OF_DOMAIN"]
        {
            return Err("invalid WGS84 UTM convergence contract".into());
        }

        let expected = TARGET_PROJECTION_FAMILIES
            .into_iter()
            .collect::<BTreeSet<_>>();
        let targets = self
            .target_families
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        if targets.len() != self.target_families.len() {
            return Err("target_families contains duplicate family IDs".into());
        }
        if targets != expected {
            return Err("target_families must contain exactly the 24 native port families".into());
        }

        validate_coordinate_operations(&self.coordinate_operations)?;

        validate_projection_operations(self, &expected)
    }
}

fn validate_coordinate_operations(operations: &[CoordinateOperation]) -> Result<(), String> {
    if operations.len() != 3
        || !operations
            .iter()
            .any(|operation| matches!(operation, CoordinateOperation::Helmert(_)))
        || !operations
            .iter()
            .any(|operation| matches!(operation, CoordinateOperation::GeocentricConversion(_)))
        || !operations
            .iter()
            .any(|operation| matches!(operation, CoordinateOperation::FrameComposition(_)))
    {
        return Err(
            "coordinate_operations must contain exact helmert, geocentric-conversion, and frame-composition families".into(),
        );
    }
    let mut seen_helmert = false;
    let mut seen_geocentric = false;
    let mut seen_frame = false;
    for operation in operations {
        match operation {
            CoordinateOperation::Helmert(operation) => {
                if seen_helmert {
                    return Err("coordinate_operations contains duplicate helmert family".into());
                }
                seen_helmert = true;
                validate_helmert_operation(operation)?;
            }
            CoordinateOperation::GeocentricConversion(operation) => {
                if seen_geocentric {
                    return Err(
                        "coordinate_operations contains duplicate geocentric-conversion family"
                            .into(),
                    );
                }
                seen_geocentric = true;
                validate_geocentric_operation(operation)?;
            }
            CoordinateOperation::FrameComposition(operation) => {
                if seen_frame {
                    return Err(
                        "coordinate_operations contains duplicate frame-composition family".into(),
                    );
                }
                seen_frame = true;
                validate_frame_operation(operation)?;
            }
        }
    }
    Ok(())
}

mod geocentric;
use geocentric::validate_geocentric_operation;
fn validate_selection_contract(
    family: &str,
    selection: &CoordinateSelectionContract,
) -> Result<(), String> {
    let expected_fields = [
        "selected_operation",
        "operation_definition",
        "raw_stages[].operation_authority",
        "raw_stages[].operation_code",
        "raw_stages[].method_authority",
        "raw_stages[].method_code",
        "proj_version",
        "proj_database_version",
    ];
    let expected_promotion = if family == "geocentric-conversion" {
        "explicit by profile: EPSG:4979 remains 3D; EPSG:4326, EPSG:3857, and EPSG:32631 surface profiles inject ellipsoidal height 0 metres"
    } else {
        "source and target promoted to 3D"
    };
    if selection.crs_promotion != expected_promotion
        || !selection.always_xy
        || selection.allow_ballpark
        || selection.allow_network
        || selection
            .retained_explain_fields
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            != expected_fields
    {
        return Err(format!(
            "coordinate operation {family} has an invalid PROJ selection/explain contract"
        ));
    }
    Ok(())
}

fn validate_coordinate_common(
    id: &str,
    status: CoordinateStatus,
    row_statuses: &[String],
    budget: &CoordinateNumericalBudget,
    fallback: &str,
    implementation: &CoordinateImplementation,
) -> Result<(), String> {
    let expected_statuses = [
        "OK",
        "NULL_INPUT",
        "INVALID_INPUT",
        "OUT_OF_DOMAIN",
        "NUMERICAL_FAILURE",
    ];
    if row_statuses.iter().map(String::as_str).collect::<Vec<_>>() != expected_statuses {
        return Err(format!(
            "coordinate profile {id} must use the complete ordered row-status contract"
        ));
    }
    for (name, value) in [
        ("horizontal", budget.maximum_horizontal_error_metres),
        ("vertical", budget.maximum_vertical_error_metres),
    ] {
        if !value.is_finite() || value != 1.0e-6 {
            return Err(format!(
                "coordinate profile {id} has invalid {name} numerical budget"
            ));
        }
    }
    if fallback != "forbidden" {
        return Err(format!(
            "coordinate profile {id} must forbid fallback execution"
        ));
    }
    if implementation.backend != "cuda-c"
        || implementation.artifact_manifest.trim().is_empty()
        || implementation.status != budget.status
        || matches!(status, CoordinateStatus::Qualified)
            != matches!(budget.status, CoordinateNumericalStatus::Qualified)
    {
        return Err(format!(
            "coordinate profile {id} has inconsistent implementation identity or status"
        ));
    }
    let evidence = [
        ("qualification lanes", &implementation.qualification_lanes),
        (
            "qualification records",
            &implementation.qualification_records,
        ),
    ];
    for (label, values) in evidence {
        if values.iter().any(|value| value.trim().is_empty()) {
            return Err(format!(
                "coordinate profile {id} has invalid {label} evidence"
            ));
        }
        if matches!(status, CoordinateStatus::Qualified) && values.is_empty() {
            return Err(format!("coordinate profile {id} has no {label} evidence"));
        }
        if !matches!(status, CoordinateStatus::Qualified) && !values.is_empty() {
            return Err(format!(
                "coordinate profile {id} cannot claim {label} evidence before qualification"
            ));
        }
    }
    Ok(())
}

fn validate_bidirectional_directions(
    id: &str,
    directions: &[CoordinateDirection],
) -> Result<(), String> {
    if directions != [CoordinateDirection::Forward, CoordinateDirection::Inverse] {
        return Err(format!(
            "coordinate profile {id} must support exact forward and inverse directions"
        ));
    }
    Ok(())
}

fn validate_bounds(id: &str, label: &str, bounds: [f64; 2]) -> Result<(), String> {
    if !bounds[0].is_finite() || !bounds[1].is_finite() || bounds[0] > bounds[1] {
        return Err(format!(
            "coordinate profile {id} has invalid {label} bounds"
        ));
    }
    Ok(())
}

fn validate_geographic_domain(
    id: &str,
    label: &str,
    domain: &GeographicInputBounds,
) -> Result<(), String> {
    if domain.longitude_degrees.is_empty() {
        return Err(format!(
            "coordinate profile {id} has no {label} longitude intervals"
        ));
    }
    for bounds in &domain.longitude_degrees {
        validate_bounds(id, &format!("{label} longitude"), *bounds)?;
        if bounds[0] < -360.0 || bounds[1] > 360.0 {
            return Err(format!(
                "coordinate profile {id} has out-of-range {label} longitude bounds"
            ));
        }
    }
    validate_bounds(id, &format!("{label} latitude"), domain.latitude_degrees)?;
    validate_bounds(id, &format!("{label} height"), domain.height_metres)?;
    if domain.latitude_degrees[0] < -90.0 || domain.latitude_degrees[1] > 90.0 {
        return Err(format!(
            "coordinate profile {id} has out-of-range {label} latitude bounds"
        ));
    }
    if let Some(epoch) = domain.epoch_decimal_years {
        validate_bounds(id, &format!("{label} epoch"), epoch)?;
    }
    Ok(())
}

mod helmert;
use helmert::validate_helmert_operation;
mod frame;
use frame::validate_frame_operation;
mod projection;
use projection::validate_projection_operations;
