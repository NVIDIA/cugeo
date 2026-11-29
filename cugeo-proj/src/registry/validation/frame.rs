// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(super) fn validate_frame_operation(operation: &FrameOperation) -> Result<(), String> {
    if operation.name.trim().is_empty() || operation.profiles.len() != 1 {
        return Err("coordinate operation frame-composition must contain exactly 1 profile".into());
    }
    validate_selection_contract("frame-composition", &operation.selection)?;
    let profile = &operation.profiles[0];
    let expected_operation_status = if profile.status == CoordinateStatus::Qualified {
        CoordinateStatus::Qualified
    } else {
        CoordinateStatus::Implemented
    };
    if operation.status != expected_operation_status {
        return Err("coordinate operation frame-composition has inconsistent family status".into());
    }
    if operation.status == CoordinateStatus::Qualified
        && profile.status != CoordinateStatus::Qualified
    {
        return Err("qualified frame-composition family contains an unqualified profile".into());
    }
    validate_bidirectional_directions(&profile.id, &profile.directions)?;
    validate_coordinate_common(
        &profile.id,
        profile.status,
        &profile.row_statuses,
        &profile.numerical_budget,
        &profile.fallback,
        &profile.implementation,
    )?;
    let expected_forward = [
        FrameStage {
            kind: "projection".into(),
            operation: "EPSG:19919".into(),
            method: "EPSG:9807".into(),
            direction: CoordinateDirection::Inverse,
        },
        FrameStage {
            kind: "geodetic-frame-transform".into(),
            operation: "DERIVED_FROM(EPSG):1840".into(),
            method: "EPSG:9606".into(),
            direction: CoordinateDirection::Forward,
        },
        FrameStage {
            kind: "projection".into(),
            operation: "EPSG:16039".into(),
            method: "EPSG:9807".into(),
            direction: CoordinateDirection::Forward,
        },
    ];
    let expected_inverse = [
        FrameStage {
            kind: "projection".into(),
            operation: "EPSG:16039".into(),
            method: "EPSG:9807".into(),
            direction: CoordinateDirection::Inverse,
        },
        FrameStage {
            kind: "geodetic-frame-transform".into(),
            operation: "DERIVED_FROM(EPSG):1840".into(),
            method: "EPSG:9606".into(),
            direction: CoordinateDirection::Inverse,
        },
        FrameStage {
            kind: "projection".into(),
            operation: "EPSG:19919".into(),
            method: "EPSG:9807".into(),
            direction: CoordinateDirection::Forward,
        },
    ];
    if profile.id != "epsg-2932-to-epsg-32639-height"
        || profile.source != "EPSG:2932 promoted to 3D"
        || profile.target != "EPSG:32639 promoted to 3D"
        || profile.dimensions != [3]
        || profile.axis_semantics
            != [
                "projected x metres",
                "projected y metres",
                "ellipsoidal height metres",
            ]
        || profile.storage_dtype != "float64"
        || profile.calculation_precision != "float64"
        || profile.selected_operation
            != "EPSG:19919 inverse -> DERIVED_FROM(EPSG):1840 forward -> EPSG:16039 forward"
        || profile.pipelines.forward != expected_forward
        || profile.pipelines.inverse != expected_inverse
        || profile.implementation.id != "cuda-c-frame-composition-fp64-v1"
        || profile.implementation.artifact_manifest != "artifacts/cuda/frame_manifest.json"
        || profile.implementation.components
            != [
                "cuda-c-tmerc-general-fp64-v1",
                "cuda-c-helmert-fp64-v1",
                "cuda-c-poder-engsager6-v2",
            ]
        || profile.qualification_cases.is_empty()
    {
        return Err(format!(
            "coordinate profile {} does not match the exact registered frame composition",
            profile.id
        ));
    }
    for (label, domain) in [
        (
            "forward input",
            &profile.implementation_limits.bounds.forward_input,
        ),
        (
            "inverse input",
            &profile.implementation_limits.bounds.inverse_input,
        ),
    ] {
        validate_bounds(&profile.id, &format!("{label} x"), domain.x_metres)?;
        validate_bounds(&profile.id, &format!("{label} y"), domain.y_metres)?;
        validate_bounds(
            &profile.id,
            &format!("{label} height"),
            domain.height_metres,
        )?;
    }
    if profile.implementation_limits.bounds.endpoints != "inclusive"
        || profile.implementation_limits.bounds.forward_input.x_metres
            != [146638.75328730507, 246944.28939662225]
        || profile.implementation_limits.bounds.forward_input.y_metres
            != [311076.6402514785, 493969.6531147308]
        || profile
            .implementation_limits
            .bounds
            .forward_input
            .height_metres
            != [-200000.0, 200000.0]
        || profile.implementation_limits.bounds.inverse_input.x_metres
            != [468521.62963301654, 568795.3077858874]
        || profile.implementation_limits.bounds.inverse_input.y_metres
            != [2715194.691324701, 2898092.8430499462]
        || profile
            .implementation_limits
            .bounds
            .inverse_input
            .height_metres
            != [-200030.71127295776, 199973.794545956]
        || !profile
            .implementation_limits
            .bounds
            .inverse_input_is_forward_image_envelope
        || profile
            .implementation_limits
            .bounds
            .rectangle_membership_guaranteed
    {
        return Err(format!(
            "coordinate profile {} has unexpected frame domain bounds",
            profile.id
        ));
    }
    Ok(())
}
