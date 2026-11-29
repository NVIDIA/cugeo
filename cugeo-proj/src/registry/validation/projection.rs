// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::collections::BTreeSet;

pub(super) fn validate_projection_operations(
    registry: &Registry,
    expected: &BTreeSet<&str>,
) -> Result<(), String> {
    let families = registry
        .operations
        .iter()
        .map(|operation| operation.family.as_str())
        .collect::<BTreeSet<_>>();
    if families.len() != registry.operations.len() {
        return Err("operations contains duplicate family IDs".into());
    }
    if &families != expected {
        return Err("operations must represent exactly the 24 target families".into());
    }

    for operation in &registry.operations {
        if !matches!(
            operation.status.as_str(),
            "planned" | "repair-required" | "implemented" | "qualified"
        ) {
            return Err(format!(
                "operation {} has invalid status {}",
                operation.family, operation.status
            ));
        }
        if operation.method.proj_aliases.is_empty() {
            return Err(format!(
                "operation {} has no accepted PROJ alias",
                operation.family
            ));
        }
        if operation.profiles.is_empty() {
            return Err(format!("operation {} has no profiles", operation.family));
        }
        let profile_ids = operation
            .profiles
            .iter()
            .map(|profile| profile.id.as_str())
            .collect::<BTreeSet<_>>();
        if profile_ids.len() != operation.profiles.len() {
            return Err(format!(
                "operation {} contains duplicate profile IDs",
                operation.family
            ));
        }
        for profile in &operation.profiles {
            if profile.implementation_limits.is_none()
                != (profile.id == REFERENCE_ALGORITHM_PROFILE_ID)
            {
                return Err(format!(
                    "profile {} implementation limit presence disagrees with its execution domain",
                    profile.id
                ));
            }
            if let Some(version) = &profile.minimum_cuda_proj_version {
                let parts = version
                    .split('.')
                    .map(str::parse::<u32>)
                    .collect::<Result<Vec<_>, _>>();
                if parts.as_ref().map_or(true, |parts| parts.len() != 3) {
                    return Err(format!(
                        "profile {} has invalid minimum CUDA PROJ version {}",
                        profile.id, version
                    ));
                }
            }
            if let Some(limits) = &profile.implementation_limits {
                limits.validate(&profile.id)?;
            }
            if let Some(samples) = &profile.validation_sample_bounds {
                samples.validate(&profile.id)?;
            }
            if let Some(area) = &profile.area_of_use {
                area.validate(&profile.id)?;
            }
            let target = profile.numerical_budget.target_horizontal_metres;
            if !target.is_finite()
                || target <= 0.0
                || target > registry.coordinate_contract.maximum_horizontal_error_metres
            {
                return Err(format!(
                    "profile {} exceeds the horizontal numerical contract",
                    profile.id
                ));
            }
            if !matches!(
                profile.status.as_str(),
                "planned" | "repair-required" | "unsupported" | "implemented" | "qualified"
            ) {
                return Err(format!(
                    "profile {} has invalid status {}",
                    profile.id, profile.status
                ));
            }
            if profile.scope == "port-target-only" {
                if !profile.implementations.is_empty() {
                    return Err(format!(
                        "port target {} must not claim implementations",
                        profile.id
                    ));
                }
                if matches!(profile.status.as_str(), "implemented" | "qualified") {
                    return Err(format!(
                        "port target {} must not claim implemented or qualified status",
                        profile.id
                    ));
                }
            }
            if profile.status == "qualified" && profile.scope != "supported" {
                return Err(format!(
                    "qualified profile {} must have supported scope",
                    profile.id
                ));
            }
            if matches!(
                profile.status.as_str(),
                "planned" | "repair-required" | "unsupported"
            ) && !profile.implementations.is_empty()
            {
                return Err(format!(
                    "{} profile {} must not claim implementations",
                    profile.status, profile.id
                ));
            }
            let explicitly_unsupported =
                profile.status == "unsupported" || profile.scope == "unsupported";
            if explicitly_unsupported {
                let reason = profile.unsupported_reason.as_ref().ok_or_else(|| {
                    format!(
                        "unsupported profile {} must provide unsupported_reason",
                        profile.id
                    )
                })?;
                for (field, value) in [
                    ("code", &reason.code),
                    ("category", &reason.category),
                    ("operation_selection", &reason.operation_selection),
                    ("fallback", &reason.fallback),
                ] {
                    if value.trim().is_empty() {
                        return Err(format!(
                            "unsupported profile {} has empty unsupported_reason.{field}",
                            profile.id
                        ));
                    }
                }
            } else if profile.unsupported_reason.is_some() {
                return Err(format!(
                    "profile {} provides unsupported_reason without unsupported status or scope",
                    profile.id
                ));
            }
            for implementation in &profile.implementations {
                if !matches!(
                    implementation.status.as_str(),
                    "implemented-unqualified" | "qualified"
                ) {
                    return Err(format!(
                        "implementation {} has invalid status {}",
                        implementation.id, implementation.status
                    ));
                }
                if implementation.status == "qualified" && profile.status != "qualified" {
                    return Err(format!(
                        "qualified implementation {} belongs to unqualified profile {}",
                        implementation.id, profile.id
                    ));
                }
            }
        }
    }
    Ok(())
}
