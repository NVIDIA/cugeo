// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

pub(crate) fn profile(id: &str) -> Option<&'static Profile> {
    registry()
        .operations
        .iter()
        .flat_map(|operation| &operation.profiles)
        .find(|profile| profile.id == id)
}

/// Whether `method` is the PROJ name of a registered map projection family.
pub(crate) fn is_projection_method(method: &str) -> bool {
    registry().operations.iter().any(|operation| {
        operation
            .method
            .proj_aliases
            .iter()
            .any(|alias| alias == method)
    })
}

pub fn capabilities_json() -> String {
    serde_json::to_string_pretty(registry()).expect("serialize registry")
}
