// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Load a grouped normalized or explain fixture with its owner-derived identities.
pub fn load_grouped_fixture<T: serde::de::DeserializeOwned>(text: &str) -> T {
    let mut value: serde_json::Value = serde_json::from_str(text).unwrap();
    if let Some(requirements) = value.get_mut("requirements") {
        for requirement in requirements.as_array_mut().unwrap() {
            requirement["profile_digest"] =
                serde_json::to_value(cugeo_geometry_plan::catalog::Profile::Postgis.digest()).unwrap();
        }
    } else {
        value["schema_digest"] = serde_json::to_value(cugeo_geometry_plan::plan_schema_digest()).unwrap();
    }
    serde_json::from_value(value).unwrap()
}
