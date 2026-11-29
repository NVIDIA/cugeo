// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reading Select's choice and native admission's strategies from the
//! `select` and `strategies` events `cugeo-geometry-query` writes to standard
//! error under `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1`.

/// The `fused` field of every `select` event in `stderr`, in order: one list
/// of fused stage implementation ABI names per plan the query ran. Panics on
/// a `select` event without a `fused` list of strings.
pub fn fused_per_plan(stderr: &str) -> Vec<Vec<String>> {
    stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| {
            event["cugeo_geometry_cudf_query_profile"].as_u64() == Some(1)
                && event["stage"].as_str() == Some("select")
        })
        .map(|event| {
            serde_json::from_value(event["fused"].clone())
                .unwrap_or_else(|_| panic!("a select event without a fused list: {event}"))
        })
        .collect()
}

/// The strategies that read demand terms in every `strategies` event in
/// `stderr`, in stage order: one list per plan the query ran. Panics on a
/// `strategies` event without a `stages` list.
pub fn demand_strategies_per_plan(stderr: &str) -> Vec<Vec<String>> {
    stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| {
            event["cugeo_geometry_cudf_query_profile"].as_u64() == Some(1)
                && event["stage"].as_str() == Some("strategies")
        })
        .map(|event| {
            event["stages"]
                .as_array()
                .unwrap_or_else(|| panic!("a strategies event without stages: {event}"))
                .iter()
                .filter(|stage| stage["reads_demand"].as_bool() == Some(true))
                .map(|stage| stage["strategy"].as_str().unwrap_or_default().to_owned())
                .collect()
        })
        .collect()
}
