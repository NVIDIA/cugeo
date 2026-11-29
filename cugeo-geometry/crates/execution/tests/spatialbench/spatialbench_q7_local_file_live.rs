// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q7_result as q7_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q7-local-files/q7-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q7-local-files/renamed-q7-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q7-local-files")
}

fn request(sql_name: &str, relation: &str, parquet_name: &str) -> LocalFileQueryRequest {
    let root = fixture_root();
    let sql_path = root.join(sql_name);
    let sql = fs::read_to_string(&sql_path).unwrap();
    assert!(!sql.contains(".parquet"));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file(relation, root.join(parquet_name))
        .unwrap();
    LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    }
}

/// Public product-path acceptance prepared ahead of Q7 runtime dispatch.  It
/// stays opt-in until that reusable execution shape is implemented.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q7_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let renamed_expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(expected["input_row_count"], 128);
    assert_eq!(expected["row_count"], 100);
    assert_eq!(renamed_expected["input_row_count"], 17);
    assert_eq!(renamed_expected["row_count"], 17);
    assert_eq!(renamed_expected["limit_truncated"], false);

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let canonical = execute_local_file_query_with_expected_rows(
        &request("q7.sql", "trip", "trip.parquet"),
        &bootstrap,
        &[("trip", 128)],
    )
    .expect("canonical Q7 must execute through the public local-file path");
    q7_result::assert_small(&canonical, &expected, q7_result::Layout::Canonical);

    let renamed = execute_local_file_query_with_expected_rows(
        &request(
            "renamed-route-detours.sql",
            "journey",
            "journey-renamed.parquet",
        ),
        &bootstrap,
        &[("journey", 17)],
    )
    .expect("fully renamed/reordered Q7 must reach the same public execution path");
    q7_result::assert_small(&renamed, &renamed_expected, q7_result::Layout::Renamed);
}
