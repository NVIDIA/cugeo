// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q1_result as q1_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q1-local-files/q1-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q1-local-files/renamed-q1-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q1-local-files")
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

/// Public-product-path acceptance over checked-in one-table Parquet against
/// the pinned rows, each distance within the band.
/// The isomorphic execution changes the relation, every source field, every
/// result field, and the data. Its under-limit result makes NULL, empty, or
/// outside-radius leakage observable rather than hidden below a TopK cutoff.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q1_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let renamed_expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(renamed_expected["input_row_count"], 10);
    assert_eq!(renamed_expected["qualifying_row_count"], 7);
    assert_eq!(renamed_expected["row_count"], 7);
    assert_eq!(renamed_expected["limit_truncated"], false);
    assert_eq!(
        renamed_expected["rejected_inputs"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let canonical = execute_local_file_query_with_expected_rows(
        &request("q1.sql", "trip", "trip.parquet"),
        &bootstrap,
        &[("trip", 129)],
    )
    .expect("canonical Q1 must execute through the public local-file path");
    let canonical_rows = q1_result::assert_small_rows_within_band(
        &canonical,
        &expected,
        &q1_result::CANONICAL_FIELDS,
    );

    let renamed = execute_local_file_query_with_expected_rows(
        &request(
            "renamed-nearest-trips.sql",
            "journey",
            "journey-renamed.parquet",
        ),
        &bootstrap,
        &[("journey", 10)],
    )
    .expect("fully renamed isomorphic Q1 must reach the same public execution path");
    let renamed_rows = q1_result::assert_small_rows_within_band(
        &renamed,
        &renamed_expected,
        &q1_result::RENAMED_FIELDS,
    );
    assert_eq!(canonical_rows.len(), 100);
    assert_eq!(renamed_rows.len(), 7);
}
