// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q3_result as q3_result;

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q3-local-files/q3-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q3-local-files")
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

/// Exact public-product-path acceptance over a checked-in one-table Parquet
/// seam. The second execution changes the relation, file, every source field,
/// and every result field so query identity cannot select a special path.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q3_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();

    let canonical =
        execute_local_file_query(&request("q3.sql", "trip", "trip.parquet"), &bootstrap)
            .expect("canonical Q3 must execute through the public local-file path");
    let canonical_rows =
        q3_result::assert_small_exact(&canonical, &expected, &q3_result::CANONICAL_FIELDS);

    let renamed = execute_local_file_query(
        &request(
            "renamed-monthly-proximity.sql",
            "journey",
            "journey-renamed.parquet",
        ),
        &bootstrap,
    )
    .expect("fully renamed isomorphic Q3 must reach the same public execution path");
    let renamed_rows =
        q3_result::assert_small_exact(&renamed, &expected, &q3_result::RENAMED_FIELDS);
    assert_eq!(renamed_rows, canonical_rows);
}
