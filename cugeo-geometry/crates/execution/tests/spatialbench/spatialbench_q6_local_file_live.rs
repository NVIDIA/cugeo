// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q6_result as q6_result;

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q6-local-files/q6-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q6-local-files")
}

fn request(
    sql_name: &str,
    left_relation: &str,
    left_file: &str,
    right_relation: &str,
    right_file: &str,
) -> LocalFileQueryRequest {
    let root = fixture_root();
    let sql_path = root.join(sql_name);
    let sql = fs::read_to_string(&sql_path).unwrap();
    assert!(!sql.contains(".parquet"));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file(left_relation, root.join(left_file))
        .unwrap();
    file_catalog
        .insert_file(right_relation, root.join(right_file))
        .unwrap();
    LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    }
}

/// Exact public-product-path acceptance over the checked-in Q6 Parquet seam.
/// The second execution renames both relations and every referenced field, and
/// reverses predicate order, preventing benchmark/catalog/field-name dispatch.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q6_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();

    let canonical = execute_local_file_query(
        &request("q6.sql", "trip", "trip.parquet", "zone", "zone.parquet"),
        &bootstrap,
    )
    .expect("canonical Q6 must execute through the public local-file path");
    let canonical_rows =
        q6_result::assert_small_exact(&canonical, &expected, &q6_result::CANONICAL_FIELDS);

    let isomorphic = execute_local_file_query(
        &request(
            "renamed-spatial-aggregate.sql",
            "journey",
            "journey.parquet",
            "region",
            "region.parquet",
        ),
        &bootstrap,
    )
    .expect("renamed isomorphic Q6 must reach the same public execution path");
    let isomorphic_rows =
        q6_result::assert_small_exact(&isomorphic, &expected, &q6_result::RENAMED_FIELDS);
    assert_eq!(isomorphic_rows, canonical_rows);
}
