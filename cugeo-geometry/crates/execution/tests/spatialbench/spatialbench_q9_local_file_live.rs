// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q9_result as q9_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q9-local-files/q9-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q9-local-files/renamed-q9-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q9-local-files")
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

/// Exact public-product-path acceptance over one shared region source. The
/// isomorphic execution changes the relation, physical field order and names,
/// output order and names, nullability, and adds a nullable source row while
/// preserving the same 100-row bag-semantic result.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q9_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let renamed_expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(expected["candidate_row_count"], 119);
    assert_eq!(expected["row_count"], 100);
    assert_eq!(expected["observable_cases"]["discarded_after_limit"], 19);
    assert_eq!(renamed_expected["nullable_source_row"], 17);
    assert_eq!(renamed_expected["empty_source_row"], 18);
    assert_eq!(renamed_expected["rows"], expected["rows"]);

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let canonical = execute_local_file_query_with_expected_rows(
        &request("q9.sql", "building", "building.parquet"),
        &bootstrap,
        &[("building", 17)],
    )
    .expect("canonical Q9 must execute through the public local-file path");
    q9_result::assert_local_exact(&canonical, &expected, q9_result::Layout::Canonical);

    let renamed = execute_local_file_query_with_expected_rows(
        &request(
            "renamed-building-overlap.sql",
            "structure",
            "structure-renamed.parquet",
        ),
        &bootstrap,
        &[("structure", 19)],
    )
    .expect("renamed/reordered nullable Q9 must reach the same structural runtime path");
    q9_result::assert_local_exact(&renamed, &renamed_expected, q9_result::Layout::Renamed);
}
