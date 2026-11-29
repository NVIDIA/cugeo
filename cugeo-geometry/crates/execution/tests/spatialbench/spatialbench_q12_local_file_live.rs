// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q12_result as q12_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q12-local-files/q12-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q12-local-files/renamed-q12-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q12-local-files")
}

fn request(
    sql_name: &str,
    trip_relation: &str,
    building_relation: &str,
    trip_file: &str,
    building_file: &str,
) -> LocalFileQueryRequest {
    let root = fixture_root();
    let sql_path = root.join(sql_name);
    let sql = fs::read_to_string(&sql_path).unwrap();
    assert!(!sql.contains(".parquet"));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file(trip_relation, root.join(trip_file))
        .unwrap();
    file_catalog
        .insert_file(building_relation, root.join(building_file))
        .unwrap();
    LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    }
}

/// Executable public-product acceptance for the descriptor-driven native KNN
/// runtime. Both callers must use the same reusable composition without query
/// names, relation names, paths, field ordinals, K, or limit selecting it.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q12_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["counts"]["groups_before_limit"], 105);
    assert_eq!(expected["counts"]["final_rows"], 100);
    assert_eq!(
        expected["observable_cases"]["duplicate_trip_group"]["knn_pair_count"],
        10
    );
    assert_eq!(
        expected["observable_cases"]["cutoff_tie"]["included_tripkeys"],
        serde_json::json!([100])
    );

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let canonical = execute_local_file_query_with_expected_rows(
        &request(
            "q12.sql",
            "trip",
            "building",
            "trip.parquet",
            "building.parquet",
        ),
        &bootstrap,
        &[("trip", 108), ("building", 10)],
    )
    .expect("canonical Q12 must execute through the public local-file path");
    q12_result::assert_local_exact(&canonical, &expected, q12_result::Layout::Canonical);

    let renamed_expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(renamed_expected["k"], 3);
    assert_eq!(renamed_expected["limit"], 37);
    assert_eq!(renamed_expected["counts"]["final_rows"], 37);
    let renamed = execute_local_file_query_with_expected_rows(
        &request(
            "renamed-isolated-rides.sql",
            "ride_log",
            "structure_dim",
            "ride-log-renamed.parquet",
            "structure-renamed.parquet",
        ),
        &bootstrap,
        &[("ride_log", 108), ("structure_dim", 10)],
    )
    .expect("renamed/reordered/nullable Q12 must reach the same structural runtime path");
    q12_result::assert_local_exact(&renamed, &renamed_expected, q12_result::Layout::Renamed);
}
