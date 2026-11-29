// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q10_result as q10_result;

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q10-local-files/q10-expected.json");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q10-local-files")
}

fn request(
    sql_name: &str,
    trip_name: &str,
    zone_name: &str,
    trip_file: &str,
    zone_file: &str,
) -> LocalFileQueryRequest {
    let root = fixture_root();
    let sql_path = root.join(sql_name);
    let sql = fs::read_to_string(&sql_path).unwrap();
    assert!(!sql.contains(".parquet"));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file(trip_name, root.join(trip_file))
        .unwrap();
    file_catalog
        .insert_file(zone_name, root.join(zone_file))
        .unwrap();
    LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    }
}

/// Exact public-product-path acceptance over the checked-in Q10 Parquet seam.
/// The second execution changes relation names, every physical field/output
/// name, and aggregate/projection order while retaining the same semantics.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q10_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();

    let canonical = execute_local_file_query(
        &request("q10.sql", "trip", "zone", "trip.parquet", "zone.parquet"),
        &bootstrap,
    )
    .expect("canonical Q10 must execute through the public local-file path");
    let canonical_tsv = q10_result::assert_small_exact(&canonical, &expected);

    let isomorphic = execute_local_file_query(
        &request(
            "renamed-spatial-aggregate.sql",
            "rides",
            "areas",
            "rides-renamed.parquet",
            "areas-renamed.parquet",
        ),
        &bootstrap,
    )
    .expect("renamed isomorphic Q10 must reach the same public execution path");
    q10_result::assert_reordered_small_exact(&isomorphic, &expected);
    assert!(!canonical_tsv.is_empty());
}
