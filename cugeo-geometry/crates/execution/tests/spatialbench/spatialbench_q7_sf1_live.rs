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
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, path::PathBuf};

const SQL: &str = include_str!("../fixtures/spatialbench-q7/q7.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q7/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q7/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q7 SF1 live gate"))
}

/// Exact profiled public-product-path acceptance over all six million SF1 trip
/// rows against the checked-in SedonaDB SF1 answer (provenance in
/// `sf1-expected.json`).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q7_executes_over_sf1_local_file() {
    assert_eq!(
        std::env::var_os("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE").as_deref(),
        Some(OsStr::new("1")),
        "the Q7 SF1 acceptance run must retain complete-query stage profiling"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["input"]["row_count"], 6_000_000);
    assert_eq!(expected["row_count"], 100);
    assert_eq!(
        expected["source_csv_sha256"],
        "d9f813c416ba27c5fa78efb1f17b7bf669b3c80e7ee55fc28f9b020df606a2d1"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    let oracle_tsv = EXPECTED_TSV;
    assert!(!SQL.contains(".parquet"));

    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: SQL.to_owned(),
        sql_path: PathBuf::from("spatialbench-q7/q7.sql"),
        file_catalog,
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result =
        execute_local_file_query_with_expected_rows(&request, &bootstrap, &[("trip", 6_000_000)])
            .unwrap();
    q7_result::assert_sf1(&result, oracle_tsv);

    // Streamed over SF1's four 1.5M-row groups as 4.5M + 1.5M rows: a later
    // chunk smaller than the first must not read as memory released below
    // the stage baseline.
    std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "4500000");
    let streamed =
        execute_local_file_query_with_expected_rows(&request, &bootstrap, &[("trip", 6_000_000)]);
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
    q7_result::assert_sf1(&streamed.unwrap(), oracle_tsv);
}
