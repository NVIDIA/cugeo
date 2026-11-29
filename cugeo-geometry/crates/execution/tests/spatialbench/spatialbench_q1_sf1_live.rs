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
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, path::PathBuf};

const SQL: &str = include_str!("../fixtures/spatialbench-q1/q1.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q1/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q1/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q1 SF1 live gate"))
}

/// Exact profiled public-product-path acceptance over all six million SF1 trip
/// rows. Float tolerance exists only at the donor CSV boundary and follows the
/// precision printed independently for each oracle field.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q1_executes_over_sf1_local_file() {
    assert_eq!(
        std::env::var_os("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE").as_deref(),
        Some(OsStr::new("1")),
        "the Q1 SF1 acceptance run must retain complete-query stage profiling"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["input"]["row_count"], 6_000_000);
    assert_eq!(expected["row_count"], 94);
    assert_eq!(
        expected["source_csv_sha256"],
        "fb8f71673cb229b36f8556f694cdb347bb8b848fa080c6204187bc4501b9b004"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert!(!SQL.contains(".parquet"));

    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: SQL.to_owned(),
        sql_path: PathBuf::from("spatialbench-q1/q1.sql"),
        file_catalog,
    };

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result =
        execute_local_file_query_with_expected_rows(&request, &bootstrap, &[("trip", 6_000_000)])
            .unwrap();
    q1_result::assert_sf1(&result, EXPECTED_TSV);

    // Streamed over SF1's four 1.5M-row groups as 4.5M + 1.5M rows: a later
    // chunk smaller than the first must not read as memory released below
    // the stage baseline.
    std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "4500000");
    let streamed =
        execute_local_file_query_with_expected_rows(&request, &bootstrap, &[("trip", 6_000_000)]);
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
    q1_result::assert_sf1(&streamed.unwrap(), EXPECTED_TSV);
}
