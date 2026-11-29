// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q6_result as q6_result;

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, path::PathBuf};

const SQL: &str = include_str!("../fixtures/spatialbench-q6/q6.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q6/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q6/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q6 SF1 live gate"))
}

/// Exact profiled product-path acceptance for Q6 over caller-mapped SF1
/// Parquet. Numeric and Duration remain exact in the product result; only this
/// historical answer comparison converts them to float64 fields.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q6_executes_over_sf1_local_files() {
    assert_eq!(
        std::env::var_os("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE").as_deref(),
        Some(OsStr::new("1")),
        "the Q6 SF1 acceptance run must retain complete-query stage profiling"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 3);
    assert_eq!(
        expected["source_csv_sha256"],
        "6a97b6fae54d4d2d0b54a26ce3ba1882f4ba5e7d2042dde8131dfe74cafd1efd"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "a8537963bb59e6f8b3ce0f47d02808daf1fc9ea6b00b6abb76cbdb3e27c5d3a0"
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
    file_catalog
        .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: SQL.to_owned(),
        sql_path: PathBuf::from("spatialbench-q6/q6.sql"),
        file_catalog,
    };

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result = execute_local_file_query(&request, &bootstrap).unwrap();
    q6_result::assert_sf1(&result, EXPECTED_TSV);

    // The zone input supplied in row-range partitions (156095 rows in 4):
    // each read against every chunk of a 4-chunk trip stream, then against a
    // resident trip input.
    std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS", "40000");
    std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "1500000");
    let outer = execute_local_file_query(&request, &bootstrap);
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
    q6_result::assert_sf1(&outer.unwrap(), EXPECTED_TSV);
    let inner = execute_local_file_query(&request, &bootstrap);
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS");
    q6_result::assert_sf1(&inner.unwrap(), EXPECTED_TSV);
}
