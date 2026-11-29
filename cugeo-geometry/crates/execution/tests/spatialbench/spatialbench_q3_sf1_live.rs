// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q3_result as q3_result;

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, path::PathBuf};

const SQL: &str = include_str!("../fixtures/spatialbench-q3/q3.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q3/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q3/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q3 SF1 live gate"))
}

/// Exact profiled public-product-path acceptance for Q3 over caller-mapped SF1
/// Parquet. Timestamp, Numeric, and Duration stay exact in the product result;
/// only comparison to Sedona's historical float64 answer normalizes them.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q3_executes_over_sf1_local_file() {
    assert_eq!(
        std::env::var_os("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE").as_deref(),
        Some(OsStr::new("1")),
        "the Q3 SF1 acceptance run must retain complete-query stage profiling"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 22);
    assert_eq!(
        expected["source_csv_sha256"],
        "6f467fb5ba555cd08c615a472cd02d3afe5e93a1db6c94c99ef64544fb42be45"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "ce13448de504b6a6c4787c3fc4e0ece7edcb8d9f28f65eff8f9732b2ae74ac01"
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
        sql_path: PathBuf::from("spatialbench-q3/q3.sql"),
        file_catalog,
    };

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result = execute_local_file_query(&request, &bootstrap).unwrap();
    q3_result::assert_sf1(&result, EXPECTED_TSV);
}
