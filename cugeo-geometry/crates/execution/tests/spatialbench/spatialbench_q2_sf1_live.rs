// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::{ffi::OsStr, path::PathBuf};

const SQL: &str = include_str!("../fixtures/spatialbench-q2/q2.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q2/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q2/sf1-expected.tsv");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q2 SF1 live gate"))
}

fn pinned_fixture() -> (serde_json::Value, i64) {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["input"]["trip_row_count"], 6_000_000);
    assert_eq!(expected["input"]["zone_row_count"], 156_095);
    assert_eq!(expected["row_count"], 1);
    assert_eq!(
        expected["query_source_revision"],
        "2c88536a24b3c34c13cc93a465e9e7c199128833"
    );
    assert_eq!(
        expected["query_source_sha256"],
        "2017ca7e9ca6ad234cfe393782495a015ade8f1ccb5ad34c493bfefb1b9bfc63"
    );
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "bde78c9b1598fc074fb3a5f4a40adcb058993251cebd07dcc5eeb286d071266e"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "8b6b30003e678bab733ebb50d6930302b3e60faa2055ef0ce0e82665401b0234"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(SQL.as_bytes())),
        expected["canonical_sql_sha256"].as_str().unwrap()
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert_eq!(
        expected["profile_receipt"]["required_environment"],
        "CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1"
    );
    assert_eq!(
        expected["profile_receipt"]["required_complete_query_stages"],
        serde_json::json!(["schema_discovery", "end_to_end"])
    );
    assert!(!SQL.contains(".parquet"));

    let expected_count = expected["rows"][0]["trip_count_in_coconino_county"]
        .as_i64()
        .expect("Q2 SF1 oracle must be an int64 count");
    assert_eq!(expected_count, 541);
    (expected, expected_count)
}

#[test]
fn q2_sf1_fixture_is_pinned() {
    let _ = pinned_fixture();
}

/// Exact profiled public-product-path acceptance for Q2 over caller-mapped SF1
/// Parquet. The checked-in scalar oracle is byte-identical to the donor CSV, so
/// the gate covers source discovery through typed host and TSV result export
/// without depending on an external oracle path.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn exact_profiled_q2_executes_over_sf1_local_files() {
    assert_eq!(
        std::env::var_os("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE").as_deref(),
        Some(OsStr::new("1")),
        "the Q2 SF1 acceptance run must retain complete-query stage profiling"
    );

    let (_, expected_count) = pinned_fixture();

    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
        .unwrap();
    file_catalog
        .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: SQL.to_owned(),
        sql_path: PathBuf::from("spatialbench-q2/q2.sql"),
        file_catalog,
    };

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result = execute_local_file_query_with_expected_rows(
        &request,
        &bootstrap,
        &[("trip", 6_000_000), ("zone", 156_095)],
    )
    .unwrap();
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.columns().len(), 1);
    assert_eq!(
        result.columns()[0].field().name,
        "trip_count_in_coconino_county"
    );
    assert_eq!(
        result.columns()[0].int64_values(),
        Some([expected_count].as_slice())
    );
    assert!(result.columns()[0].validity().is_none());

    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    assert_eq!(tsv, EXPECTED_TSV.as_bytes());
}
