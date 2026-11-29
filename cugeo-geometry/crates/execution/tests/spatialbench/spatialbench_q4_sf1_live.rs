// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const SQL: &str = include_str!("../fixtures/spatialbench-q4/q4.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q4/sf1-expected.json");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q4 SF1 live gate"))
}

/// Exact product-path acceptance for SpatialBench Q4 over caller-mapped SF1
/// Parquet files. The checked-in digest covers every ordered output value,
/// including UTF-8 zone names, without copying a second 258-row oracle into
/// this repository. Ordinary test runs skip the GPU gate.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn exact_q4_executes_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 258);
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
        sql_path: PathBuf::from("spatialbench-q4/q4.sql"),
        file_catalog,
    };

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let result = execute_local_file_query(&request, &bootstrap).unwrap();
    assert_eq!(result.row_count(), 258);
    assert_eq!(result.columns().len(), 3);
    assert_eq!(result.columns()[0].field().name, "z_zonekey");
    assert_eq!(result.columns()[1].field().name, "z_name");
    assert_eq!(result.columns()[2].field().name, "trip_count");

    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let actual = format!("{:x}", Sha256::digest(&tsv));
    assert_eq!(actual, expected["canonical_tsv_sha256"].as_str().unwrap());
}

const LIMITS_EXPECTED: &str = include_str!("../fixtures/spatialbench-q4/sf1-limits-expected.json");

/// Q4 at SF1 with inner LIMITs other than 1000 (1 selects a point in no zone,
/// 37 a few zones, 100000 thousands). Each must run the same native path as
/// LIMIT 1000 and reproduce its SedonaDB reference digest; binding once
/// admitted the Read -> TopK -> Project WKB lineage only for LIMIT 1000.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn exact_q4_inner_limits_execute_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(LIMITS_EXPECTED).unwrap();
    let limits = expected["limits"].as_object().unwrap();
    assert_eq!(limits.len(), 3);
    assert_eq!(SQL.matches("LIMIT 1000").count(), 1);
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for (limit, expected) in limits {
        let mut file_catalog = LocalFileCatalog::new();
        file_catalog
            .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
            .unwrap();
        file_catalog
            .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
            .unwrap();
        let request = LocalFileQueryRequest {
            sql: SQL.replace("LIMIT 1000", &format!("LIMIT {limit}")),
            sql_path: PathBuf::from(format!("spatialbench-q4/q4-limit{limit}.sql")),
            file_catalog,
        };
        let result = execute_local_file_query(&request, &bootstrap)
            .unwrap_or_else(|error| panic!("LIMIT {limit}: {error}"));
        assert_eq!(
            result.row_count(),
            expected["row_count"].as_u64().unwrap(),
            "LIMIT {limit}"
        );
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let actual = format!("{:x}", Sha256::digest(&tsv));
        assert_eq!(
            actual,
            expected["canonical_tsv_sha256"].as_str().unwrap(),
            "LIMIT {limit}"
        );
    }
}
