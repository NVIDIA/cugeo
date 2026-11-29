// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::path::PathBuf;

const SQL: &str = include_str!("../fixtures/spatialbench-q11/q11.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q11/sf1-expected.json");

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the Q11 SF1 live gate"))
}

fn execute(sql: &str) -> cugeo_geometry_execution::grouped_request::GroupedHostResult {
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
        .unwrap();
    file_catalog
        .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: PathBuf::from("spatialbench-q11/q11.sql"),
        file_catalog,
    };
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    execute_local_file_query(&request, &bootstrap).unwrap()
}

/// Exact product-path acceptance for SpatialBench Q11 over caller-mapped SF1
/// Parquet files. Ordinary test runs report it as ignored; when it is run,
/// missing data, bootstrap artifacts, or execution support fail.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn exact_q11_executes_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let expected_count = expected["rows"][0]["cross_zone_trip_count"]
        .as_i64()
        .expect("Q11 SF1 oracle must be an int64 count");
    assert_eq!(expected_count, 176391);
    assert!(!SQL.contains(".parquet"));

    let result = execute(SQL);
    assert_eq!(result.row_count(), 1);
    assert_eq!(result.columns().len(), 1);
    assert_eq!(result.columns()[0].field().name, "cross_zone_trip_count");
    assert_eq!(
        result.columns()[0].int64_values(),
        Some([expected_count].as_slice())
    );
    assert!(result.columns()[0].validity().is_none());

    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    assert_eq!(
        String::from_utf8(tsv).unwrap(),
        format!("cross_zone_trip_count\n{expected_count}\n")
    );
}

/// The native executor finds Q11's roles by lineage, not operation position:
/// joining the dropoff side first and writing the key comparison the other
/// way round both reach the same accelerated path and the same count.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn reordered_q11_reaches_the_same_path_over_sf1_local_files() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let expected_count = expected["rows"][0]["cross_zone_trip_count"]
        .as_i64()
        .unwrap();
    for sql in [
        "SELECT COUNT(*) AS c FROM trip t \
         JOIN zone d ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(d.z_boundary)) \
         JOIN zone p ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(p.z_boundary)) \
         WHERE p.z_zonekey != d.z_zonekey",
        "SELECT COUNT(*) AS c FROM trip t \
         JOIN zone p ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(p.z_boundary)) \
         JOIN zone d ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(d.z_boundary)) \
         WHERE d.z_zonekey <> p.z_zonekey",
    ] {
        let result = execute(sql);
        assert_eq!(
            result.columns()[0].int64_values(),
            Some([expected_count].as_slice())
        );
    }
}
