// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::spatialbench_q5_result as q5_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q5-local-files/q5-expected.json");
fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q5-local-files")
}

fn request(
    sql_name: &str,
    trip_name: &str,
    customer_name: &str,
    trip_file: &str,
    customer_file: &str,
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
        .insert_file(customer_name, root.join(customer_file))
        .unwrap();
    LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    }
}

/// Public-product acceptance over two ordinary mapped Parquet inputs. Until
/// production Q5 dispatch lands this remains skipped by default; opting in is
/// deliberately a failing executable specification at the first missing
/// source-role/native-dispatch boundary.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn checked_in_q5_files_execute_exactly_through_geometry_query() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["counts"]["joined_rows"], 671);
    assert_eq!(expected["counts"]["qualifying_groups"], 110);
    assert_eq!(expected["counts"]["final_rows"], 100);
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();

    let canonical = execute_local_file_query_with_expected_rows(
        &request(
            "q5.sql",
            "trip",
            "customer",
            "trip.parquet",
            "customer.parquet",
        ),
        &bootstrap,
        &[("trip", 661), ("customer", 113)],
    )
    .expect("canonical Q5 must execute through the public local-file path");
    let renamed = execute_local_file_query_with_expected_rows(
        &request(
            "renamed-monthly-hull.sql",
            "journey",
            "rider_dim",
            "journey-renamed.parquet",
            "rider-renamed.parquet",
        ),
        &bootstrap,
        &[("journey", 661), ("rider_dim", 113)],
    )
    .expect("renamed/reordered/nullable Q5 must reach the same structural runtime path");

    let canonical_rows =
        q5_result::assert_local_exact(&canonical, &expected, q5_result::Layout::Canonical);
    let renamed_rows =
        q5_result::assert_local_exact(&renamed, &expected, q5_result::Layout::Renamed);
    assert_eq!(renamed_rows, canonical_rows);
}
