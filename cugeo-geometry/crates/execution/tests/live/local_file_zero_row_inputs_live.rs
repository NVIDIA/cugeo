// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Zero-row Parquet inputs are ordinary inputs: every query shape must return
//! its (empty) SQL answer instead of an internal failure.
//!
//! SpatialBench SF0.1 has a zero-row `building` table (the generator's
//! 20000 * (1 + log2(SF)) is negative there), which made canonical Q8 and Q12
//! fail at SF0.1; an empty `customer` table did the same to Q5. The empty
//! inputs under `fixtures/zero-row-inputs` are the checked-in Q5/Q8/Q12 (Q8: `building-nonnull`)
//! local-file fixtures sliced to zero rows by pyarrow 23.0.1
//! (`pq.write_table(pq.read_table(src).slice(0, 0), dst)`), plus one building
//! written with no row group at all (`pq.ParquetWriter(dst, schema).close()`).

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn request(sql: &str, tables: &[(&str, &str)]) -> LocalFileQueryRequest {
    let sql_path = fixtures().join(sql);
    let sql = fs::read_to_string(&sql_path).unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    for (name, file) in tables {
        file_catalog
            .insert_file(*name, fixtures().join(file))
            .unwrap();
    }
    LocalFileQueryRequest {
        sql,
        sql_path,
        file_catalog,
    }
}

fn expect_empty(
    bootstrap: &NativeQueryBootstrap,
    case: &str,
    sql: &str,
    tables: &[(&str, &str)],
    rows: &[(&str, u64)],
    columns: &[&str],
) {
    let result =
        execute_local_file_query_with_expected_rows(&request(sql, tables), bootstrap, rows)
            .unwrap_or_else(|error| panic!("{case}: zero-row input must execute: {error}"));
    assert_eq!(
        result.row_count(),
        0,
        "{case}: SQL answer over an empty input"
    );
    let names: Vec<&str> = result
        .columns()
        .iter()
        .map(|column| column.field().name.as_str())
        .collect();
    assert_eq!(names, columns, "{case}: result schema over an empty input");
}

const Q12_COLUMNS: &[&str] = &["t_tripkey", "avg_distance_to_5_nearest"];
const Q8_COLUMNS: &[&str] = &["b_buildingkey", "b_name", "nearby_pickup_count"];
const Q5_COLUMNS: &[&str] = &[
    "c_custkey",
    "customer_name",
    "pickup_month",
    "monthly_travel_hull_area",
    "dropoff_count",
];

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn zero_row_inputs_return_empty_answers() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let q12 = "spatialbench-q12-local-files/q12.sql";
    let q12_trip = "spatialbench-q12-local-files/trip.parquet";
    let q12_building = "spatialbench-q12-local-files/building.parquet";
    // KNN (Q12 shape): empty build side, in both empty-file layouts, then an
    // empty probe side.
    for building in [
        "zero-row-inputs/q12-building-zero-rows.parquet",
        "zero-row-inputs/q12-building-no-row-groups.parquet",
    ] {
        expect_empty(
            &bootstrap,
            building,
            q12,
            &[("trip", q12_trip), ("building", building)],
            &[("trip", 108), ("building", 0)],
            Q12_COLUMNS,
        );
    }
    expect_empty(
        &bootstrap,
        "Q12 empty trip",
        q12,
        &[
            ("trip", "zero-row-inputs/q12-trip-zero-rows.parquet"),
            ("building", q12_building),
        ],
        &[("trip", 0), ("building", 10)],
        Q12_COLUMNS,
    );
    // LazyGrouped DWithin count keyed by (Int64, text) (Q8 shape) with no groups.
    expect_empty(
        &bootstrap,
        "Q8 empty building",
        "spatialbench-q8-local-files/q8.sql",
        &[
            ("trip", "spatialbench-q8-local-files/trip.parquet"),
            ("building", "zero-row-inputs/q8-building-zero-rows.parquet"),
        ],
        &[("trip", 113), ("building", 0)],
        Q8_COLUMNS,
    );
    // Joined grouped hull area (Q5 shape): empty dimension, then empty fact.
    let q5 = "spatialbench-q5-local-files/q5.sql";
    expect_empty(
        &bootstrap,
        "Q5 empty customer",
        q5,
        &[
            ("trip", "spatialbench-q5-local-files/trip.parquet"),
            ("customer", "zero-row-inputs/q5-customer-zero-rows.parquet"),
        ],
        &[("trip", 661), ("customer", 0)],
        Q5_COLUMNS,
    );
    expect_empty(
        &bootstrap,
        "Q5 empty trip",
        q5,
        &[
            ("trip", "zero-row-inputs/q5-trip-zero-rows.parquet"),
            ("customer", "spatialbench-q5-local-files/customer.parquet"),
        ],
        &[("trip", 0), ("customer", 113)],
        Q5_COLUMNS,
    );
}
