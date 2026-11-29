// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! SpatialBench Q4 with inner LIMITs other than the benchmark's 1000, over the
//! checked-in `spatialbench-streamed-top-k` fixture and its independent
//! per-LIMIT oracle (`q4-limits-expected.json`, written by `generate.py`).
//!
//! Regression: native source binding once recognized the row-preserving
//! `Read -> TopK -> Field -> Project -> Field` WKB lineage only for LIMIT 1000,
//! so every other LIMIT of the same shape failed with TYPE_MISMATCH "source
//! field storage kind". The LIMIT value is a parameter of the plan, never part
//! of its admission, so each LIMIT must run the same path and match its oracle,
//! whole and in streamed chunks, over ordered and shuffled trips.
//!
//! The chunking knob is a process environment variable, so the module holds
//! exactly one test, which tools/live_tests.py runs alone in its process, and
//! mutates it sequentially.

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const EXPECTED: &str =
    include_str!("../fixtures/spatialbench-streamed-top-k/q4-limits-expected.json");

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn request(limit: &str, trip: &str) -> LocalFileQueryRequest {
    let fixtures = fixtures();
    let sql_path = fixtures.join("spatialbench-q4/q4.sql");
    let q4 = fs::read_to_string(&sql_path).unwrap();
    assert_eq!(q4.matches("LIMIT 1000").count(), 1);
    let root = fixtures.join("spatialbench-streamed-top-k");
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file("trip", root.join(trip)).unwrap();
    file_catalog
        .insert_file("zone", root.join("zone.parquet"))
        .unwrap();
    LocalFileQueryRequest {
        sql: q4.replace("LIMIT 1000", &format!("LIMIT {limit}")),
        sql_path,
        file_catalog,
    }
}

fn run(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    chunk_rows: Option<u64>,
) -> String {
    match chunk_rows {
        Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
        None => std::env::remove_var(CHUNK_ROWS),
    }
    let result = execute_local_file_query(request, bootstrap);
    std::env::remove_var(CHUNK_ROWS);
    let result = result.unwrap_or_else(|error| panic!("{}: {error}", request.sql));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn q4_runs_every_inner_limit_against_its_oracle() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let expected: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(EXPECTED).unwrap();
    assert!(expected.len() >= 8 && !expected.contains_key("1000"));
    let mut nonempty = 0;
    for (limit, rows) in &expected {
        let mut oracle = String::from("z_zonekey\tz_name\ttrip_count\n");
        for row in rows.as_array().unwrap() {
            oracle.push_str(&format!(
                "{}\t{}\t{}\n",
                row[0],
                row[1].as_str().unwrap(),
                row[2]
            ));
        }
        nonempty += usize::from(!rows.as_array().unwrap().is_empty());
        for trip in ["trip.parquet", "trip-shuffled.parquet"] {
            let request = request(limit, trip);
            // None: the whole input; 7 and 999 split and span 250-row groups.
            for chunk_rows in [None, Some(7), Some(999)] {
                assert_eq!(
                    run(&request, &bootstrap, chunk_rows),
                    oracle,
                    "LIMIT {limit} over {trip} with chunks {chunk_rows:?}"
                );
            }
        }
    }
    assert!(nonempty >= 6, "too few LIMITs select a point inside a zone");
}
