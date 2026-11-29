// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Live: an execution whose resident attempt runs out of device memory is
//! retried with its region input in row-range partitions, through the
//! public local-file path, and returns exactly the resident result.
//!
//! The retry over a real native context (the failed attempt's
//! release, the context's reuse and a restarted streamed input) for Q4, Q6
//! (a filtered region input) and Q10 (a LEFT join's preserved region side).

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::path::PathBuf;

const QUERIES: [(&str, &str); 3] = [
    ("q4", include_str!("../fixtures/spatialbench-q4/q4.sql")),
    ("q6", include_str!("../fixtures/spatialbench-q6/q6.sql")),
    ("q10", include_str!("../fixtures/spatialbench-q10/q10.sql")),
];

fn required_path(name: &'static str) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{name} is required by the partition fallback live test"))
}

fn tsv(request: &LocalFileQueryRequest, bootstrap: &NativeQueryBootstrap) -> Vec<u8> {
    let result = execute_local_file_query(request, bootstrap)
        .unwrap_or_else(|error| panic!("{}: {error}", request.sql_path.display()));
    let mut bytes = Vec::new();
    write_tsv(&result, &mut bytes).unwrap();
    bytes
}

/// The resident attempt fails while loading the zone input, after executing
/// over it, or (with trip streamed) when its native execution aborts on
/// failed chunk reads; each retry partitions the zone input and matches the
/// resident result byte for byte.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, SPATIALBENCH_TRIP_PARQUET, SPATIALBENCH_ZONE_PARQUET; run tools/live_tests.py"]
fn an_exhausted_resident_attempt_is_retried_partitioned() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    // Four streamed chunks at SF1; smaller data (a sanitizer run) sets its own.
    let chunk_rows =
        std::env::var("PARTITION_FALLBACK_CHUNK_ROWS").unwrap_or_else(|_| "1500000".to_owned());
    for (name, sql) in QUERIES {
        let mut file_catalog = LocalFileCatalog::new();
        file_catalog
            .insert_file("trip", required_path("SPATIALBENCH_TRIP_PARQUET"))
            .unwrap();
        file_catalog
            .insert_file("zone", required_path("SPATIALBENCH_ZONE_PARQUET"))
            .unwrap();
        let request = LocalFileQueryRequest {
            sql: sql.to_owned(),
            sql_path: PathBuf::from(format!("{name}.sql")),
            file_catalog,
        };
        let resident = tsv(&request, &bootstrap);
        for (mode, chunk_rows) in [
            ("input-load", None),
            ("execution", None),
            ("execution", Some(chunk_rows.as_str())),
            ("chunk", Some(chunk_rows.as_str())),
        ] {
            std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION", mode);
            if let Some(rows) = chunk_rows {
                std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", rows);
            }
            let retried = std::panic::catch_unwind(|| tsv(&request, &bootstrap));
            std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION");
            std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
            assert!(
                retried.is_ok_and(|retried| retried == resident),
                "{name} {mode} {chunk_rows:?}"
            );
        }
    }
}
