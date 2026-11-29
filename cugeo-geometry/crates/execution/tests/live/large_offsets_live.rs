// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Int64 (large string/binary) offsets end to end.
//!
//! The fixture is the checked-in Q10 local-file pair rewritten by
//! `fixtures/spatialbench-q10-large-offsets/generate.py` with Arrow
//! large_binary WKB columns and a large_string zone name. libcudf chooses
//! Int64 offsets from payload size, so LIBCUDF_LARGE_STRINGS_THRESHOLD forces
//! them here: WKB columns (complete or streamed in chunks) decode through
//! CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64, and the zone-name text column is imported, grouped
//! on and exported with Int64 offsets, each to PostgreSQL's rows. The knobs
//! are process environment variables, so the module holds exactly one test,
//! which tools/live_tests.py runs alone in its process.

use crate::spatialbench_q10_result as q10_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const THRESHOLD: &str = "LIBCUDF_LARGE_STRINGS_THRESHOLD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q10-local-files/q10-expected.json");

fn request(fixture: &str) -> LocalFileQueryRequest {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let sql_path = fixtures.join("spatialbench-q10-local-files/q10.sql");
    let root = fixtures.join(fixture);
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    file_catalog
        .insert_file("zone", root.join("zone.parquet"))
        .unwrap();
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

fn run(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    threshold: Option<&str>,
    chunk_rows: Option<&str>,
) -> Result<Vec<u8>, LocalFileQueryError> {
    for (name, value) in [(THRESHOLD, threshold), (CHUNK_ROWS, chunk_rows)] {
        match value {
            Some(value) => std::env::set_var(name, value),
            None => std::env::remove_var(name),
        }
    }
    let result = execute_local_file_query(request, bootstrap);
    std::env::remove_var(THRESHOLD);
    std::env::remove_var(CHUNK_ROWS);
    let result = result?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(tsv)
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn int64_offsets_are_read_end_to_end() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let reference = request("spatialbench-q10-local-files");
    let large = request("spatialbench-q10-large-offsets");
    let complete = run(&reference, &bootstrap, None, None).unwrap();

    // Arrow large types alone keep libcudf's Int32 offsets.
    assert_eq!(run(&large, &bootstrap, None, None).unwrap(), complete);

    // 200 bytes: both WKB columns (315 and 744 payload bytes) use Int64
    // offsets; the 91-byte zone-name column keeps Int32 text offsets.
    std::env::set_var(THRESHOLD, "200");
    let checked = execute_local_file_query(&large, &bootstrap).unwrap();
    std::env::remove_var(THRESHOLD);
    q10_result::assert_small_exact(&checked, &expected);
    assert_eq!(
        run(&large, &bootstrap, Some("200"), None).unwrap(),
        complete
    );

    // 100 bytes with 8-row chunks: every streamed trip chunk (168 or 147 WKB
    // bytes) and the resident zone WKB use Int64 offsets.
    assert_eq!(
        run(&large, &bootstrap, Some("100"), Some("8")).unwrap(),
        complete
    );
    assert_eq!(
        run(&reference, &bootstrap, Some("100"), Some("8")).unwrap(),
        complete
    );

    // 50 bytes: the zone-name text column (91 bytes) becomes Int64 as well,
    // and is read as a grouping key and an output column.
    std::env::set_var(THRESHOLD, "50");
    let checked = execute_local_file_query(&large, &bootstrap);
    std::env::remove_var(THRESHOLD);
    q10_result::assert_small_exact(&checked.unwrap(), &expected);
    assert_eq!(run(&large, &bootstrap, Some("50"), None).unwrap(), complete);

    // 1 byte with 8-row chunks: every text and binary column and chunk with a
    // payload uses Int64 offsets.
    for fixture in [&large, &reference] {
        assert_eq!(run(fixture, &bootstrap, Some("1"), None).unwrap(), complete);
        assert_eq!(
            run(fixture, &bootstrap, Some("1"), Some("8")).unwrap(),
            complete
        );
    }
}
