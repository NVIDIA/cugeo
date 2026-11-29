// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Streamed point-input scans over the checked-in Q10 local-file fixture.
//! (Every other streamed shape is covered by SF1 forced-chunk runs of the
//! SpatialBench gates: set CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS for those binaries.)
//!
//! Every forced chunking must reproduce the complete-input result byte for
//! byte: chunk boundaries split every zone group (including duplicate and NULL
//! zone keys), one-row chunks make chunks whose aggregate arguments are
//! entirely NULL, and an injected zero-row chunk is tolerated. Injected producer faults (a gap, a premature
//! end, a producer error, a producer panic) must fail the execution closed.
//!
//! The chunking and fault knobs are process environment variables, so the
//! module holds exactly one test, which tools/live_tests.py runs alone in its
//! process, and mutates them sequentially.

use crate::spatialbench_q10_result as q10_result;

use crate::failure_codes;

use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use failure_codes::{codes, Codes};
use std::{fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const FAULT: &str = "CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT";
const Q10_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q10-local-files/q10-expected.json");

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn request(root: &str, sql: &str, tables: &[(&str, &str)]) -> LocalFileQueryRequest {
    let root = fixture(root);
    let sql_path = root.join(sql);
    let mut file_catalog = LocalFileCatalog::new();
    for (relation, file) in tables {
        file_catalog
            .insert_file(*relation, root.join(file))
            .unwrap();
    }
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

fn q10() -> LocalFileQueryRequest {
    request(
        "spatialbench-q10-local-files",
        "q10.sql",
        &[("trip", "trip.parquet"), ("zone", "zone.parquet")],
    )
}

fn run(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    chunk_rows: Option<u64>,
    fault: Option<&str>,
) -> Result<Vec<u8>, LocalFileQueryError> {
    match chunk_rows {
        Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
        None => std::env::remove_var(CHUNK_ROWS),
    }
    match fault {
        Some(fault) => std::env::set_var(FAULT, fault),
        None => std::env::remove_var(FAULT),
    }
    let result = execute_local_file_query(request, bootstrap);
    std::env::remove_var(CHUNK_ROWS);
    std::env::remove_var(FAULT);
    let result = result?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(tsv)
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn streamed_point_scans_match_complete_inputs_and_fail_closed_on_faults() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();

    // Q10: every zone group, including NULL-argument rows, crosses chunk
    // boundaries; one-row chunks hold entirely NULL AVG arguments.
    let expected: serde_json::Value = serde_json::from_str(Q10_EXPECTED).unwrap();
    let q10 = q10();
    let complete = run(&q10, &bootstrap, None, None).unwrap();
    for rows in [1, 2, 3, 4, 7, 14, 15, 16] {
        let streamed = run(&q10, &bootstrap, Some(rows), None).unwrap();
        assert_eq!(streamed, complete, "Q10 with {rows}-row chunks");
    }
    std::env::set_var(CHUNK_ROWS, "3");
    let checked = execute_local_file_query(&q10, &bootstrap).unwrap();
    std::env::remove_var(CHUNK_ROWS);
    q10_result::assert_small_exact(&checked, &expected);

    // A zero-row chunk between planned chunks is exact.
    let with_empty = run(&q10, &bootstrap, Some(4), Some("empty-chunk")).unwrap();
    assert_eq!(with_empty, run(&q10, &bootstrap, None, None).unwrap());

    // Producer faults fail closed: a broken chunk sequence with the
    // native length-mismatch status, a producer failure at input load. The
    // protocol diagnostic names which rule the stream broke.
    for (fault, stage, status, message) in [
        (
            "gap",
            FileQueryStage::Execution,
            Some("CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH"),
            "not contiguous",
        ),
        (
            "early-end",
            FileQueryStage::Execution,
            Some("CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH"),
            "ended before its declared rows",
        ),
        (
            "producer-error",
            FileQueryStage::InputLoad,
            None,
            "injected streamed producer failure",
        ),
        (
            "producer-panic",
            FileQueryStage::Execution,
            None,
            "producer panicked",
        ),
    ] {
        let error = run(&q10, &bootstrap, Some(4), Some(fault)).unwrap_err();
        assert_eq!(
            codes(&error),
            Some(Codes {
                stage,
                layer: if status.is_some() {
                    RejectionLayer::Native
                } else {
                    RejectionLayer::Planner
                },
                native_status: status,
                refusal_class: None,
            }),
            "{fault}: {error}"
        );
        assert!(error.to_string().contains(message), "{fault}: {error}");
    }

    // Rejected streams leave nothing behind that affects later executions.
    assert_eq!(
        run(&q10, &bootstrap, Some(5), None).unwrap(),
        run(&q10, &bootstrap, None, None).unwrap()
    );
}
