// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! MIN and MAX over bytea, run through the public local-file path on the GPU
//! against PostgreSQL's rows.
//!
//! Running every checked-in `bytea-extrema` query on the default route
//! and forced generic, with `blobs` read whole and in 7-row chunks, including
//! one Read that takes MIN/MAX of a column and also decodes it.
//!
//! A case whose ORDER BY is total compares its rows in order; the others
//! compare as multisets, NULLs included. Every chunked run of a case whose
//! `blobs` input streams must read it in more than one chunk.

use cugeo_geometry_execution::{
    grouped_request::GroupedHostResult,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::fmt::Write as _;
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_BYTEA_EXTREMA_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "bytea-extrema-run ";
const TEST: &str = "bytea_extrema_live::bytea_extrema_match_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bytea-extrema")
}

struct Case {
    name: String,
    streams: bool,
    ordered: bool,
}

fn cases() -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            streams: case["streams"].as_bool().unwrap(),
            ordered: case["ordered"].as_bool().unwrap(),
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    cases
}

fn rows(tsv: &str, ordered: bool) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    if !ordered {
        rows.sort_unstable();
    }
    rows
}

fn execute(
    sql: String,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("blobs", root().join("blobs.parquet"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql,
        sql_path: root().join("manifest.json"),
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )
}

fn run(case: &Case, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> String {
    let sql = fs::read_to_string(root().join(format!("{}.sql", case.name))).unwrap();
    let result = execute(sql, bootstrap, fusion)
        .unwrap_or_else(|error| panic!("{} {fusion:?}: {error}", case.name));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

/// Every (case, chunk rows, fusion) run in order; `None` reads `blobs` whole.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Option<&'static str>, Fusion)> {
    let mut runs = Vec::new();
    for chunk_rows in [None, Some("7")] {
        for case in cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                runs.push((label, case, chunk_rows, fusion));
            }
        }
    }
    runs
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    eprintln!(
        "native identity: {}",
        serde_json::to_string(
            &cugeo_geometry_execution::query_cli::native_build_identity(&bootstrap).unwrap()
        )
        .unwrap()
    );
    let cases = cases();
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let tsv = run(case, &bootstrap, fusion);
        let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(
            rows(body, case.ordered),
            rows(&expected, case.ordered),
            "{label}:\n{tsv}"
        );
    }
    std::env::remove_var(CHUNK_ROWS);
}

// The native profile reaches only stderr, so a child process runs the cases.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn bytea_extrema_match_postgresql() {
    if std::env::var_os(CHILD).is_some() {
        child();
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            TEST,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD, "1")
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .env_remove(CHUNK_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    let mut seen: Vec<(String, Vec<u64>)> = Vec::new();
    for line in stderr.lines() {
        if line.starts_with("native identity:") {
            eprintln!("{line}");
        }
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new()));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let chunks = value["input_chunks"].as_u64().unwrap();
            seen.last_mut()
                .expect("a profile line before any run")
                .1
                .push(chunks);
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    for ((label, chunks), (want, case, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        eprintln!("{label}: input_chunks={chunks:?}");
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_some() && case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn min_max_of_a_column_the_same_read_decodes_matches_input_model() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    // The fixture emitter's first two coordinate rows contain every point
    // whose Y is below 3; one of those eight cells is NULL.
    let mut candidates = Vec::new();
    for (x, y) in [
        (1.0_f64, 1.0_f64),
        (2.0, 1.0),
        (3.0, 1.0),
        (4.0, 1.0),
        (1.0, 2.0),
        (3.0, 2.0),
        (4.0, 2.0),
    ] {
        let mut wkb = vec![1, 1, 0, 0, 0];
        wkb.extend(x.to_le_bytes());
        wkb.extend(y.to_le_bytes());
        candidates.push(wkb);
    }
    candidates.sort();
    let hex = |bytes: &[u8]| {
        bytes.iter().fold(String::new(), |mut output, b| {
            write!(output, "{b:02x}").unwrap();
            output
        })
    };
    let expected = format!(
        "\\\\x{}\t\\\\x{}\n",
        hex(candidates.first().unwrap()),
        hex(candidates.last().unwrap())
    );
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let result = execute(
            "SELECT min(geom) AS lo, max(geom) AS hi FROM blobs \
             WHERE ST_Y(ST_GeomFromWKB(geom)) < 3"
                .into(),
            &bootstrap,
            fusion,
        )
        .expect("MIN/MAX and demanded decode share a raw input");
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        assert_eq!(tsv.split_once('\n').unwrap().1, expected, "{fusion:?}");
    }
}
