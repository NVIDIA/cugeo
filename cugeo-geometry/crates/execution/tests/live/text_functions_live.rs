// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! `text || text` and replace(text, text, text), run through the public
//! local-file path on the GPU against PostgreSQL's rows.
//!
//! Owns: running the checked-in `text-functions` queries on the default
//! route and forced generic, with every input read whole and in 7-row chunks:
//! concatenation and replace over columns, literals and NULL constants, NULL
//! and empty operands, overlapping and adjacent matches, an empty search
//! string, multibyte UTF-8, tab and backslash bytes, strings past 256 bytes,
//! nested calls, and the results in CASE, COALESCE, comparisons, filters and
//! GROUP BY keys.
//! Does not own: the fixture and its captured expected rows
//! (`crates/execution/tests/fixtures/text-functions`).
//!
//! Every case compares its rows as a multiset. The query profile must show
//! every chunked run of a case whose input streams reading it in more than
//! one chunk.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_TEXT_FUNCTIONS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "text-functions-run ";
const TEST: &str = "text_functions_live::text_functions_match_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/text-functions")
}

struct Case {
    name: String,
    streams: bool,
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
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    cases
}

fn rows(tsv: &str) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    rows.sort_unstable();
    rows
}

fn run(case: &Case, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> String {
    let sql_path = root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    for table in ["texts", "longs"] {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )
    .unwrap_or_else(|error| panic!("{}: {error}", case.name));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

/// Every (case, chunk rows, fusion) run in order; `None` reads inputs whole.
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
        assert_eq!(rows(body), rows(&expected), "{label}:\n{tsv}");
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn text_functions_match_postgresql() {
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
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}
