// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The query CLI's output text against `psql -X -A -F <tab>`, run through the
//! public local-file path on the GPU.
//!
//! Every query orders its rows, so rows are compared in order. NULL is `\N`
//! and Booleans are `true`/`false`, which the fixture records as the CLI
//! writes them. The native profile goes to the process's stderr, so the test
//! reruns its own binary as a child that executes every run, and checks that
//! some chunked run read an input in more than one chunk and no whole run did.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const TABLES: [&str; 5] = ["floats", "dates", "t", "u", "v"];
const CHILD: &str = "SPATIAL_EXECUTION_QUERY_OUTPUT_TEXT_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "query-output-text-run ";
const TEST: &str = "query_output_text_live::query_output_text_matches_psql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/query-output-text")
}

fn cases() -> Vec<String> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| case.as_str().unwrap().to_owned())
        .collect()
}

fn run(case: &str, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> String {
    let sql_path = root().join(format!("{case}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    for table in TABLES {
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
    .unwrap_or_else(|error| panic!("{case} {fusion:?}: {error}"));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

/// Every (case, chunk rows, fusion) run in order; `None` reads whole.
fn runs(cases: &[String]) -> Vec<(String, String, Option<&'static str>, Fusion)> {
    let mut runs = Vec::new();
    for chunk_rows in [None, Some("2")] {
        for case in cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{case} {fusion:?} chunk rows {chunk_rows:?}");
                runs.push((label, case.clone(), chunk_rows, fusion));
            }
        }
    }
    runs
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut failures = Vec::new();
    for (label, case, chunk_rows, fusion) in runs(&cases()) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let expected = fs::read_to_string(root().join(format!("{case}.tsv"))).unwrap();
        let actual = run(&case, &bootstrap, fusion);
        if actual != expected {
            failures.push(format!(
                "{label}:\n--- psql\n{expected}--- written\n{actual}"
            ));
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn query_output_text_matches_psql() {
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
        "child failed: {}\n{}\n{stderr}",
        output.status,
        String::from_utf8_lossy(&output.stdout)
    );
    let mut seen: Vec<(String, Vec<u64>)> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new()));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            seen.last_mut()
                .expect("a profile line before any run")
                .1
                .push(value["input_chunks"].as_u64().unwrap());
        }
    }
    let expected = runs(&cases());
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    let mut chunked = false;
    for ((label, chunks), (want, _, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else {
            chunked |= chunks.iter().any(|&c| c > 1);
        }
    }
    assert!(
        chunked,
        "no chunked run read an input in more than one chunk"
    );
}
