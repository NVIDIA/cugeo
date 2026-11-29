// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Dates, timestamps and intervals, run through the public local-file path on
//! the GPU against PostgreSQL's rows and errors.
//!
//! Every case compares its rows as a multiset. The query profile must show
//! every chunked run of a case whose `tt` input streams reading it in more
//! than one chunk.

use crate::postgres_errors;

use postgres_errors::{ErrorCase, VALUE_ERRORS_MARK};

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_TEMPORAL_TYPES_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "temporal-types-run ";
const TEST: &str = "temporal_types_live::temporal_types_match_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/temporal-types")
}

struct Case {
    name: String,
    streams: bool,
    /// The error of a case PostgreSQL rejects.
    error: Option<ErrorCase>,
    native_value_error: bool,
}

fn cases() -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let mut cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            streams: case["streams"].as_bool().unwrap(),
            error: None,
            native_value_error: false,
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let errors = manifest["errors"].as_array().unwrap();
    assert!(!errors.is_empty(), "the manifest lists no error cases");
    cases.extend(errors.iter().map(|case| {
        let error = ErrorCase::parse(case);
        Case {
            name: case["name"].as_str().unwrap().to_owned(),
            streams: false,
            native_value_error: error.native_value_domain_error(),
            error: Some(error),
        }
    }));
    cases
}

fn rows(tsv: &str) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    rows.sort_unstable();
    rows
}

fn run(
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    for table in ["tt", "tu", "tx"] {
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
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

/// Every (case, chunk rows, fusion) run in order; `None` reads `tt` whole.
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
    let mut native_value_errors = 0;
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let outcome = run(case, &bootstrap, fusion);
        match &case.error {
            Some(error) => {
                let failure = outcome.expect_err(&label);
                native_value_errors += usize::from(error.check(&label, &failure));
            }
            None => {
                let tsv = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                let expected =
                    fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                let body = tsv.split_once('\n').map_or("", |(_, body)| body);
                assert_eq!(rows(body), rows(&expected), "{label}:\n{tsv}");
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    eprintln!("{VALUE_ERRORS_MARK}{native_value_errors}");
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn temporal_types_match_postgresql() {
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
    let value_errors = stderr
        .lines()
        .find_map(|line| line.strip_prefix(VALUE_ERRORS_MARK))
        .map(|count| count.parse::<usize>().unwrap());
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
    let expected_value_errors = expected
        .iter()
        .filter(|(_, case, _, _)| case.native_value_error)
        .count();
    assert!(
        expected_value_errors > 0,
        "no native value-domain error cases"
    );
    assert_eq!(value_errors, Some(expected_value_errors), "{stderr}");
    for ((label, chunks), (want, case, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        if case.error.is_some() {
            continue;
        }
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}
