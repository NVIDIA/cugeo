// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Window functions and aggregate DISTINCT/FILTER, run through the public
//! local-file path on the GPU against PostgreSQL's rows and errors.
//!
//! A case marked `ordered` compares its rows in order (its ORDER BY is total);
//! every other case compares them as a multiset. The query profile must show
//! every chunked run reading its input in more than one chunk.

use crate::postgres_errors;

use postgres_errors::{ErrorCase, CLI_CONDITIONS_MARK, VALUE_ERRORS_MARK};

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, CliFailure, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_WINDOW_FUNCTIONS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "window-functions-run ";

/// A checked-in fixture: its directory, tables and test.
struct Fixture {
    dir: &'static str,
    tables: &'static [&'static str],
    test: &'static str,
}

const FUNCTIONS: Fixture = Fixture {
    dir: "window-functions",
    tables: &["wt", "wz"],
    test: "window_functions_live::window_functions_match_postgresql",
};

const RANGES: Fixture = Fixture {
    dir: "window-ranges",
    tables: &["wr", "we", "wc"],
    test: "window_functions_live::window_ranges_match_postgresql",
};

impl Fixture {
    fn root(&self) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(self.dir)
    }
}

struct Case {
    name: String,
    ordered: bool,
    /// The error of a case PostgreSQL rejects.
    error: Option<ErrorCase>,
    native_value_error: bool,
}

fn cases(fixture: &Fixture) -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixture.root().join("manifest.json")).unwrap())
            .unwrap();
    let mut cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            ordered: case["ordered"].as_bool().unwrap(),
            error: None,
            native_value_error: false,
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let errors = manifest["errors"].as_array().unwrap();
    assert!(!errors.is_empty(), "the manifest lists no error cases");
    cases.extend(errors.iter().map(|record| {
        let error = ErrorCase::parse(record);
        Case {
            name: record["name"].as_str().unwrap().to_owned(),
            ordered: false,
            native_value_error: error.native_value_domain_error(),
            error: Some(error),
        }
    }));
    if fixture.dir == RANGES.dir {
        assert!(cases.iter().any(|case| case.native_value_error));
    }
    assert!(
        cases.iter().any(|case| case
            .error
            .as_ref()
            .is_some_and(ErrorCase::native_window_argument_error)),
        "the manifest lists no native window argument conditions"
    );
    cases
}

fn rows(tsv: &str, ordered: bool) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    if !ordered {
        rows.sort_unstable();
    }
    rows
}

fn run(
    fixture: &Fixture,
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = fixture.root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    for &table in fixture.tables {
        file_catalog
            .insert_file(table, fixture.root().join(format!("{table}.parquet")))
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

fn check_cli_process(
    fixture: &Fixture,
    case: &Case,
    error: &ErrorCase,
    label: &str,
    chunk_rows: Option<&str>,
    fusion: Fusion,
) -> bool {
    let root = fixture.root();
    let mut command = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
    command
        .arg("--sql")
        .arg(root.join(format!("{}.sql", case.name)));
    for &table in fixture.tables {
        command.arg("--table").arg(format!(
            "{table}={}",
            root.join(format!("{table}.parquet")).display()
        ));
    }
    if matches!(fusion, Fusion::Disabled) {
        command.arg("--force-generic");
    }
    match chunk_rows {
        Some(rows) => command.env(CHUNK_ROWS, rows),
        None => command.env_remove(CHUNK_ROWS),
    };
    command.env_remove("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("{label}: cannot start cugeo-geometry-query: {error}"));
    let stderr = std::str::from_utf8(&output.stderr).unwrap_or_else(|error| {
        panic!("{label}: cugeo-geometry-query stderr is not UTF-8: {error}")
    });
    assert_eq!(
        output.status.code(),
        Some(5),
        "{label}: cugeo-geometry-query: {stderr}"
    );
    assert!(
        output.stdout.is_empty(),
        "{label}: cugeo-geometry-query stdout: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let mut lines = stderr.lines();
    let line = lines
        .next()
        .unwrap_or_else(|| panic!("{label}: cugeo-geometry-query emitted no failure record"));
    assert!(
        lines.next().is_none(),
        "{label}: cugeo-geometry-query stderr: {stderr}"
    );
    let record = serde_json::from_str(line).unwrap_or_else(|error| {
        panic!("{label}: invalid cugeo-geometry-query failure record: {error}: {stderr}")
    });
    error.check_cli(label, &record)
}

/// Every (case, chunk rows, fusion) run in order; `None` reads `wt` whole.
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

fn child(fixture: &Fixture) {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases(fixture);
    let mut native_value_errors = 0;
    let mut cli_conditions = 0;
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let outcome = run(fixture, case, &bootstrap, fusion);
        match &case.error {
            Some(error) => {
                let failure = outcome.expect_err(&label);
                if error.check(&label, &failure) {
                    native_value_errors += 1;
                    assert_eq!(failure.refusal_class(), None, "{label}: {failure}");
                    assert!(!failure.exhausts_device_memory(), "{label}: {failure}");
                    assert!(!failure.exhausts_host_memory(), "{label}: {failure}");
                }
                if error.check_cli(&label, &CliFailure::Run(failure).record())
                    && check_cli_process(fixture, case, error, &label, chunk_rows, fusion)
                {
                    cli_conditions += 1;
                }
            }
            None => {
                let tsv = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                let expected =
                    fs::read_to_string(fixture.root().join(format!("{}.tsv", case.name))).unwrap();
                let body = tsv.split_once('\n').map_or("", |(_, body)| body);
                assert_eq!(
                    rows(body, case.ordered),
                    rows(&expected, case.ordered),
                    "{label}:\n{tsv}"
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    eprintln!("{VALUE_ERRORS_MARK}{native_value_errors}");
    eprintln!("{CLI_CONDITIONS_MARK}{cli_conditions}");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn window_functions_match_postgresql() {
    check(&FUNCTIONS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn window_ranges_match_postgresql() {
    check(&RANGES);
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
fn check(fixture: &Fixture) {
    if std::env::var_os(CHILD).is_some() {
        child(fixture);
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            fixture.test,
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
    let cli_conditions = stderr
        .lines()
        .find_map(|line| line.strip_prefix(CLI_CONDITIONS_MARK))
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
    let cases = cases(fixture);
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    // Every run where PostgreSQL raises a value-domain error and native
    // execution raises it carried the status of PostgreSQL's condition.
    let expected_value_errors = expected
        .iter()
        .filter(|(_, case, _, _)| case.native_value_error)
        .count();
    assert_eq!(value_errors, Some(expected_value_errors), "{stderr}");
    let expected_cli_conditions = expected
        .iter()
        .filter(|(_, case, _, _)| {
            case.error
                .as_ref()
                .is_some_and(ErrorCase::native_window_argument_error)
        })
        .count();
    assert_eq!(cli_conditions, Some(expected_cli_conditions), "{stderr}");
    for ((label, chunks), (want, case, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        if case.error.is_some() {
            continue;
        }
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}
