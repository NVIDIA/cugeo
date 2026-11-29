// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! `cugeo-geometry-query`'s failure contract, run through the binary
//! (crates/execution/README.md#run-sql-from-local-files): a failed
//! run writes exactly one failure record on standard error, with every
//! documented field, and exits with the status of the record's `kind`.
//!
//! Usage, input and bootstrap failures need no GPU. A query refusal and a
//! closed standard output need the native image; those tests are live.

use std::{
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

/// The documented fields, in the README's example record.
fn documented_fields() -> Vec<String> {
    let readme =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")).unwrap();
    let example = readme
        .lines()
        .find(|line| line.starts_with('{') && line.contains("\"query_error\""))
        .expect("the README's example failure record");
    let example: serde_json::Value = serde_json::from_str(example).unwrap();
    example.as_object().unwrap().keys().cloned().collect()
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q1-local-files")
        .join(name)
}

fn trip_mapping() -> String {
    format!("trip={}", fixture("trip.parquet").display())
}

/// A directory of its own for one test's SQL files.
fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("cugeo-geometry-query-failures-{name}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn sql_file(dir: &Path, sql: &str) -> PathBuf {
    let path = dir.join("query.sql");
    std::fs::write(&path, sql).unwrap();
    path
}

/// The one failure record of a run's standard error, checked against the
/// documented fields, `kind` and the exit status `kind` documents.
fn record(
    label: &str,
    status: Option<i32>,
    stderr: &[u8],
    kind: &str,
    exit: i32,
) -> serde_json::Value {
    let stderr = String::from_utf8_lossy(stderr);
    let records: Vec<serde_json::Value> = stderr
        .lines()
        .filter(|line| line.starts_with('{'))
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|value| value.get("query_error").is_some())
        .collect();
    let [record] = &records[..] else {
        panic!("{label}: {} failure records in {stderr}", records.len());
    };
    let fields: Vec<String> = record.as_object().unwrap().keys().cloned().collect();
    assert_eq!(fields, documented_fields(), "{label}: {record}");
    assert_eq!(record["query_error"], 2, "{label}: {record}");
    assert_eq!(record["kind"], kind, "{label}: {record}");
    assert_eq!(status, Some(exit), "{label}: {record}");
    record.clone()
}

fn geometry_query() -> Command {
    Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
}

// Tier: every merge (CPU only).
#[test]
fn usage_input_and_bootstrap_failures_exit_by_kind() {
    let dir = scratch("exit-by-kind");
    let output = geometry_query().arg("--bogus").output().unwrap();
    let usage = record("usage", output.status.code(), &output.stderr, "usage", 2);
    assert_eq!(usage["stage"], serde_json::Value::Null);

    let missing = dir.as_path().join("missing.sql");
    let output = geometry_query()
        .args([
            "--sql",
            missing.to_str().unwrap(),
            "--table",
            &trip_mapping(),
        ])
        .output()
        .unwrap();
    record("input", output.status.code(), &output.stderr, "input", 3);

    let sql = sql_file(dir.as_path(), "SELECT COUNT(*) FROM trip");
    let output = geometry_query()
        .args(["--sql", sql.to_str().unwrap(), "--table", &trip_mapping()])
        .env_remove("CUGEO_GEOMETRY_CUDF_LIBRARY")
        .output()
        .unwrap();
    let bootstrap = record(
        "bootstrap",
        output.status.code(),
        &output.stderr,
        "bootstrap",
        4,
    );
    assert_eq!(bootstrap["stage"], serde_json::Value::Null);
    assert_eq!(bootstrap["native_status"], serde_json::Value::Null);
}

// Tier: every merge (live; a refusal and one small query).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn query_refusal_and_output_failures_exit_by_kind() {
    let dir = scratch("live-exit-by-kind");
    // Valid SQL PostgreSQL answers with rows; the SQL frontend does not
    // admit grouping sets.
    let sql = sql_file(
        dir.as_path(),
        "SELECT COUNT(*) FROM trip GROUP BY ROLLUP (t_tripkey)",
    );
    let output = geometry_query()
        .args(["--sql", sql.to_str().unwrap(), "--table", &trip_mapping()])
        .output()
        .unwrap();
    let query = record("query", output.status.code(), &output.stderr, "query", 5);
    assert_eq!(
        (&query["stage"], &query["layer"], &query["refusal_class"]),
        (
            &serde_json::json!("sql_compilation"),
            &serde_json::json!("frontend"),
            &serde_json::json!("unsupported_meaning")
        ),
        "{query}"
    );
    assert_eq!(query["sqlstate"], "0A000", "{query}");

    // The reader closes standard output before cugeo-geometry-query writes the result.
    let sql = sql_file(dir.as_path(), "SELECT COUNT(*) FROM trip");
    let mut child = geometry_query()
        .args(["--sql", sql.to_str().unwrap(), "--table", &trip_mapping()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let mut stderr = Vec::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_end(&mut stderr)
        .unwrap();
    let status = child.wait().unwrap();
    let written = record("output", status.code(), &stderr, "output", 6);
    assert_eq!(written["stage"], serde_json::Value::Null, "{written}");
}
