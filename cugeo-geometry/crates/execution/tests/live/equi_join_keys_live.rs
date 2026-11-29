// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Equality-join keys of every admitted comparable type, run through the
//! public local-file path on the GPU against PostgreSQL's rows.
//!
//! Every case compares its rows as a multiset. The query profile must show
//! every chunked run of a case whose `lk` input streams reading it in more
//! than one chunk, and `table_import` events (crates/execution
//! README, "Run SQL from local files") for every run. A run's events must
//! count no Text and no Binary column read with Int64 offsets without the
//! threshold and none read with Int32 offsets under it, and, in every run of
//! a case the manifest marks `payloads`, at least one Text and at least one
//! Binary column.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_EQUI_JOIN_KEYS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const THRESHOLD: &str = "LIBCUDF_LARGE_STRINGS_THRESHOLD";
const RUN_MARK: &str = "equi-join-keys-run ";
const TEST: &str = "equi_join_keys_live::equi_join_keys_match_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/equi-join-keys")
}

struct Case {
    name: String,
    payloads: bool,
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
            payloads: case["payloads"].as_bool().unwrap(),
            streams: case["streams"].as_bool().unwrap(),
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    assert!(
        cases.iter().any(|case| case.payloads),
        "the manifest lists no payload case"
    );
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
    for table in ["lk", "rk", "ek"] {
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
    .unwrap_or_else(|error| panic!("{} {fusion:?}: {error}", case.name));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

/// One run: its label, case, chunk rows (`None` reads `lk` whole), large
/// strings threshold (`None` keeps libcudf's default) and fusion.
type Run<'a> = (
    String,
    &'a Case,
    Option<&'static str>,
    Option<&'static str>,
    Fusion,
);

/// One run as its profile shows it: its label, each stage program's input
/// chunks, its `table_import` events, and the Text and the Binary columns
/// those imports read with Int32 and with Int64 offsets.
type Seen = (String, Vec<u64>, u64, [[u64; 2]; 2]);

/// Every run in order.
fn runs(cases: &[Case]) -> Vec<Run<'_>> {
    let mut runs = Vec::new();
    for threshold in [None, Some("1")] {
        for chunk_rows in [None, Some("7")] {
            for case in cases {
                for fusion in [Fusion::Enabled, Fusion::Disabled] {
                    let label = format!(
                        "{} {fusion:?} chunk rows {chunk_rows:?} large strings threshold {threshold:?}",
                        case.name
                    );
                    runs.push((label, case, chunk_rows, threshold, fusion));
                }
            }
        }
    }
    runs
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases();
    for (label, case, chunk_rows, threshold, fusion) in runs(&cases) {
        for (name, value) in [(CHUNK_ROWS, chunk_rows), (THRESHOLD, threshold)] {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
        eprintln!("{RUN_MARK}{label}");
        let tsv = run(case, &bootstrap, fusion);
        let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(rows(body), rows(&expected), "{label}:\n{tsv}");
    }
    std::env::remove_var(CHUNK_ROWS);
    std::env::remove_var(THRESHOLD);
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn equi_join_keys_match_postgresql() {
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
        .env_remove(THRESHOLD)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    let mut seen: Vec<Seen> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new(), 0, [[0; 2]; 2]));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let chunks = value["input_chunks"].as_u64().unwrap();
            seen.last_mut()
                .expect("a profile line before any run")
                .1
                .push(chunks);
        } else if line.contains("\"stage\":\"table_import\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let run = seen.last_mut().expect("a profile line before any run");
            run.2 += 1;
            for (counts, kind) in run.3.iter_mut().zip(["text", "binary"]) {
                for (count, width) in counts.iter_mut().zip(["int32", "int64"]) {
                    *count += value[format!("{kind}_{width}_offsets_columns")]
                        .as_u64()
                        .unwrap();
                }
            }
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    for ((label, chunks, imports, offsets), (want, case, chunk_rows, threshold, _)) in
        seen.iter().zip(&expected)
    {
        assert_eq!(label, want);
        assert_ne!(*imports, 0, "{label}: no table_import event");
        for ([int32, int64], kind) in offsets.iter().zip(["Text", "Binary"]) {
            if threshold.is_none() {
                assert_eq!(*int64, 0, "{label}: {kind} read with Int64 offsets");
            } else {
                assert_eq!(*int32, 0, "{label}: {kind} read with Int32 offsets");
            }
            if case.payloads {
                assert_ne!(int32 + int64, 0, "{label}: no {kind} column imported");
            }
        }
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}
