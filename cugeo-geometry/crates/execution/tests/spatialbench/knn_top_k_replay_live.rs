// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The native KNN_JOIN group bound's replay driven from Rust over Parquet.
//!
//! Q12 and its renamed, reordered, nullable isomorph over the
//! checked-in `spatialbench-q12-local-files` files, whose trip key 10050
//! repeats at rows 51 and 86. Each query is planned on the stage route with
//! the extended vocabulary, where its KNN_JOIN carries the REDUCE and BOUND
//! terms of its AVG and TopK and runs the group bound. Chunkings that split
//! the two rows make the strategy ask for a second pass, which rewinds the
//! Rust Parquet chunk stream from native. The complete input and every
//! chunking must give the reference-derived
//! expected rows: keys exactly, each average within 1e-12 absolute plus
//! 1e-12 relative. The query profile must show exactly one
//! replay pass over every chunk of a split input and none otherwise.
//!
//! The chunking knob is a process environment variable and
//! the native profile is written to the process's stderr, so the test reruns
//! its own binary as a child that executes the queries (announcing each run
//! on stderr) and checks the child's profile lines here.

use crate::spatialbench_q12_result as q12_result;

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{execute_local_file_query_configured, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_KNN_TOP_K_REPLAY_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "knn-top-k-replay-run ";
const TEST: &str = "knn_top_k_replay_live::q12_replays_repeated_keys_across_parquet_chunks";
// 1: every row a chunk; 29: the file's row groups; 58: rows 51 and 86 in
// chunks 0 and 1. Each splits the repeated key.
const CHUNKINGS: [u64; 3] = [1, 29, 58];

struct Query {
    name: &'static str,
    sql: &'static str,
    trip: (&'static str, &'static str),
    building: (&'static str, &'static str),
    expected: &'static str,
    layout: q12_result::Layout,
}

const QUERIES: [Query; 2] = [
    Query {
        name: "q12",
        sql: "q12.sql",
        trip: ("trip", "trip.parquet"),
        building: ("building", "building.parquet"),
        expected: include_str!("../fixtures/spatialbench-q12-local-files/q12-expected.json"),
        layout: q12_result::Layout::Canonical,
    },
    Query {
        name: "renamed",
        sql: "renamed-isolated-rides.sql",
        trip: ("ride_log", "ride-log-renamed.parquet"),
        building: ("structure_dim", "structure-renamed.parquet"),
        expected: include_str!(
            "../fixtures/spatialbench-q12-local-files/renamed-q12-expected.json"
        ),
        layout: q12_result::Layout::Renamed,
    },
];

fn request(query: &Query) -> LocalFileQueryRequest {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q12-local-files");
    let sql_path = root.join(query.sql);
    let mut file_catalog = LocalFileCatalog::new();
    for (relation, file) in [query.trip, query.building] {
        file_catalog.insert_file(relation, root.join(file)).unwrap();
    }
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

/// One announced run: `label` on stderr, then the query with `chunk_rows`
/// set for its duration.
fn run(label: &str, query: &Query, bootstrap: &NativeQueryBootstrap, chunk_rows: Option<u64>) {
    eprintln!("{RUN_MARK}{label}");
    match chunk_rows {
        Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
        None => std::env::remove_var(CHUNK_ROWS),
    }
    let result = execute_local_file_query_configured(&request(query), bootstrap, &[], |config| {
        config.select = SelectOptions::stage_route(Fusion::Enabled);
    });
    std::env::remove_var(CHUNK_ROWS);
    let result = result.unwrap_or_else(|error| panic!("{label}: {error}"));
    let expected: serde_json::Value = serde_json::from_str(query.expected).unwrap();
    q12_result::assert_local_exact(&result, &expected, query.layout);
}

fn labels() -> Vec<(String, Option<u64>)> {
    let mut labels = Vec::new();
    for query in &QUERIES {
        labels.push((format!("{} complete", query.name), None));
        for rows in CHUNKINGS {
            labels.push((format!("{} {rows}", query.name), Some(rows)));
        }
    }
    labels
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for (label, rows) in labels() {
        let query = QUERIES
            .iter()
            .find(|query| label.starts_with(query.name))
            .unwrap();
        run(&label, query, &bootstrap, rows);
    }
}

fn field(line: &str, name: &str) -> u64 {
    let value: serde_json::Value = serde_json::from_str(line).unwrap();
    value[name]
        .as_u64()
        .unwrap_or_else(|| panic!("{name} in {line}"))
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn q12_replays_repeated_keys_across_parquet_chunks() {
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
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    // The stage-program profile line of every announced run.
    let mut runs: Vec<(String, Option<String>)> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            runs.push((label.to_owned(), None));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let (label, profile) = runs.last_mut().expect("a profile line before any run");
            assert!(profile.is_none(), "{label}: two stage programs");
            *profile = Some(line.to_owned());
        }
    }
    let expected = labels();
    assert_eq!(runs.len(), expected.len(), "{stderr}");
    for ((label, profile), (want, rows)) in runs.iter().zip(&expected) {
        assert_eq!(label, want);
        let profile = profile
            .as_deref()
            .unwrap_or_else(|| panic!("{label}: a stage program"));
        let chunks = field(profile, "input_chunks");
        if rows.is_none() {
            assert_eq!(chunks, 1, "{label}");
            assert_eq!(field(profile, "input_replay_passes"), 0, "{label}");
        } else {
            assert!(chunks > 1, "{label}: {chunks} chunks");
            assert_eq!(field(profile, "input_replay_passes"), 1, "{label}");
            assert_eq!(field(profile, "input_replay_chunks"), chunks, "{label}");
        }
    }
}
