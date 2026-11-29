// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_AsText and ST_AsEWKT through the public local-file path on the GPU,
//! against PostgreSQL's rows.
//!
//! A case whose ORDER BY is total compares its rows in order; the others
//! compare as multisets, NULLs included. Text compares byte for byte.

use cugeo_geometry_execution::failure::RefusalClass;
use cugeo_geometry_execution::{
    data::c_abi::cugeo_geometry_cudf_status_name,
    file_query::RejectionLayer,
    grouped_request::GroupedHostResult,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_GEOMETRY_TEXT_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "geometry-text-run ";
const TEST: &str = "geometry_text_live::geometry_text_matches_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geometry-text")
}

fn manifest() -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap()
}

struct Case {
    name: String,
    ordered: bool,
    streams: bool,
}

fn cases() -> Vec<Case> {
    let cases: Vec<Case> = manifest()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            ordered: case["ordered"].as_bool().unwrap(),
            streams: case["streams"].as_bool().unwrap(),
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
    for table in ["shapes", "points", "solids", "collections"] {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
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

fn sql(name: &str) -> String {
    fs::read_to_string(root().join(format!("{name}.sql"))).unwrap()
}

/// Every (case, chunk rows, fusion) run in order; `None` reads the inputs whole.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Option<&'static str>, Fusion)> {
    let mut runs = Vec::new();
    for chunk_rows in [None, Some("3")] {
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
        let result = execute(sql(&case.name), &bootstrap, fusion)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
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
fn geometry_text_matches_postgresql() {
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
        eprintln!("{label}: input_chunks={chunks:?}");
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_some() && case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}

/// The GPU writes a column's text at one digit count, so a count that varies
/// over the rows is refused by the planner before any native call. A stage's
/// geometry input is planar XY, so the load refuses a Z or M record whose
/// ordinates the text would write, with the native status. Each names its
/// reason.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn digit_counts_over_rows_and_z_or_m_records_are_refused() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let refusals = manifest()["refusals"].as_array().unwrap().clone();
    assert!(!refusals.is_empty(), "the manifest lists no refusals");
    for refusal in refusals {
        let name = refusal["name"].as_str().unwrap();
        let code = refusal["code"].as_str();
        let reason = refusal["reason"].as_str().unwrap();
        let layer = if code.is_some() {
            RejectionLayer::Native
        } else {
            RejectionLayer::Planner
        };
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let error = execute(sql(name), &bootstrap, fusion).expect_err(name);
            let failure = error
                .stage_failure()
                .unwrap_or_else(|| panic!("{name} {fusion:?}: no stage failure: {error}"));
            assert_eq!(
                (
                    failure.layer(),
                    failure
                        .native_status()
                        .and_then(cugeo_geometry_cudf_status_name),
                    failure.refusal_class()
                ),
                (layer, code, Some(RefusalClass::MissingCapability)),
                "{name} {fusion:?}: {error}"
            );
            assert!(
                error.to_string().contains(reason),
                "{name} {fusion:?}: {error}"
            );
        }
    }
}

/// Polygon extraction preserves its captured text across chunks and routes.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn extraction_constants_keep_the_captured_text() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let source = sql("constant-geometry");
    let polygon = "ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 0))')";
    let extracted = source.replace(polygon, &format!("ST_CollectionExtract({polygon}, 3)"));
    assert_ne!(source, extracted);
    let expected = fs::read_to_string(root().join("constant-geometry.tsv")).unwrap();
    for chunk in [None, Some("3")] {
        match chunk {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for function in ["ST_AsText", "ST_AsEWKT"] {
                let query = extracted.replace("ST_AsEWKT", function);
                let result = execute(query, &bootstrap, fusion).unwrap();
                let mut tsv = Vec::new();
                write_tsv(&result, &mut tsv).unwrap();
                let actual = String::from_utf8(tsv).unwrap();
                let body = actual.split_once('\n').unwrap().1;
                assert_eq!(
                    rows(body, false),
                    rows(&expected, false),
                    "{chunk:?} {fusion:?} {function}"
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}
