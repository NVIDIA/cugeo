// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! WHERE guards and computed consumers over derived-table and CTE select
//! lists, run through the public local-file path on the GPU against
//! PostgreSQL's rows and errors.
//!
//! Rows compare in order. The query profile must show multiple input chunks
//! for chunked runs the manifest admits as streaming. A shared CTE producer
//! may materialize its input once.

use crate::postgres_errors;

use postgres_errors::{ErrorCase, VALUE_ERRORS_MARK};
use sha2::{Digest, Sha256};

use cugeo_geometry_execution::{
    data::c_abi::CUGEO_GEOMETRY_CUDF_STATUSES,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, native_build_identity, write_tsv,
        LocalFileQueryError, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const CHILD: &str = "SPATIAL_EXECUTION_PROJECTION_DEMAND_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "projection-demand-run ";
const EVIDENCE_MARK: &str = "projection-demand-evidence ";
const RUN_CHUNKS: [Option<u64>; 2] = [None, Some(1)];
const TEST: &str = "projection_demand_live::projection_demand_matches_postgresql";
/// The outer input's name in the manifest's `input_sha256`, relative to cugeo-geometry/.
const OUTER_INPUT: &str = "crates/execution/tests/fixtures/lateral-knn/outer_rows.parquet";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/projection-demand")
}

fn outer_file() -> PathBuf {
    root()
        .parent()
        .unwrap()
        .join("lateral-knn/outer_rows.parquet")
}

fn digest(path: &Path) -> String {
    format!("{:x}", Sha256::digest(fs::read(path).unwrap()))
}

struct Case {
    name: String,
    streamed: bool,
    columns: Option<serde_json::Value>,
    /// The error of a case PostgreSQL rejects.
    error: Option<ErrorCase>,
}

fn cases_in(directory: &Path, outer: &Path) -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(directory.join("manifest.json")).unwrap())
            .unwrap();
    assert_eq!(
        Some(digest(outer).as_str()),
        manifest["input_sha256"][OUTER_INPUT].as_str(),
        "retained outer input drift"
    );
    assert!(manifest["reference"]["build"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let mut cases: Vec<Case> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let chunks = case["chunks"].as_array().unwrap();
            assert!(chunks.is_empty() || *chunks == [serde_json::json!(1)]);
            assert_eq!(case["ordered"], true, "{}", case["name"]);
            Case {
                name: case["name"].as_str().unwrap().to_owned(),
                streamed: !chunks.is_empty(),
                columns: Some(case["columns"].clone()),
                error: None,
            }
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let errors = manifest["errors"].as_array().unwrap();
    assert!(!errors.is_empty(), "the manifest lists no error cases");
    cases.extend(errors.iter().map(|case| {
        let code = case["code"].as_str().unwrap();
        assert!(
            CUGEO_GEOMETRY_CUDF_STATUSES
                .iter()
                .any(|(name, _)| *name == code),
            "unknown native error code for {}",
            case["name"]
        );
        Case {
            name: case["name"].as_str().unwrap().to_owned(),
            streamed: false,
            columns: None,
            error: Some(ErrorCase::parse(case)),
        }
    }));
    let names: BTreeSet<_> = cases.iter().map(|case| case.name.as_str()).collect();
    assert_eq!(names.len(), cases.len(), "duplicate fixture case");
    let expected_files: BTreeSet<_> = cases
        .iter()
        .flat_map(|case| {
            let rows = case.error.is_none().then(|| format!("{}.tsv", case.name));
            std::iter::once(format!("{}.sql", case.name)).chain(rows)
        })
        .collect();
    let hashes = manifest["sha256"].as_object().unwrap();
    assert_eq!(
        hashes.keys().cloned().collect::<BTreeSet<_>>(),
        expected_files,
        "fixture hash inventory"
    );
    for (name, hash) in hashes {
        assert_eq!(
            digest(&directory.join(name)),
            hash.as_str().unwrap(),
            "{name}"
        );
    }
    let present: BTreeSet<_> = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".sql") || name.ends_with(".tsv"))
        .collect();
    assert_eq!(present, expected_files, "fixture file inventory");
    cases
}

fn cases() -> Vec<Case> {
    cases_in(&root(), &outer_file())
}

#[test]
fn projection_demand_fixture_fails_closed_on_host() {
    let scratch = std::env::temp_dir().join(format!(
        "projection-demand-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&scratch).unwrap();
    for entry in fs::read_dir(root()).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), scratch.join(entry.file_name())).unwrap();
    }
    let rejects = |outer: &Path| std::panic::catch_unwind(|| cases_in(&scratch, outer)).is_err();
    assert!(!rejects(&outer_file()));
    let tsv = scratch.join("derived-source-guard.tsv");
    let expected = fs::read_to_string(&tsv).unwrap();
    let lines: Vec<_> = expected.lines().collect();
    // One row fewer, as an eager division that raised on a skipped row
    // would never return, is not the pinned answer.
    fs::write(&tsv, format!("{}\n", lines[1..].join("\n"))).unwrap();
    assert!(
        rejects(&outer_file()),
        "a wrong valid row must violate its hash"
    );
    fs::remove_file(&tsv).unwrap();
    assert!(rejects(&outer_file()), "missing expected rows must fail");
    fs::write(&tsv, &expected).unwrap();
    let manifest_file = scratch.join("manifest.json");
    let original = fs::read(&manifest_file).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(&original).unwrap();
    let mut missing = manifest.clone();
    missing["cases"].as_array_mut().unwrap().remove(0);
    let mut empty = manifest.clone();
    empty["errors"] = serde_json::json!([]);
    let mut unknown = manifest.clone();
    unknown["errors"][0]["code"] = serde_json::json!("CUGEO_GEOMETRY_CUDF_UNKNOWN_STATUS");
    let mut unordered = manifest;
    unordered["cases"][0]["ordered"] = serde_json::json!(false);
    for changed in [missing, empty, unknown, unordered] {
        fs::write(&manifest_file, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(
            rejects(&outer_file()),
            "malformed fixture inventory must fail"
        );
    }
    fs::write(&manifest_file, original).unwrap();
    let bad_outer = scratch.join("outer.parquet");
    fs::write(&bad_outer, b"wrong retained input").unwrap();
    assert!(rejects(&bad_outer), "retained input drift must fail");
    fs::remove_dir_all(scratch).unwrap();
}

fn run(
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("outer_rows", outer_file())
        .unwrap();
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

/// Every (case, chunk rows, fusion) run in order; `None` reads input whole.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Option<u64>, Fusion)> {
    let mut runs = Vec::new();
    for chunk_rows in RUN_CHUNKS {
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
    let cases = cases();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    eprintln!(
        "{EVIDENCE_MARK}{}",
        serde_json::json!({
            "manifest_sha256": digest(&root().join("manifest.json")),
            "reference": manifest["reference"],
            "outer_sha256": digest(&outer_file()),
            "library": &bootstrap.library,
            "native_build_identity": native_build_identity(&bootstrap).unwrap(),
        })
    );
    let mut native_value_errors = 0;
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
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
                let (_, body) = tsv.split_once('\n').expect("query result needs a header");
                assert_eq!(body, expected, "{label}");
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    eprintln!("{VALUE_ERRORS_MARK}{native_value_errors}");
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks and result schema of each run.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn projection_demand_matches_postgresql() {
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
    let evidence: Vec<_> = stderr
        .lines()
        .filter_map(|line| line.strip_prefix(EVIDENCE_MARK))
        .collect();
    assert_eq!(evidence.len(), 1, "{stderr}");
    let evidence: serde_json::Value = serde_json::from_str(evidence[0]).unwrap();
    assert!(evidence["native_build_identity"]["complete_backend_digest"]
        .as_str()
        .is_some_and(|digest| digest.len() == 64));
    eprintln!("{EVIDENCE_MARK}{evidence}");
    let value_errors = stderr
        .lines()
        .find_map(|line| line.strip_prefix(VALUE_ERRORS_MARK))
        .map(|count| count.parse::<usize>().unwrap());
    let mut seen: Vec<(String, Vec<u64>, Vec<serde_json::Value>)> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new(), Vec::new()));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            let chunks = value["input_chunks"].as_u64().unwrap();
            seen.last_mut()
                .expect("a profile line before any run")
                .1
                .push(chunks);
        } else if line.contains("\"stage\":\"result_schema\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            seen.last_mut()
                .expect("a schema line before any run")
                .2
                .push(value["columns"].clone());
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    let error_runs = expected.iter().filter(|run| run.1.error.is_some()).count();
    assert_eq!(value_errors, Some(error_runs), "{stderr}");
    for ((label, chunks, schemas), (want, case, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        if case.error.is_some() {
            continue;
        }
        let expected_columns: Vec<_> = case
            .columns
            .as_ref()
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|pair| serde_json::json!({"name": pair[0], "type": pair[1]}))
            .collect();
        assert_eq!(
            schemas.as_slice(),
            &[serde_json::json!(expected_columns)],
            "{label}: schema"
        );
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.streamed {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}
