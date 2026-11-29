// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The rows a WKB decode is evaluated on, run through the public local-file
//! path on the GPU against PostgreSQL's rows and errors.
//!
//! Float64 cells compare by their bits; an ordered case's rows compare in
//! order, every other case's as a multiset.

use crate::distance_band::canonical;
use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    data::c_abi::cugeo_geometry_cudf_status_name,
    failure::RefusalClass,
    file_query::RejectionLayer,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_WKB_DECODE_DOMAIN_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const PARTITION_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS";
const RUN_MARK: &str = "wkb-decode-domain-run ";
const TEST: &str = "wkb_decode_domain_live::wkb_decode_domain_matches_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wkb-decode-domain")
}

enum Expect {
    Rows {
        types: String,
        ordered: bool,
        empty: bool,
    },
    Error(ErrorCase),
    Gap {
        code: String,
    },
}

struct Case {
    name: String,
    chunked: bool,
    expect: Expect,
}

fn cases() -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let list = |key: &str| {
        let list = manifest[key].as_array().unwrap().clone();
        assert!(!list.is_empty(), "the manifest lists no {key}");
        list
    };
    let name = |case: &serde_json::Value| case["name"].as_str().unwrap().to_owned();
    let chunked = |case: &serde_json::Value| case["chunked"].as_bool().unwrap();
    let mut cases: Vec<Case> = list("cases")
        .iter()
        .map(|case| Case {
            name: name(case),
            chunked: chunked(case),
            expect: Expect::Rows {
                types: case["types"].as_str().unwrap().to_owned(),
                ordered: case["ordered"].as_bool().unwrap(),
                empty: case["empty"].as_bool().unwrap(),
            },
        })
        .collect();
    cases.extend(list("errors").iter().map(|case| Case {
        name: name(case),
        chunked: chunked(case),
        expect: Expect::Error(ErrorCase::parse(case)),
    }));
    cases.extend(list("gaps").iter().map(|case| Case {
        name: name(case),
        chunked: chunked(case),
        expect: Expect::Gap {
            code: case["code"].as_str().unwrap().to_owned(),
        },
    }));
    cases
}

fn run(
    name: &str,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{name}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    for entry in fs::read_dir(root()).unwrap() {
        let path = entry.unwrap().path();
        if path
            .extension()
            .is_some_and(|extension| extension == "parquet")
        {
            let table = path.file_stem().unwrap().to_str().unwrap().to_owned();
            file_catalog.insert_file(&table, path).unwrap();
        }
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

fn rows(text: &str, types: &str, ordered: bool) -> Vec<Vec<String>> {
    let mut rows: Vec<_> = text.lines().map(|line| canonical(line, types)).collect();
    if !ordered {
        rows.sort();
    }
    rows
}

/// How a run reads its inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Delivery {
    Whole,
    /// Every input in 1-row chunks.
    Chunks,
    /// Every partitionable input in 1-row partitions.
    Partitions,
}

/// Every (case, delivery, fusion) run in order; only a `chunked` case also
/// runs over 1-row chunks.
fn runs(cases: &[Case]) -> Vec<(String, &Case, Delivery, Fusion)> {
    let mut runs = Vec::new();
    for delivery in [Delivery::Whole, Delivery::Chunks, Delivery::Partitions] {
        for case in cases
            .iter()
            .filter(|case| delivery != Delivery::Chunks || case.chunked)
        {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} {delivery:?}", case.name);
                runs.push((label, case, delivery, fusion));
            }
        }
    }
    runs
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases();
    for (label, case, delivery, fusion) in runs(&cases) {
        std::env::remove_var(CHUNK_ROWS);
        std::env::remove_var(PARTITION_ROWS);
        match delivery {
            Delivery::Whole => {}
            Delivery::Chunks => std::env::set_var(CHUNK_ROWS, "1"),
            Delivery::Partitions => std::env::set_var(PARTITION_ROWS, "1"),
        }
        eprintln!("{RUN_MARK}{label}");
        let outcome = run(&case.name, &bootstrap, fusion);
        match &case.expect {
            Expect::Rows {
                types,
                ordered,
                empty,
            } => {
                let tsv = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                let (header, body) = tsv.split_once('\n').expect("result TSV header");
                assert_eq!(header.split('\t').count(), types.len(), "{label}");
                let expected =
                    fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                assert_eq!(
                    expected.is_empty(),
                    *empty,
                    "{label}: declared empty result"
                );
                assert_eq!(
                    rows(body, types, *ordered),
                    rows(&expected, types, *ordered),
                    "{label}:\n{tsv}"
                );
            }
            Expect::Error(error) => {
                let failure = outcome.expect_err(&label);
                error.check(&label, &failure);
            }
            Expect::Gap { code } => {
                let failure = match outcome {
                    Ok(tsv) => panic!("{label}: runs; move the case from GAPS to CASES:\n{tsv}"),
                    Err(failure) => failure,
                };
                let stage = failure.stage_failure().unwrap_or_else(|| {
                    panic!("{label}: no query stage raised the failure: {failure}")
                });
                assert_eq!(stage.layer(), RejectionLayer::Native, "{label}: {failure}");
                assert_eq!(
                    stage
                        .native_status()
                        .and_then(cugeo_geometry_cudf_status_name),
                    Some(code.as_str()),
                    "{label}: {failure}"
                );
                assert_eq!(
                    stage.refusal_class(),
                    Some(RefusalClass::MissingCapability),
                    "{label}: {failure}"
                );
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    std::env::remove_var(PARTITION_ROWS);
}

/// What one run reported: each stage program's input chunks and the most
/// partitions an input was read in.
#[derive(Default)]
struct Profile {
    chunks: Vec<u64>,
    partitions: u64,
}

/// The chunk and partition sizes are read from the process environment, so
/// the test reruns its own binary as a child that executes every run
/// (announcing it on stderr), and checks that the child made every run, that
/// each chunked answered run read its input in more than one chunk, and that
/// some partitioned run read an input in more than one partition.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wkb_decode_domain_matches_postgresql() {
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
        .env_remove(PARTITION_ROWS)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    let mut seen: Vec<(String, Profile)> = Vec::new();
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Profile::default()));
            continue;
        }
        let stage_program = line.contains("\"operator\":\"stage_program\"");
        let partitions = line.contains("\"stage\":\"region_partitions\"");
        if !stage_program && !partitions {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line).unwrap();
        let profile = &mut seen.last_mut().expect("a profile line before any run").1;
        if stage_program {
            profile.chunks.push(value["input_chunks"].as_u64().unwrap());
        } else {
            profile.partitions = profile
                .partitions
                .max(value["partitions"].as_u64().unwrap());
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    let mut partitioned = false;
    for ((label, profile), (want, case, delivery, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        let Expect::Rows { .. } = case.expect else {
            continue;
        };
        assert!(!profile.chunks.is_empty(), "{label}: no stage program ran");
        match delivery {
            Delivery::Whole => {
                assert!(
                    profile.chunks.iter().all(|&c| c == 1),
                    "{label}: {:?}",
                    profile.chunks
                )
            }
            Delivery::Chunks => {
                assert!(
                    profile.chunks.iter().any(|&c| c > 1),
                    "{label}: {:?}",
                    profile.chunks
                )
            }
            Delivery::Partitions => partitioned |= profile.partitions > 1,
        }
    }
    assert!(
        partitioned,
        "no partitioned run read an input in more than one partition"
    );
}
