// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Multi geometry with EMPTY members, read from a WKB column, run through
//! the public local-file path on the GPU against PostgreSQL's rows.
//!
//! A case whose ORDER BY is total compares its rows in order; the others
//! compare as multisets. The query profile must show every chunked Parquet
//! run of a case marked streams reading its streamed table in more than one
//! chunk, and every other run reading each input in one: every case keeps
//! the decoded geometry of `regions` in its result, so `regions` streams
//! only where a filter drops rows of each chunk first (`filtered`), and the
//! join streams `probes`, whose rows fill one chunk; a CSV table declares no
//! region family, so no CSV side streams.

use cugeo_geometry_execution::{
    data::HostColumnValues,
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedHostResult,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{
        execute_local_file_query_configured, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{fmt::Write as _, fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_WKB_EMPTY_MEMBERS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "wkb-empty-members-run ";
const TEST: &str = "wkb_empty_members_live::wkb_empty_members_match_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wkb-empty-members")
}

struct Case {
    name: String,
    geometry: bool,
    streams: bool,
    ordered: bool,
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
            geometry: case["geometry"].as_bool().unwrap(),
            streams: case["streams"].as_bool().unwrap(),
            ordered: case["ordered"].as_bool().unwrap(),
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    cases
}

#[derive(Clone, Copy, Debug)]
enum Source {
    Parquet,
    CsvHex,
}

fn catalog(source: Source) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    for table in ["members", "regions", "probes"] {
        match source {
            Source::Parquet => catalog
                .insert_file(table, root().join(format!("{table}.parquet")))
                .unwrap(),
            Source::CsvHex => catalog
                .insert_csv(
                    table,
                    root().join(format!("{table}.csv")),
                    CsvSourceOptions::new(
                        CsvGeometry::HexWkb {
                            column: "wkb".into(),
                        },
                        0,
                    ),
                )
                .unwrap(),
        }
    }
    catalog
}

fn rows(tsv: &str, ordered: bool) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    if !ordered {
        rows.sort_unstable();
    }
    rows
}

/// `result`'s rows, tab-separated, NULL as `\N`: an Int64 cell in decimal
/// and a Binary cell (an ISO WKB geometry) as the lowercase hex PostgreSQL's
/// `encode(..., 'hex')` writes.
fn binary_tsv(result: &GroupedHostResult) -> String {
    let mut tsv = String::new();
    for row in 0..usize::try_from(result.row_count()).unwrap() {
        for (index, column) in result.columns().iter().enumerate() {
            if index != 0 {
                tsv.push('\t');
            }
            if column.validity().is_some_and(|validity| validity[row] == 0) {
                tsv.push_str("\\N");
                continue;
            }
            match column.values() {
                HostColumnValues::Int64(values) => write!(tsv, "{}", values[row]).unwrap(),
                HostColumnValues::Binary(values) => {
                    for byte in &values[row] {
                        write!(tsv, "{byte:02x}").unwrap();
                    }
                }
                other => panic!("unexpected result column {other:?}"),
            }
        }
        tsv.push('\n');
    }
    tsv
}

/// The rows of `case` over `source` with the geometry in `encoding`, as
/// `<case>.tsv` (EWKB) or `<case>-iso.tsv` (ISO WKB) holds them.
fn run(
    case: &Case,
    source: Source,
    encoding: ResultGeometryEncoding,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> String {
    let sql_path = root().join(format!("{}.sql", case.name));
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog: catalog(source),
    };
    let result = execute_local_file_query_configured(&request, bootstrap, &[], |config| {
        config.select = SelectOptions {
            fusion,
            ..SelectOptions::default()
        };
        config.result_geometry_encoding = encoding;
    })
    .unwrap_or_else(|error| panic!("{} {source:?} {encoding:?} {fusion:?}: {error}", case.name));
    match encoding {
        ResultGeometryEncoding::IsoWkb => binary_tsv(&result),
        _ => {
            let mut tsv = Vec::new();
            write_tsv(&result, &mut tsv).unwrap();
            let tsv = String::from_utf8(tsv).unwrap();
            tsv.split_once('\n').map_or("", |(_, body)| body).to_owned()
        }
    }
}

type Run<'a> = (
    String,
    &'a Case,
    Source,
    ResultGeometryEncoding,
    Option<&'static str>,
    Fusion,
);

/// Every (case, source, encoding, chunk rows, fusion) run in order, ISO WKB
/// only for a case that publishes a geometry; `None` reads the table whole.
fn runs(cases: &[Case]) -> Vec<Run<'_>> {
    let mut runs = Vec::new();
    for chunk_rows in [None, Some("5")] {
        for case in cases {
            for source in [Source::Parquet, Source::CsvHex] {
                for encoding in [ResultGeometryEncoding::Ewkb, ResultGeometryEncoding::IsoWkb] {
                    if encoding == ResultGeometryEncoding::IsoWkb && !case.geometry {
                        continue;
                    }
                    for fusion in [Fusion::Enabled, Fusion::Disabled] {
                        let label = format!(
                            "{} {source:?} {encoding:?} {fusion:?} chunk rows {chunk_rows:?}",
                            case.name
                        );
                        runs.push((label, case, source, encoding, chunk_rows, fusion));
                    }
                }
            }
        }
    }
    runs
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases();
    for (label, case, source, encoding, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let tsv = run(case, source, encoding, &bootstrap, fusion);
        let file = match encoding {
            ResultGeometryEncoding::IsoWkb => format!("{}-iso.tsv", case.name),
            _ => format!("{}.tsv", case.name),
        };
        let expected = fs::read_to_string(root().join(file)).unwrap();
        assert_eq!(
            rows(&tsv, case.ordered),
            rows(&expected, case.ordered),
            "{label}:\n{tsv}"
        );
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wkb_empty_members_match_postgresql() {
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
    for ((label, chunks), (want, case, source, _, chunk_rows, _)) in seen.iter().zip(&expected) {
        assert_eq!(label, want);
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_some() && case.streams && matches!(source, Source::Parquet) {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        } else {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        }
    }
}
