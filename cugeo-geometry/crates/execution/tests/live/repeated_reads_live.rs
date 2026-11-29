// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Queries that read one table twice, run through the public local-file path
//! on the GPU against PostgreSQL's rows.
//!
//! `CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION` forces the shared-input retry. The
//! `CUGEO_GEOMETRY_CUDF_QUERY_PROFILE` events distinguish shared imports and partner
//! streaming. An execution retry reuses a loaded shared partner only when
//! both Reads project the same columns; otherwise it imports a table.
//! Results compare as full row bags.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_REPEATED_READS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const PARTITION_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_PARTITION_ROWS";
const EXHAUSTION: &str = "CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION";
const RUN_MARK: &str = "repeated-reads-run ";
const TEST: &str = "repeated_reads_live::repeated_reads_match_postgresql";
/// One delivery of `rr`: scan chunk rows, partition rows, and the shared
/// attempt's injected device memory exhaustion.
type Leg = (
    Option<&'static str>,
    Option<&'static str>,
    Option<&'static str>,
);
/// The rows of a table of `rr` a run imported, and the WKB columns its load
/// released.
type Import = (u64, u64);
const LEGS: [Leg; 6] = [
    (None, None, None),
    (Some("5"), None, None),
    (None, Some("5"), None),
    (Some("5"), Some("5"), None),
    (Some("5"), None, Some("shared-input-load")),
    (Some("5"), None, Some("shared-execution")),
];
/// The cases whose Reads of `rr` are pair-join partners that no scan
/// narrows: one streams beside the other when the shared table runs out of
/// device memory. The legs that inject that exhaustion run these alone.
/// Each names the WKB columns its shared table decodes that no Read returns
/// raw, and whether its Reads project the same columns, so the shared table
/// is the partner's table.
const PARTNER_FALLBACK: [(&str, u64, bool); 4] = [
    ("near-pairs-pruned", 1, true),
    ("point-within-area", 2, false),
    ("point-within-area-wkb", 1, false),
    ("area-contains-point-count", 2, false),
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/repeated-reads")
}

/// The rows of `rr` a pushed equality keeps (from the reference): in one Read's
/// table (the manifest's `narrowed_rows`) or in the table every Read of the
/// case shares (`shared_narrowed_rows`).
#[derive(Clone, Copy, Debug)]
enum Narrowed {
    One(u64),
    Shared(u64),
}

/// Every case, with the rows the equality its scan pushes keeps, if the scan
/// narrows a table. `rr` has NULL keys (ids 4, 11 and 18) and NULL labels
/// (ids 3, 12 and 21), which no equality keeps.
fn cases() -> Vec<(String, Option<Narrowed>)> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let count = |rows: &serde_json::Value| rows.as_u64().expect("a narrowed row count");
    let cases: Vec<(String, Option<Narrowed>)> = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let one = case
                .get("narrowed_rows")
                .map(|rows| Narrowed::One(count(rows)));
            let shared = case
                .get("shared_narrowed_rows")
                .map(|rows| Narrowed::Shared(count(rows)));
            let name = case["name"].as_str().unwrap().to_owned();
            assert!(one.is_none() || shared.is_none(), "{name} narrows two ways");
            (name, one.or(shared))
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for (partner, _, _) in PARTNER_FALLBACK {
        assert!(
            cases.iter().any(|(name, _)| name == partner),
            "the manifest lists no case {partner}"
        );
    }
    assert!(
        cases
            .iter()
            .any(|(_, narrowed)| matches!(narrowed, Some(Narrowed::One(_)))),
        "the manifest records no case narrowing one Read"
    );
    assert!(
        cases
            .iter()
            .any(|(_, narrowed)| matches!(narrowed, Some(Narrowed::Shared(_)))),
        "the manifest records no case narrowing a shared table"
    );
    cases
}

fn rows(tsv: &str) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    rows.sort_unstable();
    rows
}

fn run(case: &str, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> String {
    let sql_path = root().join(format!("{case}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("rr", root().join("rr.parquet"))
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
    )
    .unwrap_or_else(|error| panic!("{case} {fusion:?}: {error}"));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

type Run<'a> = (String, &'a str, Option<Narrowed>, Leg, Fusion);

/// Every (case, leg, fusion) run in order.
fn runs(cases: &[(String, Option<Narrowed>)]) -> Vec<Run<'_>> {
    let mut runs = Vec::new();
    for leg in LEGS {
        let (chunk_rows, partition_rows, exhaustion) = leg;
        for (case, narrowed) in cases {
            if exhaustion.is_some() && !PARTNER_FALLBACK.iter().any(|(name, _, _)| name == case) {
                continue;
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!(
                    "{case} {fusion:?} chunk rows {chunk_rows:?} partition rows {partition_rows:?} \
                     exhaustion {exhaustion:?}"
                );
                runs.push((label, case.as_str(), *narrowed, leg, fusion));
            }
        }
    }
    runs
}

fn set_knob(name: &str, value: Option<&str>) {
    match value {
        Some(value) => std::env::set_var(name, value),
        None => std::env::remove_var(name),
    }
}

fn child() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases();
    for (label, case, _, (chunk_rows, partition_rows, exhaustion), fusion) in runs(&cases) {
        set_knob(CHUNK_ROWS, chunk_rows);
        set_knob(PARTITION_ROWS, partition_rows);
        set_knob(EXHAUSTION, exhaustion);
        eprintln!("{RUN_MARK}{label}");
        let tsv = run(case, &bootstrap, fusion);
        let expected = fs::read_to_string(root().join(format!("{case}.tsv"))).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(rows(body), rows(&expected), "{label}:\n{tsv}");
    }
    set_knob(CHUNK_ROWS, None);
    set_knob(PARTITION_ROWS, None);
    set_knob(EXHAUSTION, None);
}

/// The query profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and counts the tables of `rr` each run imported.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn repeated_reads_match_postgresql() {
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
        .env_remove(EXHAUSTION)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child failed: {}\n{stderr}",
        output.status
    );
    // (run label, each `rr` table imported, in order, partner stream
    // fallbacks)
    let mut seen: Vec<(String, Vec<Import>, usize)> = Vec::new();
    let mut released = 0;
    for line in stderr.lines() {
        if let Some(label) = line.strip_prefix(RUN_MARK) {
            seen.push((label.to_owned(), Vec::new(), 0));
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        if value["stage"] == "wkb_release" && value["input"] == "rr" {
            released = value["columns"].as_u64().expect("a release's column count");
        }
        if value["stage"] == "table_import" && value["input"] == "rr" {
            let rows = value["rows"].as_u64().expect("a table import's row count");
            seen.last_mut()
                .expect("a table import before any run")
                .1
                .push((rows, std::mem::take(&mut released)));
        }
        if value["stage"] == "partner_stream_fallback" {
            assert_eq!(value["streamed_input"], "rr", "{line}");
            seen.last_mut().expect("a fallback before any run").2 += 1;
        }
    }
    let cases = cases();
    let expected = runs(&cases);
    assert_eq!(seen.len(), expected.len(), "{stderr}");
    for ((label, imported, fallbacks), (want, case, narrowed, (chunk_rows, _, exhaustion), _)) in
        seen.iter().zip(&expected)
    {
        assert_eq!(label, want);
        let imports: Vec<u64> = imported.iter().map(|(rows, _)| *rows).collect();
        if let Some(exhaustion) = exhaustion {
            let (_, unreturned, same_table) = PARTNER_FALLBACK
                .iter()
                .find(|(name, _, _)| name == case)
                .expect("an exhaustion leg runs a partner case");
            assert_eq!(
                imported[0].1, *unreturned,
                "{label}: the shared table releases the WKB of each column it decodes that no \
                 Read returns raw, as the retry's tables do ({imported:?})"
            );
            assert_eq!(
                *fallbacks, 1,
                "{label}: the exhausted shared attempt runs again with a Read streamed"
            );
            let whole = imports.iter().filter(|rows| **rows == imports[0]).count();
            let expected = if *exhaustion == "shared-execution" && *same_table {
                1
            } else {
                2
            };
            assert_eq!(
                whole, expected,
                "{label}: rr imports whole for the shared table, and again unless that table \
                 loaded and is the partner's ({imports:?})"
            );
            assert!(
                imports.len() > whole + 1,
                "{label}: the streamed Read's chunks import apart ({imports:?})"
            );
            continue;
        }
        assert_eq!(
            *fallbacks, 0,
            "{label}: a shared attempt that fits runs once"
        );
        match narrowed {
            Some(Narrowed::Shared(rows)) => assert_eq!(
                imports,
                &[*rows],
                "{label}: both Reads bind one table holding exactly the rows equal to the literal"
            ),
            Some(Narrowed::One(rows)) if chunk_rows.is_some() => {
                assert!(
                    imports.len() > 2,
                    "{label}: the narrowed Read's table and the other Read's chunks import apart"
                );
                assert_eq!(
                    imports[0], *rows,
                    "{label}: the narrowed Read's table holds exactly the rows equal to the literal"
                );
            }
            _ => assert_eq!(
                imports.len(),
                1,
                "{label}: both Reads of rr bind one imported table"
            ),
        }
    }
}
