// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Boolean vocabulary composed with ordinary relational operators, run
//! through the public local-file path on the GPU against PostgreSQL's rows.
//!
//! A case whose ORDER BY is total compares its rows in order; the others
//! compare as multisets. The query profile must show every chunked run of a
//! case whose `vals` input streams reading it in more than one chunk.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{collections::BTreeMap, fmt::Write, fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_BOOLEAN_VOCABULARY_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "boolean-vocabulary-run ";
const TEST: &str = "boolean_vocabulary_live::boolean_vocabulary_matches_postgresql";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/boolean-vocabulary")
}

struct DistinctCandidate {
    id: i64,
    text: String,
    fare: Option<i32>,
}

struct Case {
    name: String,
    streams: bool,
    ordered: bool,
    modeled: Option<(String, String)>,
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
            ordered: case["ordered"].as_bool().unwrap(),
            modeled: None,
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    cases.extend(ordering_cases());
    cases
}

// The scalar inputs follow vals_rows in the fixture generator. Ranks are
// modeled by the unique id order; payloads repeat and contain NULLs.
fn ordering_cases() -> Vec<Case> {
    let inputs: Vec<_> = (0_i64..36)
        .map(|i| {
            (
                i + 1,
                (i % 6 != 4).then_some(i % 9 - 2),
                (i % 8 != 3).then_some(i % 5),
                if i % 9 == 5 {
                    "\\N"
                } else {
                    ["x", "y", "z"][(i % 3) as usize]
                },
            )
        })
        .collect();
    let mut cases = Vec::new();
    for (name, projection, order, mode) in [
        ("hidden_window_alias", "id, t, row_number() OVER (ORDER BY id) AS rn, row_number() OVER (ORDER BY id DESC) AS back", "i4 ASC NULLS LAST, rn DESC, vals.i4 DESC NULLS FIRST, rn ASC", 0),
        ("hidden_window_ordinal", "id, t, row_number() OVER (ORDER BY id) AS rn, row_number() OVER (ORDER BY id DESC) AS back", "i4 ASC NULLS LAST, 3 DESC, i4 DESC NULLS FIRST, 3 ASC", 0),
        ("hidden_window_other_alias", "id, t, row_number() OVER (ORDER BY id) AS rn, row_number() OVER (ORDER BY id DESC) AS back", "i4 ASC NULLS LAST, back DESC", 1),
        ("hidden_window_composition", "id, t, row_number() OVER (ORDER BY id) > 18 AS late", "i4 ASC NULLS LAST, late DESC, id DESC", 2),
        ("hidden_duplicates", "id, t", "i4 DESC NULLS FIRST, vals.i4 ASC NULLS LAST, id DESC", 3),
        ("selected_duplicates", "id, t, i8 AS a, i8 AS b", "a ASC NULLS LAST, 3 DESC NULLS FIRST, b DESC, 4 ASC, id DESC", 4),
        ("mixed_duplicates", "id, t, i8 AS a, i8 AS b", "i4 ASC NULLS LAST, a ASC NULLS LAST, 3 DESC NULLS FIRST, b DESC, 4 ASC, id DESC", 5),
    ] {
        for limit in [false, true] {
            let mut rows = inputs.clone();
            rows.sort_by(|a, b| {
                let null_last = |value: Option<i64>| (value.is_none(), value);
                match mode {
                    0 | 2 => null_last(a.1).cmp(&null_last(b.1)).then(b.0.cmp(&a.0)),
                    1 => null_last(a.1).cmp(&null_last(b.1)).then(a.0.cmp(&b.0)),
                    3 => null_last(b.1).cmp(&null_last(a.1)).then(b.0.cmp(&a.0)),
                    4 => null_last(a.2).cmp(&null_last(b.2)).then(b.0.cmp(&a.0)),
                    _ => null_last(a.1).cmp(&null_last(b.1)).then(null_last(a.2).cmp(&null_last(b.2))).then(b.0.cmp(&a.0)),
                }
            });
            if limit { rows.truncate(13); }
            let mut expected = String::new();
            for &(id, _, i8, payload) in &rows {
                let tail = match mode {
                    0 | 1 => format!("\t{id}\t{}", 37 - id),
                    2 => format!("\t{}", id > 18),
                    3 => String::new(),
                    _ => { let value = i8.map_or("\\N".into(), |v| v.to_string()); format!("\t{value}\t{value}") }
                };
                writeln!(expected, "{id}\t{payload}{tail}").unwrap();
            }
            cases.push(Case {
                name: format!("{name}_limit_{limit}"), streams: true, ordered: true,
                modeled: Some((format!("SELECT {projection} FROM vals ORDER BY {order}{}", if limit { " LIMIT 13" } else { "" }), expected)),
            });
        }
    }
    cases
}

fn rows(tsv: &str, ordered: bool) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    if !ordered {
        rows.sort_unstable();
    }
    rows
}

fn run(case: &Case, bootstrap: &NativeQueryBootstrap, fusion: Fusion) -> String {
    let sql_path = root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    for table in ["vals", "zns", "edge", "wide", "coalesce_wide", "ints"] {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: case
            .modeled
            .as_ref()
            .map(|(sql, _)| sql.clone())
            .unwrap_or_else(|| fs::read_to_string(&sql_path).unwrap()),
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

/// Every (case, chunk rows, fusion) run in order; `None` reads `vals` whole.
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
    eprintln!(
        "native identity: {}",
        serde_json::to_string(
            &cugeo_geometry_execution::query_cli::native_build_identity(&bootstrap).unwrap()
        )
        .unwrap()
    );
    let cases = cases();
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let tsv = run(case, &bootstrap, fusion);
        let expected = case
            .modeled
            .as_ref()
            .map(|(_, rows)| rows.clone())
            .unwrap_or_else(|| {
                fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap()
            });
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(
            rows(body, case.ordered),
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
fn boolean_vocabulary_matches_postgresql() {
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
        if line.starts_with("native identity:") {
            eprintln!("{line}");
        }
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
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn distinct_on_selects_a_whole_maximum_row() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut candidates: BTreeMap<Option<i64>, Vec<DistinctCandidate>> = BTreeMap::new();
    for i in 0..36_i64 {
        let key = (i % 8 != 3).then_some(i % 5);
        let fare = (i % 10 != 7).then_some((i % 4) as i32);
        let text = if i % 9 == 5 {
            "\\N".to_owned()
        } else {
            char::from(b"xyz"[(i % 3) as usize]).to_string()
        };
        candidates.entry(key).or_default().push(DistinctCandidate {
            id: i + 1,
            text,
            fare,
        });
    }
    let key_text = |key: Option<i64>| key.map_or("\\N".to_owned(), |value| value.to_string());
    let fare_text = |fare: Option<i32>| {
        fare.map_or("\\N".to_owned(), |value| {
            (f64::from(value) / 2.0).to_string()
        })
    };
    let sql = [
        "SELECT DISTINCT ON (i8) i8, id, t FROM vals \
         ORDER BY i8 NULLS FIRST, f DESC NULLS LAST",
        "SELECT DISTINCT ON (i8) i8, f FROM vals \
         ORDER BY i8 NULLS FIRST, f DESC NULLS LAST",
    ];
    for chunk_rows in [None, Some("7")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for (query, sql) in sql.iter().enumerate() {
                let mut file_catalog = LocalFileCatalog::new();
                file_catalog
                    .insert_file("vals", root().join("vals.parquet"))
                    .unwrap();
                let request = LocalFileQueryRequest {
                    sql: (*sql).to_owned(),
                    sql_path: root().join("select-distinct.sql"),
                    file_catalog,
                };
                let result = execute_local_file_query_with_options(
                    &request,
                    &bootstrap,
                    &[],
                    SelectOptions {
                        fusion,
                        ..SelectOptions::default()
                    },
                    &UniqueKeys::new(),
                    0,
                    None,
                )
                .unwrap();
                let mut tsv = Vec::new();
                write_tsv(&result, &mut tsv).unwrap();
                let output = String::from_utf8(tsv).unwrap();
                let rows: Vec<&str> = output.lines().skip(1).collect();
                assert_eq!(
                    rows.len(),
                    candidates.len(),
                    "{chunk_rows:?} {fusion:?}: {output}"
                );
                for (actual, (key, group)) in rows.into_iter().zip(&candidates) {
                    let maximum = group.iter().map(|row| row.fare).max().unwrap();
                    let allowed: Vec<String> = if query == 0 {
                        group
                            .iter()
                            .filter(|row| row.fare == maximum)
                            .map(|row| format!("{}\t{}\t{}", key_text(*key), row.id, row.text))
                            .collect()
                    } else {
                        vec![format!("{}\t{}", key_text(*key), fare_text(maximum))]
                    };
                    assert!(
                        allowed.iter().any(|row| row == actual),
                        "{chunk_rows:?} {fusion:?}: {actual:?} not in {allowed:?}"
                    );
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn distinct_on_matches_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<_> = cases()
        .into_iter()
        .filter(|case| case.name.starts_with("distinct-on-"))
        .collect();
    assert!(!cases.is_empty());
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(value) => std::env::set_var(CHUNK_ROWS, value),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        let actual = run(case, &bootstrap, fusion);
        let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
        let body = actual.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(
            rows(body, case.ordered),
            rows(&expected, case.ordered),
            "{label}:\n{actual}"
        );
    }
    std::env::remove_var(CHUNK_ROWS);
}
