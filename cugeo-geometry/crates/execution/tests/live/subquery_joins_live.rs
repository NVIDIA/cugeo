// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Predicate subqueries (EXISTS, IN, `op ANY`, `op ALL` and their
//! negations) decorrelated into semi and anti joins, run through the public
//! local-file path on the GPU against PostgreSQL's rows.
//!
//! Running the checked-in `subquery-joins` queries on the default
//! route and forced generic, with `so` read whole and in 7-row chunks:
//! semi / anti EQUI_JOINs and SPATIAL_JOINs (Within, Contains, Intersects,
//! Point-Point DWithin at radii 0 and NULL; either input preserved; with
//! residuals), NOT IN's and ALL's NULL meaning, LIMIT 0 and 1 and aggregates
//! inside the subquery, nesting, a self reference, uncorrelated EXISTS as a
//! value and in OR, and grouping, ordering and LIMIT above, with NULL and
//! duplicate keys and duplicate outer rows. Also checks arithmetic `t`/`tp` inputs
//! and their arithmetic and PostgreSQL expectations for guarded subquery demand,
//! complete schemas/rows/errors and bounded result delivery.
//!
//! Every case compares its rows as a multiset. The query profile must show
//! every chunked run of a case whose `so` input streams reading it in more
//! than one chunk.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_SUBQUERY_JOINS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const RUN_MARK: &str = "subquery-joins-run ";
const TEST: &str = "subquery_joins_live::subquery_joins_match_postgresql";
const DEMAND_CHILD: &str = "SPATIAL_EXECUTION_DEMAND_CHILD";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/subquery-joins")
}

struct Case {
    name: String,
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
            streams: case["streams"].as_bool().unwrap(),
        })
        .collect();
    assert!(!cases.is_empty(), "the manifest lists no cases");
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
    for table in ["so", "si", "sr"] {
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

/// Every (case, chunk rows, fusion) run in order; `None` reads `so` whole.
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
    let cases = cases();
    for (label, case, chunk_rows, fusion) in runs(&cases) {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        eprintln!("{RUN_MARK}{label}");
        let tsv = run(case, &bootstrap, fusion);
        let expected = fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(rows(body), rows(&expected), "{label}:\n{tsv}");
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// The native profile goes to the process's stderr, so the test reruns its
/// own binary as a child that executes every run (announcing it on stderr)
/// and checks the input chunks each run's stage program read.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn subquery_joins_match_postgresql() {
    if std::env::var_os(DEMAND_CHILD).is_some() {
        guarded_subquery_demand();
        return;
    }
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
        assert!(!chunks.is_empty(), "{label}: no stage program ran");
        if chunk_rows.is_none() {
            assert!(chunks.iter().all(|&c| c == 1), "{label}: {chunks:?}");
        } else if case.streams {
            assert!(chunks.iter().any(|&c| c > 1), "{label}: {chunks:?}");
        }
    }
    guarded_subquery_demand();
}

fn guarded_subquery_demand() {
    use cugeo_geometry_execution::{
        data::c_abi::{
            CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION, CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO,
        },
        file_query::{FileQueryStage, RejectionLayer, ResultGeometryEncoding},
        query_cli::{QuerySession, SessionMemory},
    };
    use cugeo_geometry_plan::ValueType;
    if std::env::var_os(DEMAND_CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--exact", "--include-ignored", "--nocapture"])
            .env(DEMAND_CHILD, "1")
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!("{stderr}");
        assert!(output.status.success(), "{}\n{stderr}", output.status);
        let mut runs = Vec::new();
        for line in stderr.lines() {
            if let Some(label) = line.strip_prefix("demand-run ") {
                runs.push((label.to_owned(), Vec::new(), Vec::new()));
            } else if let Ok(event) = serde_json::from_str::<serde_json::Value>(line) {
                let run = runs.last_mut().expect("profile before run");
                if event["operator"] == "stage_program" {
                    run.1.push(event["input_chunks"].as_u64().unwrap());
                } else if event["stage"] == "select" {
                    run.2.push(event);
                }
            }
        }
        assert!(!runs.is_empty());
        for (label, chunks, selections) in runs {
            assert!(!selections.is_empty(), "{label}: no selection");
            if label.contains("error=true") {
                assert!(chunks.is_empty(), "{label}: unexpected completed delivery");
            } else if !label.contains("result_stream=true") {
                assert!(!chunks.is_empty(), "{label}: no completed delivery");
                if label.contains("split=true") {
                    assert!(chunks.iter().any(|&n| n > 1), "{label}: {chunks:?}");
                }
            }
            eprintln!("demand-delivery {label}: chunks={chunks:?} selections={selections:?}");
        }
        return;
    }
    let directory = std::env::temp_dir().join(format!("cugeo-demand-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    let generated = Command::new("uv")
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(["run", "--no-sync", "python", "-c", r#"
import pathlib, struct, sys, pyarrow as pa, pyarrow.parquet as pq
p = pathlib.Path(sys.argv[1])
t = pq.read_table(sys.argv[2])
pq.write_table(t,p/'t.parquet',row_group_size=1)
pq.write_table(t.append_column('geom',pa.array([struct.pack('<BIdd',1,1,x,y) for x,y in [(1.,1.),(1.,1.),(2.,3.)]],type=pa.binary())),p/'tp.parquet',row_group_size=1)
"#]).arg(&directory).arg(root().join("t.parquet")).output().unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let kept = "SELECT f8/g8 FROM t WHERE g8=0.0 ORDER BY name LIMIT 1";
    let mut cases = Vec::new();
    let reference: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let reference_cases = reference["demand_cases"].as_array().unwrap();
    assert!(!reference_cases.is_empty());
    for case in reference_cases {
        let status = match case.get("sqlstate").unwrap() {
            serde_json::Value::Null => None,
            serde_json::Value::String(state) if state == "22012" => {
                Some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO)
            }
            serde_json::Value::String(state) if state == "21000" => {
                Some(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION)
            }
            other => panic!("unmapped PostgreSQL error: {other:?}"),
        };
        let header = case["fields"]
            .as_array()
            .unwrap()
            .iter()
            .map(|field| field[0].as_str().unwrap())
            .collect::<Vec<_>>()
            .join("\t");
        cases.push((
            case["sql"].as_str().unwrap().into(),
            if status.is_some() {
                format!("{header}\n")
            } else {
                case["tsv"].as_str().unwrap().to_owned()
            },
            status,
            false,
        ));
    }
    for (guard, demanded) in [("i8<0", false), ("i8>0", true)] {
        let outer = format!("(SELECT * FROM t WHERE {guard}) q");
        for (sql, header) in [
            (format!("SELECT ({kept}) AS r FROM t WHERE {guard}"), "r\n"),
            (
                format!("SELECT i8 FROM t WHERE {guard} AND f8 IN ({kept})"),
                "i8\n",
            ),
        ] {
            cases.push((
                sql,
                header.into(),
                demanded.then_some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO),
                false,
            ));
        }
        for (sql, header) in [
            (format!("SELECT ({kept}) AS r FROM {outer}"), "r\n"),
            (
                format!("SELECT i8 FROM t WHERE {guard} AND f8 IN ({kept})"),
                "i8\n",
            ),
        ] {
            cases.push((
                sql,
                header.into(),
                demanded.then_some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO),
                false,
            ));
        }
        for (body, value, multiple) in [
            ("SELECT f8 FROM t WHERE i8<0", "\\N".to_owned(), false),
            (
                "SELECT f8/g8 FROM t WHERE g8=2.0",
                (1.0_f64 / 2.0).to_string(),
                false,
            ),
            ("SELECT f8 FROM t", String::new(), true),
        ] {
            let expected = format!(
                "r\n{}",
                if demanded {
                    format!("{value}\n").repeat(3)
                } else {
                    String::new()
                }
            );
            cases.push((
                format!("SELECT ({body}) AS r FROM {outer}"),
                expected,
                (demanded && multiple).then_some(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION),
                false,
            ));
        }
        cases.push((format!("WITH j AS (SELECT a.i8,a.f8,a.g8,a.name FROM t a JOIN t b ON a.name=b.name) SELECT (SELECT f8/g8 FROM j WHERE g8=0.0 ORDER BY name LIMIT 1) AS r FROM (SELECT * FROM j WHERE {guard}) q"), "r\n".into(), demanded.then_some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO), false));
    }
    // The input arithmetic gives 1/2 exactly; repeated outer rows keep their
    // nullable payloads. No division is used in the multiple-row oracle.
    let scalar_rows = |value: &str| {
        format!("i8\tname\tpayload\tr\n1\tb\t\\N\t{value}\n1\ta\tA\t{value}\n2\tc\tC\t{value}\n")
    };
    for (sql, expected, error, split) in [
        ("SELECT i8,name,payload,(SELECT f8/g8 FROM t WHERE g8=2.0) AS r FROM t", scalar_rows(&(1.0_f64/2.0).to_string()), None, false),
        ("SELECT i8,name,payload,(SELECT f8/NULLIF(g8,0.0) FROM t WHERE g8=0.0) AS r FROM t", scalar_rows("\\N"), None, false),
        ("WITH j AS (SELECT a.* FROM t a JOIN t b ON a.name=b.name) SELECT i8,name,payload,(SELECT f8/g8 FROM j WHERE g8=2.0 ORDER BY name LIMIT 1) AS r FROM (SELECT * FROM j WHERE i8>0) q", scalar_rows(&(1.0_f64/2.0).to_string()), None, false),
        ("SELECT i8,name,payload FROM t WHERE f8 IN (SELECT CASE WHEN name='c' THEN NULL::double precision ELSE f8 END FROM t)", "i8\tname\tpayload\n1\tb\t\\N\n1\ta\tA\n".into(), None, false),
        ("SELECT i8,name,payload FROM t WHERE f8 NOT IN (SELECT f8 FROM t WHERE g8=2.0)", "i8\tname\tpayload\n2\tc\tC\n".into(), None, false),
        ("SELECT i8,name,payload FROM (SELECT i8,name,payload,(SELECT f8/g8 FROM t WHERE g8=0.0) AS unused FROM t) q", "i8\tname\tpayload\n1\tb\t\\N\n1\ta\tA\n2\tc\tC\n".into(), None, false),
        ("WITH q AS (SELECT f8/g8 AS r FROM t WHERE g8=0.0), e AS (SELECT (SELECT r FROM q) AS r FROM (SELECT * FROM t WHERE i8<0) z) SELECT count(*) AS n,(SELECT r FROM q) AS r FROM e", String::new(), Some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO), false),
        ("SELECT i8,name,payload FROM tp WHERE ST_X(ST_GeomFromWKB(geom))>1 AND f8 IN (SELECT f8 FROM t WHERE g8=1.0)", "i8\tname\tpayload\n2\tc\tC\n".into(), None, true),
        ("SELECT i8,name,payload,(SELECT f8/g8 FROM t WHERE g8=2.0) AS r FROM (SELECT * FROM tp WHERE ST_X(ST_GeomFromWKB(geom))>1) q", "i8\tname\tpayload\tr\n2\tc\tC\t0.5\n".into(), None, false),
        ("SELECT (SELECT f8/g8 FROM t WHERE g8=0.0) AS r FROM (SELECT * FROM tp WHERE ST_X(ST_GeomFromWKB(geom))<0) q", "r\n".into(), None, false),
    ] { cases.push((sql.into(), expected, error, split)); }
    let null_rows = "r\n\\N\n\\N\n\\N\n".to_owned();
    let mixed_rows =
        "i8\tname\tpayload\tr\n1\tb\t\\N\t\\N\n1\ta\tA\t\\N\n2\tc\tC\t0.5\n".to_owned();
    for (sql, expected, error) in [
        ("SELECT CASE WHEN i8<0 THEN (SELECT f8/g8 FROM t ORDER BY name LIMIT 1) ELSE NULL::double precision END AS r FROM t", null_rows.clone(), None),
        ("SELECT CASE WHEN i8<0 THEN (SELECT f8/g8 FROM t WHERE g8=0.0 ORDER BY name LIMIT 1) ELSE NULL::double precision END AS r FROM t", null_rows.clone(), None),
        ("SELECT CASE WHEN i8=2 THEN (SELECT f8/g8 FROM t WHERE g8=0.0 ORDER BY name LIMIT 1) ELSE NULL::double precision END AS r FROM t", String::new(), Some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO)),
        ("SELECT i8,name,payload,CASE WHEN i8=2 THEN (SELECT f8/g8 FROM t WHERE g8=2.0 ORDER BY name LIMIT 1) ELSE NULL::double precision END AS r FROM t", mixed_rows.clone(), None),
        ("SELECT CASE WHEN i8<0 THEN (SELECT f8 FROM t) ELSE NULL::double precision END AS r FROM t", null_rows.clone(), None),
        ("SELECT CASE WHEN i8=2 THEN (SELECT f8 FROM t) ELSE NULL::double precision END AS r FROM t", String::new(), Some(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION)),
        ("SELECT CASE WHEN i8<0 AND (SELECT f8/g8 FROM t WHERE g8=0.0)>0.0 THEN 1.0 ELSE NULL::double precision END AS r FROM t", null_rows.clone(), None),
        ("SELECT CASE WHEN i8>0 OR (SELECT f8/g8 FROM t WHERE g8=0.0)>0.0 THEN NULL::double precision ELSE 1.0 END AS r FROM t", null_rows.clone(), None),
        ("SELECT COALESCE(f8,(SELECT f8/g8 FROM t WHERE g8=0.0)) AS r FROM t", "r\n1\n1\n3\n".into(), None),
        ("SELECT COALESCE(NULLIF(f8,1.0),(SELECT f8/g8 FROM t WHERE g8=2.0)) AS r FROM t", "r\n0.5\n0.5\n3\n".into(), None),
        ("SELECT (SELECT f8/g8 FROM t ORDER BY name LIMIT 1) AS r FROM t WHERE i8<0", "r\n".into(), None),
    ] { cases.push((sql.into(), expected, error, false)); }
    // The subquery's f8/g8 divides by zero only on 'b', which its ORDER BY
    // name LIMIT 1 drops in favor of 'a' (0.5): an item no sort key reads
    // raises only on a row the LIMIT keeps (contracts/limit.md). PostgreSQL
    // 18.6 evaluates the cheap item on every row below its Sort and raises,
    // a reference divergence recorded beside the rows.
    for (sql, expected, postgresql) in [
        ("SELECT CASE WHEN i8>0 THEN (SELECT f8/g8 FROM t ORDER BY name LIMIT 1) ELSE NULL::double precision END AS r FROM t", "r\n0.5\n0.5\n0.5\n", "ERROR: division by zero (22012)"),
        ("SELECT i8 FROM t WHERE i8>(SELECT f8/g8 FROM t ORDER BY name LIMIT 1)", "i8\n1\n1\n2\n", "ERROR: division by zero (22012)"),
    ] {
        eprintln!("reference divergence: PostgreSQL 18.6 returns {postgresql} for {sql}");
        cases.push((sql.into(), expected.into(), None, false));
    }
    // i8<0 is false on every row, so the WHERE is false whatever the scalar
    // is, and its division error is absorbed in either conjunct order.
    // PostgreSQL 18.6 evaluates the scalar conjunct first here and raises, a
    // reference divergence; the other order's answer is stored.
    let sql = format!("SELECT i8 FROM t WHERE f8>({kept}) AND i8<0");
    eprintln!(
        "reference divergence: PostgreSQL 18.6 returns ERROR: division by zero (22012) for {sql}"
    );
    cases.push((sql, "i8\n".into(), None, false));
    let shared_rows =
        "WITH j AS (SELECT a.i8,a.f8,a.g8,a.name,a.payload FROM t a JOIN t b ON a.name=b.name)";
    for (guard, body, expected, error) in [
        ("i8<0", "g8=0.0", scalar_rows("\\N"), None),
        ("i8=2", "g8=2.0", mixed_rows, None),
        (
            "i8=2",
            "g8=0.0",
            String::new(),
            Some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO),
        ),
    ] {
        cases.push((format!("{shared_rows} SELECT i8,name,payload,CASE WHEN {guard} THEN (SELECT f8/g8 FROM j WHERE {body} ORDER BY name LIMIT 1) ELSE NULL::double precision END AS r FROM j"), expected, error, false));
    }
    let stream_cases = cases.clone();
    let shared = "WITH j AS (SELECT a.i8,a.f8,a.g8,a.name FROM t a JOIN t b ON a.name=b.name)";
    for (sql, expected) in [
        (
            format!(
                "{shared} SELECT q.f8,(SELECT max(g8) FROM j) AS r \
                     FROM (SELECT * FROM j ORDER BY f8 DESC,name LIMIT 2) q"
            ),
            "f8\tr\n3\t2\n1\t2\n",
        ),
        (
            format!(
                "{shared} SELECT f8 FROM (SELECT * FROM j ORDER BY f8 DESC,name LIMIT 2) q \
                     WHERE f8 IN (SELECT f8+g8 FROM j)"
            ),
            "f8\n3\n1\n",
        ),
        (
            "WITH p AS (SELECT i8 FROM tp WHERE ST_X(ST_GeomFromWKB(geom))>0) \
             SELECT c FROM (SELECT count(*) AS c FROM p) q \
             WHERE c IN (SELECT i8+2 FROM p ORDER BY i8 LIMIT 1)"
                .into(),
            "c\n3\n",
        ),
        (
            "WITH p AS (SELECT i8 FROM tp WHERE ST_X(ST_GeomFromWKB(geom))>0) \
             SELECT c,(SELECT i8::double precision FROM p ORDER BY i8 LIMIT 1) AS r \
             FROM (SELECT c+0 AS c FROM (SELECT count(*) AS c FROM p) g) q"
                .into(),
            "c\tr\n3\t1\n",
        ),
        (
            format!(
                "SELECT ({kept}) AS r \
                     FROM (SELECT c FROM (SELECT count(*) AS c FROM t) g WHERE c<0) q"
            ),
            "r\n",
        ),
        (
            "WITH j AS (SELECT a.i8,a.f8 FROM tp a JOIN tp b ON \
             ST_DWithin(ST_GeomFromWKB(a.geom),ST_GeomFromWKB(b.geom),0.5)) \
             SELECT c FROM (SELECT count(*) AS c FROM j) q \
             WHERE c IN (SELECT count(*) FROM j WHERE f8>1)"
                .into(),
            "c\n",
        ),
    ] {
        cases.push((sql, expected.into(), None, false));
    }
    cases.push((
        format!(
            "SELECT ({kept}) AS r \
                 FROM (SELECT c FROM (SELECT count(*) AS c FROM t) g WHERE c>0) q"
        ),
        String::new(),
        Some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO),
        false,
    ));
    for kept_guard in [false, true] {
        let count = if kept_guard { 1 } else { 2 };
        let guard = format!("(SELECT count(*) AS c FROM t WHERE i8>1 HAVING count(*)={count}) q");
        for (body, value, error) in [
            ("SELECT f8 FROM t ORDER BY name LIMIT 1", "1", None),
            ("SELECT max(g8) FROM t", "2", None),
            (
                "SELECT f8/g8 FROM t WHERE g8=0.0",
                "",
                Some(CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO),
            ),
            (
                "SELECT f8 FROM t ORDER BY name LIMIT 2",
                "",
                Some(CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION),
            ),
        ] {
            cases.push((
                format!("SELECT c,({body}) AS r FROM {guard}"),
                if kept_guard {
                    format!("c\tr\n1\t{value}\n")
                } else {
                    "c\tr\n".into()
                },
                if kept_guard { error } else { None },
                false,
            ));
        }
        cases.push((
            format!(
                "SELECT i8,c,(SELECT f8 FROM t ORDER BY name LIMIT 1) AS r \
                     FROM (SELECT i8,count(*) AS c FROM t GROUP BY i8 HAVING count(*)={count}) q"
            ),
            if kept_guard {
                "i8\tc\tr\n2\t1\t1\n"
            } else {
                "i8\tc\tr\n1\t2\t1\n"
            }
            .into(),
            None,
            false,
        ));
        cases.push((
            format!(
                "SELECT c,r0,(SELECT f8 FROM t ORDER BY name LIMIT 1) AS r \
                     FROM (SELECT c,(SELECT min(g8) FROM t) AS r0 FROM {guard}) n"
            ),
            if kept_guard {
                "c\tr0\tr\n1\t0\t1\n"
            } else {
                "c\tr0\tr\n"
            }
            .into(),
            None,
            false,
        ));
    }
    let type_of = |name: &str| match name {
        "r" | "r0" => ValueType::float64(true),
        "i8" => ValueType::int64(true),
        "c" => ValueType::int64(false),
        "f8" => ValueType::float64(true),
        "name" | "payload" => ValueType::text(true),
        _ => panic!("unknown field"),
    };
    for case in reference_cases {
        for field in case["fields"].as_array().unwrap() {
            let name = field[0].as_str().unwrap();
            let reference_type = match field[1].as_str().unwrap() {
                "float8" => ValueType::float64(true),
                "int8" => ValueType::int64(true),
                "text" => ValueType::text(true),
                other => panic!("unmapped PostgreSQL type: {other}"),
            };
            assert_eq!(type_of(name), reference_type, "{case}");
        }
    }
    let expected_schema = |expected: &str| {
        let (header, _) = expected.split_once('\n').unwrap();
        header
            .split('\t')
            .map(|name| (name.to_owned(), type_of(name)))
            .collect::<Vec<_>>()
    };
    for chunk in [None, Some("1")] {
        match chunk {
            Some(n) => std::env::set_var(CHUNK_ROWS, n),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for (index, (sql, expected, status, split)) in cases.iter().enumerate() {
                eprintln!(
                    "demand-run {index} chunk={chunk:?} fusion={fusion:?} error={} split={} {sql}",
                    status.is_some(),
                    *split && chunk.is_some()
                );
                let mut file_catalog = LocalFileCatalog::new();
                for table in ["t", "tp"] {
                    file_catalog
                        .insert_file(table, directory.join(format!("{table}.parquet")))
                        .unwrap();
                }
                let outcome = execute_local_file_query_with_options(
                    &LocalFileQueryRequest {
                        sql: sql.clone(),
                        sql_path: directory.join("query.sql"),
                        file_catalog,
                    },
                    &bootstrap,
                    &[],
                    SelectOptions {
                        fusion,
                        ..SelectOptions::default()
                    },
                    &UniqueKeys::new(),
                    0,
                    None,
                );
                if let Some(status) = status {
                    let error = outcome.expect_err(sql);
                    eprintln!("demand-error {sql}: {error:?}");
                    let failure = error.stage_failure().unwrap();
                    assert_eq!(failure.stage(), FileQueryStage::Execution, "{sql}: {error}");
                    assert_eq!(failure.layer(), RejectionLayer::Native);
                    assert_eq!(failure.native_status(), Some(*status));
                    assert_eq!(failure.refusal_class(), None);
                    assert_eq!(failure.sql_code(), None);
                    assert_eq!(
                        failure.sqlstate(),
                        Some(if *status == CUGEO_GEOMETRY_CUDF_CARDINALITY_VIOLATION {
                            "21000"
                        } else {
                            "22012"
                        })
                    );
                } else {
                    let result = outcome.unwrap_or_else(|e| panic!("{sql}: {e}"));
                    let schema: Vec<_> = result
                        .columns()
                        .iter()
                        .map(|c| (c.field().name.clone(), c.field().value_type.clone()))
                        .collect();
                    let wanted = expected_schema(expected);
                    assert_eq!(schema, wanted, "{sql}");
                    let mut tsv = Vec::new();
                    write_tsv(&result, &mut tsv).unwrap();
                    let tsv = String::from_utf8(tsv).unwrap();
                    eprintln!("demand-result {sql}: {schema:?}\n{tsv}");
                    assert_eq!(rows(&tsv), rows(expected), "{sql}");
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    let mut session = QuerySession::new(bootstrap, 0, SessionMemory::default()).unwrap();
    let mut files = LocalFileCatalog::new();
    files.insert_file("t", directory.join("t.parquet")).unwrap();
    for (sql, expected, status, _) in stream_cases
        .iter()
        .filter(|(sql, ..)| sql.starts_with("WITH j AS"))
    {
        eprintln!(
            "demand-run result_stream=true error={} split=false {sql}",
            status.is_some()
        );
        let outcome = session.execute_chunked(sql, &files, ResultGeometryEncoding::Auto, 1);
        if let Some(status) = status {
            let error = outcome.unwrap_err();
            eprintln!("demand-error {sql}: {error:?}");
            assert_eq!(
                error.stage_failure().unwrap().native_status(),
                Some(*status)
            );
            continue;
        }
        let mut chunks = outcome.unwrap();
        assert!(chunks.streamed(), "{sql}");
        let schema: Vec<_> = chunks
            .fields()
            .iter()
            .map(|f| (f.name.clone(), f.value_type.clone()))
            .collect();
        let wanted = expected_schema(expected);
        assert_eq!(schema, wanted, "{sql}");
        let mut delivered = String::new();
        let mut count = 0;
        while let Some(mut chunk) = chunks.read_chunk().unwrap() {
            let mut tsv = Vec::new();
            write_tsv(&chunk.export_host().unwrap(), &mut tsv).unwrap();
            let tsv = std::str::from_utf8(&tsv).unwrap();
            delivered.push_str(if count == 0 {
                tsv
            } else {
                tsv.split_once('\n').unwrap().1
            });
            count += 1;
        }
        assert_eq!(rows(&delivered), rows(expected), "{sql}");
        // result-streams.md: a row exceeding the byte limit is its own batch.
        assert_eq!(count, expected.lines().count().saturating_sub(1).max(1));
        eprintln!("demand-stream-result {schema:?}\n{delivered}batches={count}");
    }
    fs::remove_dir_all(directory).unwrap();
}
