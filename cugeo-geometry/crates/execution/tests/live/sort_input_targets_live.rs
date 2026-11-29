#![cfg(feature = "cudf-request")]
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sort-input target demand against a three-row arithmetic/input model of
//! `contracts/limit.md`, without a reference service: under ORDER BY ...
//! LIMIT, an item no sort key reads raises only on a row the LIMIT keeps; a
//! sort key, and every relation below the sort, raises as without a LIMIT.
//! PostgreSQL 18.6 evaluates a cheap such item on every row below its Sort
//! and raises where cuGeo returns the kept rows. Each such case records
//! PostgreSQL's error beside its rows, a reference divergence.
use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use cugeo_geometry_plan::ValueType;
use std::{fs, path::PathBuf, process::Command};

const TEST: &str = "sort_input_targets_live::sort_input_targets_follow_arithmetic_model";
const CHILD: &str = "SPATIAL_EXECUTION_SORT_INPUT_CHILD";
const CHUNKS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn sort_input_targets_follow_arithmetic_model() {
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--exact", "--ignored", "--nocapture"])
            .env(CHILD, "1")
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .env_remove(CHUNKS)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!("{stderr}");
        assert!(output.status.success(), "{stderr}");
        let mut chunked = false;
        let mut profiles = 0;
        let mut small = false;
        for line in stderr.lines() {
            if line.starts_with("sort-input run ") {
                small = line.contains("small=true");
            }
            if line.contains("\"operator\":\"stage_program\"") {
                let value: serde_json::Value = serde_json::from_str(line).unwrap();
                let chunks = value["input_chunks"].as_u64().unwrap();
                eprintln!("small={small} input_chunks={chunks}");
                profiles += 1;
                if small {
                    chunked |= chunks > 1;
                } else {
                    assert_eq!(chunks, 1);
                }
            }
        }
        assert!(
            profiles > 0 && chunked,
            "missing whole/small execution evidence"
        );
        return;
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let directory = root.join(format!("build/sort-input-{}", std::process::id()));
    assert!(Command::new("uv")
        .args(["run", "--no-sync", "--project"])
        .arg(&root)
        .arg("python")
        .arg(root.join("crates/execution/tests/support/sort_input_rows.py"))
        .arg(&directory)
        .status()
        .unwrap()
        .success());
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let identity = cugeo_geometry_execution::query_cli::native_build_identity(&bootstrap).unwrap();
    eprintln!(
        "native identity: {}",
        serde_json::to_string(&identity).unwrap()
    );
    let expensive = format!("f8/g8{}", " + 0.0".repeat(11));
    let deferred =
        format!("SELECT f8 / f8 AS cheap, {expensive} AS deferred FROM t ORDER BY name LIMIT 1");
    // The bad input is (1,1,0,'b'), (1,1,2,'a'), (2,3,1,'c'): f8/g8 divides
    // by zero on 'b' only. The good input replaces divisors by (1,2,NULL):
    // a=.5, b=1, c=NULL. A case's last field is PostgreSQL 18.6's outcome where
    // it differs: it evaluates the cheap f8/g8 on 'b' below its Sort, which
    // LIMIT 1 then drops in favor of 'a'.
    const PG_DIVIDES_BY_ZERO: Option<&str> = Some("ERROR: division by zero (22012)");
    let cases = [
        (
            "bad",
            "SELECT s.f8/s.g8 AS r FROM (SELECT f8,g8,label FROM points ORDER BY label LIMIT 1) s",
            Some("r\n0.5\n"),
            None,
        ),
        (
            "bad",
            "SELECT i8, f8/g8 AS r FROM t ORDER BY name LIMIT 1",
            Some("i8\tr\n1\t0.5\n"),
            PG_DIVIDES_BY_ZERO,
        ),
        (
            "bad",
            "SELECT r FROM (SELECT f8/g8 AS r, i8 FROM t ORDER BY name LIMIT 1) s",
            Some("r\n0.5\n"),
            PG_DIVIDES_BY_ZERO,
        ),
        (
            "bad",
            "SELECT i8 FROM (SELECT f8/g8 AS unused, i8 FROM t ORDER BY name LIMIT 1) s",
            Some("i8\n1\n"),
            None,
        ),
        (
            "bad",
            "SELECT i8, f8/g8 AS r FROM t ORDER BY name DESC LIMIT 2",
            None,
            None,
        ),
        ("bad", "SELECT i8 FROM t ORDER BY f8/g8 LIMIT 1", None, None),
        ("bad", "SELECT i8, f8/g8 AS r FROM t", None, None),
        (
            "good",
            "SELECT i8, f8/g8 AS r FROM t ORDER BY name LIMIT 1",
            Some("i8\tr\n1\t0.5\n"),
            None,
        ),
        (
            "good",
            "SELECT i8, f8/g8 AS r, name, payload FROM t ORDER BY g8 NULLS FIRST, name LIMIT 3",
            Some("i8\tr\tname\tpayload\n2\t\\N\tc\t\\\\x78\n1\t1\tb\t\\\\x78\n1\t0.5\ta\t\\N\n"),
            None,
        ),
        (
            "bad",
            deferred.as_str(),
            Some("cheap\tdeferred\n1\t0.5\n"),
            None,
        ),
        (
            "bad",
            "SELECT i8, f8/g8 AS r FROM t WHERE g8 <> 0.0 ORDER BY name LIMIT 1",
            Some("i8\tr\n1\t0.5\n"),
            None,
        ),
        (
            "good",
            "SELECT i8, count(*) AS n FROM t GROUP BY i8 ORDER BY n DESC LIMIT 1",
            Some("i8\tn\n1\t2\n"),
            None,
        ),
    ];
    for small in [false, true] {
        if small {
            std::env::set_var(CHUNKS, "1");
        } else {
            std::env::remove_var(CHUNKS);
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for (source, sql, expected, postgresql) in &cases {
                eprintln!("sort-input run small={small} fusion={fusion:?} {source}: {sql}");
                if let Some(postgresql) = postgresql {
                    eprintln!("reference divergence: PostgreSQL 18.6 returns {postgresql}");
                }
                let mut file_catalog = LocalFileCatalog::new();
                for table in ["t", "points"] {
                    file_catalog
                        .insert_file(table, directory.join(format!("{source}.parquet")))
                        .unwrap();
                }
                let request = LocalFileQueryRequest {
                    sql: (*sql).into(),
                    sql_path: directory.join("model.sql"),
                    file_catalog,
                };
                let actual = execute_local_file_query_with_options(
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
                );
                if let Some(text) = expected {
                    let types: Vec<_> = text
                        .lines()
                        .next()
                        .unwrap()
                        .split('\t')
                        .map(|name| match name {
                            "i8" => ValueType::int64(true),
                            "n" => ValueType::int64(false),
                            "name" => ValueType::text(true),
                            "payload" => ValueType::binary(true),
                            "r" | "cheap" | "deferred" => ValueType::float64(true),
                            _ => panic!("unknown model field {name}"),
                        })
                        .collect();
                    let result = actual.unwrap_or_else(|error| panic!("{sql}: {error}"));
                    assert!(
                        result
                            .columns()
                            .iter()
                            .map(|c| c.field().value_type.clone())
                            .eq(types),
                        "{sql}: result types"
                    );
                    let mut output = Vec::new();
                    write_tsv(&result, &mut output).unwrap();
                    assert_eq!(String::from_utf8(output).unwrap(), *text, "{sql}");
                } else {
                    let error = actual.expect_err(sql);
                    let failure = error.stage_failure().unwrap();
                    assert_eq!(failure.stage(), FileQueryStage::Execution);
                    assert_eq!(failure.layer(), RejectionLayer::Native);
                    assert_eq!(
                        failure.native_status(),
                        Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO)
                    );
                    assert_eq!(failure.refusal_class(), None);
                    assert_eq!(error.sqlstate(), Some("22012"));
                    eprintln!("typed division error: {error}");
                }
            }
        }
    }
    std::env::remove_var(CHUNKS);
    fs::remove_dir_all(directory).unwrap();
}
