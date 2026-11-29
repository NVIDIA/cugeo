// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    data::HostColumnValues,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fmt::Write as _, fs, path::PathBuf, process::Command};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/make-line")
}

fn child(file: &str) {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&fs::read_to_string(root().join(file)).unwrap()).unwrap();
    assert!(!cases.is_empty());
    let mut checked = 0;
    for chunk in [None, Some("3")] {
        match chunk {
            Some(rows) => std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", rows),
            None => std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS"),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for case in &cases {
                let label = format!("{} {chunk:?} {fusion:?}", case["name"]);
                let mut catalog = LocalFileCatalog::new();
                catalog
                    .insert_file("pairs", root().join("pairs.parquet"))
                    .unwrap();
                let request = LocalFileQueryRequest {
                    sql: case["sql"].as_str().unwrap().into(),
                    sql_path: root().join(file),
                    file_catalog: catalog,
                };
                let result = execute_local_file_query_with_options(
                    &request,
                    &bootstrap,
                    &[],
                    SelectOptions::stage_route(fusion),
                    &UniqueKeys::new(),
                    0,
                    None,
                );
                if case["sqlstate"] != "00000" {
                    let error = result.expect_err(&label);
                    let failure = error.stage_failure().unwrap();
                    assert_eq!(
                        failure.native_status(),
                        Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_MIXED_SRID),
                        "{label}: {error}"
                    );
                    assert!(
                        error
                            .to_string()
                            .contains(case["message"].as_str().unwrap()),
                        "{label}: {error}"
                    );
                    checked += 1;
                    continue;
                }
                let result = result.unwrap_or_else(|error| panic!("{label}: {error}"));
                let expected = case["rows"].as_array().unwrap();
                assert_eq!(result.row_count() as usize, expected.len(), "{label}");
                assert_eq!(
                    result.columns().len(),
                    case["columns"].as_array().unwrap().len(),
                    "{label}"
                );
                for (row, expected) in expected.iter().enumerate() {
                    for (col, column) in result.columns().iter().enumerate() {
                        let null = column.validity().is_some_and(|v| v[row] == 0);
                        assert_eq!(null, expected[col].is_null(), "{label} ({row},{col}) NULL");
                        if null {
                            checked += 1;
                            continue;
                        }
                        let wanted = expected[col].as_str().unwrap();
                        let actual = match column.values() {
                            HostColumnValues::Boolean(v) => {
                                if v[row] != 0 { "t" } else { "f" }.into()
                            }
                            HostColumnValues::Int32(v) => v[row].to_string(),
                            HostColumnValues::Int64(v) => v[row].to_string(),
                            HostColumnValues::Float64(v) => {
                                let expected: f64 = wanted.parse().unwrap();
                                let actual = v[row];
                                assert!(
                                    actual == expected
                                        || (actual.is_nan() && expected.is_nan())
                                        || (actual - expected).abs()
                                            <= 1e-12 * expected.abs().max(1.0),
                                    "{label} ({row},{col}): {actual} != {expected}"
                                );
                                checked += 1;
                                continue;
                            }
                            HostColumnValues::Text(v) => v[row].clone(),
                            HostColumnValues::Binary(v) => {
                                v[row].iter().fold(String::new(), |mut s, b| {
                                    write!(s, "{b:02x}").unwrap();
                                    s
                                })
                            }
                        };
                        assert_eq!(actual, wanted, "{label} ({row},{col})");
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked != 0, "no stored oracle cells checked");
    eprintln!("MakeLine: {checked} stored cells/errors checked");
}

fn run_cases(test: &str, file: &str) {
    const CHILD: &str = "CUGEO_MAKE_LINE_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        child(file);
        return;
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--ignored", "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    eprint!("{}", String::from_utf8_lossy(&output.stderr));
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn make_line_stage_values_match_stored_postgis() {
    run_cases(
        "make_line_live::make_line_stage_values_match_stored_postgis",
        "cases.json",
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn singleton_polygon_relations_match_stored_postgis() {
    run_cases(
        "make_line_live::singleton_polygon_relations_match_stored_postgis",
        "polygon-cases.json",
    );
}
