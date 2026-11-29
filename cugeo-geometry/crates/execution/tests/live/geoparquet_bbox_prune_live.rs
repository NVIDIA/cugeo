// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! GeoParquet covering twins through the public local-file path.
//!
//! Declared ISO WKB assures SRID 0 for one-argument Binary decode. The
//! covering twin skips far row groups and returns the stored Q1 oracle;
//! the uncovered twin reads complete. Malformed or contradicting EWKB in
//! excluded row groups is not decoded, and demanded records still fail.

use crate::spatialbench_q1_result as q1_result;

use crate::failure_codes;

use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    grouped_request::GroupedHostResult,
    query_cli::{
        execute_local_file_query_with_expected_rows, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use failure_codes::{codes, Codes};
use std::{fs, path::PathBuf, process::Command};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q1-local-files/q1-expected.json");
const ROWS: u64 = 180;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/geoparquet-bbox-prune")
        .join(name)
}

fn q1(name: &str) -> Result<GroupedHostResult, LocalFileQueryError> {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file("trip", fixture(name)).unwrap();
    execute_local_file_query_with_expected_rows(
        &LocalFileQueryRequest {
            sql: fs::read_to_string(q1_sql()).unwrap(),
            sql_path: q1_sql(),
            file_catalog,
        },
        &bootstrap,
        &[("trip", ROWS)],
    )
}

fn q1_sql() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q1-local-files/q1.sql")
}

/// Scan reduction permitted by docs/implementation/scan-pruning-demand.md.
fn assert_trip_read(stderr: &str, pruned: bool) {
    let events = stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| event["stage"] == "parquet_read" && event["input"] == "trip")
        .collect::<Vec<_>>();
    let [event] = events.as_slice() else {
        panic!("expected one trip parquet_read event:\n{stderr}");
    };
    if pruned {
        assert_ne!(event["row_groups_pruned"].as_u64().unwrap(), 0, "{event}");
        assert!(event["rows"].as_u64().unwrap() < ROWS, "{event}");
    } else {
        assert!(event.get("filtered").is_none(), "{event}");
        assert_eq!(event["rows"], ROWS, "{event}");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn q1_declared_encoding_prunes_only_the_covered_twin_with_the_pinned_rows() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    for name in ["trip-covered.parquet", "trip-uncovered.parquet"] {
        let result = q1(name).unwrap_or_else(|error| panic!("{name}: Q1 must execute: {error}"));
        let rows = q1_result::assert_small_rows_within_band(
            &result,
            &expected,
            &q1_result::CANONICAL_FIELDS,
        );
        assert_eq!(rows.len(), 100, "{name}");

        let mapping = format!("trip={}", fixture(name).display());
        let output = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
            .args(["--sql", q1_sql().to_str().unwrap(), "--table", &mapping])
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .output()
            .expect("launch cugeo-geometry-query");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{name}: cugeo-geometry-query failed: {stderr}"
        );
        assert_trip_read(&stderr, name == "trip-covered.parquet");
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn malformed_wkb_is_silent_when_pruned_and_raises_when_demanded() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let result = q1("trip-corrupt-covered.parquet").unwrap();
    q1_result::assert_small_rows_within_band(&result, &expected, &q1_result::CANONICAL_FIELDS);
    let name = "trip-corrupt-uncovered.parquet";
    let error = q1(name).expect_err("demanded malformed WKB must fail decode");
    assert_eq!(
        codes(&error),
        Some(Codes {
            stage: FileQueryStage::InputLoad,
            layer: RejectionLayer::Native,
            native_status: Some("CUGEO_GEOMETRY_CUDF_INVALID_WKB"),
            refusal_class: None,
        }),
        "{name}: {error}"
    );
    assert_eq!(
        error.stage_failure().and_then(|failure| failure.sqlstate()),
        Some("XX000"),
        "{name}: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("invalid WKB record: truncated record"),
        "{name}: {error}"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn declared_crs_and_encoding_control_pruning_and_demanded_srid_errors() {
    let directory = std::env::temp_dir().join(format!("sx-encoding-prune-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let generated = Command::new("uv")
        .args(["run", "--locked", "--only-group", "benchmark", "python", "-c", r#"
import json, pathlib, struct, sys
import pyarrow as pa
import pyarrow.parquet as pq
source, output = map(pathlib.Path, sys.argv[1:])
table = pq.read_table(source)
geo = json.loads(table.schema.metadata[b'geo'])
column = geo['columns']['t_pickuploc']
column['crs'] = {'id': {'authority': 'EPSG', 'code': 4326}}
for name in ('declared', 'unknown', 'contradicting-covered', 'contradicting-uncovered'):
    value = table
    metadata = json.loads(json.dumps(geo))
    if name.startswith('contradicting'):
        rows = value['t_pickuploc'].to_pylist()
        order = '<' if rows[-1][0] == 1 else '>'
        kind, = struct.unpack(order + 'I', rows[-1][1:5])
        rows[-1] = rows[-1][:1] + struct.pack(order + 'Ii', kind | 0x20000000, 4326) + rows[-1][5:]
        index = value.schema.get_field_index('t_pickuploc')
        value = value.set_column(index, value.schema.field(index), pa.array(rows, pa.binary()))
    if name.endswith('uncovered'):
        del metadata['columns']['t_pickuploc']['covering']
    value = value.replace_schema_metadata(None if name == 'unknown' else {'geo': json.dumps(metadata)})
    pq.write_table(value, output / (name + '.parquet'), row_group_size=17, write_statistics=True)
"#])
        .arg(fixture("trip-covered.parquet"))
        .arg(&directory)
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .output().unwrap();
    assert!(
        generated.status.success(),
        "{}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    for (name, pruned) in [
        ("declared", true),
        ("unknown", false),
        ("contradicting-covered", true),
    ] {
        let path = directory.join(format!("{name}.parquet"));
        let result = q1(path.to_str().unwrap()).unwrap();
        q1_result::assert_small_rows_within_band(&result, &expected, &q1_result::CANONICAL_FIELDS);
        let output = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
            .args([
                "--sql",
                q1_sql().to_str().unwrap(),
                "--table",
                &format!("trip={}", path.display()),
            ])
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_trip_read(&String::from_utf8_lossy(&output.stderr), pruned);
    }
    let error = q1(directory
        .join("contradicting-uncovered.parquet")
        .to_str()
        .unwrap())
    .unwrap_err();
    assert_eq!(
        codes(&error),
        Some(Codes {
            stage: FileQueryStage::InputLoad,
            layer: RejectionLayer::Native,
            native_status: Some("CUGEO_GEOMETRY_CUDF_DATA_CONTRACT"),
            refusal_class: None,
        }),
        "{error}"
    );
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", directory.join("contradicting-covered.parquet"))
        .unwrap();
    let demanded = cugeo_geometry_execution::query_cli::execute_local_file_query(
        &LocalFileQueryRequest {
            sql: "SELECT ST_XMin(ST_GeomFromWKB(t_pickuploc)) FROM trip".into(),
            sql_path: q1_sql(),
            file_catalog,
        },
        &bootstrap,
    )
    .unwrap_err();
    assert_eq!(codes(&demanded), codes(&error), "{demanded}");

    // SRID changes preserve emptiness; the stored emptiness corpus checks
    // the header path independently across geometry families and axes.
    let mut expected = None;
    for name in ["declared", "contradicting-covered"] {
        let mut file_catalog = LocalFileCatalog::new();
        file_catalog
            .insert_file("trip", directory.join(format!("{name}.parquet")))
            .unwrap();
        let result = cugeo_geometry_execution::query_cli::execute_local_file_query(
            &LocalFileQueryRequest {
                sql: "SELECT t_tripkey, ST_IsEmpty(ST_GeomFromWKB(t_pickuploc)) AS e FROM trip"
                    .into(),
                sql_path: q1_sql(),
                file_catalog,
            },
            &bootstrap,
        )
        .unwrap();
        let mut output = Vec::new();
        cugeo_geometry_execution::query_cli::write_tsv(&result, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        let mut rows: Vec<_> = output.lines().map(str::to_owned).collect();
        rows.sort_unstable();
        if let Some(expected) = &expected {
            assert_eq!(&rows, expected, "{name}");
        } else {
            expected = Some(rows);
        }
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn scan_pruning_preserves_captured_rows_and_demanded_errors() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scan-pruning-demand");
    let checked = Command::new("uv")
        .args(["run", "--locked", "--only-group", "benchmark", "python"])
        .arg("tools/oracle_manifest.py")
        .arg("verify")
        .arg("crates/execution/tests/fixtures/scan-pruning-demand/manifest.json")
        .current_dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "fixture check: {}\n{}",
        String::from_utf8_lossy(&checked.stdout),
        String::from_utf8_lossy(&checked.stderr)
    );
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("manifest.json")).unwrap()).unwrap();
    let cases = manifest["cases"].as_array().expect("fixture cases");
    assert!(!cases.is_empty(), "no captured comparisons");
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    eprintln!(
        "scan-demand evidence: {}",
        serde_json::json!({
            "cases": cases.len(),
            "library": bootstrap.library,
            "native_build_identity": cugeo_geometry_execution::query_cli::native_build_identity(&bootstrap).unwrap(),
        })
    );
    let mut checked_rows = 0;
    let mut checked_errors = 0;
    for chunk_rows in [None, Some("1")] {
        if let Some(rows) = chunk_rows {
            std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", rows);
        } else {
            std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
        }
        for case in cases {
            for covering in ["covered", "uncovered"] {
                let name = case["name"].as_str().unwrap();
                let state = case["state"].as_str().unwrap();
                let label = format!("{name}, {covering}, chunk rows {chunk_rows:?}");
                let mut file_catalog = LocalFileCatalog::new();
                file_catalog
                    .insert_file(
                        "scan_demand",
                        root.join(format!("{state}-{covering}.parquet")),
                    )
                    .unwrap();
                let result = cugeo_geometry_execution::query_cli::execute_local_file_query(
                    &LocalFileQueryRequest {
                        sql: case["sql"].as_str().unwrap().to_owned(),
                        sql_path: root.join("manifest.json"),
                        file_catalog,
                    },
                    &bootstrap,
                );
                let expected = &case["expected"];
                match expected["kind"].as_str().unwrap() {
                    "error" => {
                        let error = result.expect_err(&label);
                        let oracle = crate::postgres_errors::ErrorCase::parse(&serde_json::json!({
                            "postgresql": expected,
                            "code": "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO",
                            "sqlstate": "22012",
                        }));
                        assert!(oracle.check(&label, &error));
                        checked_errors += 1;
                    }
                    "rows" => {
                        let result = result.unwrap_or_else(|error| panic!("{label}: {error}"));
                        let mut output = Vec::new();
                        cugeo_geometry_execution::query_cli::write_tsv(&result, &mut output)
                            .unwrap();
                        let output = String::from_utf8(output).unwrap();
                        let mut lines = output.lines();
                        let columns: Vec<String> =
                            serde_json::from_value(expected["columns"].clone()).unwrap();
                        assert_eq!(lines.next(), Some(columns.join("\t").as_str()), "{label}");
                        let mut actual: Vec<_> = lines.map(str::to_owned).collect();
                        let rows: Vec<Vec<i64>> =
                            serde_json::from_value(expected["rows"].clone()).unwrap();
                        let mut expected: Vec<_> = rows
                            .iter()
                            .map(|row| {
                                row.iter()
                                    .map(ToString::to_string)
                                    .collect::<Vec<_>>()
                                    .join("\t")
                            })
                            .collect();
                        actual.sort();
                        expected.sort();
                        assert_eq!(actual, expected, "{label}");
                        checked_rows += 1;
                    }
                    other => panic!("unrecognized captured outcome: {other}"),
                }
            }
        }
    }
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
    assert!(
        checked_rows > 0 && checked_errors > 0,
        "rows and errors must both be compared"
    );
    eprintln!("scan-demand comparisons: {checked_rows} full-row results, {checked_errors} errors");
}
