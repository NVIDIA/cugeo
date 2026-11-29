// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! General collected geometry through local-file SQL against sealed PostGIS
//! outcomes. Collection member order is free; occurrences, copied coordinates,
//! types, NULL and EMPTY are exact. Constructed hull/centroid coordinates use
//! the shared geometry vertex allowance; areas use 1e-9 relative agreement.

use crate::overlay_cells::same_cell;
use cugeo_geometry_execution::{
    data::HostColumnValues,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{fmt::Write as _, fs, path::PathBuf, process::Command};

const CHILD: &str = "CUGEO_COLLECT_CONSUMERS_CHILD";
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const TEST: &str = "collect_geometry_live::grouped_and_keyless_collection_consumers_match_postgis";
const RUN: &str = "collect-run ";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/stage_oracle/collect")
}

fn multipoint(hex: &str) -> Vec<Vec<u8>> {
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    assert_eq!(&bytes[..5], &[1, 4, 0, 0, 0]);
    let count = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), 9 + 21 * count);
    let mut members: Vec<_> = bytes[9..].chunks_exact(21).map(<[u8]>::to_vec).collect();
    for member in &members {
        assert_eq!(&member[..5], &[1, 1, 0, 0, 0]);
    }
    members.sort();
    members
}

fn multipoint_text(text: &str) -> Vec<String> {
    let body = text
        .strip_prefix("MULTIPOINT(")
        .unwrap()
        .strip_suffix(')')
        .unwrap();
    let mut members: Vec<_> = body
        .split(',')
        .map(|s| {
            s.trim()
                .trim_start_matches('(')
                .trim_end_matches(')')
                .to_owned()
        })
        .collect();
    members.sort();
    members
}

fn execute(leg: &str) {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&fs::read_to_string(root().join("cases.json")).unwrap()).unwrap();
    assert_eq!(cases.len(), 28);
    let mut checked = 0;
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            eprintln!("{RUN}{name} {fusion:?} {leg}");
            let mut catalog = LocalFileCatalog::new();
            if leg == "csv" {
                catalog
                    .insert_csv(
                        "points",
                        root().join("points.csv"),
                        CsvSourceOptions::new(
                            CsvGeometry::HexWkb {
                                column: "wkb".into(),
                            },
                            0,
                        ),
                    )
                    .unwrap();
            } else {
                catalog
                    .insert_file("points", root().join("points.parquet"))
                    .unwrap();
            }
            let request = LocalFileQueryRequest {
                sql: case["sql"].as_str().unwrap().into(),
                sql_path: root().join("cases.json"),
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
            )
            .unwrap_or_else(|error| panic!("{name} {fusion:?}: {error}"));
            let expected = case["rows"].as_array().unwrap();
            let kinds = case["kinds"].as_str().unwrap().as_bytes();
            assert_eq!(
                result.row_count() as usize,
                expected.len(),
                "{name} {fusion:?}"
            );
            assert_eq!(result.columns().len(), kinds.len(), "{name} {fusion:?}");
            for (row, wanted) in expected.iter().enumerate() {
                for (col, (&kind, column)) in kinds.iter().zip(result.columns()).enumerate() {
                    let null = column.validity().is_some_and(|v| v[row] == 0);
                    assert_eq!(
                        null,
                        wanted[col].is_null(),
                        "{name} {fusion:?} ({row},{col}) NULL"
                    );
                    if null {
                        continue;
                    }
                    let actual = match column.values() {
                        HostColumnValues::Text(v) => v[row].clone(),
                        HostColumnValues::Binary(v) => {
                            v[row].iter().fold(String::new(), |mut s, b| {
                                write!(s, "{b:02x}").unwrap();
                                s
                            })
                        }
                        HostColumnValues::Float64(v) => v[row].to_string(),
                        other => panic!("{name}: unexpected {other:?}"),
                    };
                    let wanted = wanted[col].as_str().unwrap();
                    let same = if name.contains("collect") && kind == b'g' {
                        multipoint(&actual) == multipoint(wanted)
                    } else if kind == b'e' {
                        actual == wanted
                    } else if kind == b't' {
                        multipoint_text(&actual) == multipoint_text(wanted)
                    } else {
                        same_cell(&actual, wanted, kind)
                    };
                    assert!(
                        same,
                        "{name} {fusion:?} ({row},{col}): {actual} != {wanted}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(
        checked > 100,
        "must compare non-NULL cells from both routes"
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn grouped_and_keyless_collection_consumers_match_postgis() {
    if std::env::var_os(CHILD).is_some() {
        for leg in ["csv", "parquet", "parquet-chunked"] {
            if leg == "parquet-chunked" {
                std::env::set_var(CHUNK_ROWS, "3");
            } else {
                std::env::remove_var(CHUNK_ROWS);
            }
            execute(leg);
        }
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
        if let Some(label) = line.strip_prefix(RUN) {
            seen.push((label.into(), Vec::new()));
        } else if line.contains("\"operator\":\"stage_program\"") {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            seen.last_mut()
                .expect("profile before run")
                .1
                .push(value["input_chunks"].as_u64().unwrap());
        }
    }
    assert_eq!(seen.len(), 28 * 2 * 3);
    for (label, chunks) in seen {
        assert!(!chunks.is_empty(), "{label}: no stage program");
        if label.starts_with("grouped_") && label.ends_with("parquet-chunked") {
            assert!(chunks.iter().any(|&n| n > 1), "{label}: {chunks:?}");
        }
        eprintln!("{label}: input_chunks={chunks:?}");
    }
}
