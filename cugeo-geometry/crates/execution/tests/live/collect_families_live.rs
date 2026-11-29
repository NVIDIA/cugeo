// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Local-file collection consumers against sealed family/dimension captures.
//! Counts, NULL, EMPTY, types and copied member text are exact; collection
//! order is free and hull area uses 1e-9 relative agreement.

use std::{fs, path::PathBuf, process::Command};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/stage_oracle/collect/families")
}

fn member_text(text: &str) -> Vec<&str> {
    let body = text
        .strip_prefix("GEOMETRYCOLLECTION(")
        .unwrap()
        .strip_suffix(')')
        .unwrap();
    let mut members = Vec::new();
    let mut depth = 0;
    let mut start = 0;
    for (index, byte) in body.bytes().enumerate() {
        match byte {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => {
                members.push(body[start..index].trim());
                start = index + 1;
            }
            _ => {}
        }
    }
    assert_eq!(depth, 0);
    members.push(body[start..].trim());
    members.sort();
    members
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn collected_families_and_dimensions_match_stored_postgis() {
    run(root());
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn collected_demand_matches_stored_postgis() {
    run(root().parent().unwrap().join("demand"));
}

fn run(root: PathBuf) {
    let cases: Vec<serde_json::Value> =
        serde_json::from_slice(&fs::read(root.join("cases.json")).unwrap()).unwrap();
    assert!(!cases.is_empty());
    let scratch = std::env::temp_dir().join(format!(
        "cugeo-collect-{}-{}",
        root.file_name().unwrap().to_str().unwrap(),
        std::process::id()
    ));
    fs::create_dir(&scratch).unwrap();
    let mut checked = 0;
    for generic in [false, true] {
        for chunked in [false, true] {
            for case in &cases {
                let name = case["name"].as_str().unwrap();
                let sql = scratch.join("query.sql");
                fs::write(&sql, case["sql"].as_str().unwrap()).unwrap();
                let source = root.join(case["source"].as_str().unwrap());
                let mut command = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
                command
                    .arg("--sql")
                    .arg(&sql)
                    .arg("--table")
                    .arg(format!("points={}", source.display()))
                    .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1");
                if generic {
                    command.arg("--force-generic");
                }
                if chunked {
                    command.env("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "2");
                } else {
                    command.env_remove("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
                }
                let result = command.output().unwrap();
                let stderr = String::from_utf8(result.stderr).unwrap();
                if case["expect_replay"] == true {
                    assert!(
                        stderr
                            .lines()
                            .any(|line| serde_json::from_str::<serde_json::Value>(line)
                                .is_ok_and(|event| event["stage"] == "select"
                                    && event["purpose"] == "refuted_observation")),
                        "{name}: no checked-observation replay: {stderr}"
                    );
                }
                let expected = case["rows"].as_array().unwrap();
                eprintln!("collect-family {name} generic={generic} chunked={chunked}");
                if case["sqlstate"] != "00000" {
                    assert!(!result.status.success(), "{name}: expected a SQL error");
                    let errors: Vec<serde_json::Value> = stderr
                        .lines()
                        .filter_map(|line| serde_json::from_str(line).ok())
                        .filter(|event: &serde_json::Value| event.get("query_error").is_some())
                        .collect();
                    assert_eq!(errors.len(), 1, "{name}: {stderr}");
                    assert_eq!(errors[0]["native_status"], 40, "{name}: {stderr}");
                    assert_eq!(errors[0]["sqlstate"], case["sqlstate"], "{name}: {stderr}");
                    assert!(errors[0]["refusal_class"].is_null());
                    assert!(result.stdout.is_empty());
                    checked += 1;
                    continue;
                }
                assert!(
                    result.status.success(),
                    "{name} generic={generic} chunked={chunked}: {stderr}"
                );
                assert!(
                    stderr.lines().any(|line| {
                        serde_json::from_str::<serde_json::Value>(line)
                            .is_ok_and(|event| event["operator"] == "stage_program")
                    }),
                    "{name}: no GPU stage program: {stderr}"
                );
                let stdout = String::from_utf8(result.stdout).unwrap();
                let mut lines = stdout.lines();
                let kinds = case["kinds"].as_str().unwrap().as_bytes();
                assert_eq!(
                    lines.next().unwrap().split('\t').count(),
                    kinds.len(),
                    "{name}"
                );
                let rows: Vec<_> = lines
                    .map(|line| line.split('\t').collect::<Vec<_>>())
                    .collect();
                assert_eq!(rows.len(), expected.len(), "{name}: {stdout}");
                for (row, wanted) in rows.iter().zip(expected) {
                    let wanted = wanted.as_array().unwrap();
                    assert_eq!(row.len(), kinds.len());
                    for ((actual, wanted), kind) in row.iter().zip(wanted).zip(kinds) {
                        if wanted.is_null() {
                            assert_eq!(*actual, "\\N", "{name}");
                        } else if *kind == b'c' {
                            assert_eq!(
                                member_text(actual),
                                member_text(wanted.as_str().unwrap()),
                                "{name}"
                            );
                        } else if *kind == b'a' {
                            let expected = wanted.as_str().unwrap().parse::<f64>().unwrap();
                            let actual = actual.parse::<f64>().unwrap();
                            assert!(
                                (actual - expected).abs() <= 1e-9 * expected.abs().max(1.),
                                "{name}: {actual} != {expected}"
                            );
                        } else {
                            assert_eq!(*actual, wanted.as_str().unwrap(), "{name}");
                        }
                    }
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, cases.len() * 4);
    fs::remove_dir_all(scratch).unwrap();
}
