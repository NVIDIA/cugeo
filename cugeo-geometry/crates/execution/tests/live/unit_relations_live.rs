// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{
        execute_local_file_query_configured, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use cugeo_geometry_sql::{CompileOutcome, SqlLimits};
use serde_json::{json, Value};
use std::{fs, path::PathBuf, process::Command};

const CHILD: &str = "SPATIAL_EXECUTION_UNIT_CHILD";
const TEST: &str = "unit_relations_live::unit_relations_match_postgres";
const CHUNKS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

fn cell(value: &str, column: &Value, reference: bool) -> String {
    match column["sql_type"]["name"].as_str().unwrap() {
        "float8" => value.parse::<f64>().unwrap().to_bits().to_string(),
        "bool" if reference => match value {
            "t" => "true".into(),
            "f" => "false".into(),
            _ => panic!("invalid Boolean"),
        },
        "interval" if reference => {
            crate::postgres_datetime::interval_microseconds(value).to_string()
        }
        _ if reference => escape(value),
        _ => value.into(),
    }
}

fn assert_rows(case: &Value, text: &str) {
    let columns = case["columns"].as_array().unwrap();
    let mut lines = text.lines();
    let header = columns
        .iter()
        .map(|c| escape(c["name"].as_str().unwrap()))
        .collect::<Vec<_>>()
        .join("\t");
    assert_eq!(lines.next(), Some(header.as_str()), "{}", case["name"]);
    let mut actual = lines
        .map(|line| {
            let cells = line.split('\t').collect::<Vec<_>>();
            assert_eq!(cells.len(), columns.len());
            cells
                .into_iter()
                .zip(columns)
                .map(|(v, c)| {
                    if v == "\\N" {
                        None
                    } else {
                        Some(cell(v, c, false))
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut expected = case["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let row = row.as_array().unwrap();
            assert_eq!(row.len(), columns.len());
            row.iter()
                .zip(columns)
                .map(|(v, c)| v.as_str().map(|v| cell(v, c, true)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    actual.sort();
    expected.sort();
    assert_eq!(actual, expected, "{} full row multiset", case["name"]);
}

fn error_case(case: &Value) -> ErrorCase {
    ErrorCase::parse(&json!({
        "postgresql": case["error"], "sqlstate": case["error"]["sqlstate"], "divergence": null,
        "code": "CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO"
    }))
}

fn run(case: &Value, manifest: &Value, fusion: Fusion, bootstrap: &NativeQueryBootstrap) {
    let mut files = LocalFileCatalog::new();
    for input in case["inputs"].as_array().unwrap() {
        let name = input.as_str().unwrap();
        let relative = manifest["inputs"][name]["file"].as_str().unwrap();
        files
            .insert_file(
                name,
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../..")
                    .join(relative),
            )
            .unwrap();
    }
    let sql_path = std::env::temp_dir().join(format!(
        "unit-{}-{}.sql",
        std::process::id(),
        case["name"].as_str().unwrap()
    ));
    fs::write(&sql_path, case["sql"].as_str().unwrap()).unwrap();
    let request = LocalFileQueryRequest {
        sql: case["sql"].as_str().unwrap().into(),
        sql_path: sql_path.clone(),
        file_catalog: files,
    };
    let mut fields = Vec::new();
    let result = execute_local_file_query_configured(&request, bootstrap, &[], |config| {
        config.select = SelectOptions::stage_route(fusion);
        match cugeo_geometry_sql::compile(&request.sql, &config.sql_catalog, &SqlLimits::default())
        {
            CompileOutcome::Compiled(compiled) => {
                assert!(compiled.metadata_is_current(&config.sql_catalog));
                let columns = case["columns"].as_array().unwrap();
                if !columns.is_empty() {
                    assert_eq!(compiled.result_columns().len(), columns.len());
                }
                for ((metadata, field), expected) in compiled
                    .result_columns()
                    .iter()
                    .zip(&compiled.plan.graph().result.fields)
                    .zip(columns)
                {
                    let builtin = match expected["oid"].as_u64().unwrap() {
                        16 => "bool",
                        17 => "bytea",
                        20 => "int8",
                        23 => "int4",
                        25 => "text",
                        701 => "float8",
                        1114 => "timestamp",
                        1186 => "interval",
                        1700 => "numeric",
                        _ => {
                            assert_eq!(
                                expected["sql_type"],
                                json!({"schema":"public","name":"geometry"})
                            );
                            "geometry"
                        }
                    };
                    assert_eq!(expected["sql_type"]["name"], builtin);
                    assert_eq!(field.name, expected["name"].as_str().unwrap());
                    assert_eq!(
                        serde_json::to_value(&metadata.sql_type).unwrap(),
                        expected["sql_type"]
                    );
                    assert_eq!(metadata.typmod, expected["typmod"].as_i64().unwrap() as i32);
                }
                fields = compiled.plan.graph().result.fields.clone();
            }
            other => panic!("{}: {other:?}", case["name"]),
        }
    });
    if case["error"].is_null() {
        let result = result.unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        assert_eq!(result.columns().len(), fields.len());
        for (column, field) in result.columns().iter().zip(fields) {
            assert_eq!(column.field(), &field);
        }
        let mut text = Vec::new();
        write_tsv(&result, &mut text).unwrap();
        assert_rows(case, &String::from_utf8(text).unwrap());
    } else {
        let error = result.unwrap_err();
        assert!(error.refusal_class().is_none());
        assert_eq!(error.stage(), Some("execution"));
        error_case(case).check(case["name"].as_str().unwrap(), &error);
    }
    let mut cli = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
    cli.arg("--sql").arg(&sql_path);
    if fusion == Fusion::Disabled {
        cli.arg("--force-generic");
    }
    for input in case["inputs"].as_array().unwrap() {
        let name = input.as_str().unwrap();
        let relative = manifest["inputs"][name]["file"].as_str().unwrap();
        cli.arg("--table").arg(format!(
            "{name}={}",
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../..")
                .join(relative)
                .display()
        ));
    }
    let output = cli.output().unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    eprint!("{stderr}");
    if case["error"].is_null() {
        assert!(output.status.success(), "{}: {stderr}", case["name"]);
        assert_rows(case, &String::from_utf8(output.stdout).unwrap());
    } else {
        assert_eq!(output.status.code(), Some(5), "{stderr}");
        assert!(output.stdout.is_empty());
        let failure: Value = stderr
            .lines()
            .filter_map(|s| serde_json::from_str::<Value>(s).ok())
            .find(|v| v["query_error"] == 2)
            .expect("primary CLI failure");
        assert_eq!(failure["sqlstate"], case["error"]["sqlstate"]);
        assert!(failure["refusal_class"].is_null());
        assert_eq!(failure["layer"], "native");
        assert_eq!(failure["stage"], "execution");
    }
    fs::remove_file(sql_path).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn unit_relations_match_postgres() {
    if std::env::var_os(CHILD).is_some() {
        let mut manifest: Value = serde_json::from_str(
            &fs::read_to_string(root().join("unit-relations/manifest.json")).unwrap(),
        )
        .unwrap();
        let native: Value = serde_json::from_str(
            &fs::read_to_string(root().join("unit-relations/native-planning-errors.json")).unwrap(),
        )
        .unwrap();
        assert!(!native["cases"].as_array().unwrap().is_empty());
        manifest["inputs"]
            .as_object_mut()
            .unwrap()
            .extend(native["inputs"].as_object().unwrap().clone());
        manifest["cases"]
            .as_array_mut()
            .unwrap()
            .extend(native["cases"].as_array().unwrap().clone());
        let cases = manifest["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
        for case in cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                eprintln!("unit-run {} {fusion:?}", case["name"]);
                run(case, &manifest, fusion, &bootstrap);
            }
        }
        return;
    }
    let mut split = false;
    let mut unit_seen = false;
    for chunks in [None, Some("2")] {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                TEST,
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1");
        if let Some(chunks) = chunks {
            command.env(CHUNKS, chunks);
        } else {
            command.env_remove(CHUNKS);
        }
        let output = command.output().unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        eprint!("{stderr}");
        assert!(
            output.status.success(),
            "{}\n{stderr}",
            String::from_utf8_lossy(&output.stdout)
        );
        for profile in stderr
            .lines()
            .filter_map(|s| serde_json::from_str::<Value>(s).ok())
        {
            // contracts/unit.md requires Select's ordinary Unit stage.
            if profile["stage"] == "select" {
                unit_seen |= profile["selection"].as_str().unwrap().contains("UNIT");
            }
            if let Some(count) = profile["input_chunks"].as_u64() {
                if chunks.is_none() {
                    assert!(count <= 1, "whole input split: {profile}");
                }
                split |= chunks.is_some() && count > 1;
            }
        }
    }
    assert!(split, "no requested-small run actually split an input");
    assert!(unit_seen, "no executed selection contained Unit");
}
