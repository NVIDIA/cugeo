#![cfg(feature = "cudf-request")]
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Point/EMPTY/SRID answers are retained SQL srid-label captures; multiplicity
//! and source declarations use an independent input model. The chunk knob is
//! process-wide, so the live runner isolates this test.

use cugeo_geometry_execution::{
    data::c_abi::{
        CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
    },
    failure::RefusalClass,
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedHostResult,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap, QuerySession, SessionMemory,
    },
    source::{FileRelation, FileSource, LocalFileCatalog},
};
use cugeo_geometry_plan::{Crs, DataType, Family, PropertyState, PropertyValue, ValueType};
use std::fmt::Write as _;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inputs() -> (PathBuf, serde_json::Value) {
    let directory = std::env::temp_dir().join(format!(
        "wkb-decode-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&directory).unwrap();
    let output = Command::new("uv")
        .current_dir(root())
        .args([
            "run",
            "--no-sync",
            "python",
            "-B",
            "tools/wkb_decode_input_model.py",
            "--output",
        ])
        .arg(&directory)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "input emitter: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    eprintln!("WKB input models: {}", directory.display());
    let model =
        serde_json::from_str(&fs::read_to_string(directory.join("models.json")).unwrap()).unwrap();
    (directory, model)
}

fn catalog(directory: &Path, file: &str) -> LocalFileCatalog {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("t", directory.join(format!("{file}.parquet")))
        .unwrap();
    catalog
}

fn execute(
    directory: &Path,
    file: &str,
    sql: &str,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    eprintln!(
        "WKB query {file} {fusion:?}: {sql} [chunk rows {:?}]",
        std::env::var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS").ok()
    );
    let request = LocalFileQueryRequest {
        sql: sql.into(),
        sql_path: directory.join("models.json"),
        file_catalog: catalog(directory, file),
    };
    execute_local_file_query_with_options(
        &request,
        bootstrap,
        &[],
        SelectOptions {
            fusion,
            ..SelectOptions::default()
        },
        &UniqueKeys::new(),
        0,
        None,
    )
}

fn body(result: &GroupedHostResult) -> String {
    let mut tsv = Vec::new();
    write_tsv(result, &mut tsv).unwrap();
    String::from_utf8(tsv)
        .unwrap()
        .split_once('\n')
        .unwrap()
        .1
        .into()
}

fn bytea(value: &serde_json::Value) -> String {
    value
        .as_str()
        .map_or_else(|| "\\N".into(), |hex| format!("\\\\x{hex}"))
}

pub(super) fn answer(fixture: &serde_json::Value, name: &str) -> String {
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap()["answer"]["ewkb"]
        .as_str()
        .unwrap()
        .to_ascii_uppercase()
}

fn point_answer(fixture: &serde_json::Value, row: &serde_json::Value, srid: i32) -> String {
    match row["kind"].as_str().unwrap() {
        "null" => "\\N".into(),
        "point" => answer(
            fixture,
            if srid == 0 {
                "encoded_override_zero"
            } else if srid == 4326 {
                "set_point_epsg_4326"
            } else {
                "encoded_override_3857"
            },
        ),
        "empty" => answer(
            fixture,
            if srid == 0 {
                "set_empty_zero"
            } else {
                "set_empty_epsg_4326"
            },
        ),
        kind => panic!("not a retained point/EMPTY input: {kind}"),
    }
}

pub(super) fn crs(result: &GroupedHostResult, index: usize, expected: Option<i32>) {
    let column = &result.columns()[index];
    assert_eq!(
        column.geometry_encoding(),
        Some(ResultGeometryEncoding::Ewkb)
    );
    let DataType::Geometry(geometry) = &column.field().value_type.data else {
        panic!("geometry field")
    };
    let value = &geometry
        .properties
        .iter()
        .find(|p| p.id == "spatial:crs")
        .unwrap()
        .value;
    let expected = match expected {
        None => PropertyState::Unknown,
        Some(0) => PropertyState::Absent,
        Some(srid) => PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
            producer: "postgis:srid".into(),
            identity: srid.to_string(),
        }))),
    };
    assert_eq!(value, &expected);
}

fn status(error: LocalFileQueryError, expected: i32) {
    assert_eq!(
        error.stage_failure().unwrap().native_status(),
        Some(expected),
        "{error}"
    );
    if expected == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE {
        assert_eq!(
            error.refusal_class(),
            Some(RefusalClass::MissingCapability),
            "{error}"
        );
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn literal_policies_full_rows_declarations_and_prepared_reuse() {
    const CHILD: &str = "SPATIAL_EXECUTION_WKB_POLICY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "wkb_decode_live::literal_policies_full_rows_declarations_and_prepared_reuse",
                "--exact",
                "--include-ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprint!("{stderr}");
        assert!(
            output.status.success(),
            "WKB query child failed: {}",
            output.status
        );
        let mut main = Vec::new();
        let mut active = None;
        for line in stderr.lines() {
            if line.starts_with("WKB query ") {
                active = if line.starts_with("WKB query mixed ")
                    && line.contains("SELECT id,payload,")
                {
                    main.push((line.to_owned(), Vec::new()));
                    Some(main.len() - 1)
                } else {
                    None
                };
            } else if line.contains("\"operator\":\"stage_program\"") {
                if let Some(index) = active {
                    let profile: serde_json::Value = serde_json::from_str(line).unwrap();
                    main[index]
                        .1
                        .push(profile["input_chunks"].as_u64().unwrap());
                }
            }
        }
        assert_eq!(
            main.len(),
            6,
            "each fusion/chunk configuration must execute"
        );
        for (label, chunks) in main {
            assert!(!chunks.is_empty(), "no stage program executed: {label}");
            if label.contains("[chunk rows Some(") {
                assert!(
                    chunks.iter().any(|count| *count > 1),
                    "no streaming chunks: {label}: {chunks:?}"
                );
            }
            eprintln!("WKB full-row profile {label}: {chunks:?}");
        }
        return;
    }
    let (directory, model) = inputs();
    let fixture: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root().join("tests/fixtures/srid-label/manifest.json")).unwrap(),
    )
    .unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    eprintln!(
        "native identity: {}",
        serde_json::to_string(
            &cugeo_geometry_execution::query_cli::native_build_identity(&bootstrap).unwrap()
        )
        .unwrap()
    );
    let sql = "SELECT id,payload,g,ST_GeomFromWKB(g,0) a,ST_GeomFromWKB(g,4326) b,ST_X(ST_GeomFromWKB(g,4326)) x,ST_Y(ST_GeomFromWKB(g,0)) y,ST_IsEmpty(ST_GeomFromWKB(g,0)) e FROM t ORDER BY id";
    for chunks in [None, Some("1"), Some("3")] {
        match chunks {
            Some(rows) => std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", rows),
            None => std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS"),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for file in ["mixed", "plain", "nulls", "empty"] {
                let result = execute(&directory, file, sql, &bootstrap, fusion)
                    .unwrap_or_else(|e| panic!("{file} {chunks:?} {fusion:?}: {e}"));
                let mut expected = String::new();
                for row in model[file].as_array().unwrap() {
                    let (x, y, empty) = match row["kind"].as_str().unwrap() {
                        "point" => ("1", "2", "false"),
                        "empty" => ("\\N", "\\N", "true"),
                        _ => ("\\N", "\\N", "\\N"),
                    };
                    expected.push_str(&format!(
                        "{}\t{}\t{}\t{}\t{}\t{x}\t{y}\t{empty}\n",
                        row["id"],
                        bytea(&row["payload"]),
                        bytea(&row["raw"]),
                        point_answer(&fixture, row, 0),
                        point_answer(&fixture, row, 4326)
                    ));
                }
                assert_eq!(body(&result), expected, "{file} {chunks:?} {fusion:?}");
                crs(&result, 3, Some(0));
                crs(&result, 4, Some(4326));
                assert_eq!(
                    result.columns()[2].field().value_type.data,
                    DataType::Binary
                );
                assert_eq!(
                    result.columns()[1].field().value_type.data,
                    DataType::Binary
                );
                if file == "plain" {
                    for (label, answer_column, srid) in
                        [("", 3, None), (",0", 3, Some(0)), (",4326", 4, Some(4326))]
                    {
                        let query = format!(
                            "SELECT a.id,a.g,ST_IsEmpty(ST_GeomFromWKB(a.g{label})) e,ST_GeomFromWKB(b.g{label}) d FROM t a JOIN t b ON a.id=b.id ORDER BY a.id"
                        );
                        let cross_read =
                            execute(&directory, file, &query, &bootstrap, fusion).unwrap();
                        let expected_projection =
                            expected.lines().fold(String::new(), |mut out, row| {
                                let columns: Vec<_> = row.split('\t').collect();
                                writeln!(
                                    out,
                                    "{}\t{}\t{}\t{}",
                                    columns[0], columns[2], columns[7], columns[answer_column]
                                )
                                .unwrap();
                                out
                            });
                        assert_eq!(
                            body(&cross_read),
                            expected_projection,
                            "cross-Read {label} {chunks:?} {fusion:?}"
                        );
                        assert_eq!(
                            cross_read
                                .columns()
                                .iter()
                                .map(|column| column.field().name.as_str())
                                .collect::<Vec<_>>(),
                            ["id", "g", "e", "d"]
                        );
                        for (index, value_type) in [
                            (0, ValueType::int64(false)),
                            (1, ValueType::binary(true)),
                            (2, ValueType::boolean(true)),
                        ] {
                            assert_eq!(cross_read.columns()[index].field().value_type, value_type);
                            assert_eq!(cross_read.columns()[index].geometry_encoding(), None);
                        }
                        crs(&cross_read, 3, srid);
                    }
                }
                if file == "mixed" {
                    let policies = execute(
                        &directory,
                        file,
                        "SELECT id,ST_GeomFromWKB(g,0) a,ST_GeomFromWKB(g,4326) b FROM t ORDER BY id",
                        &bootstrap,
                        fusion,
                    )
                    .unwrap();
                    let expected_projection =
                        expected.lines().fold(String::new(), |mut out, row| {
                            let columns: Vec<_> = row.split('\t').collect();
                            writeln!(out, "{}\t{}\t{}", columns[0], columns[3], columns[4])
                                .unwrap();
                            out
                        });
                    assert_eq!(
                        body(&policies),
                        expected_projection,
                        "policy-only {chunks:?} {fusion:?}"
                    );
                    assert_eq!(
                        policies
                            .columns()
                            .iter()
                            .map(|column| column.field().name.as_str())
                            .collect::<Vec<_>>(),
                        ["id", "a", "b"]
                    );
                    assert_eq!(
                        policies.row_count(),
                        model[file].as_array().unwrap().len() as u64
                    );
                    assert_eq!(
                        policies.columns()[0].field().value_type,
                        ValueType::int64(false)
                    );
                    assert_eq!(policies.columns()[0].geometry_encoding(), None);
                    for (index, srid) in [(1, 0), (2, 4326)] {
                        crs(&policies, index, Some(srid));
                        let mut actual = policies.columns()[index].field().value_type.clone();
                        let mut expected_type = ValueType::geometry(Family::all(), true);
                        let DataType::Geometry(geometry) = &mut actual.data else {
                            unreachable!()
                        };
                        geometry
                            .properties
                            .iter_mut()
                            .find(|property| property.id == "spatial:crs")
                            .unwrap()
                            .value = PropertyState::Absent;
                        for data in [&mut actual.data, &mut expected_type.data] {
                            let DataType::Geometry(geometry) = data else {
                                unreachable!()
                            };
                            geometry.properties.sort_by(|a, b| a.id.cmp(&b.id));
                        }
                        assert_eq!(actual, expected_type);
                    }
                }
            }
            // Single-policy adapter controls retain full independent rows.
            for srid in [0, 4326] {
                let query = format!("SELECT id,ST_GeomFromWKB(g,{srid}) a FROM t ORDER BY id");
                let result = execute(&directory, "mixed", &query, &bootstrap, fusion).unwrap();
                let expected = model["mixed"].as_array().unwrap().iter().fold(
                    String::new(),
                    |mut output, row| {
                        writeln!(
                            output,
                            "{}\t{}",
                            row["id"],
                            point_answer(&fixture, row, srid)
                        )
                        .unwrap();
                        output
                    },
                );
                assert_eq!(body(&result), expected);
                crs(&result, 1, Some(srid));
            }
            let unary = execute(
                &directory,
                "plain",
                "SELECT id,g,ST_GeomFromWKB(g) a,ST_GeomFromWKB(g,0) b FROM t ORDER BY id",
                &bootstrap,
                fusion,
            )
            .unwrap();
            let expected =
                model["plain"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .fold(String::new(), |mut output, row| {
                        writeln!(
                            output,
                            "{}\t{}\t{}\t{}",
                            row["id"],
                            bytea(&row["raw"]),
                            point_answer(&fixture, row, 0),
                            point_answer(&fixture, row, 0)
                        )
                        .unwrap();
                        output
                    });
            assert_eq!(body(&unary), expected);
            let paired = execute(
                &directory,
                "mixed",
                "SELECT a.id,b.id,a.g,ST_GeomFromWKB(a.g,0) ga,ST_GeomFromWKB(b.g,4326) gb FROM t a JOIN t b ON a.id=b.id ORDER BY a.id,b.id",
                &bootstrap,
                fusion,
            ).unwrap();
            let expected =
                model["mixed"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .fold(String::new(), |mut output, row| {
                        writeln!(
                            output,
                            "{}\t{}\t{}\t{}\t{}",
                            row["id"],
                            row["id"],
                            bytea(&row["raw"]),
                            point_answer(&fixture, row, 0),
                            point_answer(&fixture, row, 4326)
                        )
                        .unwrap();
                        output
                    });
            assert_eq!(
                body(&paired),
                expected,
                "two Reads retain distinct source meanings"
            );
            crs(&paired, 3, Some(0));
            crs(&paired, 4, Some(4326));
            let broadcast = execute(&directory, "mixed", "SELECT a.id,a.g,ST_GeomFromWKB(b.g,0),ST_GeomFromWKB(a.g,4326) FROM t a CROSS JOIN (SELECT g FROM t WHERE id=1 LIMIT 1) b ORDER BY a.id", &bootstrap, fusion).unwrap();
            let constant = point_answer(&fixture, &model["mixed"][1], 0);
            let expected =
                model["mixed"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .fold(String::new(), |mut output, row| {
                        writeln!(
                            output,
                            "{}\t{}\t{constant}\t{}",
                            row["id"],
                            bytea(&row["raw"]),
                            point_answer(&fixture, row, 4326)
                        )
                        .unwrap();
                        output
                    });
            assert_eq!(body(&broadcast), expected);
            // Mixed row SRIDs require a heterogeneous result column.
            status(
                execute(
                    &directory,
                    "mixed",
                    "SELECT ST_GeomFromWKB(g) FROM t",
                    &bootstrap,
                    fusion,
                )
                .unwrap_err(),
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            );
            status(
                execute(
                    &directory,
                    "mixed",
                    "SELECT g,ST_GeomFromWKB(g) FROM t",
                    &bootstrap,
                    fusion,
                )
                .unwrap_err(),
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            );

            for query in [
                "SELECT ST_IsEmpty(ST_GeomFromWKB(g,0)) FROM t WHERE id=5",
                "SELECT id,ST_IsEmpty(ST_GeomFromWKB(g,0)),ST_IsEmpty(ST_GeomFromWKB(g,4326)) FROM t WHERE id=5",
                "SELECT ST_IsEmpty(ST_GeomFromWKB(b.g,0)) FROM (SELECT id+5 k FROM t WHERE id=0) a JOIN t b ON a.k=b.id",
            ] {
                let error = execute(&directory, "declared", query, &bootstrap, fusion).unwrap_err();
                assert!(error.to_string().contains("dataset row 5"), "{error}");
                status(error, CUGEO_GEOMETRY_CUDF_DATA_CONTRACT);
            }

            let valid = execute(
                &directory,
                "declared",
                "SELECT id,g,ST_GeomFromWKB(g,0) a FROM t WHERE id<3 ORDER BY id",
                &bootstrap,
                fusion,
            )
            .unwrap();
            let expected = model["declared"].as_array().unwrap().iter().take(3).fold(
                String::new(),
                |mut output, row| {
                    writeln!(
                        output,
                        "{}\t{}\t{}",
                        row["id"],
                        bytea(&row["raw"]),
                        row["raw"]
                            .as_str()
                            .map_or("\\N".into(), str::to_ascii_uppercase)
                    )
                    .unwrap();
                    output
                },
            );
            assert_eq!(body(&valid), expected);
            crs(&valid, 2, Some(0));
            // A failing earlier chunk raises before later chunks are decoded;
            // malformed-input precedence applies within an evaluated frame.
            for (condition, expected) in [
                ("id<6", CUGEO_GEOMETRY_CUDF_DATA_CONTRACT),
                (
                    "id<8",
                    if chunks.is_none() {
                        CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH
                    } else {
                        CUGEO_GEOMETRY_CUDF_DATA_CONTRACT
                    },
                ),
                ("id=8", CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
                ("id=9", CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
            ] {
                let query = format!("SELECT id,g,ST_GeomFromWKB(g,0) FROM t WHERE {condition}");
                let error =
                    execute(&directory, "declared", &query, &bootstrap, fusion).unwrap_err();
                if condition == "id<6" {
                    assert!(error.to_string().contains("dataset row 5"), "{error}");
                }
                if condition == "id<8" {
                    let row = if chunks.is_none() { 7 } else { 5 };
                    assert!(
                        error.to_string().contains(&format!("dataset row {row}")),
                        "{error}"
                    );
                }
                status(error, expected);
            }
            for query in [
                "SELECT id,g,ST_GeomFromWKB(g,0) FROM t WHERE id=5",
                "SELECT a.k,a.g,ST_GeomFromWKB(b.g,0),ST_GeomFromWKB(a.g,4326) FROM (SELECT id+5 k,g FROM t WHERE id=0) a JOIN t b ON a.k=b.id WHERE b.id=5",
                "SELECT a.id,a.g,ST_GeomFromWKB(b.g,0),ST_GeomFromWKB(a.g,4326) FROM t a CROSS JOIN (SELECT g FROM t WHERE id=5 LIMIT 1) b WHERE a.id=0",
            ] {
                let error = execute(&directory, "declared", query, &bootstrap, fusion).unwrap_err();
                assert!(error.to_string().contains("dataset row 5"), "{error}");
                status(error, CUGEO_GEOMETRY_CUDF_DATA_CONTRACT);
            }
            for file in ["unrestricted", "multifamily"] {
                let result = execute(
                    &directory,
                    file,
                    "SELECT id,g,ST_GeomFromWKB(g,0) FROM t WHERE id<6 ORDER BY id",
                    &bootstrap,
                    fusion,
                )
                .unwrap();
                let expected = model[file].as_array().unwrap().iter().take(6).fold(
                    String::new(),
                    |mut output, row| {
                        writeln!(
                            output,
                            "{}\t{}\t{}",
                            row["id"],
                            bytea(&row["raw"]),
                            row["raw"]
                                .as_str()
                                .map_or("\\N".into(), str::to_ascii_uppercase)
                        )
                        .unwrap();
                        output
                    },
                );
                assert_eq!(body(&result), expected);
            }
            let multi = execute(&directory, "decode_only", "SELECT id,g,ST_GeomFromWKB(g,0) a,ST_NPoints(ST_GeomFromWKB(g,0)) n,ST_Area(ST_GeomFromWKB(g,0)) area FROM t ORDER BY id", &bootstrap, fusion).unwrap();
            let expected = model["decode_only"].as_array().unwrap().iter().fold(
                String::new(),
                |mut output, row| {
                    let (points, area) = match row["kind"].as_str().unwrap() {
                        "null" => ("\\N", "\\N"),
                        "multi_empty" => ("0", "0"),
                        _ => ("2", "0"),
                    };
                    writeln!(
                        output,
                        "{}\t{}\t{}\t{points}\t{area}",
                        row["id"],
                        bytea(&row["raw"]),
                        row["raw"]
                            .as_str()
                            .map_or("\\N".into(), str::to_ascii_uppercase)
                    )
                    .unwrap();
                    output
                },
            );
            assert_eq!(body(&multi), expected);
            for (file, code) in [
                ("decode_only", CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
                ("decode_only_declared", CUGEO_GEOMETRY_CUDF_DATA_CONTRACT),
            ] {
                status(
                    execute(
                        &directory,
                        file,
                        "SELECT g,ST_X(ST_GeomFromWKB(g,0)) FROM t",
                        &bootstrap,
                        fusion,
                    )
                    .unwrap_err(),
                    code,
                );
            }
            status(
                execute(
                    &directory,
                    "declared",
                    "SELECT g,GeometryType(ST_GeomFromWKB(g,0)) FROM t WHERE id=9",
                    &bootstrap,
                    fusion,
                )
                .unwrap_err(),
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            );
            let guarded = execute(&directory, "declared", "SELECT id,g,CASE WHEN id<3 THEN ST_Area(ST_GeomFromWKB(g,0)) ELSE NULL END a FROM t ORDER BY id", &bootstrap, fusion).unwrap();
            let expected = model["declared"].as_array().unwrap().iter().fold(
                String::new(),
                |mut output, row| {
                    writeln!(
                        output,
                        "{}\t{}\t{}",
                        row["id"],
                        bytea(&row["raw"]),
                        match row["id"].as_i64().unwrap() {
                            0 => "2",
                            2 => "0",
                            _ => "\\N",
                        }
                    )
                    .unwrap();
                    output
                },
            );
            assert_eq!(body(&guarded), expected);
            let geometry_guarded = execute(&directory, "declared", "SELECT id,g,CASE WHEN id<3 THEN ST_GeomFromWKB(g,0) ELSE NULL END a FROM t ORDER BY id", &bootstrap, fusion).unwrap();
            let expected = model["declared"].as_array().unwrap().iter().fold(
                String::new(),
                |mut output, row| {
                    let selected = if row["id"].as_i64().unwrap() < 3 {
                        row["raw"]
                            .as_str()
                            .map_or("\\N".into(), str::to_ascii_uppercase)
                    } else {
                        "\\N".into()
                    };
                    writeln!(output, "{}\t{}\t{selected}", row["id"], bytea(&row["raw"])).unwrap();
                    output
                },
            );
            assert_eq!(body(&geometry_guarded), expected);
            assert_eq!(
                geometry_guarded
                    .columns()
                    .iter()
                    .map(|column| column.field().name.as_str())
                    .collect::<Vec<_>>(),
                ["id", "g", "a"]
            );
            crs(&geometry_guarded, 2, Some(0));
            for id in [8, 9] {
                let result = execute(
                    &directory,
                    "declared",
                    &format!("SELECT id,g,ST_Area(ST_GeomFromWKB(g,0)) FROM t WHERE id={id}"),
                    &bootstrap,
                    fusion,
                )
                .unwrap();
                let row = &model["declared"][id as usize];
                assert_eq!(body(&result), format!("{id}\t{}\t2\n", bytea(&row["raw"])));
            }
            // Homogeneous source validation retains its loaded-row domain.
            status(
                execute(
                    &directory,
                    "declared",
                    "SELECT ST_GeomFromWKB(g,0) FROM t WHERE id<3",
                    &bootstrap,
                    fusion,
                )
                .unwrap_err(),
                CUGEO_GEOMETRY_CUDF_DATA_CONTRACT,
            );
        }
    }
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
    let mut session = QuerySession::new(
        bootstrap,
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap();
    let prepared = session
        .prepare_geometry(
            &FileSource {
                path: directory.join("mixed.parquet"),
                format: None,
                options: serde_json::Map::new(),
            },
            "g",
        )
        .unwrap();
    let mut source = LocalFileCatalog::new();
    source
        .insert_prepared(FileRelation::new("t").unwrap(), &prepared)
        .unwrap();
    for label in [Some(0), Some(4326), Some(0), None, Some(0), Some(4326)] {
        eprintln!("WKB prepared query {label:?}");
        let call = label.map_or_else(
            || "ST_GeomFromWKB(g)".into(),
            |srid| format!("ST_GeomFromWKB(g,{srid})"),
        );
        let run = session.execute(
            &format!("SELECT id,{call} a FROM t ORDER BY id"),
            &source,
            ResultGeometryEncoding::Ewkb,
        );
        if let Some(srid) = label {
            let host = run.unwrap().export_host().unwrap();
            let expected =
                model["mixed"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .fold(String::new(), |mut output, row| {
                        writeln!(
                            output,
                            "{}\t{}",
                            row["id"],
                            point_answer(&fixture, row, srid)
                        )
                        .unwrap();
                        output
                    });
            assert_eq!(body(&host), expected);
            crs(&host, 1, Some(srid));
        } else {
            status(
                run.err()
                    .expect("unary rows of different SRIDs remain refused"),
                CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
            );
        }
    }
    let info = prepared.info().unwrap().unwrap();
    assert_eq!(
        (info.decodes, info.geometry_hits),
        (1, 2),
        "PreparedGeometryInfo::decodes and ::geometry_hits count retained materializations and compatible hits"
    );
    let raw = session
        .execute(
            "SELECT id,g,payload FROM t ORDER BY id",
            &source,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    let registered = session.register_result(&raw, &[]).unwrap();
    let mut registered_source = LocalFileCatalog::new();
    registered_source
        .insert_registered(FileRelation::new("t").unwrap(), registered)
        .unwrap();
    for label in [0, 4326, -1] {
        eprintln!("WKB registered query {label}");
        let rows = session
            .execute(
                &format!("SELECT id,g,ST_GeomFromWKB(g,{label}) FROM t ORDER BY id"),
                &registered_source,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap()
            .export_host()
            .unwrap();
        let expected_label = if label < 0 { 0 } else { label };
        let expected =
            model["mixed"]
                .as_array()
                .unwrap()
                .iter()
                .fold(String::new(), |mut output, row| {
                    writeln!(
                        output,
                        "{}\t{}\t{}",
                        row["id"],
                        bytea(&row["raw"]),
                        point_answer(&fixture, row, expected_label)
                    )
                    .unwrap();
                    output
                });
        assert_eq!(body(&rows), expected);
        crs(&rows, 2, Some(expected_label));
    }
}
