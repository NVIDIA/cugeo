// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "cudf-request", target_os = "linux"))]

use cugeo_geometry_execution::{
    file_query::ResultGeometryEncoding,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{CsvGeometry, CsvSourceOptions, FileRelation, LocalFileCatalog},
};
use std::{ffi::CString, fmt::Write as _, fs, path::PathBuf};

struct Row {
    left: String,
    right: String,
    radius: f64,
    radius_valid: bool,
    mode: Option<bool>,
    expected: Option<bool>,
}

fn number(value: &str) -> f64 {
    let value = CString::new(value).unwrap();
    let mut end = std::ptr::null_mut();
    // SAFETY: the terminated input and writable end pointer outlive the call.
    let result = unsafe { libc::strtod(value.as_ptr(), &mut end) };
    assert_eq!(
        end.cast_const(),
        value.as_ptr().wrapping_add(value.as_bytes().len())
    );
    result
}

fn mathematical_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for line in include_str!("../../../../backends/cuda/tests/sdk/point-within/rows.tsv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 8);
        assert!(matches!(fields[5], "0" | "1"));
        assert!(matches!(fields[6], "0" | "1"));
        let point = |x, y| format!("POINT({:e} {:e})", number(x), number(y));
        rows.push(Row {
            left: point(fields[0], fields[1]),
            right: point(fields[2], fields[3]),
            radius: number(fields[4]),
            radius_valid: true,
            mode: Some(fields[5] == "0"),
            expected: Some(fields[6] == "1"),
        });
    }
    assert!(!rows.is_empty());
    rows
}

fn guard_rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for line in include_str!("../../../../backends/cuda/tests/sdk/point_geography_within.tsv")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 7);
        assert!(matches!(fields[1], "sphere" | "spheroid"));
        rows.push(Row {
            left: fields[2].into(),
            right: fields[3].into(),
            radius: number(fields[4]),
            radius_valid: fields[5] == "1",
            mode: Some(fields[1] == "spheroid"),
            expected: match fields[6] {
                "NULL" => None,
                "0" => Some(false),
                "1" => Some(true),
                _ => panic!("guard answer"),
            },
        });
    }
    assert!(!rows.is_empty());
    let null_mode: serde_json::Value =
        include_str!("../../../../tests/fixtures/geography-point/base.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .find(|row| row["id"] == "null-mode/within")
            .unwrap();
    assert_eq!(null_mode["sqlstate"], "00000");
    assert!(null_mode["row"]["within"].is_null());
    rows.push(Row {
        left: "POINT(0 0)".into(),
        right: "POINT(0.1 0.05)".into(),
        radius: 1.,
        radius_valid: true,
        mode: None,
        expected: None,
    });
    rows
}

fn text(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "true",
        Some(false) => "false",
        None => "\\N",
    }
}

fn execute(session: &mut QuerySession, sources: &LocalFileCatalog, sql: &str) -> Vec<Vec<String>> {
    let mut result = session
        .execute(sql, sources, ResultGeometryEncoding::Ewkb)
        .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    let mut output = Vec::new();
    write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
    String::from_utf8(output)
        .unwrap()
        .lines()
        .skip(1)
        .map(|line| line.split('\t').map(str::to_owned).collect())
        .collect()
}

fn sources(session: &mut QuerySession, rows: &[Row], directory: &PathBuf) -> LocalFileCatalog {
    fs::create_dir_all(directory).unwrap();
    let mut raw = LocalFileCatalog::new();
    for (name, left) in [("left_points", true), ("right_points", false)] {
        let mut csv = String::from("id,payload,location,radius,radius_kind,use_spheroid\n");
        let indices: Vec<_> = if left {
            (0..rows.len()).collect()
        } else {
            (0..rows.len()).rev().collect()
        };
        for i in indices {
            let row = &rows[i];
            let geometry = if left { &row.left } else { &row.right };
            let geometry = if geometry == "NULL" { "" } else { geometry };
            let (radius, kind) = if !row.radius_valid {
                (0., "null")
            } else if row.radius.is_nan() {
                (0., "nan")
            } else if row.radius == f64::INFINITY {
                (0., "positive_infinity")
            } else if row.radius == f64::NEG_INFINITY {
                (0., "negative_infinity")
            } else {
                (row.radius, "finite")
            };
            writeln!(
                csv,
                "{i},{name}-{i},{geometry},{radius:e},{kind},{}",
                text(row.mode)
            )
            .unwrap();
        }
        let path = directory.join(format!("{name}.csv"));
        fs::write(&path, csv).unwrap();
        raw.insert_csv(
            name,
            path,
            CsvSourceOptions::new(
                CsvGeometry::Wkt {
                    column: "location".into(),
                },
                4326,
            ),
        )
        .unwrap();
    }
    let mut typed = LocalFileCatalog::new();
    for name in ["left_points", "right_points"] {
        let sql = format!("SELECT id,payload,geometry AS geom,geometry::geography AS g,CASE WHEN radius_kind='null' THEN NULL::float8 WHEN radius_kind='nan' THEN 'NaN'::float8 WHEN radius_kind='positive_infinity' THEN 'Infinity'::float8 WHEN radius_kind='negative_infinity' THEN '-Infinity'::float8 ELSE radius END AS radius,CASE WHEN use_spheroid='true' THEN true WHEN use_spheroid='false' THEN false END AS mode FROM {name}");
        let result = session
            .execute(&sql, &raw, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let registered = session.register_result(&result, &[]).unwrap();
        typed
            .insert_registered(FileRelation::new(name).unwrap(), registered)
            .unwrap();
    }
    typed
}

fn expected(i: usize, row: &Row) -> Vec<String> {
    vec![
        i.to_string(),
        format!("left_points-{i}"),
        format!("right_points-{i}"),
        text(row.expected).into(),
    ]
}

fn ewkb(point: &str) -> String {
    let ordinates: Vec<_> = point
        .strip_prefix("POINT(")
        .unwrap()
        .strip_suffix(')')
        .unwrap()
        .split_whitespace()
        .map(number)
        .collect();
    assert_eq!(ordinates.len(), 2);
    let mut bytes = vec![1];
    bytes.extend(0x20000001u32.to_le_bytes());
    bytes.extend(4326u32.to_le_bytes());
    for value in ordinates {
        bytes.extend(value.to_le_bytes());
    }
    use std::fmt::Write;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02X}").unwrap();
    }
    text
}

fn session(fusion: Fusion) -> QuerySession {
    QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap()
    .with_select_options(SelectOptions {
        fusion,
        ..Default::default()
    })
}

fn directory(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("sx-geography-dwithin-{tag}-{}", std::process::id()))
}

fn composition(rows: &[Row], tag: &str, check_copied_inputs: bool) {
    let directory = directory(tag);
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = session(fusion);
        let sources = sources(&mut session, rows, &directory);
        if check_copied_inputs {
            let actual = execute(&mut session, &sources, "SELECT l.id,l.g AS left_g,r.g AS right_g,l.radius,l.mode FROM left_points l JOIN right_points r ON l.id=r.id ORDER BY l.id");
            assert_eq!(actual.len(), rows.len());
            for (i, (actual, row)) in actual.iter().zip(rows).enumerate() {
                assert_eq!(actual.len(), 5);
                assert_eq!(actual[0], i.to_string());
                assert_eq!(actual[1], ewkb(&row.left), "{i}: copied left coordinates");
                assert_eq!(actual[2], ewkb(&row.right), "{i}: copied right coordinates");
                assert_eq!(
                    actual[3].parse::<f64>().unwrap().to_bits(),
                    row.radius.to_bits(),
                    "{i}: binary64 radius"
                );
                assert_eq!(actual[4], text(row.mode));
            }
        }
        let predicate = "ST_DWithin(l.g,r.g,l.radius,l.mode)";
        let from = "FROM left_points l JOIN right_points r ON l.id=r.id";
        let projection = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,{predicate} AS within {from}");
        let wanted: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| expected(i, row))
            .collect();
        assert_eq!(
            execute(
                &mut session,
                &sources,
                &format!("{projection} ORDER BY l.id")
            ),
            wanted,
            "{fusion:?} projection"
        );
        assert_eq!(
            execute(
                &mut session,
                &sources,
                &format!("{projection} WHERE {predicate} ORDER BY l.id")
            ),
            rows.iter()
                .enumerate()
                .filter(|(_, row)| row.expected == Some(true))
                .map(|(i, row)| expected(i, row))
                .collect::<Vec<_>>(),
            "{fusion:?} filter"
        );
        let inner = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,{predicate} AS within FROM left_points l JOIN right_points r ON l.id=r.id AND {predicate} WHERE l.id>=7 AND l.id<103 ORDER BY l.id");
        assert_eq!(
            execute(&mut session, &sources, &inner),
            rows.iter()
                .enumerate()
                .filter(|(i, row)| (7..103).contains(i) && row.expected == Some(true))
                .map(|(i, row)| expected(i, row))
                .collect::<Vec<_>>(),
            "{fusion:?} inner ON"
        );
        let left = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,{predicate} AS within FROM left_points l LEFT JOIN right_points r ON l.id=r.id AND {predicate} WHERE l.id>=7 AND l.id<103 ORDER BY l.id");
        let wanted: Vec<_> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| (7..103).contains(i))
            .map(|(i, row)| {
                if row.expected == Some(true) {
                    expected(i, row)
                } else {
                    vec![
                        i.to_string(),
                        format!("left_points-{i}"),
                        "\\N".into(),
                        "\\N".into(),
                    ]
                }
            })
            .collect();
        assert_eq!(
            execute(&mut session, &sources, &left),
            wanted,
            "{fusion:?} left ON"
        );
        let case = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,CASE WHEN l.id%5=0 THEN NULL::boolean ELSE {predicate} END AS within {from} ORDER BY l.id");
        let wanted: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut result = expected(i, row);
                if i % 5 == 0 {
                    result[3] = "\\N".into();
                }
                result
            })
            .collect();
        assert_eq!(
            execute(&mut session, &sources, &case),
            wanted,
            "{fusion:?} CASE"
        );
        let case_demand = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,CASE WHEN l.id>=0 THEN {predicate} ELSE ST_DWithin(l.g,ST_SetSRID(ST_MakePoint(0,0),4269)::geography,l.radius,l.mode) END AS within {from} ORDER BY l.id");
        assert_eq!(
            execute(&mut session, &sources, &case_demand),
            rows.iter()
                .enumerate()
                .map(|(i, row)| expected(i, row))
                .collect::<Vec<_>>(),
            "{fusion:?} CASE skips mixed-SRID body"
        );
        let default = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,ST_DWithin(l.g,r.g,l.radius) AS within {from} WHERE l.mode ORDER BY l.id");
        assert_eq!(
            execute(&mut session, &sources, &default),
            rows.iter()
                .enumerate()
                .filter(|(_, row)| row.mode == Some(true))
                .map(|(i, row)| expected(i, row))
                .collect::<Vec<_>>(),
            "{fusion:?} default spheroid"
        );
        if !check_copied_inputs {
            let mixed_srid =
                "ST_DWithin(l.g,ST_SetSRID(ST_MakePoint(0,0),4269)::geography,l.radius,l.mode)";
            let all_ids = (0..rows.len()).map(|i| vec![i.to_string()]).collect();
            for (operator, verdict, wanted) in
                [("AND", "l.id<0", Vec::new()), ("OR", "l.id>=0", all_ids)]
            {
                for condition in [
                    format!("{verdict} {operator} {mixed_srid}"),
                    format!("{mixed_srid} {operator} {verdict}"),
                ] {
                    let sql =
                        format!("SELECT l.id FROM left_points l WHERE {condition} ORDER BY l.id");
                    assert_eq!(
                        execute(&mut session, &sources, &sql),
                        wanted,
                        "{fusion:?} {condition}"
                    );
                }
            }
        }
        for predicate in [
            "ST_DWithin(l.g,ST_SetSRID(ST_MakePoint(0,0),3857)::geography,NULL::float8,l.mode)",
            "ST_DWithin(l.g,ST_SetSRID(ST_MakePoint(0,0),3857)::geography,l.radius,NULL::boolean)",
        ] {
            let sql = format!("SELECT l.id,{predicate} AS within FROM left_points l ORDER BY l.id");
            assert_eq!(
                execute(&mut session, &sources, &sql),
                (0..rows.len())
                    .map(|i| vec![i.to_string(), "\\N".into()])
                    .collect::<Vec<_>>(),
                "{fusion:?} strict demand"
            );
        }
        // The radius overflows only where the mode is NULL, which decides the
        // row, so no error is demanded there (AGENTS.md "The reference defines
        // answers, not the engine"); elsewhere it is the row's radius plus +0.
        let overflow = "CASE WHEN l.mode IS NULL THEN 1.7e308::float8 ELSE 0::float8 END";
        let lazy_radius = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,ST_DWithin(l.g,r.g,({overflow}+{overflow})+l.radius,l.mode) AS within {from} ORDER BY l.id");
        assert_eq!(
            execute(&mut session, &sources, &lazy_radius),
            rows.iter()
                .enumerate()
                .map(|(i, row)| expected(i, row))
                .collect::<Vec<_>>(),
            "{fusion:?} radius demanded only by a non-NULL mode"
        );
        let lazy_left = format!("(CASE WHEN l.mode IS NULL THEN ST_SetSRID(ST_MakePoint({overflow}+{overflow},0),4326) ELSE ST_GeomFromWKB(l.geom,4326) END)::geography");
        for mode in ["l.mode", "l.mode AND l.id>=0"] {
            let sql = format!("SELECT l.id,l.payload AS left_payload,r.payload AS right_payload,ST_DWithin({lazy_left},r.g,l.radius,{mode}) AS within {from} ORDER BY l.id");
            assert_eq!(
                execute(&mut session, &sources, &sql),
                rows.iter()
                    .enumerate()
                    .map(|(i, row)| expected(i, row))
                    .collect::<Vec<_>>(),
                "{fusion:?} operand demanded only by a non-NULL mode"
            );
        }
        for mode in ["true", "false"] {
            let sql = format!("SELECT ST_DWithin(ST_MakePoint(0,0)::geography,ST_MakePoint(1,1)::geography,0,{mode}) AS within");
            assert_eq!(
                execute(&mut session, &LocalFileCatalog::new(), &sql),
                vec![vec!["false".to_owned()]]
            );
        }
        eprintln!("PASS {tag} {fusion:?}: {} sealed Point rows, complete projection/filter/inner/left/CASE/default/NULL/lazy-radius/lazy-operand outputs", rows.len());
    }
    fs::remove_dir_all(directory).unwrap();
}

fn mixed_srid_errors(rows: &[Row], tag: &str) {
    let frozen: Vec<serde_json::Value> =
        include_str!("../../../../tests/fixtures/geography-point/base.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
    let reference = |id: &str| frozen.iter().find(|row| row["id"] == id).unwrap();
    let directory = directory(tag);
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = session(fusion);
        let sources = sources(&mut session, rows, &directory);
        for mode in ["true", "false"] {
            for i in [
                Some(0),
                rows.iter().position(|row| row.left == "POINT EMPTY"),
                rows.iter().position(|row| row.left == "NULL"),
            ]
            .into_iter()
            .flatten()
            {
                let row = &rows[i];
                let sql = format!("SELECT ST_DWithin(g,ST_SetSRID(ST_MakePoint(1,2),4269)::geography,-1,{mode}) AS within FROM left_points WHERE id={i}");
                if row.left == "NULL" {
                    assert_eq!(
                        execute(&mut session, &sources, &sql),
                        vec![vec!["\\N".to_owned()]]
                    );
                } else {
                    let error = session
                        .execute(&sql, &sources, ResultGeometryEncoding::Ewkb)
                        .err()
                        .expect("mixed SRID before negative radius and EMPTY");
                    let failure = error.stage_failure().unwrap();
                    let expected = reference(if row.left == "POINT EMPTY" {
                        "mixed-empty/-1"
                    } else {
                        "mixed/-1"
                    });
                    assert_eq!(
                        failure.native_status(),
                        Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_MIXED_SRID)
                    );
                    assert_eq!(
                        cugeo_geometry_execution::data::c_abi::cugeo_geometry_cudf_status_sqlstate(
                            failure.native_status().unwrap()
                        ),
                        expected["sqlstate"].as_str()
                    );
                    let message = expected["message"].as_str().unwrap();
                    assert!(
                        failure.detail().ends_with(&format!(": {message}")),
                        "{fusion:?} row {i}: {} does not end with {message}",
                        failure.detail()
                    );
                }
            }
        }
        eprintln!(
            "PASS {tag} {fusion:?}: {} sealed Point rows, mixed-SRID errors before negative radius and EMPTY",
            rows.len()
        );
    }
    fs::remove_dir_all(directory).unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_dwithin_matches_mathematical_thresholds() {
    composition(&mathematical_rows(), "mathematical", true);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_dwithin_preserves_frozen_guards_and_lazy_modes() {
    composition(&guard_rows(), "guards", false);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, CUGEO_PROJ_LIBRARY; run tools/live_tests.py"]
fn geography_dwithin_reports_mixed_srid_before_radius_and_empty() {
    mixed_srid_errors(&mathematical_rows(), "mathematical-crs");
    mixed_srid_errors(&guard_rows(), "guards-crs");
}
