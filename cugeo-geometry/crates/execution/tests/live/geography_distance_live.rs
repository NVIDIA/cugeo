// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    file_query::ResultGeometryEncoding,
    planning::physical::select::{Fusion, SelectOptions},
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{CsvGeometry, CsvSourceOptions, FileRelation, LocalFileCatalog},
};
use serde_json::Value;
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geography-point")
}

fn compare(case: &str, text: &str, expected: &[Value]) {
    let mut lines = text.lines();
    let columns: Vec<_> = lines.next().expect("result header").split('\t').collect();
    let mut rows: Vec<_> = lines
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .collect();
    let key = |row: &&Value| {
        let row = &row["row"];
        (
            row["a"].as_i64().or_else(|| row["id"].as_i64()).unwrap(),
            row["b"].as_i64(),
        )
    };
    let mut wanted: Vec<_> = expected.iter().filter(|row| row["case"] == case).collect();
    assert!(!wanted.is_empty(), "{case}: no reference rows");
    wanted.sort_by_key(key);
    let id = columns
        .iter()
        .position(|name| matches!(*name, "a" | "id"))
        .unwrap();
    let right = columns.iter().position(|name| *name == "b");
    rows.sort_by_key(|row| {
        (
            row[id].parse::<i64>().unwrap(),
            right.and_then(|i| row[i].parse::<i64>().ok()),
        )
    });
    assert_eq!(rows.len(), wanted.len(), "{case}: multiplicity");
    let mut maximum_error = 0.0f64;
    for (actual, expected) in rows.iter().zip(wanted) {
        assert_eq!(actual.len(), columns.len());
        assert_eq!(expected["row"].as_object().unwrap().len(), columns.len());
        for (name, actual) in columns.iter().zip(actual) {
            let value = &expected["row"][*name];
            if value.is_null() {
                assert_eq!(*actual, "\\N", "{case} {name}");
            } else if name.ends_with("meters") {
                let distance = actual.parse::<f64>().unwrap();
                let expected = value.as_f64().unwrap();
                maximum_error = maximum_error.max((distance - expected).abs());
                assert!(
                    (distance - expected).abs() <= 1e-6,
                    "{case} {name}: {distance} != {expected}"
                );
            } else {
                let expected = value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string());
                assert_eq!(*actual, expected, "{case} {name}");
            }
        }
    }
    eprintln!(
        "PASS {case}: {} whole rows; maximum distance error {maximum_error:.12e} m",
        rows.len()
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_sql_composition_matches_full_sealed_rows() {
    let expected: Vec<Value> = fs::read_to_string(root().join("rows.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for (fusion, encoding, host_arrow) in
        [Fusion::Enabled, Fusion::Disabled]
            .into_iter()
            .flat_map(|fusion| {
                [
                    (ResultGeometryEncoding::IsoWkb, false),
                    (ResultGeometryEncoding::Auto, false),
                    (ResultGeometryEncoding::GeoArrow, false),
                    (ResultGeometryEncoding::Auto, true),
                    (ResultGeometryEncoding::GeoArrow, true),
                ]
                .map(|(encoding, host)| (fusion, encoding, host))
            })
    {
        let mut session = QuerySession::new(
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
        });
        let mut raw = LocalFileCatalog::new();
        for name in ["authored_left", "authored_right"] {
            raw.insert_csv(
                name,
                root().join(format!("{name}.csv")),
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
        for name in ["authored_left", "authored_right"] {
            let mode = if name == "authored_left" {
                ",CASE WHEN use_spheroid = 'true' THEN true WHEN use_spheroid = 'false' THEN false END AS use_spheroid"
            } else {
                ""
            };
            let sql =
                format!("SELECT id,k,payload,geometry::geography AS location{mode} FROM {name}");
            let mut rows = session.execute(&sql, &raw, encoding).unwrap();
            let registered = if host_arrow {
                host_arrow_source(&mut session, &mut rows, None).unwrap()
            } else {
                session.register_result(&rows, &[]).unwrap()
            };
            typed
                .insert_registered(FileRelation::new(name).unwrap(), registered)
                .unwrap();
        }
        for case in ["left_join", "filter_and_broadcast", "ordinary_join_modes"] {
            let mut sql = fs::read_to_string(root().join(format!("{case}.sql"))).unwrap();
            sql = sql.replace(
                "'POINT(-180 0)'::geography",
                "ST_MakePoint(-180,0)::geography",
            );
            let mut result = session
                .execute(&sql, &typed, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("{fusion:?} {case}: {error:?}"));
            let mut output = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
            compare(case, &String::from_utf8(output).unwrap(), &expected);
        }
    }
}

/// A `use_spheroid` column measures each row in its own mode: every row of
/// the frozen sphere and spheroid observations, NULL where the mode is NULL,
/// whether the frame holds both modes, one, or only NULL modes, and with an
/// operand or radius that overflows only where the mode is NULL.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_mode_columns_match_frozen_modes() {
    let frozen: Vec<Value> = fs::read_to_string(root().join("rows.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|row| row["case"] == "ordinary_join_modes")
        .collect();
    let modes: std::collections::BTreeMap<i64, Option<bool>> =
        fs::read_to_string(root().join("authored_left.csv"))
            .unwrap()
            .lines()
            .skip(1)
            .map(|line| {
                let fields: Vec<_> = line.split(',').collect();
                let mode = match *fields.last().unwrap() {
                    "true" => Some(true),
                    "false" => Some(false),
                    "" => None,
                    other => panic!("use_spheroid {other}"),
                };
                (fields[0].parse().unwrap(), mode)
            })
            .collect();
    assert!(modes.values().any(|mode| *mode == Some(true)));
    assert!(modes.values().any(|mode| *mode == Some(false)));
    assert!(modes.values().any(Option::is_none));
    let column = |spheroid: bool| {
        if spheroid {
            "spheroid_meters"
        } else {
            "sphere_meters"
        }
    };
    let meters = |row: &Value| {
        let a = row["row"]["a"].as_i64().unwrap();
        modes[&a].and_then(|spheroid| row["row"][column(spheroid)].as_f64())
    };
    let radius = |a: i64| match a {
        1 => Some(1395.4),
        2 => Some(3_940_000.),
        3 => None,
        5 => Some(1113.),
        6 => Some(2225.),
        _ => Some(0.),
    };
    let radius_sql = "CASE l.id WHEN 1 THEN 1395.4::float8 WHEN 2 THEN 3940000::float8 WHEN 3 THEN NULL::float8 WHEN 5 THEN 1113::float8 WHEN 6 THEN 2225::float8 ELSE 0::float8 END";
    let within = |row: &Value| {
        let a = row["row"]["a"].as_i64().unwrap();
        let mode = modes[&a]?;
        let radius = radius(a)?;
        let left = &row["row"]["left_payload"];
        let right = &row["row"]["right_payload"];
        if left == "null coordinate" {
            return None;
        }
        if left == "empty" || right == "empty counterpart" {
            return Some(false);
        }
        let distance = row["row"][column(mode)].as_f64()?;
        assert!(
            (distance - radius).abs() > 1e-3 || (distance == 0. && radius == 0.),
            "{a}: radius {radius} too close to {distance} for an exact oracle"
        );
        Some(distance <= radius)
    };
    let overflow = "CASE WHEN l.use_spheroid IS NULL THEN 1.7e308::float8 ELSE 0::float8 END";
    let lazy_left = format!("(CASE WHEN l.use_spheroid IS NULL THEN ST_SetSRID(ST_MakePoint({overflow}+{overflow},0),4326) ELSE ST_GeomFromWKB(l.geom,4326) END)::geography");
    // Overflows only where the radius is NULL, which decides the DWithin row.
    let radius_overflow =
        format!("CASE WHEN ({radius_sql}) IS NULL THEN 1.7e308::float8 ELSE 0::float8 END");
    let radius_lazy_left = format!("(CASE WHEN ({radius_sql}) IS NULL THEN ST_SetSRID(ST_MakePoint({radius_overflow}+{radius_overflow},0),4326) ELSE ST_GeomFromWKB(l.geom,4326) END)::geography");
    let head = "SELECT l.id AS a,r.id AS b,l.payload AS left_payload,r.payload AS right_payload";
    let from = "FROM authored_left l JOIN authored_right r ON l.k=r.k";
    let key = |row: &Value| {
        format!(
            "{}\t{}\t{}\t{}",
            row["row"]["a"],
            row["row"]["b"],
            row["row"]["left_payload"].as_str().unwrap(),
            row["row"]["right_payload"].as_str().unwrap()
        )
    };
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = session().with_select_options(SelectOptions {
            fusion,
            ..Default::default()
        });
        let mut raw = LocalFileCatalog::new();
        for name in ["authored_left", "authored_right"] {
            raw.insert_csv(
                name,
                root().join(format!("{name}.csv")),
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
        for (name, mode) in [
            ("authored_left", ",CASE WHEN use_spheroid = 'true' THEN true WHEN use_spheroid = 'false' THEN false END AS use_spheroid"),
            ("authored_right", ""),
        ] {
            let sql = format!(
                "SELECT id,k,payload,geometry AS geom,geometry::geography AS location{mode} FROM {name}"
            );
            let rows = session
                .execute(&sql, &raw, ResultGeometryEncoding::Ewkb)
                .unwrap();
            let registered = session.register_result(&rows, &[]).unwrap();
            typed
                .insert_registered(FileRelation::new(name).unwrap(), registered)
                .unwrap();
        }
        let mut run = |sql: &str| {
            let mut result = session
                .execute(sql, &typed, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("{fusion:?} {sql}: {error:?}"));
            let mut output = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
            String::from_utf8(output)
                .unwrap()
                .lines()
                .skip(1)
                .map(|line| line.split('\t').map(str::to_owned).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        for (filter, keep) in [
            ("", None),
            ("WHERE l.use_spheroid", Some(Some(true))),
            ("WHERE NOT l.use_spheroid", Some(Some(false))),
            ("WHERE l.use_spheroid IS NULL", Some(None)),
        ] {
            let kept: Vec<_> = frozen
                .iter()
                .filter(|row| {
                    keep.is_none_or(|keep| modes[&row["row"]["a"].as_i64().unwrap()] == keep)
                })
                .collect();
            assert!(!kept.is_empty(), "{filter}: no frozen rows");
            for left in ["l.location", lazy_left.as_str(), radius_lazy_left.as_str()] {
                // ST_Distance takes no radius, so it demands that operand's overflow.
                if left != radius_lazy_left {
                    let sql = format!("{head},ST_Distance({left},r.location,l.use_spheroid) AS meters {from} {filter} ORDER BY a,b");
                    let actual = run(&sql);
                    assert_eq!(actual.len(), kept.len(), "{fusion:?} {sql}: multiplicity");
                    for (actual, row) in actual.iter().zip(&kept) {
                        assert_eq!(
                            actual[..4].join("\t"),
                            key(row),
                            "{fusion:?} {sql}: row identity"
                        );
                        match meters(row) {
                            None => assert_eq!(actual[4], "\\N", "{fusion:?} {sql}: {}", key(row)),
                            Some(expected) => {
                                let distance: f64 = actual[4].parse().unwrap();
                                assert!(
                                    (distance - expected).abs() <= 1e-6,
                                    "{fusion:?} {sql}: {} {distance} != {expected}",
                                    key(row)
                                );
                            }
                        }
                    }
                }
                let sql = format!("{head},ST_DWithin({left},r.location,{radius_sql},l.use_spheroid) AS within {from} {filter} ORDER BY a,b");
                let actual = run(&sql);
                assert_eq!(actual.len(), kept.len(), "{fusion:?} {sql}: multiplicity");
                for (actual, row) in actual.iter().zip(&kept) {
                    assert_eq!(
                        actual[..4].join("\t"),
                        key(row),
                        "{fusion:?} {sql}: row identity"
                    );
                    let expected = match within(row) {
                        None => "\\N",
                        Some(true) => "true",
                        Some(false) => "false",
                    };
                    assert_eq!(actual[4], expected, "{fusion:?} {sql}: {}", key(row));
                }
            }
            let joined = format!("{head} FROM authored_left l JOIN authored_right r ON l.k=r.k AND ST_DWithin({lazy_left},r.location,{radius_sql},l.use_spheroid) {filter} ORDER BY a,b");
            let wanted: Vec<_> = kept
                .iter()
                .filter(|row| within(row) == Some(true))
                .map(|row| key(row))
                .collect();
            assert!(filter.contains("IS NULL") || !wanted.is_empty());
            assert_eq!(
                run(&joined)
                    .iter()
                    .map(|row| row.join("\t"))
                    .collect::<Vec<_>>(),
                wanted,
                "{fusion:?} {joined}"
            );
        }
        eprintln!(
            "PASS {fusion:?}: {} frozen rows in per-row modes; all, spheroid-only, sphere-only and NULL-mode frames; Distance, DWithin and ON join; NULL-radius operand demand",
            frozen.len()
        );
    }
}

fn frozen_points() -> Vec<Value> {
    include_str!("../../../../tests/fixtures/geography-point/base.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn session() -> QuerySession {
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
}

fn check_casts(session: &mut QuerySession, frozen: &[Value], casts: &[(&str, &str, &str, i32)]) {
    for &(case, x, y, srid) in casts {
        let sql = format!("SELECT ST_SetSRID(ST_MakePoint({x},{y}),{srid})::geography AS g");
        let mut rows = session
            .execute(&sql, &LocalFileCatalog::new(), ResultGeometryEncoding::Ewkb)
            .unwrap();
        let mut output = Vec::new();
        write_tsv(&rows.export_host().unwrap(), &mut output).unwrap();
        let expected = frozen.iter().find(|row| row["id"] == case).unwrap();
        assert_eq!(
            String::from_utf8(output).unwrap().lines().nth(1),
            Some(
                expected["row"]["ewkb"]
                    .as_str()
                    .unwrap()
                    .to_uppercase()
                    .as_str()
            ),
            "{case}"
        );
    }
}

const POINT: &str = "ST_SetSRID(ST_MakePoint(1,2),4326)::geography";
const OTHER: &str = "ST_SetSRID(ST_MakePoint(1,2),4269)::geography";

fn check_mixed(session: &mut QuerySession, frozen: &[Value], cases: &[(&str, String)]) {
    let mut files = LocalFileCatalog::new();
    files
        .insert_csv(
            "authored_left",
            root().join("authored_left.csv"),
            CsvSourceOptions::new(
                CsvGeometry::Wkt {
                    column: "location".into(),
                },
                4326,
            ),
        )
        .unwrap();
    for &(case, ref sql) in cases {
        let expected = frozen.iter().find(|row| row["id"] == case).unwrap();
        match session.execute(sql, &files, ResultGeometryEncoding::Ewkb) {
            Ok(mut result) => {
                assert_eq!(expected["sqlstate"], "00000", "{case}");
                let mut output = Vec::new();
                write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
                assert_eq!(
                    String::from_utf8(output).unwrap(),
                    "distance_m\n\\N\n",
                    "{case}"
                );
            }
            Err(error) => {
                let status = error
                    .stage_failure()
                    .and_then(|failure| failure.native_status())
                    .unwrap_or_else(|| panic!("{case}: {error:?}"));
                assert_eq!(
                    cugeo_geometry_execution::data::c_abi::cugeo_geometry_cudf_status_sqlstate(
                        status
                    ),
                    expected["sqlstate"].as_str(),
                    "{case}: {error}"
                );
            }
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn explicit_geography_construction_preserves_sealed_bytes_and_null_demand() {
    let frozen = frozen_points();
    let mut session = session();
    check_casts(
        &mut session,
        &frozen,
        &[
            ("cast/0", "0", "0", 0),
            ("cast/1", "1", "2", 0),
            ("cast/2", "'-0'::float8", "'-0'::float8", 4326),
            ("cast/3", "181", "91", 4326),
            ("cast/4", "-541", "-271", 4326),
            ("cast/5", "1e20", "1e20", 4326),
        ],
    );
    check_mixed(
        &mut session,
        &frozen,
        &[
            (
                "mixed-null/distance",
                format!("SELECT ST_Distance(NULL::geography,{OTHER}) AS distance_m"),
            ),
            (
                "null-mode/distance",
                format!("SELECT ST_Distance({POINT},{OTHER},NULL::boolean) AS distance_m"),
            ),
        ],
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY, CUGEO_PROJ_LIBRARY; run tools/live_tests.py"]
fn explicit_geography_construction_resolves_other_crs() {
    let frozen = frozen_points();
    let mut session = session();
    check_casts(&mut session, &frozen, &[("cast/11", "1", "2", 4269)]);
    check_mixed(
        &mut session,
        &frozen,
        &[
            (
                "mixed/distance",
                format!("SELECT ST_Distance({POINT},{OTHER}) AS distance_m"),
            ),
            (
                "mixed-empty/distance",
                format!("SELECT ST_Distance(geometry::geography,{OTHER}) AS distance_m FROM authored_left WHERE id=3"),
            ),
        ],
    );
    let error = session
        .execute(
            "SELECT ST_SetSRID(ST_MakePoint(1,2),3857)::geography",
            &LocalFileCatalog::new(),
            ResultGeometryEncoding::Ewkb,
        )
        .err()
        .expect("projected cast error");
    let failure = error.stage_failure().unwrap();
    assert_eq!(
        failure.native_status(),
        Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_INVALID_GEOGRAPHY_CRS)
    );
    assert_eq!(
        cugeo_geometry_execution::data::c_abi::cugeo_geometry_cudf_status_sqlstate(
            failure.native_status().unwrap()
        ),
        Some("22023")
    );
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_distance_diffuse_sweep_matches_frozen_modes() {
    let distances: Vec<Value> =
        serde_json::from_slice(&fs::read(root().join("distances.json")).unwrap()).unwrap();
    let expected: Vec<_> = distances
        .into_iter()
        .map(|row| serde_json::json!({"case":"diffuse", "row":row}))
        .collect();
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = QuerySession::new(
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
        });
        let mut files = LocalFileCatalog::new();
        for side in ["left", "right"] {
            files
                .insert_csv(
                    format!("points_{side}"),
                    root().join(format!("distance_{side}.csv")),
                    CsvSourceOptions::new(
                        CsvGeometry::Wkt {
                            column: "location".into(),
                        },
                        4326,
                    ),
                )
                .unwrap();
        }
        // EWKB's independent wire model verifies that the cast preserves stored axes.
        for (name, flags, coordinates) in [
            ("z/lr", 0xa0000001u32, vec![10.0f64, 20.0, 100.0]),
            ("m/lr", 0x60000001u32, vec![10.0f64, 20.0, 100.0]),
            ("zm/lr", 0xe0000001u32, vec![10.0f64, 20.0, 100.0, 7.0]),
        ] {
            let mut bytes = vec![1u8];
            bytes.extend(flags.to_le_bytes());
            bytes.extend(4326u32.to_le_bytes());
            for coordinate in coordinates {
                bytes.extend(coordinate.to_le_bytes());
            }
            let expected = hex(&bytes);
            let mut result = session
                .execute(
                    &format!(
                        "SELECT geometry::geography AS g FROM points_left WHERE name='{name}'"
                    ),
                    &files,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let mut output = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
            assert_eq!(
                String::from_utf8(output).unwrap(),
                format!("g\n{expected}\n"),
                "{name}"
            );
            let retained = session.register_result(&result, &[]).unwrap();
            let mut stored = LocalFileCatalog::new();
            stored
                .insert_registered(FileRelation::new("stored").unwrap(), retained)
                .unwrap();
            let mut result = session
                .execute(
                    "SELECT g FROM stored",
                    &stored,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let mut output = Vec::new();
            write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
            assert_eq!(
                String::from_utf8(output).unwrap(),
                format!("g\n{expected}\n"),
                "retained {name}"
            );
        }
        let sql = "SELECT l.id,l.name,ST_Distance(l.geometry::geography,r.geometry::geography,false) AS sphere_meters,ST_Distance(l.geometry::geography,r.geometry::geography,true) AS spheroid_meters FROM points_left l JOIN points_right r ON l.id=r.id";
        let mut result = session
            .execute(sql, &files, ResultGeometryEncoding::Ewkb)
            .unwrap();
        let mut output = Vec::new();
        write_tsv(&result.export_host().unwrap(), &mut output).unwrap();
        compare("diffuse", &String::from_utf8(output).unwrap(), &expected);
        let error = session
            .execute(
                "SELECT geometry FROM points_left WHERE name='z/lr'",
                &files,
                ResultGeometryEncoding::Ewkb,
            )
            .err()
            .expect("planar source retains XY admission");
        assert_eq!(
            error
                .stage_failure()
                .and_then(|failure| failure.native_status()),
            Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE)
        );
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(text, "{byte:02X}").unwrap();
    }
    text
}

fn tsv_rows(result: &cugeo_geometry_execution::grouped_request::GroupedHostResult) -> Vec<String> {
    let mut output = Vec::new();
    write_tsv(result, &mut output).unwrap();
    let mut rows: Vec<_> = String::from_utf8(output)
        .unwrap()
        .lines()
        .skip(1)
        .map(str::to_owned)
        .collect();
    rows.sort();
    rows
}

fn host_arrow_source(
    session: &mut QuerySession,
    result: &mut cugeo_geometry_execution::query_cli::SessionResult,
    entries: Option<&[(&str, &str)]>,
) -> Result<
    cugeo_geometry_execution::native_grouped_request::RegisteredTable,
    cugeo_geometry_execution::query_cli::LocalFileQueryError,
> {
    use cugeo_geometry_execution::data::arrow::{copy_schema, release_schema, ArrowStreamReader};
    use cugeo_geometry_execution::native_grouped_request::HostResultTable;
    let table = std::sync::Arc::new(result.export_host_table(None).unwrap());
    let stream = HostResultTable::arrow_stream(&table).unwrap();
    // SAFETY: the reader takes ownership of the live host stream.
    let mut reader = unsafe { ArrowStreamReader::of_array_stream(stream) };
    let mut schema = reader.schema().unwrap();
    let declared = if let Some(entries) = entries {
        let mut metadata = (entries.len() as i32).to_le_bytes().to_vec();
        for (key, value) in entries {
            for text in [key, value] {
                metadata.extend((text.len() as i32).to_le_bytes());
                metadata.extend(text.as_bytes());
            }
        }
        // SAFETY: this schema uniquely owns two live fields. The replacement is
        // copied while metadata lives, then the original pointer is restored before release.
        unsafe {
            assert_eq!(schema.n_children, 2);
            let field = &mut **schema.children.add(1);
            let previous = field.metadata;
            field.metadata = metadata.as_ptr().cast();
            let declared = copy_schema(&schema).unwrap();
            (**schema.children.add(1)).metadata = previous;
            release_schema(&mut schema);
            declared
        }
    } else {
        schema
    };
    session
        .register_arrow_batches(declared, &[], false, || reader.pull())
        .map_err(|error| match error {
            cugeo_geometry_execution::native_grouped_request::ArrowBatchesError::Registration(
                error,
            ) => error,
            cugeo_geometry_execution::native_grouped_request::ArrowBatchesError::Producer(
                error,
            ) => {
                panic!("host Arrow producer: {error}")
            }
        })
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn native_geography_arrow_roundtrips_keep_logical_edges_and_whole_rows() {
    use cugeo_geometry_execution::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
    };
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/eager-files");
    let frozen: Vec<Value> =
        serde_json::from_slice(&fs::read(fixture.join("points.json")).unwrap()).unwrap();
    let mut expected: Vec<_> = frozen
        .iter()
        .map(|row| {
            let ewkb = row["wkb"].as_str().map_or_else(
                || "\\N".to_owned(),
                |wkb| {
                    // Point EWKB adds the explicit stored SRID; coordinates are frozen input bytes.
                    format!("0101000020E6100000{}", &wkb[10..]).to_uppercase()
                },
            );
            format!("{}\t{ewkb}", row["id"])
        })
        .collect();
    expected.sort();
    assert!(!expected.is_empty());
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
        let mut session = QuerySession::new(
            bootstrap,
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
        });
        let mut files = LocalFileCatalog::new();
        files
            .insert_file("np", fixture.join("native-point.parquet"))
            .unwrap();
        for encoding in [
            ResultGeometryEncoding::Auto,
            ResultGeometryEncoding::GeoArrow,
            ResultGeometryEncoding::IsoWkb,
        ] {
            for cast in [
                "geometry::geography",
                "ST_SetSRID(geometry,4326)::geography",
            ] {
                let mut result = session
                    .execute(
                        &format!("SELECT payload,{cast} AS gg FROM np"),
                        &files,
                        encoding,
                    )
                    .unwrap();
                let extension = if encoding == ResultGeometryEncoding::IsoWkb {
                    "geoarrow.wkb"
                } else {
                    "geoarrow.point"
                };
                let schema = result.arrow_schema().unwrap();
                // SAFETY: the exported schema owns the two selected fields.
                let metadata = super::device_export_live::metadata(unsafe {
                    (**schema.schema().children.add(1)).metadata
                });
                assert_eq!(metadata["ARROW:extension:name"], extension);
                assert_eq!(metadata["spatial-cudf.logical-type"], "geography");
                let facts: Value =
                    serde_json::from_str(&metadata["ARROW:extension:metadata"]).unwrap();
                assert_eq!(facts["edges"], "spherical");
                for host_arrow in [false, true] {
                    let registered = if host_arrow {
                        host_arrow_source(&mut session, &mut result, None).unwrap()
                    } else {
                        session.register_result(&result, &[]).unwrap()
                    };
                    let mut stored = LocalFileCatalog::new();
                    stored
                        .insert_registered(FileRelation::new("stored").unwrap(), registered)
                        .unwrap();
                    let mut rows = session
                        .execute(
                            "SELECT payload,gg FROM stored",
                            &stored,
                            ResultGeometryEncoding::Ewkb,
                        )
                        .unwrap();
                    assert_eq!(
                        tsv_rows(&rows.export_host().unwrap()),
                        expected,
                        "{fusion:?} {encoding:?} {cast} host={host_arrow}"
                    );
                }
                let legacy = [
                    ("ARROW:extension:name", extension),
                    (
                        "ARROW:extension:metadata",
                        r#"{"crs":"4326","crs_type":"srid"}"#,
                    ),
                    ("spatial-cudf.logical-type", "geography"),
                ];
                let registered =
                    host_arrow_source(&mut session, &mut result, Some(&legacy)).unwrap();
                let mut stored = LocalFileCatalog::new();
                stored
                    .insert_registered(FileRelation::new("stored").unwrap(), registered)
                    .unwrap();
                let mut rows = session
                    .execute(
                        "SELECT payload,gg FROM stored",
                        &stored,
                        ResultGeometryEncoding::Ewkb,
                    )
                    .unwrap();
                assert_eq!(
                    tsv_rows(&rows.export_host().unwrap()),
                    expected,
                    "implicit geography edges {fusion:?} {encoding:?}"
                );
                let schema = rows.arrow_schema().unwrap();
                // SAFETY: the exported schema owns the two selected fields.
                let metadata = super::device_export_live::metadata(unsafe {
                    (**schema.schema().children.add(1)).metadata
                });
                let facts: Value =
                    serde_json::from_str(&metadata["ARROW:extension:metadata"]).unwrap();
                assert_eq!(facts["edges"], "spherical");
                for (edges, geography, status) in [
                    ("planar", true, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT),
                    ("spherical", false, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
                    ("vincenty", true, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
                ] {
                    let facts = format!(r#"{{"edges":"{edges}","crs":"4326","crs_type":"srid"}}"#);
                    let mut entries = vec![
                        ("ARROW:extension:name", extension),
                        ("ARROW:extension:metadata", facts.as_str()),
                    ];
                    if geography {
                        entries.push(("spatial-cudf.logical-type", "geography"));
                    }
                    let error = host_arrow_source(&mut session, &mut result, Some(&entries))
                        .expect_err("contradictory or unsupported edge declaration");
                    assert_eq!(
                        error
                            .stage_failure()
                            .and_then(|failure| failure.native_status()),
                        Some(status),
                        "{fusion:?} {encoding:?}: {edges} geography={geography}"
                    );
                }
            }
        }
    }
    NativeQueryBootstrap::from_process_env()
        .unwrap()
        .trim_io_pinned_cache(0)
        .unwrap();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wkb_geography_cast_preserves_frozen_point_axes() {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/srid-label-rows");
    let manifest: Value =
        serde_json::from_slice(&fs::read(fixture.join("manifest.json")).unwrap()).unwrap();
    let reference = manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "zm_base")
        .unwrap();
    let mut expected: Vec<String> = reference["answer"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| matches!(row[0].as_i64(), Some(101 | 102 | 103 | 107 | 110)))
        .map(|row| {
            let hex = row[1]
                .as_str()
                .map(|encoded| {
                    let mut bytes: Vec<u8> = encoded
                        .as_bytes()
                        .chunks_exact(2)
                        .map(|pair| {
                            u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap()
                        })
                        .collect();
                    assert_eq!(bytes[0], 1);
                    if u32::from_le_bytes(bytes[1..5].try_into().unwrap()) & 0x20000000 != 0 {
                        bytes[5..9].copy_from_slice(&4326u32.to_le_bytes());
                    }
                    hex(&bytes)
                })
                .unwrap_or_else(|| "\\N".into());
            format!("{}\t{hex}", row[0])
        })
        .collect();
    let expected_iso: Vec<_> = expected
        .iter()
        .map(|row| {
            let (id, value) = row.split_once('\t').unwrap();
            if value == "\\N" {
                return format!("{id}\t\\N");
            }
            let bytes: Vec<u8> = value
                .as_bytes()
                .chunks_exact(2)
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect();
            let kind = u32::from_le_bytes(bytes[1..5].try_into().unwrap());
            let iso_type = 1u32
                + 1000 * u32::from(kind & 0x80000000 != 0)
                + 2000 * u32::from(kind & 0x40000000 != 0);
            let mut iso = vec![1u8];
            iso.extend(iso_type.to_le_bytes());
            iso.extend(&bytes[9..]);
            format!("{id}\t{}", hex(&iso))
        })
        .collect();
    expected.sort();
    assert!(!expected.is_empty());
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = QuerySession::new(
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
        });
        let mut files = LocalFileCatalog::new();
        files
            .insert_file("t_zm", fixture.join("t_zm.parquet"))
            .unwrap();
        let mut raw = session
            .execute(
                "SELECT id,g FROM t_zm WHERE id IN (101,102,103,107,110)",
                &files,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap();
        let table = session.register_result(&raw, &[]).unwrap();
        let mut stored = LocalFileCatalog::new();
        stored
            .insert_registered(FileRelation::new("p").unwrap(), table)
            .unwrap();
        let declared = host_arrow_source(
            &mut session,
            &mut raw,
            Some(&[
                ("ARROW:extension:name", "geoarrow.wkb"),
                (
                    "ARROW:extension:metadata",
                    r#"{"crs":"4326","crs_type":"srid"}"#,
                ),
            ]),
        )
        .unwrap();
        stored
            .insert_registered(FileRelation::new("declared").unwrap(), declared)
            .unwrap();
        stored
            .insert_file("t_zm", fixture.join("t_zm.parquet"))
            .unwrap();
        session
            .execute(
                "SELECT id,ST_X(ST_GeomFromWKB(g)) AS x FROM p",
                &stored,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap();
        // One-argument ST_GeomFromWKB lets each record decide its SRID, so
        // its geography names no uniform EWKB field CRS; every row still
        // carries SRID 4326.
        let statements = [
            ("SELECT id,ST_GeomFromWKB(g)::geography AS gg FROM p", Value::Null),
            ("SELECT id,ST_SetSRID(ST_GeomFromWKB(g),4326)::geography AS gg FROM p", "4326".into()),
            ("WITH d AS (SELECT id,ST_GeomFromWKB(g) AS g FROM p) SELECT id,ST_SetSRID(g,4326)::geography AS gg FROM d", "4326".into()),
            ("SELECT id,g::geography AS gg FROM declared", "4326".into()),
            ("SELECT id,ST_SetSRID(g,4326)::geography AS gg FROM declared", "4326".into()),
            ("SELECT id,ST_SetSRID(ST_GeomFromWKB(g),4326)::geography AS gg FROM t_zm WHERE id IN (101,102,103,107,110) ORDER BY id", "4326".into()),
        ];
        for (sql, field_crs) in statements {
            let mut result = session
                .execute(sql, &stored, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("{sql}: {error}"));
            let schema = result.arrow_schema().unwrap();
            // SAFETY: the live result schema owns its two exported fields.
            let field = unsafe { &**schema.schema().children.add(1) };
            let metadata = super::device_export_live::metadata(field.metadata);
            assert_eq!(metadata["ARROW:extension:name"], "geoarrow.wkb");
            let extension: Value =
                serde_json::from_str(&metadata["ARROW:extension:metadata"]).unwrap();
            assert_eq!(extension["edges"], "spherical");
            assert_eq!(extension["crs"], field_crs, "{fusion:?}: {sql}");
            let actual = tsv_rows(&result.export_host().unwrap());
            assert_eq!(actual, expected, "{fusion:?}: {sql}");
            let retained = session.register_result(&result, &[]).unwrap();
            let mut catalog = LocalFileCatalog::new();
            catalog
                .insert_registered(FileRelation::new("retained").unwrap(), retained)
                .unwrap();
            let mut result = session
                .execute(
                    "SELECT id,gg FROM retained",
                    &catalog,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let actual = tsv_rows(&result.export_host().unwrap());
            assert_eq!(actual, expected, "retained {fusion:?}: {sql}");
        }
        for (sql, encoding) in [
            (
                "SELECT id,ST_GeomFromWKB(g)::geography AS gg,g AS raw FROM p",
                ResultGeometryEncoding::Ewkb,
            ),
            (
                "SELECT id,ST_GeomFromWKB(g)::geography AS gg FROM p",
                ResultGeometryEncoding::IsoWkb,
            ),
        ] {
            let mut result = session.execute(sql, &stored, encoding).unwrap();
            let host = result.export_host().unwrap();
            let mut actual: Vec<_> = if encoding == ResultGeometryEncoding::IsoWkb {
                use cugeo_geometry_execution::data::HostColumnValues;
                let HostColumnValues::Int64(ids) = host.columns()[0].values() else {
                    panic!("expected integer IDs");
                };
                let column = &host.columns()[1];
                let HostColumnValues::Binary(values) = column.values() else {
                    panic!("expected WKB bytes");
                };
                ids.iter()
                    .enumerate()
                    .map(|(row, id)| {
                        let hex = if column.validity().is_some_and(|validity| validity[row] == 0) {
                            "\\N".to_owned()
                        } else {
                            hex(&values[row])
                        };
                        format!("{id}\t{hex}")
                    })
                    .collect()
            } else {
                let mut output = Vec::new();
                write_tsv(&host, &mut output).unwrap();
                String::from_utf8(output)
                    .unwrap()
                    .lines()
                    .skip(1)
                    .map(str::to_owned)
                    .collect()
            };
            actual.sort();
            let mut wanted = expected_iso.clone();
            if encoding == ResultGeometryEncoding::Ewkb {
                wanted = expected
                    .iter()
                    .map(|row| {
                        let id = row.split_once('\t').unwrap().0;
                        let iso = expected_iso
                            .iter()
                            .find(|iso| iso.split_once('\t').unwrap().0 == id)
                            .unwrap()
                            .split_once('\t')
                            .unwrap()
                            .1;
                        let raw = if iso == "\\N" {
                            iso.to_owned()
                        } else {
                            format!(r"\\x{}", iso.to_lowercase())
                        };
                        format!("{row}\t{raw}")
                    })
                    .collect();
            }
            wanted.sort();
            assert_eq!(actual, wanted, "raw retention {fusion:?}: {sql}");
            if encoding == ResultGeometryEncoding::IsoWkb {
                let arrow = host_arrow_source(&mut session, &mut result, None).unwrap();
                let mut external = LocalFileCatalog::new();
                external
                    .insert_registered(FileRelation::new("external").unwrap(), arrow)
                    .unwrap();
                let mut exported = session
                    .execute(
                        "SELECT id,gg FROM external",
                        &external,
                        ResultGeometryEncoding::Ewkb,
                    )
                    .unwrap();
                assert_eq!(
                    tsv_rows(&exported.export_host().unwrap()),
                    expected,
                    "host Arrow retained {fusion:?}"
                );
                let table = session.register_result(&result, &[]).unwrap();
                let mut catalog = LocalFileCatalog::new();
                catalog
                    .insert_registered(FileRelation::new("iso").unwrap(), table)
                    .unwrap();
                let mut result = session
                    .execute(
                        "SELECT id,gg FROM iso",
                        &catalog,
                        ResultGeometryEncoding::Ewkb,
                    )
                    .unwrap();
                let actual = tsv_rows(&result.export_host().unwrap());
                assert_eq!(actual, expected, "ISO retained {fusion:?}");
            }
        }
        let mut result = session.execute("SELECT id,ST_GeomFromWKB(g)::geography AS zero_srid,ST_GeomFromWKB(g,4326)::geography AS explicit_srid FROM p",
            &stored, ResultGeometryEncoding::Ewkb).unwrap();
        let actual = tsv_rows(&result.export_host().unwrap());
        let mut wanted: Vec<_> = expected
            .iter()
            .map(|row| format!("{row}\t{}", row.split_once('\t').unwrap().1))
            .collect();
        wanted.sort();
        assert_eq!(actual, wanted, "mixed WKB policies {fusion:?}");
        let mut result = session
            .execute(
                "SELECT id,ST_X(ST_GeomFromWKB(g)) AS x FROM p",
                &stored,
                ResultGeometryEncoding::Ewkb,
            )
            .unwrap();
        let actual = tsv_rows(&result.export_host().unwrap());
        let mut wanted: Vec<_> = expected
            .iter()
            .map(|row| {
                let (id, value) = row.split_once('\t').unwrap();
                let x = if matches!(id, "107" | "110") {
                    "\\N".to_owned()
                } else {
                    let bytes: Vec<u8> = value[18..34]
                        .as_bytes()
                        .chunks_exact(2)
                        .map(|pair| {
                            u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap()
                        })
                        .collect();
                    f64::from_le_bytes(bytes.try_into().unwrap()).to_string()
                };
                format!("{id}\t{x}")
            })
            .collect();
        wanted.sort();
        assert_eq!(actual, wanted, "ordinary planar projection {fusion:?}");
        for sql in [
            "SELECT id,ST_GeomFromWKB(g)::geography AS gg,ST_X(ST_GeomFromWKB(g)) AS x FROM p",
            "SELECT id,ST_GeomFromWKB(g)::geography AS gg FROM p ORDER BY ST_GeomFromWKB(g),id",
        ] {
            let error = session
                .execute(sql, &stored, ResultGeometryEncoding::Ewkb)
                .err()
                .expect("a planar decode must not flatten a geography result");
            assert_eq!(
                error
                    .stage_failure()
                    .and_then(|failure| failure.native_status()),
                Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE)
            );
        }
        for sql in [
            "SELECT id,CASE WHEN id < 0 THEN ST_Distance(ST_SetSRID(ST_GeomFromWKB(g),3857)::geography,ST_MakePoint(0,0)::geography) END AS gg FROM p",
            "SELECT id,ST_SetSRID(ST_GeomFromWKB(g),3857)::geography AS gg FROM p WHERE id=110",
        ] {
            let mut result = session.execute(sql, &stored, ResultGeometryEncoding::Ewkb).unwrap();
            let actual = tsv_rows(&result.export_host().unwrap());
            let mut wanted: Vec<_> = expected.iter().filter(|row| !sql.contains("id=110") || row.starts_with("110\t"))
                .map(|row| format!("{}\t\\N", row.split_once('\t').unwrap().0)).collect();
            wanted.sort();
            assert_eq!(actual, wanted, "demand {fusion:?}: {sql}");
        }
        let error = session
            .execute(
                "SELECT id,ST_SetSRID(ST_GeomFromWKB(g),4326) AS geom FROM p",
                &stored,
                ResultGeometryEncoding::Ewkb,
            )
            .err()
            .expect("ordinary planar axis-preserving output remains refused");
        assert_eq!(
            error
                .stage_failure()
                .and_then(|failure| failure.native_status()),
            Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE)
        );
    }
    NativeQueryBootstrap::from_process_env()
        .unwrap()
        .trim_io_pinned_cache(0)
        .unwrap();
}

/// Row 1's planar leaf raises a row error before its Geography leaf runs, and
/// LIMIT keeps only row 2 (contracts/limit.md "Row-level errors"), so the
/// Geography call never evaluates row 1. Its arc has antipodal endpoints, a
/// capability refusal (`CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH`) wherever row 1 is evaluated.
/// Row 2's planar leaf is NULL, so every sum is NULL.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geography_calls_skip_rows_an_earlier_call_raised_on() {
    let directory =
        std::env::temp_dir().join(format!("sx-geography-replay-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    for (name, rows) in [
        (
            "arcs",
            "1,\"LINESTRING(0 0,180 0)\"\n2,\"LINESTRING(0 0,1 0)\"\n",
        ),
        ("early_error", "1,POINT(0 0)\n2,\n"),
        ("rhs", "1,POINT(0 0)\n2,POINT(0 0)\n"),
    ] {
        fs::write(
            directory.join(format!("{name}.csv")),
            format!("id,location\n{rows}"),
        )
        .unwrap();
    }
    let earlier = "ST_Distance(ST_GeomFromWKB(e.g,4326),ST_GeomFromWKB(r.other,4269))";
    let within = |arguments: &str| {
        format!("+CASE WHEN ST_DWithin(a.g,r.natural,{arguments}) THEN 0.0 ELSE 1.0 END")
    };
    let leaves = [
        String::new(),
        "+ST_Distance(a.g,r.natural)".to_owned(),
        "+ST_Distance(a.g,r.natural,false)".to_owned(),
        "+ST_Distance(a.g,r.natural,a.id<0)".to_owned(),
        within("1.0"),
        within("1.0,false"),
        within("a.id::float8"),
        within("a.id::float8,true"),
        within("1.0,a.id<0"),
        within("a.id::float8,a.id<0"),
        "+ST_Distance(a.g,r.natural,a.id>1)".to_owned(),
        "+ST_Distance(a.g,r.natural,ST_IsEmpty(e.g))".to_owned(),
        within("a.id::float8,a.id>1"),
        within("a.id::float8,ST_IsEmpty(e.g)"),
    ];
    let from = "FROM arcs a JOIN early_error e ON a.id=e.id JOIN rhs r ON a.id=r.id";
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        let mut session = session().with_select_options(SelectOptions {
            fusion,
            ..Default::default()
        });
        let mut raw = LocalFileCatalog::new();
        let mut typed = LocalFileCatalog::new();
        for (name, projection) in [
            ("arcs", "geometry::geography AS g"),
            ("early_error", "geometry AS g"),
            (
                "rhs",
                "geometry::geography AS natural,ST_SetSRID(geometry,4269) AS other",
            ),
        ] {
            raw.insert_csv(
                name,
                directory.join(format!("{name}.csv")),
                CsvSourceOptions::new(
                    CsvGeometry::Wkt {
                        column: "location".into(),
                    },
                    4326,
                ),
            )
            .unwrap();
            let result = session
                .execute(
                    &format!("SELECT id,{projection} FROM {name}"),
                    &raw,
                    ResultGeometryEncoding::Ewkb,
                )
                .unwrap();
            let registered = session.register_result(&result, &[]).unwrap();
            typed
                .insert_registered(FileRelation::new(name).unwrap(), registered)
                .unwrap();
        }
        let error = session
            .execute(
                &format!("SELECT a.id,ST_Distance(a.g,r.natural,false) AS d {from} WHERE a.id=1"),
                &typed,
                ResultGeometryEncoding::Ewkb,
            )
            .err()
            .expect("row 1's arc is refused where it is evaluated");
        assert_eq!(
            error
                .stage_failure()
                .and_then(|failure| failure.native_status()),
            Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH),
            "{fusion:?} row 1 alone"
        );
        // A NULL mode decides row 1 without an earlier mark, so its arc is
        // never evaluated; row 2 touches the right Point.
        let null_mode = "CASE WHEN a.id=1 THEN NULL::boolean ELSE a.id>1 END";
        let sql = format!("SELECT a.id,ST_Distance(a.g,r.natural,{null_mode}) AS d,ST_DWithin(a.g,r.natural,a.id::float8,{null_mode}) AS w FROM arcs a JOIN rhs r ON a.id=r.id ORDER BY a.id");
        let mut result = session
            .execute(&sql, &typed, ResultGeometryEncoding::Ewkb)
            .unwrap_or_else(|error| panic!("{fusion:?} {sql}: {error:?}"));
        let rows = tsv_rows(&result.export_host().unwrap());
        assert_eq!(rows.len(), 2, "{fusion:?} {sql}");
        assert_eq!(rows[0], "1\t\\N\t\\N", "{fusion:?} {sql}");
        let fields: Vec<_> = rows[1].split('\t').collect();
        assert_eq!(fields[0], "2", "{fusion:?} {sql}");
        assert_eq!(fields[1].parse::<f64>().unwrap(), 0.0, "{fusion:?} {sql}");
        assert_eq!(fields[2], "true", "{fusion:?} {sql}");
        for leaf in &leaves {
            let sql = format!("SELECT a.id,{earlier}{leaf} AS d {from} ORDER BY a.id DESC LIMIT 1");
            let mut result = session
                .execute(&sql, &typed, ResultGeometryEncoding::Ewkb)
                .unwrap_or_else(|error| panic!("{fusion:?} {sql}: {error:?}"));
            assert_eq!(
                tsv_rows(&result.export_host().unwrap()),
                vec!["2\t\\N".to_owned()],
                "{fusion:?} {sql}"
            );
        }
    }
    fs::remove_dir_all(directory).unwrap();
}
