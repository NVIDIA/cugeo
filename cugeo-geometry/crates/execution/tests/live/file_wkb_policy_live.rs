#![cfg(feature = "cudf-request")]
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-SRID scalar answers are retained pinned SQL captures; source encodings
//! supply NULL, EMPTY and duplicate inputs independently.

use super::wkb_decode_live::{answer, crs};
use cugeo_geometry_execution::{
    failure::RefusalClass,
    file_query::{FileQueryStage, RejectionLayer},
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
use std::{fmt::Write as _, fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn raw_wkb_queries() -> [&'static str; 5] {
    [
        "SELECT geometry,ST_GeomFromWKB(geometry) AS g FROM src",
        "SELECT geometry,ST_GeomFromWKB(geometry,0) AS g FROM src",
        "SELECT geometry,ST_GeomFromWKB(geometry,4326) AS g FROM src",
        "SELECT ST_GeomFromWKB(geometry) AS a,ST_GeomFromWKB(geometry,0) AS b FROM src",
        "SELECT ST_GeomFromWKB(geometry,0) AS a,ST_GeomFromWKB(geometry,4326) AS b FROM src",
    ]
}

fn fixture() -> serde_json::Value {
    serde_json::from_slice(
        &fs::read(root().join("../../tests/fixtures/srid-label/manifest.json")).unwrap(),
    )
    .unwrap()
}

fn execute(
    catalog: &LocalFileCatalog,
    fusion: Fusion,
    sql: String,
) -> Result<
    cugeo_geometry_execution::grouped_request::GroupedHostResult,
    cugeo_geometry_execution::query_cli::LocalFileQueryError,
> {
    eprintln!("file policy {fusion:?}: {sql}");
    execute_local_file_query_with_options(
        &LocalFileQueryRequest {
            sql,
            sql_path: root().join("../../tests/fixtures/srid-label/manifest.json"),
            file_catalog: catalog.clone(),
        },
        &NativeQueryBootstrap::from_process_env().unwrap(),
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

fn tsv(result: &cugeo_geometry_execution::grouped_request::GroupedHostResult) -> String {
    let mut bytes = Vec::new();
    write_tsv(result, &mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}

/// Reads a Binary `geometry` column under each requested label: `None` is
/// unary record-labelled decode, `Some(srid)` the literal label, which
/// overrides the source declaration and any encoded SRID. `rows` are the
/// expected `(id, kind)` rows; a `point` labelled 3857 is the fixture's
/// `encoded_override_3857` answer.
fn check(catalog: LocalFileCatalog, id: &str, rows: &[(i64, &str)], requested: &[Option<i32>]) {
    let fixture = fixture();
    for fusion in [Fusion::Enabled, Fusion::Disabled] {
        for requested in requested {
            let label = requested.map_or(String::new(), |srid| format!(",{srid}"));
            let result = execute(
                &catalog,
                fusion,
                format!(
                    "SELECT {id} AS id,ST_GeomFromWKB(geometry{label}) AS g FROM src ORDER BY id"
                ),
            )
            .unwrap();
            assert_eq!(
                result
                    .columns()
                    .iter()
                    .map(|c| c.field().name.as_str())
                    .collect::<Vec<_>>(),
                ["id", "g"]
            );
            let srid = requested.unwrap_or(0);
            crs(&result, 1, *requested);
            let expected = rows.iter().fold(String::new(), |mut output, (id, kind)| {
                let value = if *kind == "null" {
                    "\\N".into()
                } else if srid == 3857 {
                    assert_eq!(*kind, "point");
                    answer(&fixture, "encoded_override_3857")
                } else {
                    answer(
                        &fixture,
                        &format!(
                            "set_{kind}_{}",
                            if srid == 0 { "zero" } else { "epsg_4326" }
                        ),
                    )
                };
                writeln!(output, "{id}\t{value}").unwrap();
                output
            });
            assert_eq!(tsv(&result), format!("id\tg\n{expected}"));
        }
        for sql in raw_wkb_queries() {
            let error = execute(&catalog, fusion, sql.into()).unwrap_err();
            assert_eq!(
                error.stage_failure().unwrap().stage(),
                FileQueryStage::PhysicalLowering
            );
            assert_eq!(error.layer(), Some(RejectionLayer::Planner));
            assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability));
            assert!(error.to_string().contains("src.geometry"), "{error}");
        }
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_literal_policies_override_header_crs() {
    for file in [
        "epsg.fgb",
        "non_epsg_authority.fgb",
        "wkt_only.fgb",
        "no_crs.fgb",
    ] {
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_file(
                "src",
                root().join("tests/fixtures/flatgeobuf/crs").join(file),
            )
            .unwrap();
        check(
            catalog,
            "id",
            &[(1, "point")],
            &[None, Some(0), Some(3857), Some(4326)],
        );
    }
}

/// SRID-0 CSV exposes Binary `geometry`: literal labels override encoded
/// SRIDs, including EWKT/EWKB SRIDs that disagree with the declaration or lie
/// outside the int4 range. CSV declared 3857 exposes typed Geometry: its rows
/// read at SRID 3857 directly and through unary `ST_GeomFromWKB`, and a
/// literal label relabels them to the captured `geometry_relabel_point_*`
/// answers.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn csv_literal_policies_override_text_and_hex_srid() {
    let directory = std::env::temp_dir().join(format!("csv-wkb-policy-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let csv = |name: &str, geometry: &CsvGeometry, text: &str, srid: i32| {
        let path = directory.join(format!("{name}.csv"));
        fs::write(&path, text).unwrap();
        let mut catalog = LocalFileCatalog::new();
        catalog
            .insert_csv("src", &path, CsvSourceOptions::new(geometry.clone(), srid))
            .unwrap();
        catalog
    };
    let fixture = fixture();
    let labels = [Some(0), Some(3857), Some(4326)];
    for (name, geometry, text, plain) in [
        ("wkt", CsvGeometry::Wkt { column: "g".into() }, "id,g\n1,SRID=0;POINT(1 2)\n2,\n3,SRID=0;POINT(1 2)\n4,POINT EMPTY\n", "id,g\n1,POINT(1 2)\n2,\n3,POINT(1 2)\n"),
        ("hex", CsvGeometry::HexWkb { column: "g".into() }, "id,g\n1,010100002000000000000000000000f03f0000000000000040\n2,\n3,010100002000000000000000000000f03f0000000000000040\n4,0101000000000000000000f87f000000000000f87f\n", "id,g\n1,0101000000000000000000f03f0000000000000040\n2,\n3,0101000000000000000000f03f0000000000000040\n"),
        ("point", CsvGeometry::PointXy { x: "x".into(), y: "y".into() }, "id,x,y\n1,1,2\n2,,\n3,1,2\n", "id,x,y\n1,1,2\n2,,\n3,1,2\n"),
    ] {
        let rows = if name == "point" { &[(1, "point"), (2, "null"), (3, "point")][..] }
            else { &[(1, "point"), (2, "null"), (3, "point"), (4, "empty")][..] };
        check(csv(name, &geometry, text, 0), "id", rows, &[None, Some(0), Some(4326)]);
        let encoded = text.lines().take(4).collect::<Vec<_>>().join("\n") + "\n";
        if name != "point" {
            let overridden = encoded.replace("SRID=0;", "SRID=4326;")
                .replace("010100002000000000", "0101000020e6100000");
            check(csv(name, &geometry, &overridden, 0), "id", &rows[..3], &labels);
            let catalog = csv("unary-encoded", &geometry, &overridden, 0);
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                for (query, runtime) in [
                    ("SELECT ST_GeomFromWKB(geometry) AS g FROM src", true),
                    ("SELECT geometry,ST_GeomFromWKB(geometry) AS g FROM src", false),
                ] {
                    let error = execute(&catalog, fusion, query.into()).unwrap_err();
                    let failure = error.stage_failure().unwrap();
                    if runtime {
                        assert_eq!(failure.native_status(), Some(cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE), "{error}");
                        assert_eq!(failure.layer(), RejectionLayer::Native);
                    } else {
                        assert_eq!(failure.stage(), FileQueryStage::PhysicalLowering);
                        assert_eq!(failure.layer(), RejectionLayer::Planner);
                    }
                    assert_eq!(error.refusal_class(), Some(RefusalClass::MissingCapability), "{error}");
                    assert_eq!(error.sqlstate(), Some("0A000"), "{error}");
                }
            }
        }
        if name == "wkt" {
            for prefix in ["2147483648", "99999999999999"] {
                let text = encoded.replace("SRID=0;", &format!("SRID={prefix};"));
                check(csv(name, &geometry, &text, 0), "id", &rows[..3], &labels);
            }
        }
        let typed = csv(name, &geometry, plain, 3857);
        let expected = rows[..3].iter().fold(String::new(), |mut output, (id, kind)| {
            let value = if *kind == "null" { "\\N".into() } else { answer(&fixture, "encoded_override_3857") };
            writeln!(output, "{id}\t{value}").unwrap();
            output
        });
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for read in ["geometry", "ST_GeomFromWKB(geometry)"] {
                let result = execute(&typed, fusion, format!("SELECT id AS id,{read} AS g FROM src ORDER BY id")).unwrap();
                crs(&result, 1, Some(3857));
                assert_eq!(tsv(&result), format!("id\tg\n{expected}"), "{read}");
            }
            for (srid, name) in [(0, "zero"), (3857, "3857"), (4326, "epsg_4326"), (-1, "negative")] {
                let result = execute(&typed, fusion, format!("SELECT id AS id,ST_GeomFromWKB(geometry,{srid}) AS g FROM src ORDER BY id")).unwrap();
                crs(&result, 1, Some(srid.max(0)));
                let relabelled = answer(&fixture, &format!("geometry_relabel_point_{name}"));
                let expected = rows[..3].iter().fold(String::new(), |mut output, (id, kind)| {
                    let value = if *kind == "null" { "\\N" } else { relabelled.as_str() };
                    writeln!(output, "{id}\t{value}").unwrap();
                    output
                });
                assert_eq!(tsv(&result), format!("id\tg\n{expected}"), "{srid}");
            }
        }
    }
    fs::remove_dir_all(&directory).ok();
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shapefile_literal_policies_and_mixed_refusal() {
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file(
            "src",
            root().join("tests/fixtures/shapefile/srid_points.shp"),
        )
        .unwrap();
    check(
        catalog,
        "\"ID\"",
        &[(1, "point"), (2, "null"), (3, "point")],
        &[None, Some(0), Some(4326)],
    );
}

/// GeoJSON scalar/SRID answers are captured in fixtures/geojson-discovery.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geojson_identity_reads_and_literal_labels() {
    let directory = root().join("tests/fixtures/geojson-discovery");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join("manifest.json")).unwrap()).unwrap();
    let documents = manifest["documents"].as_array().unwrap();
    assert!(!documents.is_empty());
    for document in documents {
        let file = document["file"].as_str().unwrap();
        let mut catalog = LocalFileCatalog::new();
        catalog.insert_file("src", directory.join(file)).unwrap();
        let projections = document["projections"].as_array().unwrap();
        assert!(!projections.is_empty(), "{file}");
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for projection in projections {
                let sql = projection["sql"].as_str().unwrap();
                let result = execute(&catalog, fusion, sql.into()).unwrap();
                let columns: Vec<_> = projection["columns"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|c| c.as_str().unwrap())
                    .collect();
                for (index, srids) in projection["srids"].as_array().unwrap().iter().enumerate() {
                    match srids.as_array().unwrap().as_slice() {
                        [] => {}
                        [srid] => crs(&result, index, Some(srid.as_i64().unwrap() as i32)),
                        many => panic!("{file}: {sql}: column {index} has SRIDs {many:?}"),
                    }
                }
                let text = tsv(&result);
                let mut lines = text.lines();
                assert_eq!(
                    lines.next(),
                    Some(columns.join("\t").as_str()),
                    "{file}: {sql}"
                );
                let mut actual: Vec<_> = lines.map(str::to_owned).collect();
                let mut expected: Vec<_> = projection["rows"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|row| {
                        row.as_array()
                            .unwrap()
                            .iter()
                            .map(|cell| cell.as_str().unwrap_or("\\N"))
                            .collect::<Vec<_>>()
                            .join("\t")
                    })
                    .collect();
                actual.sort();
                expected.sort();
                assert_eq!(actual, expected, "{file}: {sql} ({fusion:?})");
            }
        }
    }
}
