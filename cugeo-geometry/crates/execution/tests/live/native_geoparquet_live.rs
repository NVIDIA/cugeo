// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]
//! Native GeoParquet file queries against the pinned member models written by
//! tools/native_geoarrow_file_fixture.py, including duplicate payload keys.

use cugeo_geometry_execution::{
    file_query::ResultGeometryEncoding,
    grouped_request::GroupedRequestLimits,
    native_grouped_request::{
        NativeGroupedRequestRuntime, NativeGroupedResources, NativeGroupedRuntimeConfig,
    },
    query_cli::{write_tsv, NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{FileRelation, FileSource, LocalFileCatalog},
};
use cugeo_geometry_plan::{Axes, DataType, Family};
use std::{fs, path::PathBuf, process::Command};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../backends/cudf/tests/fixtures/native_geoarrow")
}
fn cases() -> Vec<serde_json::Value> {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(&fs::read_to_string(root().join("expected.json")).unwrap()).unwrap();
    assert!(!cases.is_empty(), "the native fixture lists no cases");
    cases
}
fn text(value: &serde_json::Value) -> String {
    value.as_str().map_or_else(|| "\\N".into(), str::to_owned)
}
fn hex(value: &serde_json::Value) -> String {
    text(value).to_uppercase()
}
fn rows(case: &serde_json::Value) -> &[serde_json::Value] {
    case["rows"].as_array().unwrap()
}
fn expected(case: &serde_json::Value) -> Vec<String> {
    let rows = rows(case);
    rows.iter()
        .zip(rows.iter().rev())
        .map(|(row, other)| {
            format!(
                "{}\t{}\t{}\t{}\t{}",
                row["id"],
                text(&row["label"]),
                hex(&row["ewkb_srid"]),
                hex(&other["ewkb"]),
                hex(&row["ewkb_srid"])
            )
        })
        .collect()
}
fn assert_rows(output: &str, mut want: Vec<String>) {
    let mut got = output
        .lines()
        .skip(1)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
}
fn cli(case: &str, sql: &str, chunked: bool, csv: Option<(&str, &str, &str)>) -> (String, String) {
    let directory =
        std::env::temp_dir().join(format!("cugeo-native-query-{}-{case}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let query = directory.join("query.sql");
    fs::write(&query, sql).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"));
    command.args([
        "--sql",
        query.to_str().unwrap(),
        "--table",
        &format!("n={}", root().join(format!("{case}.parquet")).display()),
    ]);
    if let Some((relation, file, geometry)) = csv {
        command.args([
            "--csv",
            &format!("{relation}={}", root().join(file).display()),
            geometry,
        ]);
    }
    if chunked {
        command
            .env("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", "3")
            .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1");
    }
    let output = command.output().unwrap();
    fs::remove_dir_all(directory).unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "{case}: {stderr}");
    (String::from_utf8(output.stdout).unwrap(), stderr)
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn native_geoparquet_six_families_keep_full_rows_and_point_bounded_associations() {
    let mut families = std::collections::BTreeSet::new();
    for case in cases().iter().filter(|case| case["axes"] == "XY") {
        families.insert(case["family"].as_str().unwrap().to_owned());
        let name = case["name"].as_str().unwrap();
        let (output, _) = cli(
            name,
            "SELECT id, label, geom, other, ST_GeomFromWKB(geom) AS identity FROM n",
            false,
            None,
        );
        assert_rows(&output, expected(case));
        let mut groups = std::collections::BTreeMap::new();
        for (row, other) in rows(case).iter().zip(rows(case).iter().rev()) {
            let entry = groups
                .entry((row["id"].as_i64().unwrap(), text(&row["label"])))
                .or_insert((0_u64, [None::<u64>; 3]));
            entry.0 += 1;
            for (sum, points) in entry.1.iter_mut().zip([
                row["npoints"].as_u64(),
                other["npoints"].as_u64(),
                row["npoints"].as_u64(),
            ]) {
                if let Some(points) = points {
                    *sum = Some(sum.unwrap_or(0) + points);
                }
            }
        }
        let wanted = groups
            .into_iter()
            .map(|((id, label), (count, sums))| {
                let sums =
                    sums.map(|sum| sum.map_or_else(|| "\\N".into(), |value| value.to_string()));
                format!(
                    "{id}\t{label}\t{count}\t{}\t{}\t{}",
                    sums[0], sums[1], sums[2]
                )
            })
            .collect();
        let (output, profile) = cli(name,
            "SELECT id, label, COUNT(*) AS n, SUM(ST_NPoints(geom)) AS a, SUM(ST_NPoints(other)) AS b, SUM(ST_NPoints(ST_GeomFromWKB(wkb))) AS c FROM n GROUP BY id, label", true, None);
        assert_rows(&output, wanted);
        let reads = profile
            .lines()
            .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
            .filter(|event| event["stage"] == "parquet_read")
            .count();
        if case["family"] == "point" {
            assert!(reads > 1, "{name}: bounded read was not reached: {profile}");
        }
    }
    assert_eq!(families.len(), 6, "all six standard families must execute");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn native_geoparquet_filter_and_mixed_csv_join_keep_occurrences_and_members() {
    let cases = cases();
    let case = cases
        .iter()
        .find(|case| case["name"] == "multipolygon-XY")
        .unwrap();
    let (output, _) = cli(
        "multipolygon-XY",
        "SELECT id, label, geom, other, ST_GeomFromWKB(geom) AS identity FROM n WHERE id = 0",
        false,
        None,
    );
    let wanted = expected(case)
        .into_iter()
        .zip(rows(case))
        .filter(|(_, row)| row["id"] == 0)
        .map(|(line, _)| line)
        .collect();
    assert_rows(&output, wanted);
    let (output, _) = cli(
        "multipolygon-XY",
        "SELECT n.id, n.label, n.geom, tags.tag FROM n JOIN tags ON n.id = tags.id",
        false,
        Some(("tags", "tags.csv", "none")),
    );
    let mut wanted = Vec::new();
    for row in rows(case) {
        let tags: &[&str] = match row["id"].as_i64().unwrap() {
            0 => &["first", "duplicate"],
            1 => &["one"],
            2 => &["two"],
            _ => unreachable!(),
        };
        for tag in tags {
            wanted.push(format!(
                "{}\t{}\t{}\t{tag}",
                row["id"],
                text(&row["label"]),
                hex(&row["ewkb_srid"])
            ));
        }
    }
    assert_rows(&output, wanted);
    let sql = fs::read_to_string(root().join("mixed-spatial.sql")).unwrap();
    let (output, _) = cli(
        "point-XY",
        &sql,
        false,
        Some(("p", "points.csv", "point:x,y")),
    );
    let wanted = fs::read_to_string(root().join("mixed-spatial.tsv")).unwrap();
    assert_rows(&output, wanted.lines().map(str::to_owned).collect());
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn native_geoparquet_catalog_distinguishes_declared_and_unknown_axes() {
    let library = PathBuf::from(std::env::var_os("CUGEO_GEOMETRY_CUDF_LIBRARY").unwrap());
    let config = NativeGroupedRuntimeConfig::new(NativeGroupedResources::phase4_development());
    // SAFETY: the live gate supplies the exact built image from this source tree.
    let mut runtime = unsafe { NativeGroupedRequestRuntime::load(library, config) }.unwrap();
    for case in cases() {
        let mut files = LocalFileCatalog::new();
        files
            .insert_file(
                "n",
                root().join(format!("{}.parquet", case["name"].as_str().unwrap())),
            )
            .unwrap();
        let discovered = runtime
            .discover_local_file_catalog(
                cugeo_geometry_execution::file_query::sql_source_assignments(&files).unwrap(),
                GroupedRequestLimits::default(),
            )
            .unwrap();
        let relation = &discovered.declarations()[0];
        for name in ["geom", "other"] {
            let field = relation
                .fields
                .iter()
                .find(|field| field.name == name)
                .unwrap();
            let DataType::Geometry(geometry) = &field.value_type.data else {
                panic!("not typed geometry: {field:?}")
            };
            let family = match case["family"].as_str().unwrap() {
                "point" => Family::Point,
                "linestring" => Family::LineString,
                "polygon" => Family::Polygon,
                "multipoint" => Family::MultiPoint,
                "multilinestring" => Family::MultiLineString,
                "multipolygon" => Family::MultiPolygon,
                other => panic!("unexpected fixture family {other}"),
            };
            assert_eq!(geometry.families, [family].into());
            let axes = match case["declared_axes"].as_str() {
                None => Axes::all(),
                Some("XY") => [Axes::XY].into(),
                Some("XYZ") => [Axes::XYZ].into(),
                Some("XYM") => [Axes::XYM].into(),
                Some("XYZM") => [Axes::XYZM].into(),
                _ => unreachable!(),
            };
            assert_eq!(geometry.axes, axes, "{}.{name}", case["name"]);
            assert_eq!(
                field.value_type.nullable,
                case["nullable"].as_bool().unwrap()
            );
            assert_eq!(
                discovered.geometry_srids().get(&("n".into(), name.into())),
                Some(&if name == "geom" { 4326 } else { 0 })
            );
        }
        assert_eq!(
            relation
                .fields
                .iter()
                .find(|field| field.name == "wkb")
                .unwrap()
                .value_type
                .data,
            DataType::Binary
        );
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn native_geoparquet_result_outlives_session_and_reopens_mutated_sources() {
    let directory = std::env::temp_dir().join(format!("cugeo-native-owner-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("n.parquet");
    fs::copy(root().join("multipolygon-XY.parquet"), &path).unwrap();
    let mut files = LocalFileCatalog::new();
    files.insert_file("n", &path).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut session = QuerySession::new(bootstrap.clone(), 0, SessionMemory::default()).unwrap();
    let prepared = session
        .prepare_geometry(
            &FileSource {
                path: path.clone(),
                format: None,
                options: Default::default(),
            },
            "geom",
        )
        .unwrap();
    let mut prepared_files = LocalFileCatalog::new();
    prepared_files
        .insert_prepared(FileRelation::new("n").unwrap(), &prepared)
        .unwrap();
    let mut retained = session
        .execute(
            "SELECT id, label, geom, other, ST_GeomFromWKB(geom) AS identity FROM n",
            &prepared_files,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    fs::copy(root().join("point-XY.parquet"), &path).unwrap();
    let error = session
        .execute(
            "SELECT geom FROM n",
            &prepared_files,
            ResultGeometryEncoding::Ewkb,
        )
        .err()
        .expect("a changed prepared source must fail");
    assert_eq!(
        crate::failure_codes::codes(&error).unwrap().native_status,
        Some("CUGEO_GEOMETRY_CUDF_IO_ERROR")
    );
    let mut fresh = session
        .execute(
            "SELECT id, label, geom, other, ST_GeomFromWKB(geom) AS identity FROM n",
            &files,
            ResultGeometryEncoding::Ewkb,
        )
        .unwrap();
    drop(prepared_files);
    drop(prepared);
    session.close();
    drop(session);
    fs::remove_dir_all(directory).unwrap();
    let cases = cases();
    for (result, name) in [(&mut retained, "multipolygon-XY"), (&mut fresh, "point-XY")] {
        let host = result.export_host().unwrap();
        let mut output = Vec::new();
        write_tsv(&host, &mut output).unwrap();
        assert_rows(
            &String::from_utf8(output).unwrap(),
            expected(cases.iter().find(|case| case["name"] == name).unwrap()),
        );
    }
    drop(retained);
    drop(fresh);
    assert!(bootstrap.trim_io_pinned_cache(0).unwrap() > 0);
}
