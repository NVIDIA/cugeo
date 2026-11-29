// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A `.fgb` path is a query source: the header columns become typed columns
//! and the features a Binary `geometry` column that SQL decodes with
//! `ST_GeomFromWKB` (the FlatGeobuf decode runs on the device). Binary decode
//! has Unknown CRS, so compiled queries cannot prove row SRIDs and read every
//! feature even when the file has a packed R-tree. The reader retains its
//! bbox-selection support. The oracle is the fixture generator's feature list
//! (`fixtures/flatgeobuf/expected.json`, checked against GDAL) and its
//! byte-exact `expected_native.tsv`. Full multipolygon output uses
//! `expected_geometry.tsv`; CRS controls use the retained independent
//! importer/constructor rows in `fixtures/flatgeobuf/crs/`.

use crate::failure_codes;
use cugeo_geometry_execution::failure::RefusalClass;
use std::fmt::Write as _;

use cugeo_geometry_execution::{
    data::HostColumnValues,
    file_query::{FileQueryStage, RejectionLayer},
    grouped_request::GroupedHostResult,
    query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use failure_codes::{codes, Codes};
use std::{fs, path::Path, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/flatgeobuf")
}

fn expected_json() -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(fixtures().join("expected.json")).unwrap()).unwrap()
}

fn query(relation: &str, path: &Path, sql: &str) -> Result<GroupedHostResult, LocalFileQueryError> {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file(relation, path).unwrap();
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: fixtures().join(format!("{relation}.sql")),
        file_catalog,
    };
    execute_local_file_query(&request, &bootstrap)
}

const BOX_SQL: &str = r#"SELECT p.id AS id, p.name AS name
FROM pts p
WHERE ST_Intersects(ST_GeomFromWKB(p.geometry),
  ST_GeomFromText('POLYGON ((10 10, 40 10, 40 30, 10 30, 10 10))'))
ORDER BY id ASC
LIMIT 1000"#;

/// Ids and names of the points in the closed box [10, 40] x [10, 30].
fn box_oracle() -> Vec<(i32, String)> {
    let json = expected_json();
    let mut rows = Vec::new();
    for feature in json["fixtures"]["points.fgb"]["features"]
        .as_array()
        .unwrap()
    {
        let Some(wkt) = feature["wkt"].as_str() else {
            continue;
        };
        let coordinates = wkt
            .strip_prefix("POINT (")
            .and_then(|rest| rest.strip_suffix(')'))
            .unwrap();
        let mut parts = coordinates.split(' ').map(|v| v.parse::<f64>().unwrap());
        let (x, y) = (parts.next().unwrap(), parts.next().unwrap());
        if (10.0..=40.0).contains(&x) && (10.0..=30.0).contains(&y) {
            let properties = &feature["properties"];
            rows.push((
                i32::try_from(properties["id"].as_i64().unwrap()).unwrap(),
                properties["name"].as_str().unwrap().to_owned(),
            ));
        }
    }
    rows.sort();
    rows
}

fn box_rows(result: &GroupedHostResult) -> Vec<(i32, String)> {
    let columns = result.columns();
    let HostColumnValues::Int32(ids) = columns[0].values() else {
        panic!("id is INT32");
    };
    let names = columns[1].text_values().unwrap();
    ids.iter().copied().zip(names.iter().cloned()).collect()
}

/// The same box query over indexed and unindexed files returns the oracle
/// rows. Unknown CRS keeps both reads complete; the Filter selects the box.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_box_query_matches_with_and_without_an_index() {
    let expected = box_oracle();
    assert!(expected.len() > 3, "the oracle selects several points");
    for file in ["points.fgb", "points_noindex.fgb"] {
        let result = query("pts", &fixtures().join(file), BOX_SQL)
            .unwrap_or_else(|error| panic!("{file} box query must execute: {error}"));
        assert_eq!(box_rows(&result), expected, "{file}");
    }
}

/// Feature 0 of points.fgb (outside the box) is corrupted. Unknown CRS
/// prevents index pruning, so every query reads that feature and raises the
/// source error naming it. The intact box query retains the independent
/// oracle rows. A geometry read only through ST_GeomFromWKB decodes with
/// malformed rows admitted, with or without a LIMIT, so by the
/// `cugeo_geometry_cudf_flatgeobuf_source_read` contract
/// (backends/cudf/include/cugeo/geometry/cudf/api.h) the properties read
/// reports the malformed feature as IO_ERROR, as a read without a geometry
/// does.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_unknown_crs_does_not_skip_corrupt_features() {
    let result = query("pts", &fixtures().join("points.fgb"), BOX_SQL).unwrap();
    assert_eq!(box_rows(&result), box_oracle());
    let mut bytes = fs::read(fixtures().join("points.fgb")).unwrap();
    let header = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    // 200 features, node size 16: 200 + 13 + 1 nodes of 40 bytes.
    let feature_count = 200_usize;
    let nodes = feature_count + feature_count.div_ceil(16) + 1;
    let index = 12 + header;
    // Leaf 0 is feature 0 at data offset 0 (the Hilbert-first point, id 18
    // at (93.3183, 8.0067)).
    let leaf = index + (nodes - feature_count) * 40;
    let min_x = f64::from_le_bytes(bytes[leaf..leaf + 8].try_into().unwrap());
    let offset = u64::from_le_bytes(bytes[leaf + 32..leaf + 40].try_into().unwrap());
    assert!(min_x > 90.0 && offset == 0, "fixture layout changed");
    let feature = index + nodes * 40;
    bytes[feature + 4..feature + 8].copy_from_slice(&0xFFFF_FFF0_u32.to_le_bytes());
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("points_corrupt_feature0.fgb");
    fs::write(&path, bytes).unwrap();

    let unlimited = BOX_SQL.strip_suffix("\nLIMIT 1000").unwrap();
    for sql in [unlimited, BOX_SQL, "SELECT p.id AS id FROM pts p"] {
        let error =
            query("pts", &path, sql).expect_err("Unknown CRS requires reading the corrupt feature");
        assert_eq!(
            codes(&error),
            Some(Codes {
                stage: FileQueryStage::InputLoad,
                layer: RejectionLayer::Native,
                native_status: Some("CUGEO_GEOMETRY_CUDF_IO_ERROR"),
                refusal_class: None,
            }),
            "{sql}: {error}"
        );
        assert!(
            error.to_string().contains("invalid FlatGeobuf feature 0"),
            "{sql}: {error}"
        );
    }
    fs::remove_file(&path).unwrap();
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        use std::fmt::Write;
        write!(text, "{byte:02x}").unwrap();
        text
    })
}

/// Int, String, Double, Long, Bool, Short, Float, DateTime and Json header
/// columns project with their nulls, byte-exact against the native oracle.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_scalar_columns_project() {
    let result = query(
        "pts",
        &fixtures().join("points.fgb"),
        "SELECT p.id, p.name, p.value, p.big, p.flag, p.small, p.ratio, p.stamp, p.meta FROM pts p",
    )
    .unwrap_or_else(|error| panic!("FlatGeobuf projection must execute: {error}"));
    assert_eq!(result.row_count(), 200);
    let tsv = fs::read_to_string(fixtures().join("expected_native.tsv")).unwrap();
    let oracle = |field: &str, row: usize| -> String {
        let prefix = format!("value\tpoints.fgb\t{row}\t{field}\t");
        tsv.lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("oracle points.fgb {row} {field}"))
            .to_owned()
    };
    let columns = result.columns();
    let fields = [
        "id", "name", "value", "big", "flag", "small", "ratio", "stamp", "meta",
    ];
    for (column, field) in columns.iter().zip(fields) {
        assert_eq!(column.field().name, field);
        for row in 0..200 {
            let valid = column.validity().is_none_or(|validity| validity[row] != 0);
            let got = if !valid {
                "null".to_owned()
            } else {
                match column.values() {
                    HostColumnValues::Int32(values) => format!("i:{}", values[row]),
                    HostColumnValues::Int64(values) => format!("i:{}", values[row]),
                    HostColumnValues::Boolean(values) => format!("b:{}", values[row]),
                    HostColumnValues::Float64(values) => {
                        format!("f:{}", hex(&values[row].to_le_bytes()))
                    }
                    HostColumnValues::Text(values) => {
                        format!("s:{}", hex(values[row].as_bytes()))
                    }
                    HostColumnValues::Binary(values) => format!("x:{}", hex(&values[row])),
                }
            };
            assert_eq!(got, oracle(field, row), "row {row} {field}");
        }
    }
    let types: Vec<_> = columns
        .iter()
        .map(|column| column.field().value_type.data.clone())
        .collect();
    use cugeo_geometry_plan::DataType;
    assert!(matches!(types[0], DataType::Int32));
    assert!(matches!(types[3], DataType::Int64));
    assert!(matches!(types[4], DataType::Boolean));
    assert!(matches!(types[5], DataType::Int32));
    assert!(matches!(types[6], DataType::Float64));
}

/// Every ring of a WKT MULTIPOLYGON (shells and holes alike).
fn rings(wkt: &str) -> Vec<Vec<(f64, f64)>> {
    let body = wkt.strip_prefix("MULTIPOLYGON ").unwrap();
    let mut depth = 0;
    let mut ring = String::new();
    let mut rings = Vec::new();
    for character in body.chars() {
        match character {
            '(' => {
                depth += 1;
                ring.clear();
            }
            ')' => {
                if depth == 3 {
                    rings.push(
                        ring.split(',')
                            .map(|pair| {
                                let mut values =
                                    pair.split_whitespace().map(|v| v.parse::<f64>().unwrap());
                                (values.next().unwrap(), values.next().unwrap())
                            })
                            .collect(),
                    );
                }
                depth -= 1;
            }
            _ if depth == 3 => ring.push(character),
            _ => {}
        }
    }
    rings
}

/// Even-odd point in multipolygon over all rings: exact for the fixtures'
/// disjoint polygons with holes inside their shells and probes off every edge.
fn contains(rings: &[Vec<(f64, f64)>], (x, y): (f64, f64)) -> bool {
    let mut inside = false;
    for ring in rings {
        for edge in ring.windows(2) {
            let ((x0, y0), (x1, y1)) = (edge[0], edge[1]);
            if (y0 > y) != (y1 > y) && x < x0 + (y - y0) * (x1 - x0) / (y1 - y0) {
                inside = !inside;
            }
        }
    }
    inside
}

fn join(regions: &Path, sql: &str) -> Result<GroupedHostResult, LocalFileQueryError> {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("pts", fixtures().join("points.fgb"))
        .unwrap();
    file_catalog.insert_file("mp", regions).unwrap();
    let request = LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: fixtures().join("join.sql"),
        file_catalog,
    };
    execute_local_file_query(&request, &bootstrap)
}

const JOIN_SQL: &str = r#"SELECT m.id AS mid, p.id AS pid, p.name AS name
FROM mp m JOIN pts p
  ON ST_Intersects(ST_GeomFromWKB(m.geometry), ST_GeomFromWKB(p.geometry))
"#;

/// A point-in-multipolygon join of the 200 points against multipolygons
/// whose holes sit in first, second and third polygons: a hole attributed
/// to the wrong polygon (or dropped) changes which points a multipolygon
/// contains. The unindexed copy adds a NULL and an EMPTY feature.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_multipolygon_holes_keep_their_polygons() {
    let json = expected_json();
    // Some point ids and names are NULL (never both): the pair identifies
    // a point up to duplicates, so rows compare as sorted multisets.
    type Key = (Option<i32>, Option<String>);
    let points: Vec<(Key, (f64, f64))> = json["fixtures"]["points.fgb"]["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|feature| {
            let wkt = feature["wkt"].as_str().unwrap();
            let mut values = wkt
                .strip_prefix("POINT (")
                .and_then(|rest| rest.strip_suffix(')'))
                .unwrap()
                .split(' ')
                .map(|v| v.parse::<f64>().unwrap());
            (
                (
                    feature["properties"]["id"]
                        .as_i64()
                        .map(|id| i32::try_from(id).unwrap()),
                    feature["properties"]["name"].as_str().map(str::to_owned),
                ),
                (values.next().unwrap(), values.next().unwrap()),
            )
        })
        .collect();
    for file in ["multipolygons.fgb", "multipolygons_noindex.fgb"] {
        let mut expected = Vec::new();
        let mut in_holes = 0;
        for feature in json["fixtures"][file]["features"].as_array().unwrap() {
            let id = i32::try_from(feature["properties"]["id"].as_i64().unwrap()).unwrap();
            let rings = feature["wkt"].as_str().map(rings).unwrap_or_default();
            for (key, point) in &points {
                if contains(&rings, *point) {
                    expected.push((id, key.clone()));
                } else if rings
                    .iter()
                    .any(|ring| contains(std::slice::from_ref(ring), *point))
                {
                    in_holes += 1;
                }
            }
        }
        expected.sort_unstable();
        assert!(
            expected.len() > 5 && in_holes > 3,
            "{file}: the oracle exercises shells and holes"
        );
        let result = join(&fixtures().join(file), JOIN_SQL)
            .unwrap_or_else(|error| panic!("{file} join must execute: {error}"));
        let columns = result.columns();
        let (HostColumnValues::Int32(mids), HostColumnValues::Int32(pids)) =
            (columns[0].values(), columns[1].values())
        else {
            panic!("ids are INT32");
        };
        let names = columns[2].text_values().unwrap();
        let valid = |column: usize, row: usize| {
            columns[column]
                .validity()
                .is_none_or(|validity| validity[row] != 0)
        };
        let mut got: Vec<(i32, Key)> = (0..mids.len())
            .map(|row| {
                (
                    mids[row],
                    (
                        valid(1, row).then_some(pids[row]),
                        valid(2, row).then(|| names[row].clone()),
                    ),
                )
            })
            .collect();
        got.sort_unstable();
        assert_eq!(got, expected, "{file}");
    }
}

/// Z or M ordinates decode but do not execute: the query is refused.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_z_geometry_is_refused() {
    let error = join(&fixtures().join("polygons_z.fgb"), JOIN_SQL)
        .expect_err("XYZ polygons do not execute");
    assert_eq!(
        codes(&error),
        Some(Codes {
            stage: FileQueryStage::InputLoad,
            layer: RejectionLayer::Native,
            native_status: Some("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
            refusal_class: Some(RefusalClass::MissingCapability),
        }),
        "{error}"
    );
    // The refusal names its reason.
    assert!(error.to_string().contains("Z or M ordinates"), "{error}");
}

/// A text equality on a FlatGeobuf relation is not pushed into the read (a
/// FlatGeobuf read has no scan filter): the complete read plus the Filter
/// selects the same rows as the oracle.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_text_equality_filters_after_a_complete_read() {
    let json = expected_json();
    let features = json["fixtures"]["points.fgb"]["features"]
        .as_array()
        .unwrap();
    // A (non-ASCII) name shared by several features, a unique one and one
    // that matches none.
    for name in ["Zürich", "pt-018", "nobody"] {
        let mut expected: Vec<Option<i32>> = features
            .iter()
            .filter(|feature| feature["properties"]["name"].as_str() == Some(name))
            .map(|feature| {
                feature["properties"]["id"]
                    .as_i64()
                    .map(|id| i32::try_from(id).unwrap())
            })
            .collect();
        expected.sort_unstable();
        let result = query(
            "pts",
            &fixtures().join("points.fgb"),
            &format!("SELECT p.id AS id FROM pts p WHERE p.name = '{name}'"),
        )
        .unwrap_or_else(|error| panic!("text equality on {name} must execute: {error}"));
        let column = &result.columns()[0];
        let HostColumnValues::Int32(ids) = column.values() else {
            panic!("id is INT32");
        };
        let mut got: Vec<Option<i32>> = (0..ids.len())
            .map(|row| {
                column
                    .validity()
                    .is_none_or(|validity| validity[row] != 0)
                    .then_some(ids[row])
            })
            .collect();
        got.sort_unstable();
        assert_eq!(got, expected, "name = {name}");
        let want = match name {
            "Zürich" => 18,
            "pt-018" => 1,
            _ => 0,
        };
        assert_eq!(expected.len(), want, "oracle rows for {name}");
    }
}

/// Overwrites the header's features_count (FlatBuffer field 8) in place.
fn patch_features_count(bytes: &mut [u8], value: u64) {
    let read_u32 = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let table = 12 + read_u32(12) as usize;
    let soffset = i32::from_le_bytes(bytes[table..table + 4].try_into().unwrap());
    let vtable = usize::try_from(table as i64 - i64::from(soffset)).unwrap();
    let slot = vtable + 4 + 2 * 8;
    let field = u16::from_le_bytes(bytes[slot..slot + 2].try_into().unwrap()) as usize;
    assert_ne!(field, 0, "features_count is stored");
    bytes[table + field..table + field + 8].copy_from_slice(&value.to_le_bytes());
}

/// A header count of 0 is unknown in FlatGeobuf: discovery reports no row
/// count, so an expected-row assertion is refused rather than compared with
/// 0, while the query itself reads (and counts) every feature.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_unknown_feature_count_refuses_row_assertions() {
    let mut bytes = fs::read(fixtures().join("points_noindex.fgb")).unwrap();
    patch_features_count(&mut bytes, 0);
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("points_unknown_count.fgb");
    fs::write(&path, bytes).unwrap();
    let result = query("pts", &path, "SELECT p.id AS id FROM pts p")
        .unwrap_or_else(|error| panic!("an unknown count still reads: {error}"));
    assert_eq!(result.row_count(), 200);

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file("pts", &path).unwrap();
    let request = LocalFileQueryRequest {
        sql: "SELECT p.id AS id FROM pts p".to_owned(),
        sql_path: fixtures().join("pts.sql"),
        file_catalog,
    };
    for expected in [0, 200] {
        let error =
            cugeo_geometry_execution::query_cli::execute_local_file_query_with_expected_rows(
                &request,
                &bootstrap,
                &[("pts", expected)],
            )
            .expect_err("an unknown count has no row assertion");
        // A request the caller cannot make: no query stage raised it and no
        // code classifies it, so the diagnostic is what names the cause.
        assert_eq!(codes(&error), None, "{error}");
        assert!(error.to_string().contains("unknown row count"), "{error}");
    }
    fs::remove_file(&path).unwrap();
}

fn int_pairs(result: &GroupedHostResult) -> Vec<(i32, i32)> {
    let columns = result.columns();
    let (HostColumnValues::Int32(a), HostColumnValues::Int32(b)) =
        (columns[0].values(), columns[1].values())
    else {
        panic!("ids are INT32");
    };
    let mut pairs: Vec<(i32, i32)> = a.iter().copied().zip(b.iter().copied()).collect();
    pairs.sort_unstable();
    pairs
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_unbound_crs_keeps_complete_geometry_and_payload() {
    let cases = fs::read_to_string(fixtures().join("crs/cases.tsv")).unwrap();
    let mut checked = 0;
    for line in cases.lines() {
        let case: Vec<_> = line.split('\t').collect();
        assert_eq!(case.len(), 7);
        if case[2] != "0" {
            continue;
        }
        let result = query(
            "src",
            &fixtures().join("crs").join(case[0]),
            "SELECT s.id, s.payload, ST_GeomFromWKB(s.geometry) AS g FROM src s ORDER BY s.id",
        )
        .unwrap_or_else(|error| panic!("{}: {error}", case[0]));
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let text = String::from_utf8(tsv).unwrap();
        let payload: Vec<_> = case[6]
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
        let want = format!(
            "{}\t{}\t{}\n",
            case[5],
            String::from_utf8(payload).unwrap(),
            case[4].to_uppercase()
        );
        assert_eq!(text.split_once('\n').unwrap().1, want, "{}", case[0]);
        checked += 1;
    }
    assert_ne!(checked, 0);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_full_multipolygons_keep_null_empty_and_ring_membership() {
    let expected = fs::read_to_string(fixtures().join("expected_geometry.tsv")).unwrap();
    assert!(!expected.is_empty());
    let result = query(
        "mp",
        &fixtures().join("multipolygons_noindex.fgb"),
        "SELECT m.id, ST_GeomFromWKB(m.geometry) AS g FROM mp m ORDER BY m.id",
    )
    .unwrap_or_else(|error| panic!("full geometry projection: {error}"));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let text = String::from_utf8(tsv).unwrap();
    let mut want = String::new();
    for line in expected.lines() {
        let (id, geometry) = line.split_once('\t').unwrap();
        writeln!(
            want,
            "{id}\t{}",
            if geometry == "null" {
                "\\N".to_owned()
            } else {
                geometry.to_uppercase()
            }
        )
        .unwrap();
    }
    assert_eq!(text.split_once('\n').unwrap().1, want);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_point_and_region_mix_executes() {
    let filtered = query(
        "mix",
        &fixtures().join("mixed_point_region.fgb"),
        "SELECT m.id AS id, m.id AS same FROM mix m WHERE ST_Intersects(ST_GeomFromWKB(m.geometry), \
         ST_GeomFromText('POLYGON ((-6 0, 2 0, 2 8, -6 8, -6 0))'))",
    )
    .unwrap_or_else(|error| panic!("mixed filter must execute: {error}"));
    assert_eq!(int_pairs(&filtered), vec![(1, 1), (2, 2), (3, 3)]);
}

/// Unknown headers declare every family; a self-join of the mixed column is
/// the region x region SPATIAL_JOIN over its decoded rows (Point rows family
/// 1), whose rows decide. Expected pairs: DuckDB spatial (1.5.5) over the
/// same file, `[(1, 2)]` (Point (1 2) lies in polygon 2).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn flatgeobuf_point_and_region_mix_self_join_executes() {
    let pairs = query(
        "mix",
        &fixtures().join("mixed_point_region.fgb"),
        "SELECT a.id AS a, b.id AS b FROM mix a JOIN mix b \
         ON a.id < b.id AND ST_Intersects(ST_GeomFromWKB(a.geometry), ST_GeomFromWKB(b.geometry))",
    )
    .unwrap_or_else(|error| panic!("mixed self-join must execute: {error}"));
    assert_eq!(int_pairs(&pairs), vec![(1, 2)]);
}
