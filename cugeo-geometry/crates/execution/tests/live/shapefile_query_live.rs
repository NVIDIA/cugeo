// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A `.shp` path is a query source: the DBF attributes become typed columns
//! and the shapes a WKB-compatible `geometry` column that SQL decodes with
//! `ST_GeomFromWKB`. The oracle is the fixture generator's own record list
//! (`fixtures/shapefile/expected.json`), and PostgreSQL's rows for the
//! wide-decimal queries (`fixtures/shapefile-wide-decimal`).

use crate::failure_codes;

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use failure_codes::codes;
use std::{fs, path::PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shapefile")
}

const CENTER: (f64, f64) = (-111.76, 34.87);
const RADIUS: f64 = 0.1;

const SQL: &str = r#"SELECT p."ID" AS id, p."NAME" AS name,
  ST_Distance(ST_GeomFromWKB(p.geometry), ST_GeomFromText('POINT (-111.76 34.87)')) AS distance
FROM pts p
WHERE ST_DWithin(ST_GeomFromWKB(p.geometry), ST_GeomFromText('POINT (-111.76 34.87)'), 0.1)
ORDER BY distance ASC, id ASC
LIMIT 100"#;

fn expected() -> Vec<(i64, String, f64)> {
    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixtures().join("expected.json")).unwrap())
            .unwrap();
    let mut rows = Vec::new();
    for record in json["points"]["records"].as_array().unwrap() {
        if record["deleted"].as_bool().unwrap() {
            continue;
        }
        let wkt = record["wkt"].as_str().unwrap();
        let coordinates = wkt
            .strip_prefix("POINT (")
            .and_then(|rest| rest.strip_suffix(')'))
            .unwrap();
        let mut parts = coordinates.split(' ').map(|v| v.parse::<f64>().unwrap());
        let (x, y) = (parts.next().unwrap(), parts.next().unwrap());
        let distance = (x - CENTER.0).hypot(y - CENTER.1);
        if distance <= RADIUS {
            let attributes = &record["attributes"];
            rows.push((
                attributes["ID"].as_i64().unwrap(),
                attributes["NAME"].as_str().unwrap().to_owned(),
                distance,
            ));
        }
    }
    rows.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)));
    rows
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shapefile_points_answer_a_distance_query() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("pts", fixtures().join("points.shp"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: SQL.to_owned(),
        sql_path: fixtures().join("points.sql"),
        file_catalog,
    };
    let result = execute_local_file_query(&request, &bootstrap)
        .unwrap_or_else(|error| panic!("shapefile query must execute: {error}"));

    let expected = expected();
    assert!(expected.len() > 3, "the oracle selects several points");
    assert_eq!(result.row_count(), expected.len() as u64);
    let columns = result.columns();
    let names: Vec<&str> = columns.iter().map(|c| c.field().name.as_str()).collect();
    assert_eq!(names, ["id", "name", "distance"]);
    let ids = columns[0].int64_values().unwrap();
    let text = columns[1].text_values().unwrap();
    let cugeo_geometry_execution::data::HostColumnValues::Float64(distances) = columns[2].values()
    else {
        panic!("distance is FLOAT64");
    };
    for (row, (id, name, distance)) in expected.iter().enumerate() {
        assert_eq!(ids[row], *id, "row {row} id");
        assert_eq!(&text[row], name, "row {row} name (CP1252 decoded)");
        assert!(
            (distances[row] - distance).abs() <= 1e-12,
            "row {row} distance {} vs {distance}",
            distances[row]
        );
    }
}

/// One DBF column of each non-text scalar type — `N(4,0)` as INT32, `F` as
/// FLOAT64, `L` as BOOLEAN and `D` as DATE — imports, projects and exports
/// with its nulls, against the generator's own `numbers` records.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shapefile_int32_float64_boolean_and_date_columns_project() {
    use cugeo_geometry_execution::data::HostColumnValues;
    use cugeo_geometry_plan::DataType;

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("nums", fixtures().join("numbers.shp"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: r#"SELECT n."SMALL" AS small, n."F" AS f, n."OK" AS ok, n."DAY" AS day FROM nums n"#
            .to_owned(),
        sql_path: fixtures().join("numbers.sql"),
        file_catalog,
    };
    let result = execute_local_file_query(&request, &bootstrap)
        .unwrap_or_else(|error| panic!("shapefile projection must execute: {error}"));

    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixtures().join("expected.json")).unwrap())
            .unwrap();
    let records: Vec<&serde_json::Value> = json["numbers"]["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| !record["deleted"].as_bool().unwrap())
        .map(|record| &record["attributes"])
        .collect();
    assert_eq!(result.row_count(), records.len() as u64);
    let columns = result.columns();
    let types: Vec<&DataType> = columns
        .iter()
        .map(|column| &column.field().value_type.data)
        .collect();
    assert_eq!(
        types,
        [
            &DataType::Int32,
            &DataType::Float64,
            &DataType::Boolean,
            &DataType::Date
        ]
    );
    let valid = |column: usize, row: usize| {
        columns[column]
            .validity()
            .is_none_or(|validity| validity[row] != 0)
    };
    let (
        HostColumnValues::Int32(small),
        HostColumnValues::Float64(f),
        HostColumnValues::Boolean(ok),
        HostColumnValues::Int32(day),
    ) = (
        columns[0].values(),
        columns[1].values(),
        columns[2].values(),
        columns[3].values(),
    )
    else {
        panic!("INT32, FLOAT64, BOOLEAN and DATE (i32 days) host storage");
    };
    // The exact oracle is the generator's native TSV (Float64 as its
    // little-endian bytes; serde_json's default float parse is not
    // correctly rounded). Projection over one relation keeps input order.
    let tsv = fs::read_to_string(fixtures().join("expected_native.tsv")).unwrap();
    let oracle = |field: &str, row: usize| -> String {
        let prefix = format!("value\tnumbers\t{row}\t{field}\t");
        tsv.lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("oracle numbers {row} {field}"))
            .to_owned()
    };
    for (row, attributes) in records.iter().enumerate() {
        let expect = |column: usize, field: &str, actual: String| {
            let want = oracle(field, row);
            let got = if valid(column, row) {
                actual
            } else {
                "null".into()
            };
            assert_eq!(got, want, "row {row} {field}");
        };
        expect(0, "SMALL", format!("i:{}", small[row]));
        let bytes = f[row]
            .to_le_bytes()
            .iter()
            .fold(String::new(), |mut text, byte| {
                use std::fmt::Write;
                write!(text, "{byte:02x}").unwrap();
                text
            });
        expect(1, "F", format!("f:{bytes}"));
        expect(2, "OK", format!("b:{}", ok[row]));
        expect(3, "DAY", format!("t:{}", day[row]));
        if let Some(text) = attributes["DAY"].as_str() {
            let (year, month, date) =
                cugeo_geometry_execution::query_cli::civil_from_days(day[row]);
            assert_eq!(
                format!("{year:04}-{month:02}-{date:02}"),
                text,
                "row {row} DAY text"
            );
        }
    }
}

/// A text equality on a Shapefile relation is not pushed into the read (a
/// Shapefile read has no scan filter): the complete read plus the Filter
/// selects the same rows as the oracle, a CP1252-decoded name included.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shapefile_text_equality_filters_after_a_complete_read() {
    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(fixtures().join("expected.json")).unwrap())
            .unwrap();
    let records = json["points"]["records"].as_array().unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for name in ["pt5-€Š", "pt3", "nobody"] {
        let mut expected: Vec<i64> = records
            .iter()
            .filter(|record| {
                !record["deleted"].as_bool().unwrap()
                    && record["attributes"]["NAME"].as_str() == Some(name)
            })
            .map(|record| record["attributes"]["ID"].as_i64().unwrap())
            .collect();
        expected.sort_unstable();
        assert_eq!(
            expected.len(),
            usize::from(name != "nobody"),
            "oracle rows for {name}"
        );
        let mut file_catalog = LocalFileCatalog::new();
        file_catalog
            .insert_file("pts", fixtures().join("points.shp"))
            .unwrap();
        let request = LocalFileQueryRequest {
            sql: format!(r#"SELECT p."ID" AS id FROM pts p WHERE p."NAME" = '{name}'"#),
            sql_path: fixtures().join("points_name.sql"),
            file_catalog,
        };
        let result = execute_local_file_query(&request, &bootstrap)
            .unwrap_or_else(|error| panic!("text equality on {name} must execute: {error}"));
        let mut got = result.columns()[0].int64_values().unwrap().to_vec();
        got.sort_unstable();
        assert_eq!(got, expected, "NAME = {name}");
    }
}

fn wide_decimal_manifest() -> serde_json::Value {
    let path = fixtures().join("../shapefile-wide-decimal/manifest.json");
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn sorted_rows(tsv: &str) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    rows.sort_unstable();
    rows
}

/// DBF `N` fields of precision 19 and 38 read as DECIMAL128 and scan,
/// filter and project with PostgreSQL's rows, compared as multisets.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shapefile_wide_decimals_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let manifest = wide_decimal_manifest();
    let root = fixtures().join("../shapefile-wide-decimal");
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no case");
    for case in cases {
        let case = case.as_str().unwrap();
        let mut file_catalog = LocalFileCatalog::new();
        for (table, stem) in manifest["tables"].as_object().unwrap() {
            file_catalog
                .insert_file(
                    table,
                    fixtures().join(format!("{}.shp", stem.as_str().unwrap())),
                )
                .unwrap();
        }
        let sql_path = root.join(format!("{case}.sql"));
        let request = LocalFileQueryRequest {
            sql: fs::read_to_string(&sql_path).unwrap(),
            sql_path,
            file_catalog,
        };
        let result = execute_local_file_query(&request, &bootstrap)
            .unwrap_or_else(|error| panic!("{case}: {error}"));
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        let expected = fs::read_to_string(root.join(format!("{case}.tsv"))).unwrap();
        assert_eq!(sorted_rows(body), sorted_rows(&expected), "{case}:\n{tsv}");
    }
}

/// A value one digit past a DECIMAL128 field's precision fails the read with
/// the codes of the same value in a DECIMAL64 field (`N18`); the cast to the
/// field's `numeric(p,s)` rejects it too (the manifest's SQLSTATE).
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn shapefile_wide_decimal_over_precision_fails_as_narrow() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let query = |field: &str| {
        let mut file_catalog = LocalFileCatalog::new();
        file_catalog
            .insert_file("bw", fixtures().join("bad_wide_decimals.shp"))
            .unwrap();
        let request = LocalFileQueryRequest {
            sql: format!(r#"SELECT "{field}" FROM bw"#),
            sql_path: fixtures().join("bad_wide_decimals.sql"),
            file_catalog,
        };
        execute_local_file_query(&request, &bootstrap).unwrap_err()
    };
    let narrow = codes(&query("N18")).expect("N18 fails in a query stage");
    assert_eq!(narrow.native_status, Some("CUGEO_GEOMETRY_CUDF_IO_ERROR"));
    let errors = wide_decimal_manifest()["errors"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(errors.len(), 5, "N18 and four wide fields");
    for error in &errors {
        assert_eq!(error["sqlstate"], "22003", "{error}");
        let field = error["name"].as_str().unwrap();
        let failure = query(field);
        assert_eq!(codes(&failure), Some(narrow), "{field}: {failure}");
    }
}
