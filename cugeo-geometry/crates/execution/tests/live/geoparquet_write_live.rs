// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The Rust-planned GeoParquet write path, read back by the query path.
//!
//! `trip-uncovered.parquet` (geoparquet-bbox-prune) declares a WKB
//! geometry but no covering, so Q1 reads it complete. Rewriting it through
//! `write_local_geoparquet` (one 17-row row group per chunk, in source order,
//! with the default `bbox` covering) preserves the canonical Q1 oracle and
//! every attribute the plan selected. Declared ISO WKB assures SRID 0 for
//! Binary `ST_GeomFromWKB`, so the rewritten file skips far row groups.
//!
//! The admission test writes the `geoparquet-write` sources: plain-binary
//! and `"crs": null` XY sources are written with `"crs": null`, the omitted
//! crs of `trip-uncovered.parquet` stays omitted, Z sources (declared, or
//! only present in plain-binary rows) keep Z through the device decode and are
//! written as ISO Z WKB with `" Z"` geometry_types (a rewrite of the output
//! reads the same Z back), and M sources (declared, or only present in
//! plain-binary rows) and spherical edges are refused before any output
//! exists.

use crate::spatialbench_q1_result as q1_result;

use cugeo_geometry_execution::{
    geoparquet_write::{
        GeoParquetAttributes, GeoParquetCovering, GeoParquetCrs, GeoParquetWriteRequest,
    },
    query_cli::{
        execute_local_file_query_with_expected_rows, write_local_geoparquet, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const EXPECTED: &str = include_str!("../fixtures/spatialbench-q1-local-files/q1-expected.json");
const ROWS: u64 = 180;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/geoparquet-bbox-prune")
        .join(name)
}

fn write_fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/geoparquet-write")
        .join(name)
}

/// The written `geo` footer JSON (stored verbatim in the Parquet footer).
fn geo_footer(path: &Path) -> String {
    let bytes = fs::read(path).unwrap();
    let marker = br#"{"version":"1.1.0","#;
    let start = bytes
        .windows(marker.len())
        .position(|window| window == marker)
        .expect("geo footer");
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, &byte) in bytes[start..].iter().enumerate() {
        if in_string {
            match (escaped, byte) {
                (true, _) => escaped = false,
                (false, b'\\') => escaped = true,
                (false, b'"') => in_string = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    let text = &bytes[start..start + offset + 1];
                    return String::from_utf8(text.to_vec()).unwrap();
                }
            }
            _ => {}
        }
    }
    panic!("unterminated geo footer in {}", path.display());
}

fn geometry_crs(path: &Path, column: &str) -> Option<serde_json::Value> {
    let geo: serde_json::Value = serde_json::from_str(&geo_footer(path)).unwrap();
    geo["columns"][column]
        .as_object()
        .expect("geometry column metadata")
        .get("crs")
        .cloned()
}

fn q1_sql() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-q1-local-files/q1.sql")
}

fn output_directory(tag: &str) -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("sx-geoparquet-write-{tag}-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    directory
}

/// Q1's trip parquet_read profile event for `path`.
fn trip_read_event(path: &Path) -> serde_json::Value {
    let mapping = format!("trip={}", path.display());
    let output = Command::new(env!("CARGO_BIN_EXE_cugeo-geometry-query"))
        .args(["--sql", q1_sql().to_str().unwrap(), "--table", &mapping])
        .env("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1")
        .output()
        .expect("launch cugeo-geometry-query");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "cugeo-geometry-query failed: {stderr}"
    );
    let events = stderr
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|event| event["stage"] == "parquet_read" && event["input"] == "trip")
        .collect::<Vec<_>>();
    let [event] = events.as_slice() else {
        panic!("expected one trip parquet_read event:\n{stderr}");
    };
    event.clone()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn rewritten_geoparquet_declared_encoding_prunes_and_keeps_the_pinned_q1_rows() {
    use cugeo_geometry_execution::{
        data::c_abi::CUGEO_GEOMETRY_CUDF_IO_ERROR,
        file_query::{FileQueryStage, RejectionLayer},
        query_cli::LocalFileQueryError,
    };

    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let directory = output_directory("q1");
    let source = directory.join("trip-source.parquet");
    fs::copy(fixture("trip-uncovered.parquet"), &source).unwrap();
    let output = directory.join("trip-rewritten.parquet");
    let mut request = GeoParquetWriteRequest::new(&source, &output, "t_pickuploc");
    request.chunk_rows = 17;
    let (plan, summary) = write_local_geoparquet(&request, &bootstrap).unwrap();
    assert_eq!(
        plan.attributes,
        ["t_tripkey", "t_pickuptime", "unprojected_note"]
    );
    assert_eq!(plan.covering.as_deref(), Some("bbox"));
    // The source omits crs (OGC:CRS84), so the rewrite omits it too.
    assert_eq!(plan.crs, GeoParquetCrs::Omitted);
    assert_eq!(geometry_crs(&output, "t_pickuploc"), None);
    assert_eq!(summary.rows, ROWS);
    assert_eq!(summary.chunks, ROWS.div_ceil(17));
    assert!(summary.wkb_bytes >= ROWS * 21 - 21 * 10, "{summary:?}");

    // Declared ISO WKB supplies the SRID proof in scan-pruning-demand.md.
    for path in [fixture("trip-uncovered.parquet"), output.clone()] {
        let event = trip_read_event(&path);
        if path == output {
            assert_ne!(event["row_groups_pruned"].as_u64().unwrap(), 0, "{event}");
            assert!(event["rows"].as_u64().unwrap() < ROWS, "{event}");
        } else {
            assert!(event.get("filtered").is_none(), "{event}");
            assert_eq!(event["rows"], ROWS, "{event}");
        }
    }

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog.insert_file("trip", &output).unwrap();
    let result = execute_local_file_query_with_expected_rows(
        &LocalFileQueryRequest {
            sql: fs::read_to_string(q1_sql()).unwrap(),
            sql_path: q1_sql(),
            file_catalog,
        },
        &bootstrap,
        &[("trip", ROWS)],
    )
    .unwrap();
    let rows =
        q1_result::assert_small_rows_within_band(&result, &expected, &q1_result::CANONICAL_FIELDS);
    assert_eq!(rows.len(), 100);

    let source_bytes = fs::read(&request.source).unwrap();
    let output_bytes = fs::read(&output).unwrap();
    let error = write_local_geoparquet(&request, &bootstrap).unwrap_err();
    assert!(
        matches!(&error, LocalFileQueryError::Failed(_)),
        "{error:?}"
    );
    assert_eq!(
        error.stage_failure().unwrap().stage(),
        FileQueryStage::Execution
    );
    assert_eq!(error.layer(), Some(RejectionLayer::Native));
    assert_eq!(error.refusal_class(), None);
    assert_eq!(error.native_status(), Some(CUGEO_GEOMETRY_CUDF_IO_ERROR));
    assert_eq!(error.sqlstate(), Some("58030"));
    assert_eq!(fs::read(&output).unwrap(), output_bytes);
    request.replace = true;
    request.attributes = GeoParquetAttributes::Columns(vec!["t_tripkey".into()]);
    request.covering = GeoParquetCovering::Named("t_pickuploc_bbox".into());
    let (plan, summary) = write_local_geoparquet(&request, &bootstrap).unwrap();
    assert_eq!(plan.attributes, ["t_tripkey"]);
    assert_eq!(summary.rows, ROWS);
    let mut over_source = request.clone();
    over_source.output = source;
    let error = write_local_geoparquet(&over_source, &bootstrap).unwrap_err();
    assert!(
        matches!(&error, LocalFileQueryError::Failed(_)),
        "{error:?}"
    );
    assert_eq!(
        error.stage_failure().unwrap().stage(),
        FileQueryStage::PhysicalLowering
    );
    assert_eq!(error.layer(), Some(RejectionLayer::Planner));
    assert_eq!(error.refusal_class(), None);
    assert_eq!(error.native_status(), None);
    assert_eq!(error.sqlstate(), None);
    assert_eq!(fs::read(&request.source).unwrap(), source_bytes);

    let blocked_output = directory.join("directory.parquet");
    fs::create_dir(&blocked_output).unwrap();
    let sentinel = blocked_output.join("sentinel");
    fs::write(&sentinel, b"keep this directory").unwrap();
    let mut blocked = request.clone();
    blocked.output = blocked_output.clone();
    // Replacement publishes a temporary file by rename, which cannot replace a directory.
    let error = write_local_geoparquet(&blocked, &bootstrap).unwrap_err();
    assert!(
        matches!(&error, LocalFileQueryError::Failed(_)),
        "{error:?}"
    );
    assert_eq!(
        error.stage_failure().unwrap().stage(),
        FileQueryStage::Execution
    );
    assert_eq!(error.layer(), Some(RejectionLayer::Native));
    assert_eq!(error.refusal_class(), None);
    assert_eq!(error.native_status(), Some(CUGEO_GEOMETRY_CUDF_IO_ERROR));
    assert_eq!(error.sqlstate(), Some("58030"));
    assert!(blocked_output.is_dir());
    assert_eq!(fs::read(&sentinel).unwrap(), b"keep this directory");
    assert_eq!(fs::read(&request.source).unwrap(), source_bytes);
    let mut entries = fs::read_dir(&directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    entries.sort();
    assert_eq!(
        entries,
        [
            "directory.parquet",
            "trip-rewritten.parquet",
            "trip-source.parquet"
        ]
    );
    if std::env::var_os("SX_GEOPARQUET_TEST_KEEP").is_none() {
        fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn write_admits_planar_xy_and_xyz_and_preserves_the_crs_form() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let catalog_directory = output_directory("catalog-crs");
    let catalog: serde_json::Value = serde_json::from_str(include_str!(
        "../../../plan/tests/fixtures/srid-authority-catalog/catalog.json"
    ))
    .unwrap();
    for (authority, code) in [
        ("EPSG", 4326),
        ("ESRI", 102100),
        ("ESRI", 3857),
        ("EPSG", 900913),
    ] {
        let expected = catalog["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["auth_name"] == authority && row["auth_srid"] == code)
            .map_or(0, |row| row["srid"].as_i64().unwrap() as i32);
        let object = format!(r#"{{ "id": {{ "authority": "{authority}", "code": {code} }} }}"#);
        let source = catalog_directory.join(format!("{authority}-{code}-source.parquet"));
        let project = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let generated = Command::new("uv")
            .env_remove("UV_PROJECT_ENVIRONMENT")
            .args(["run", "--project"])
            .arg(&project)
            .args(["--no-sync", "python", "-c"])
            .arg(
                r#"import sys, pyarrow.parquet as pq
table = pq.read_table(sys.argv[1])
geo = ('{"version":"1.1.0","primary_column":"geom","columns":{"geom":'
       '{"encoding":"WKB","geometry_types":["Point"],"crs":' + sys.argv[3] + '}}}')
pq.write_table(table.replace_schema_metadata({b'geo': geo.encode()}), sys.argv[2])
"#,
            )
            .arg(write_fixture("plain-xy.parquet"))
            .arg(&source)
            .arg(&object)
            .output()
            .unwrap();
        assert!(
            generated.status.success(),
            "{}",
            String::from_utf8_lossy(&generated.stderr)
        );
        let mut input = source;
        for round in 0..2 {
            let output = catalog_directory.join(format!("{authority}-{code}-{round}.parquet"));
            let mut request = GeoParquetWriteRequest::new(&input, &output, "geom");
            request.covering = GeoParquetCovering::None;
            let (plan, _) = write_local_geoparquet(&request, &bootstrap).unwrap();
            assert_eq!(plan.srid, expected, "{authority}:{code}");
            assert_eq!(plan.crs, GeoParquetCrs::Object(object.clone()));
            assert!(geo_footer(&output).contains(&object), "verbatim CRS object");
            let comparison = Command::new("uv")
                .env_remove("UV_PROJECT_ENVIRONMENT")
                .args(["run", "--project"])
                .arg(&project)
                .args(["--no-sync", "python", "-c"])
                .arg("import sys, pyarrow.parquet as pq; assert pq.read_table(sys.argv[1]).to_pydict() == pq.read_table(sys.argv[2]).to_pydict()")
                .arg(&input)
                .arg(&output)
                .output()
                .unwrap();
            assert!(
                comparison.status.success(),
                "{}",
                String::from_utf8_lossy(&comparison.stderr)
            );
            input = output;
        }
    }
    if std::env::var_os("SX_GEOPARQUET_TEST_KEEP").is_none() {
        fs::remove_dir_all(catalog_directory).unwrap();
    }
    let directory = output_directory("admission");
    for source in ["plain-xy.parquet", "geo-crs-null.parquet"] {
        let output = directory.join(source);
        let request = GeoParquetWriteRequest::new(write_fixture(source), &output, "geom");
        let (plan, summary) = write_local_geoparquet(&request, &bootstrap).unwrap();
        assert_eq!(plan.crs, GeoParquetCrs::Null, "{source}");
        assert_eq!(plan.attributes, ["id"], "{source}");
        assert_eq!(summary.rows, 4, "{source}");
        assert_eq!(
            geometry_crs(&output, "geom"),
            Some(serde_json::Value::Null),
            "{source}"
        );
        let geo: serde_json::Value = serde_json::from_str(&geo_footer(&output)).unwrap();
        assert_eq!(
            geo["columns"]["geom"]["geometry_types"],
            serde_json::json!(["Point"])
        );
    }
    // Z survives: ISO Point WKB is 21 bytes, ISO Point Z WKB 29 (type 1001).
    for (source, rows, types, wkb_bytes) in [
        (
            "plain-z.parquet",
            3,
            serde_json::json!(["Point", "Point Z"]),
            21 + 29,
        ),
        ("geo-z.parquet", 1, serde_json::json!(["Point Z"]), 29),
        // MultiPoint Z (two members) and MultiLineString Z (one two-point
        // line) decode one part per point or line and re-encode unchanged.
        (
            "plain-multi-z.parquet",
            3,
            serde_json::json!(["MultiPoint Z", "MultiLineString Z"]),
            (9 + 2 * 29) + (9 + 9 + 2 * 24),
        ),
    ] {
        let output = directory.join(source);
        let request = GeoParquetWriteRequest::new(write_fixture(source), &output, "geom");
        let (_, summary) = write_local_geoparquet(&request, &bootstrap).unwrap();
        assert_eq!(summary.rows, rows, "{source}");
        assert_eq!(summary.wkb_bytes, wkb_bytes, "{source}: Z ordinates kept");
        let geo: serde_json::Value = serde_json::from_str(&geo_footer(&output)).unwrap();
        assert_eq!(geo["columns"]["geom"]["geometry_types"], types, "{source}");
        // The written file is itself an admissible Z source whose rewrite
        // reads the same Z rows back.
        let again = directory.join(format!("again-{source}"));
        let request = GeoParquetWriteRequest::new(&output, &again, "geom");
        let (_, rewritten) = write_local_geoparquet(&request, &bootstrap).unwrap();
        assert_eq!(rewritten.wkb_bytes, wkb_bytes, "{source}: Z round trip");
        let geo: serde_json::Value = serde_json::from_str(&geo_footer(&again)).unwrap();
        assert_eq!(geo["columns"]["geom"]["geometry_types"], types, "{source}");
    }
    for (source, refusal) in [
        ("plain-m.parquet", "M ordinates or an unrecognized header"),
        ("geo-zm.parquet", "declares M ordinates"),
        ("geo-spherical.parquet", "non-planar edges"),
    ] {
        let output = directory.join(source);
        let request = GeoParquetWriteRequest::new(write_fixture(source), &output, "geom");
        let error = write_local_geoparquet(&request, &bootstrap).unwrap_err();
        assert!(error.to_string().contains(refusal), "{source}: {error}");
        assert!(!output.exists(), "{source}: no output after refusal");
    }
    let mut entries = fs::read_dir(&directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect::<Vec<_>>();
    entries.sort();
    assert_eq!(
        entries,
        [
            "again-geo-z.parquet",
            "again-plain-multi-z.parquet",
            "again-plain-z.parquet",
            "geo-crs-null.parquet",
            "geo-z.parquet",
            "plain-multi-z.parquet",
            "plain-xy.parquet",
            "plain-z.parquet"
        ]
    );
    if std::env::var_os("SX_GEOPARQUET_TEST_KEEP").is_none() {
        fs::remove_dir_all(directory).unwrap();
    }
}
