// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Topology filters of a column declared Polygon and GeometryCollection
//! against a constant Polygon, through the public local-file path on the
//! GPU, on the default route and forced generic, resident and in small scan
//! chunks.
//!
//! Owns: running the checked-in `constant-topology-collection` queries (each
//! of ST_Intersects, ST_Contains, ST_Within, ST_Covers, ST_CoveredBy and
//! ST_Touches, the constant on either side) over a `footprints` column
//! declared Polygon and GeometryCollection: against PostGIS's stored rows
//! when it holds Polygons (one with a hole, one EMPTY) and a NULL, and refused
//! by the native input decode as a missing capability when it holds
//! GeometryCollections (Points, LineStrings and Polygons; nested; EMPTY).
//! Does not own: the fixture
//! (`crates/execution/tests/fixtures/constant-topology-collection`)
//! or the Select decision (`cugeo-geometry-cases` `stage_select_column_families.rs`).

use crate::failure_codes::codes;
use cugeo_geometry_execution::{
    failure::RefusalClass,
    file_query::{FileQueryStage, RejectionLayer},
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

/// Overrides the rows per scan chunk; three split every fixture table.
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/constant-topology-collection")
}

fn request(sql: &str, file: &str) -> LocalFileQueryRequest {
    let sql_path = root().join(sql);
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("footprints", root().join(file))
        .unwrap();
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

fn run(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        request,
        bootstrap,
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn constant_topology_filters_over_a_polygon_and_collection_declaration_match_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let request = request(case["sql"].as_str().unwrap(), "footprints.parquet");
        let expected: Vec<String> =
            fs::read_to_string(root().join(case["expected"].as_str().unwrap()))
                .unwrap()
                .lines()
                .map(str::to_owned)
                .collect();
        assert!(!expected.is_empty(), "{name}");
        for chunk_rows in [None, Some("3")] {
            match chunk_rows {
                Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                None => std::env::remove_var(CHUNK_ROWS),
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let tsv = run(&request, &bootstrap, fusion).unwrap_or_else(|error| {
                    panic!("{name} {fusion:?} chunk rows {chunk_rows:?}: {error}")
                });
                let actual: Vec<String> = tsv.lines().skip(1).map(str::to_owned).collect();
                assert_eq!(
                    actual, expected,
                    "{name} {fusion:?} chunk rows {chunk_rows:?}:\n{tsv}"
                );
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
}

/// The same queries plan against the declaration, and the native input decode
/// refuses the collection rows, which no topology predicate reads from a
/// file, as a missing capability, in every run and never with an answer.
#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn constant_topology_filters_refuse_collection_rows() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let request = request(
            case["sql"].as_str().unwrap(),
            "footprints-collections.parquet",
        );
        for chunk_rows in [None, Some("3")] {
            match chunk_rows {
                Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                None => std::env::remove_var(CHUNK_ROWS),
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
                let error = run(&request, &bootstrap, fusion).expect_err(&label);
                let codes = codes(&error).unwrap_or_else(|| panic!("{label}: {error}"));
                assert_eq!(codes.stage, FileQueryStage::InputLoad, "{label}: {error}");
                assert_eq!(codes.layer, RejectionLayer::Native, "{label}: {error}");
                assert_eq!(
                    codes.native_status,
                    Some("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
                    "{label}: {error}"
                );
                assert_eq!(
                    codes.refusal_class,
                    Some(RefusalClass::MissingCapability),
                    "{label}: {error}"
                );
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
}
