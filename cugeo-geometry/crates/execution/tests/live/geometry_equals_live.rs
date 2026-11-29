// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_Equals through the public local-file path on the GPU, against the
//! pinned PostGIS's stored answers.
//!
//! Owns: running the checked-in `geometry-equals` queries on the default
//! route and forced generic, each table read whole and in 1-row and 5-row
//! chunks: ST_Equals of two per-row columns of Points, LineStrings, Polygons
//! with holes and MultiPolygons (equal up to ring start, orientation,
//! repeated and collinear vertices, hole and part order; EMPTY rows of any
//! families equal; NULL rows NULL) in both operand orders, as a projection,
//! a filter, its negation, a group key and a CASE arm; against a constant
//! Polygon and with a constant Point first; over Point columns; of an
//! ST_Intersection clip against stored polygons, a line and EMPTY; as the
//! only condition of a join of two tables; mixed
//! SRIDs (PostGIS's XX000, EMPTY rows included; NULL rows NULL); invalid
//! polygons, identical (equal, as PostGIS's byte comparison answers) or not;
//! and Points with NaN or infinite ordinates and a MultiPoint operand, both
//! refused as missing capabilities. Rows compare as exact text, as row multisets; a
//! row the manifest lists in a case's `differences` must hold PostGIS's
//! stored answer and is compared with cuGeo's. Does not own: the fixture and its answers
//! (`tools/geometry_equals_file_fixture.py`).

use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    data::c_abi::cugeo_geometry_cudf_status_name,
    failure::RefusalClass,
    file_query::RejectionLayer,
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const TABLES: [&str; 6] = ["pairs", "points", "clips", "multis", "invalid", "nonfinite"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/geometry-equals")
}

fn run(name: &str, fusion: Fusion) -> Result<String, LocalFileQueryError> {
    let mut file_catalog = LocalFileCatalog::new();
    for table in TABLES {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    let sql_path = root().join(format!("{name}.sql"));
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    };
    let select = SelectOptions {
        fusion,
        ..SelectOptions::default()
    };
    let result = execute_local_file_query_with_options(
        &request,
        &NativeQueryBootstrap::from_process_env().unwrap(),
        &[],
        select,
        &UniqueKeys::new(),
        0,
        None,
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let tsv = String::from_utf8(tsv).unwrap();
    Ok(tsv.split_once('\n').map_or("", |(_, body)| body).to_owned())
}

fn sorted_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = text.lines().collect();
    lines.sort_unstable();
    lines
}

/// Panics, naming `label`, unless `error` is the native missing-capability
/// refusal with status `code` whose message names `reason`.
fn check_refusal(label: &str, refusal: &serde_json::Value, error: &LocalFileQueryError) {
    let failure = error
        .stage_failure()
        .unwrap_or_else(|| panic!("{label}: no query stage raised the failure: {error}"));
    assert_eq!(
        (
            failure.layer(),
            failure
                .native_status()
                .and_then(cugeo_geometry_cudf_status_name),
            failure.refusal_class(),
        ),
        (
            RejectionLayer::Native,
            refusal["code"].as_str(),
            Some(RefusalClass::MissingCapability),
        ),
        "{label}: {error}"
    );
    let reason = refusal["reason"].as_str().unwrap();
    assert!(error.to_string().contains(reason), "{label}: {error}");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn geometry_equals_matches_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for chunk_rows in [None, Some("1"), Some("5")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in cases {
            let name = case["name"].as_str().unwrap();
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
                let outcome = run(name, fusion);
                if !case["error"].is_null() {
                    ErrorCase::parse(&case["error"]).check(&label, &outcome.expect_err(&label));
                } else if !case["refusal"].is_null() {
                    check_refusal(&label, &case["refusal"], &outcome.expect_err(&label));
                } else {
                    let actual = outcome.unwrap_or_else(|error| panic!("{label}: {error}"));
                    let mut expected =
                        fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
                    for difference in case["differences"].as_array().into_iter().flatten() {
                        let postgis = format!("{}\n", difference["postgis"].as_str().unwrap());
                        let cugeo = format!("{}\n", difference["cugeo"].as_str().unwrap());
                        assert!(
                            expected.contains(&postgis),
                            "{label}: {postgis:?} not stored"
                        );
                        expected = expected.replacen(&postgis, &cugeo, 1);
                    }
                    assert_eq!(sorted_lines(&actual), sorted_lines(&expected), "{label}");
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}
