// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_DistanceSphere through the public local-file path on the GPU, against
//! PostgreSQL's rows.
//!
//! Owns: running the checked-in `distance-sphere` queries on the default
//! route and forced generic, with the tables read whole and in 2-row scan
//! chunks: both overloads over Point columns of SRID 4326 and 0, a literal,
//! a column and a unit radius, a constant operand, a join's pairs (the
//! kilometre form of the taxi workflow beside the two-operand form), NULL and
//! EMPTY operands, NULL, negative, zero, infinite and NaN radii, coincident,
//! antipodal, polar, antimeridian, out-of-range and huge ordinates; the
//! mixed-SRID error with PostgreSQL's SQLSTATE and message, and its absence
//! for rows whose radius is NULL; the refusal (missing capability) of
//! non-Point operands and of the two-operand form over a projected SRID.
//! Does not own: the fixture and its rows
//! (`tests/fixtures/distance-sphere/README.md`).
//!
//! Rows compare in order: a cell whose expected and actual text both parse
//! as floats within the case's tolerance plus 2^-50 times the larger
//! magnitude (NaN and infinities exactly), any other cell as exact text.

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

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/distance-sphere")
}

struct Case {
    name: String,
    tolerance: f64,
    /// The error PostgreSQL raises, which cuGeo raises too.
    error: Option<ErrorCase>,
    /// The reason the native image names when it refuses the case.
    refusal: Option<String>,
}

fn cases() -> Vec<Case> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    manifest["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            name: case["name"].as_str().unwrap().to_owned(),
            tolerance: case["tolerance"].as_f64().unwrap(),
            error: (!case["error"].is_null()).then(|| ErrorCase::parse(&case["error"])),
            refusal: case["refusal"]["reason"].as_str().map(str::to_owned),
        })
        .collect()
}

/// The case's rows as tab-separated text, without the header line.
fn run(
    case: &Case,
    bootstrap: &NativeQueryBootstrap,
    fusion: Fusion,
) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{}.sql", case.name));
    let mut file_catalog = LocalFileCatalog::new();
    for table in ["pairs", "shapes"] {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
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
        bootstrap,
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

fn same_cell(actual: &str, expected: &str, tolerance: f64) -> bool {
    match (actual.parse::<f64>(), expected.parse::<f64>()) {
        (Ok(a), Ok(e)) if a.is_nan() || e.is_nan() => a.is_nan() && e.is_nan(),
        (Ok(a), Ok(e)) if a.is_infinite() || e.is_infinite() => a == e,
        (Ok(a), Ok(e)) => (a - e).abs() <= tolerance + (-50f64).exp2() * a.abs().max(e.abs()),
        _ => actual == expected,
    }
}

/// The first difference between `actual` and `expected` rows, if any.
fn difference(actual: &str, expected: &str, tolerance: f64) -> Option<String> {
    let (actual, expected): (Vec<_>, Vec<_>) =
        (actual.lines().collect(), expected.lines().collect());
    if actual.len() != expected.len() {
        return Some(format!(
            "{} rows, PostgreSQL {}",
            actual.len(),
            expected.len()
        ));
    }
    actual.iter().zip(&expected).find_map(|(a, e)| {
        let (cells, wanted): (Vec<_>, Vec<_>) = (a.split('\t').collect(), e.split('\t').collect());
        (cells.len() != wanted.len()
            || cells
                .iter()
                .zip(&wanted)
                .any(|(cell, want)| !same_cell(cell, want, tolerance)))
        .then(|| format!("row {a:?}, PostgreSQL {e:?}"))
    })
}

/// Panics, naming `label`, unless `error` is the native image's capability
/// refusal naming `reason`.
fn check_refusal(label: &str, reason: &str, error: &LocalFileQueryError) {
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
            Some("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
            Some(RefusalClass::MissingCapability),
        ),
        "{label}: {error}"
    );
    let text = error.to_string();
    assert!(text.contains(reason), "{label}: {text}");
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn distance_sphere_matches_postgis() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = cases();
    let mut failures = Vec::new();
    for chunk_rows in [None, Some("2")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in &cases {
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{} {fusion:?} chunk rows {chunk_rows:?}", case.name);
                match (run(case, &bootstrap, fusion), &case.error, &case.refusal) {
                    (Ok(actual), None, None) => {
                        let expected =
                            fs::read_to_string(root().join(format!("{}.tsv", case.name))).unwrap();
                        if let Some(difference) = difference(&actual, &expected, case.tolerance) {
                            failures.push(format!("{label}: {difference}"));
                        }
                    }
                    (Err(error), Some(expected), None) => {
                        expected.check(&label, &error);
                    }
                    (Err(error), None, Some(reason)) => check_refusal(&label, reason, &error),
                    (Ok(rows), _, _) => failures.push(format!(
                        "{label}: answered where PostgreSQL fails or cuGeo refuses:\n{rows}"
                    )),
                    (Err(error), _, _) => failures.push(format!("{label}: {error}")),
                }
            }
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
