// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! The reference's implicit `bytea -> geometry` cast over WKB columns, run through
//! the public local-file path on the GPU against PostgreSQL.
//!
//! Rows compare as multisets. Copied coordinates compare exactly; computed
//! Float64 cells allow 1e-12 relative or absolute error.

use crate::postgres_errors::ErrorCase;
use cugeo_geometry_execution::{
    failure::RefusalClass,
    query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bytea-geometry-cast")
}

fn manifest() -> serde_json::Value {
    serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap()
}

fn run(name: &str, bootstrap: &NativeQueryBootstrap) -> Result<String, LocalFileQueryError> {
    let sql_path = root().join(format!("{name}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    for table in ["shapes", "points", "ewkb", "bad"] {
        file_catalog
            .insert_file(table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    };
    let result = execute_local_file_query(&request, bootstrap)?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

fn same_row(actual: &str, expected: &str, types: &str) -> bool {
    let actual: Vec<_> = actual.split('\t').collect();
    let expected: Vec<_> = expected.split('\t').collect();
    actual.len() == types.len()
        && expected.len() == types.len()
        && actual
            .iter()
            .zip(&expected)
            .zip(types.chars())
            .all(
                |((a, e), kind)| match (kind, a.parse::<f64>(), e.parse::<f64>()) {
                    ('d', Ok(a), Ok(e)) => a.to_bits() == e.to_bits(),
                    ('f', Ok(a), Ok(e)) => {
                        a == e
                            || a.is_finite()
                                && e.is_finite()
                                && (a - e).abs() <= 1e-12 * e.abs().max(1.0)
                    }
                    _ => a == e,
                },
            )
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn bytea_geometry_casts_match_postgresql() {
    let manifest = manifest();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let types = case["types"].as_str().unwrap();
        let tsv = run(name, &bootstrap).unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut actual: Vec<_> = tsv.lines().skip(1).collect();
        let expected_text = fs::read_to_string(root().join(format!("{name}.tsv"))).unwrap();
        let expected: Vec<_> = expected_text.lines().collect();
        assert!(!expected.is_empty(), "{name}");
        assert_eq!(actual.len(), expected.len(), "{name}:\n{tsv}");
        for row in expected {
            let index = actual
                .iter()
                .position(|candidate| same_row(candidate, row, types))
                .unwrap_or_else(|| panic!("{name}: missing expected row {row:?}:\n{tsv}"));
            actual.swap_remove(index);
        }
        assert!(actual.is_empty(), "{name}:\n{tsv}");
    }
    let errors = manifest["errors"].as_array().unwrap();
    assert!(!errors.is_empty(), "the manifest lists no errors");
    for error in errors {
        let name = error["name"].as_str().unwrap();
        let failure = run(name, &bootstrap).expect_err(name);
        ErrorCase::parse(error).check(name, &failure);
        if error["code"] == "CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE" {
            assert_eq!(
                failure.stage_failure().unwrap().refusal_class(),
                Some(RefusalClass::MissingCapability),
                "{name}: {failure}"
            );
        }
    }
}
