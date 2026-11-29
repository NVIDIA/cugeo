// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Parquet DECIMAL columns of precision 19 to 38, run through the public
//! local-file path on the GPU against PostgreSQL's rows.
//!
//! Every case compares its rows as a multiset.

use crate::failure_codes;
use crate::postgres_errors;
use cugeo_geometry_execution::failure::RefusalClass;

use failure_codes::{codes, Codes};
use postgres_errors::ErrorCase;

use cugeo_geometry_execution::{
    file_query::{FileQueryStage, RejectionLayer},
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/wide-decimal")
}

fn listed(key: &str) -> Vec<String> {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let names: Vec<String> = manifest[key]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap().to_owned())
        .collect();
    assert!(!names.is_empty(), "the manifest lists no {key}");
    names
}

fn rows(tsv: &str) -> Vec<&str> {
    let mut rows: Vec<&str> = tsv.lines().collect();
    rows.sort_unstable();
    rows
}

fn run(case: &str, bootstrap: &NativeQueryBootstrap) -> String {
    let sql_path = root().join(format!("{case}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    for table in listed("tables") {
        file_catalog
            .insert_file(&table, root().join(format!("{table}.parquet")))
            .unwrap();
    }
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    };
    let result = execute_local_file_query(&request, bootstrap)
        .unwrap_or_else(|error| panic!("{case}: {error}"));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    String::from_utf8(tsv).unwrap()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn wide_decimals_match_postgresql() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for chunk_rows in [None, Some("4"), Some("6")] {
        match chunk_rows {
            Some(value) => std::env::set_var(CHUNK_ROWS, value),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for case in listed("cases") {
            let tsv = run(&case, &bootstrap);
            let expected = fs::read_to_string(root().join(format!("{case}.tsv"))).unwrap();
            let body = tsv.split_once('\n').map_or("", |(_, body)| body);
            assert_eq!(
                rows(body),
                rows(&expected),
                "{case} chunk rows {chunk_rows:?}:\n{tsv}"
            );
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

/// `d` alone, stored in at most 8 bytes, reads at 64 bits up to precision 18;
/// beside the DECIMAL(38,0) `w` it reads at its physical width.
const SELECTIONS: [&str; 2] = ["SELECT id, d FROM wo", "SELECT id, d, w FROM wo"];

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn decimals_beyond_their_precision_are_out_of_range() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let errors = manifest["errors"].as_array().unwrap();
    assert!(!errors.is_empty(), "the manifest lists no error cases");
    for chunk_rows in [None, Some("2")] {
        match chunk_rows {
            Some(value) => std::env::set_var(CHUNK_ROWS, value),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for (case, sql) in errors
            .iter()
            .flat_map(|case| SELECTIONS.map(|sql| (case, sql)))
        {
            let name = case["name"].as_str().unwrap();
            let mut file_catalog = LocalFileCatalog::new();
            file_catalog
                .insert_file("wo", root().join(format!("error-{name}.parquet")))
                .unwrap();
            let request = LocalFileQueryRequest {
                sql: sql.to_owned(),
                sql_path: root().join("manifest.json"),
                file_catalog,
            };
            let label = format!("{name} `{sql}` chunk rows {chunk_rows:?}");
            let Err(error) = execute_local_file_query(&request, &bootstrap) else {
                panic!("{label}: returned rows, not an error");
            };
            assert!(
                ErrorCase::parse(case).check(&label, &error),
                "{label}: {error}"
            );
        }
    }
    std::env::remove_var(CHUNK_ROWS);
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn undecodable_byte_array_decimals_are_refused() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    // inspect_source describes the column as opaque from the footers, so the
    // planner refuses it before any page is decoded.
    let expected = Codes {
        stage: FileQueryStage::InputLoad,
        layer: RejectionLayer::Planner,
        native_status: None,
        refusal_class: Some(RefusalClass::MissingCapability),
    };
    // refused_table in the fixture generator writes ids 0 to 12.
    let ids: Vec<String> = (0..13).map(|id| id.to_string()).collect();
    for name in listed("refused") {
        let query = |sql: &str| {
            let mut file_catalog = LocalFileCatalog::new();
            file_catalog
                .insert_file("wr", root().join(format!("refused-{name}.parquet")))
                .unwrap();
            let request = LocalFileQueryRequest {
                sql: sql.to_owned(),
                sql_path: root().join("manifest.json"),
                file_catalog,
            };
            execute_local_file_query(&request, &bootstrap)
        };
        let error = query("SELECT id, d FROM wr").unwrap_err();
        assert_eq!(codes(&error), Some(expected), "{name}: {error}");
        let result = query("SELECT id FROM wr").unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        let body = tsv.split_once('\n').map_or("", |(_, body)| body);
        assert_eq!(rows(body), rows(&ids.join("\n")), "{name}:\n{tsv}");
    }
}
