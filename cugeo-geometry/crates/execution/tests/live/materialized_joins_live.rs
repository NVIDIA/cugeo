// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Joins whose input is another join's pairs and must be resident, from SQL,
//! through the public local-file path on the GPU, fused and unfused,
//! resident and in small scan chunks, against the pinned reference. The
//! columns a case's manifest record names as distances compare within the
//! distance band (`distance_band.rs`); every other cell compares exactly.
//!
//! Running the checked-in `materialized-joins` queries over
//! `zone`, `building` and `trip` (rectangles and Points with NULL and EMPTY
//! rows, duplicate geometries and duplicate matches), undeclared and
//! declared in GeoParquet: zone x building, then trip x that output under
//! ST_DWithin, ST_Intersects and ST_Within, as written, in the other join
//! order, through a renamed CTE and as a LEFT join; an
//! equality join of two pair joins; a KNN join whose target is a pair join's
//! Points; and a three-way join whose paged Point side moves.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

use crate::distance_band::{canonical, Band};

/// Overrides the rows per scan chunk; three split every fixture table.
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const TABLES: [&str; 3] = ["zone", "building", "trip"];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/materialized-joins")
}

fn request(sql: &str, tables: &[(&str, &str)]) -> LocalFileQueryRequest {
    let sql_path = root().join(sql);
    let mut file_catalog = LocalFileCatalog::new();
    for &(name, file) in tables {
        file_catalog.insert_file(name, root().join(file)).unwrap();
    }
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
) -> Result<String, String> {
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
    )
    .map_err(|error| error.to_string())?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn joins_over_resident_pairs_match_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let types = case["types"].as_str().unwrap();
        let band = Band::of(&manifest, case);
        let tables = TABLES.map(|table| (table, case[table].as_str().unwrap()));
        let request = request(case["sql"].as_str().unwrap(), &tables);
        let mut expected: Vec<_> =
            fs::read_to_string(root().join(case["expected"].as_str().unwrap()))
                .unwrap()
                .lines()
                .map(|line| canonical(line, types))
                .collect();
        assert!(!expected.is_empty(), "{name}");
        let ordered = case["ordered"].as_bool().unwrap();
        if !ordered {
            expected.sort();
        }
        for chunk_rows in [None, Some("3")] {
            match chunk_rows {
                Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                None => std::env::remove_var(CHUNK_ROWS),
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
                match run(&request, &bootstrap, fusion) {
                    Ok(tsv) => {
                        let mut actual: Vec<_> = tsv
                            .lines()
                            .skip(1)
                            .map(|line| canonical(line, types))
                            .collect();
                        if !ordered {
                            actual.sort();
                        }
                        if !band.rows_match(&actual, &expected, types) {
                            failures.push(format!("{label}: {actual:?}, expected {expected:?}"));
                        }
                    }
                    Err(error) => failures.push(format!("{label}: {error}")),
                }
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
