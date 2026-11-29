// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Tables holding Point and Polygon geometry columns, through the public
//! local-file path on the GPU, on the default route and forced generic,
//! resident and in small scan chunks, against an independent model checked
//! against the reference: each distance-valued column within the distance band
//! (`distance_band.rs`), every other cell exactly.
//!
//! Running the checked-in `column-families` queries over a `rides`
//! table (two Point columns and a Polygon column), a Point-only `stations`
//! table and a `parcels` table whose `"Shape"` and `shape` differ only in
//! case, declared and undeclared in GeoParquet (undeclared with and without
//! the Parquet column statistics whose WKB prefixes bound each column's
//! families), including two Reads of
//! `rides` that decode different columns (one also publishing the raw WKB
//! of the column the other decodes, forwarding it through an unused alias,
//! also inside a nearest-origins top k, or testing it for NULL), and an
//! undeclared Polygon column filtered by a literal region that only its
//! statistics, or the decode refusing the Point family the query alone
//! implies, show to be a region. Does not
//! own: the fixture and its expected rows
//! (`crates/execution/tests/fixtures/column-families`) or the Select decisions
//! (`cugeo-geometry-cases` `stage_select_column_families.rs`).

use crate::distance_band::{canonical, Band};
use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

/// Overrides the rows per scan chunk; three split every fixture table.
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/column-families")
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
fn point_and_polygon_columns_of_one_table_match_the_model() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let types = case["types"].as_str().unwrap();
        let band = Band::of(&manifest, case);
        let tables =
            ["rides", "stations", "parcels"].map(|table| (table, case[table].as_str().unwrap()));
        let request = request(case["sql"].as_str().unwrap(), &tables);
        let expected: Vec<_> = fs::read_to_string(root().join(case["expected"].as_str().unwrap()))
            .unwrap()
            .lines()
            .map(|line| canonical(line, types))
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
                let actual: Vec<_> = tsv.lines().skip(1).map(|l| canonical(l, types)).collect();
                assert!(
                    band.rows_match(&actual, &expected, types),
                    "{name} {fusion:?} chunk rows {chunk_rows:?}: {actual:?} against {expected:?}\n{tsv}"
                );
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
}
