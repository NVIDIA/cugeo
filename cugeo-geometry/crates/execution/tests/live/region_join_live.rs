// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Region joins from SQL, through the public local-file path on the GPU, on
//! the default route and forced generic, resident and in small scan chunks,
//! against a hand-labelled model checked against the reference.
//!
//! Running the checked-in `region-join` queries (ST_Intersects
//! between two different region tables: a pair bag, counts per zone, a
//! residual with swapped operands, a LEFT join, a count; ST_Covers of a
//! parcel by a zone, the right input's operand first; self-joins of one
//! column, keyless, keyed by = and IS NOT DISTINCT FROM, LEFT with a key
//! residual and under ST_Covers; three-way joins whose second join probes
//! with the first join's pairs) over
//! `parcels` and `zones` columns mixing Points, LineStrings, Polygons with
//! holes and MultiPolygons with NULL and EMPTY rows, and over their
//! Polygon/MultiPolygon-only subsets (which Select decides as two region
//! sides, one streamed), each undeclared with and without Parquet column
//! statistics and declared in GeoParquet.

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
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/region-join")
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
fn region_joins_match_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let tables = ["parcels", "zones"].map(|table| (table, case[table].as_str().unwrap()));
        let request = request(case["sql"].as_str().unwrap(), &tables);
        let mut expected: Vec<String> =
            fs::read_to_string(root().join(case["expected"].as_str().unwrap()))
                .unwrap()
                .lines()
                .map(str::to_owned)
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
                let tsv = run(&request, &bootstrap, fusion).unwrap_or_else(|error| {
                    panic!("{name} {fusion:?} chunk rows {chunk_rows:?}: {error}")
                });
                let mut actual: Vec<String> = tsv.lines().skip(1).map(str::to_owned).collect();
                if !ordered {
                    actual.sort();
                }
                assert_eq!(
                    actual, expected,
                    "{name} {fusion:?} chunk rows {chunk_rows:?}:\n{tsv}"
                );
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
}
