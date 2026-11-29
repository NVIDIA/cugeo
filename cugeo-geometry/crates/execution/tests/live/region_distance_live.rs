// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_Distance, ST_DWithin and fixed-k nearest queries between and within
//! region tables, from SQL, through the public local-file path on the GPU,
//! fused and unfused, resident and in small scan chunks, against the pinned
//! reference: each distance-valued column within the distance band
//! (`distance_band.rs`), every other cell exactly, the rows in any order
//! their ORDER BY admits.
//!
//! Running the checked-in `region-distance` queries (DWithin joins
//! projecting ST_Distance, a DWithin count whose radius equals pair
//! distances, a LEFT DWithin join, a zone self-join under a key order,
//! ST_KNN from zones to parcels and of the zones with themselves, the
//! PostgreSQL LATERAL kNN join (both directions, k above the target count, a
//! filtered inner relation under an outer filter, after an equality join,
//! the zones with themselves) whose NULL and EMPTY operands rank last,
//! ORDER BY `<->` with LIMIT, distances to a Point and a Polygon constant) over
//! `parcels` and `zones` columns mixing Points, LineStrings (one closed),
//! Polygons with holes and MultiPolygons with NULL and EMPTY rows, and over
//! their Polygon/MultiPolygon-only subsets, undeclared with and without
//! Parquet column statistics and declared in GeoParquet.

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
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/region-distance")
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
fn distance_dwithin_and_nearest_queries_match_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let types = case["types"].as_str().unwrap();
        let band = Band::of(&manifest, case);
        let tables = ["parcels", "zones"].map(|table| (table, case[table].as_str().unwrap()));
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
                let actual: Vec<_> = tsv
                    .lines()
                    .skip(1)
                    .map(|line| canonical(line, types))
                    .collect();
                assert!(
                    band.results_match(&actual, &expected, types),
                    "{name} {fusion:?} chunk rows {chunk_rows:?}: {actual:?} against {expected:?}\n{tsv}"
                );
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
}
