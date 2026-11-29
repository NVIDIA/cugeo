// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! A prepared geometry column read beside another geometry column of the
//! same file, in a streamed execution: the first query decodes both; every
//! later query binds the prepared one, skips its WKB column, decodes the
//! other and frees that column's WKB by the scanner's numbering, and returns
//! the reference rows (`column-families/case-differing-columns.tsv`).
//!
//! The chunking knob is a process environment variable, so the module holds
//! exactly one test, which tools/live_tests.py runs alone in its process.

use cugeo_geometry_execution::{
    file_query::ResultGeometryEncoding,
    query_cli::{NativeQueryBootstrap, QuerySession, SessionMemory},
    source::{FileRelation, FileSource, LocalFileCatalog},
};
use std::{fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn expected(root: &std::path::Path) -> Vec<(i64, i64)> {
    fs::read_to_string(root.join("case-differing-columns.tsv"))
        .unwrap()
        .lines()
        .map(|line| {
            let (id, n) = line.split_once('\t').unwrap();
            (id.parse().unwrap(), n.parse().unwrap())
        })
        .collect()
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_prepared_column_beside_another_geometry_column_streams_on_every_query() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/column-families");
    let sql = fs::read_to_string(root.join("case-differing-columns.sql")).unwrap();
    let expected = expected(&root);
    let mut session = QuerySession::new(
        NativeQueryBootstrap::from_process_env().unwrap(),
        0,
        SessionMemory {
            device_memory_limit_bytes: 0,
            device_allocator: None,
            device_reserve: None,
        },
    )
    .unwrap();
    // "Shape" precedes "shape" in the file, so binding it shifts the
    // scanner's numbering of "shape" by one.
    let parcels = session
        .prepare_geometry(
            &FileSource {
                path: root.join("parcels.parquet"),
                format: None,
                options: serde_json::Map::new(),
            },
            "Shape",
        )
        .unwrap();
    let mut catalog = LocalFileCatalog::new();
    catalog
        .insert_file("stations", root.join("stations.parquet"))
        .unwrap();
    catalog
        .insert_prepared(FileRelation::new("parcels").unwrap(), &parcels)
        .unwrap();

    std::env::set_var(CHUNK_ROWS, "1");
    let runs = (0..3)
        .map(|_| {
            let mut result = session
                .execute(&sql, &catalog, ResultGeometryEncoding::Ewkb)
                .map_err(|error| error.to_string())?;
            let host = result.export_host().unwrap();
            let column = |index: usize| host.columns()[index].int64_values().unwrap().to_vec();
            Ok::<_, String>(column(0).into_iter().zip(column(1)).collect::<Vec<_>>())
        })
        .collect::<Vec<_>>();
    std::env::remove_var(CHUNK_ROWS);

    for (query, rows) in runs.into_iter().enumerate() {
        match rows {
            Ok(rows) => assert_eq!(rows, expected, "query {query}"),
            Err(error) => panic!("query {query}: {error}"),
        }
    }
    let info = parcels.info().unwrap().unwrap();
    assert_eq!(
        (info.decodes, info.geometry_hits),
        (1, 2),
        "the first query decodes the prepared column and the others bind it"
    );
}
