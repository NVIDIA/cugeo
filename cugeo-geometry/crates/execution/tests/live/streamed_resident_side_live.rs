// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn a_stream_beside_a_resident_row_side_matches_postgis() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/materialized-joins");
    let mut file_catalog = LocalFileCatalog::new();
    for table in ["trip", "zone", "building"] {
        file_catalog
            .insert_file(table, root.join(format!("{table}-declared.parquet")))
            .unwrap();
    }
    let sql_path = root.join("chain-dwithin.sql");
    let request = LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    };
    let expected = fs::read_to_string(root.join("chain-dwithin.tsv")).unwrap();
    assert!(!expected.is_empty());
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    for rows in [None, Some("3")] {
        match rows {
            Some(rows) => std::env::set_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS", rows),
            None => std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS"),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let result = execute_local_file_query_with_options(
                &request,
                &bootstrap,
                &[],
                SelectOptions::stage_route(fusion),
                &UniqueKeys::new(),
                0,
                None,
            )
            .unwrap();
            let mut tsv = Vec::new();
            write_tsv(&result, &mut tsv).unwrap();
            let tsv = String::from_utf8(tsv).unwrap();
            assert_eq!(
                tsv.lines().skip(1).collect::<Vec<_>>(),
                expected.lines().collect::<Vec<_>>(),
                "{fusion:?} chunks={rows:?}"
            );
        }
    }
    std::env::remove_var("CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS");
}
