// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! ST_Contains, ST_Within, ST_Covers and ST_CoveredBy joins of two different
//! region tables from SQL, in both operand orders, through the public
//! local-file path on the GPU, on the default route and forced generic,
//! resident and in small scan chunks, against a hand-labelled model checked
//! against the reference.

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
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/region-contains")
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
fn null_only_read_beside_collection_preserves_rows() {
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("parcels", root().join("parcels-regions.parquet"))
        .unwrap();
    let request = LocalFileQueryRequest {
        sql: "SELECT p.p_id FROM parcels p CROSS JOIN \
              (SELECT ST_Envelope(ST_Collect(ST_GeomFromWKB(p_geom))) AS geom FROM parcels) b \
              WHERE p.p_geom IS NOT NULL AND b.geom IS NOT NULL ORDER BY p.p_id NULLS LAST"
            .into(),
        sql_path: root().join("parcels-regions.parquet"),
        file_catalog,
    };
    // The fixture's NULL geometry is id 10; EMPTY id 11 and the NULL id remain.
    let expected = [
        "1", "2", "3", "4", "9", "11", "12", "13", "15", "16", "17", "19", "22", "23", "25", "26",
        "27", "29", "30", "35", "36", "37", "\\N",
    ];
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let mut failures = Vec::new();
    for chunk_rows in [None, Some("3")] {
        match chunk_rows {
            Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
            None => std::env::remove_var(CHUNK_ROWS),
        }
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let tsv = match run(&request, &bootstrap, fusion) {
                Ok(tsv) => tsv,
                Err(error) => {
                    failures.push(format!("{fusion:?} chunk rows {chunk_rows:?}: {error}"));
                    continue;
                }
            };
            assert_eq!(
                tsv.lines().skip(1).collect::<Vec<_>>(),
                expected,
                "{fusion:?} chunk rows {chunk_rows:?}"
            );
        }
    }
    std::env::remove_var(CHUNK_ROWS);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn containment_joins_of_two_region_tables_match_postgis() {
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
