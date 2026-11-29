// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Scalar LATERAL projections and the PostgreSQL nearest-neighbor join,
//! from SQL, through the public
//! local-file path on the GPU, fused and forced-generic, resident and in
//! small scan chunks, against retained pinned reference rows. Scalar cases
//! cover duplicate and NULL rows, subqueries, ON filters and conditional
//! demand. For nearest-neighbor joins, NULL distances
//! (a NULL or EMPTY operand, or a distance not below the binary32 maximum)
//! rank last so each query row gets min(k, targets) rows, query rows a LEFT
//! JOIN NULL-extends keep theirs, and a target that would raise on a row
//! outside the LIMIT is not evaluated there. The `ST_KNN` spelling of the same
//! join runs against the LATERAL query it returns, where a NULL distance forms
//! no pair, through the generic join and the fused kNN average. Computed
//! per-row operands (a centroid target, a constructed query Point, both, and
//! both sides projected with ST_Transform) run the same join. The columns
//! a case's manifest record names as distances compare within the distance
//! band (`distance_band.rs`); every other cell compares exactly. A case the
//! manifest marks `transform` is refused with the missing-executor reason on
//! an image built without ST_Transform.
//!
//! Running the checked-in `lateral-knn` queries.

use cugeo_geometry_execution::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    query_cli::{
        execute_local_file_query_with_options, write_tsv, LocalFileQueryError,
        LocalFileQueryRequest, NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

use crate::distance_band::{canonical, Band};
use crate::wkb_row_srid_live::{check_refusal, with_transform};

/// Overrides the rows per scan chunk; two split every fixture table.
const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/lateral-knn")
}

fn request(sql: &str, tables: &[String]) -> LocalFileQueryRequest {
    let sql_path = root().join(sql);
    let mut file_catalog = LocalFileCatalog::new();
    for name in tables {
        file_catalog
            .insert_file(name, root().join(format!("{name}.parquet")))
            .unwrap();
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
) -> Result<String, LocalFileQueryError> {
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
    )?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(String::from_utf8(tsv).unwrap())
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn lateral_nearest_neighbors_match_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let tables: Vec<String> = manifest["tables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|table| table.as_str().unwrap().to_owned())
        .collect();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    let transform = with_transform(&bootstrap);
    let mut failures = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let types = case["types"].as_str().unwrap();
        let band = Band::of(&manifest, case);
        let request = request(case["sql"].as_str().unwrap(), &tables);
        let mut expected: Vec<_> =
            fs::read_to_string(root().join(case["expected"].as_str().unwrap()))
                .unwrap()
                .lines()
                .map(|line| canonical(line, types))
                .collect();
        let ordered = case["ordered"].as_bool().unwrap();
        if !ordered {
            expected.sort();
        }
        for chunk_rows in [None, Some("2")] {
            match chunk_rows {
                Some(rows) => std::env::set_var(CHUNK_ROWS, rows),
                None => std::env::remove_var(CHUNK_ROWS),
            }
            for fusion in [Fusion::Enabled, Fusion::Disabled] {
                let label = format!("{name} {fusion:?} chunk rows {chunk_rows:?}");
                let result = run(&request, &bootstrap, fusion);
                if case["transform"].as_bool().unwrap() && !transform {
                    match result {
                        Err(error) => check_refusal(
                            &label,
                            &error,
                            Some("CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE"),
                            "requires a coordinate transformation executor",
                        ),
                        Ok(tsv) => failures.push(format!("{label}: not refused:\n{tsv}")),
                    }
                    continue;
                }
                let tsv = match result {
                    Ok(tsv) => tsv,
                    Err(error) => {
                        failures.push(format!("{label}: {error}"));
                        continue;
                    }
                };
                let mut actual: Vec<_> = tsv
                    .lines()
                    .skip(1)
                    .map(|line| canonical(line, types))
                    .collect();
                if !ordered {
                    actual.sort();
                }
                if !band.rows_match(&actual, &expected, types) {
                    failures.push(format!("{label}: expected {expected:?}\n{tsv}"));
                }
            }
        }
        std::env::remove_var(CHUNK_ROWS);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
