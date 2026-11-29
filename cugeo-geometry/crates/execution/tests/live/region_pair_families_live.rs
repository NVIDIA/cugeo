// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Region self-joins (a keyed SPATIAL_JOIN and its overlap areas) from SQL
//! over every geometry family a decode holds, through the public local-file
//! path, against the reference.
//!
//! Running the checked-in `region-pair-families` queries (SpatialBench
//! Q9 and a `<>` overlap bag) over Point, LineString/Polygon/MultiPolygon,
//! zero-length-line columns and a column mixing Points with region rows,
//! declared and undeclared in GeoParquet.

use crate::distance_band::canonical;
use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/region-pair-families")
}

fn request(sql: &str, table: &str) -> LocalFileQueryRequest {
    let sql_path = root().join(sql);
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("building", root().join(table))
        .unwrap();
    LocalFileQueryRequest {
        sql: fs::read_to_string(&sql_path).unwrap(),
        sql_path,
        file_catalog,
    }
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn region_self_joins_over_every_family_match_postgis() {
    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root().join("manifest.json")).unwrap()).unwrap();
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty(), "the manifest lists no cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let types = case["types"].as_str().unwrap();
        let result = execute_local_file_query(
            &request(
                case["sql"].as_str().unwrap(),
                case["table"].as_str().unwrap(),
            ),
            &bootstrap,
        )
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut tsv = Vec::new();
        write_tsv(&result, &mut tsv).unwrap();
        let tsv = String::from_utf8(tsv).unwrap();
        let mut actual: Vec<_> = tsv.lines().skip(1).map(|l| canonical(l, types)).collect();
        let expected_text =
            fs::read_to_string(root().join(case["expected"].as_str().unwrap())).unwrap();
        let mut expected: Vec<_> = expected_text.lines().map(|l| canonical(l, types)).collect();
        assert!(!expected.is_empty(), "{name}");
        if !case["ordered"].as_bool().unwrap() {
            actual.sort();
            expected.sort();
        }
        assert_eq!(actual, expected, "{name}:\n{tsv}");
    }
}
