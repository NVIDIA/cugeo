// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Spatial joins whose Point and region sides predicate direction or
//! grouping keys chose wrongly for the data, over the checked-in
//! `spatialbench-streamed-top-k` fixture (Point trips, Polygon zones).
//!
//! The end-to-end retry of such a join as a join observed at run time
//! (the evidence plan's decode refuses the data; the query is planned again
//! with sides decided by declared families only), checked against PostgreSQL
//! semantics: a Point never contains a polygon, and a join grouped by the
//! Point side's key equals the host aggregation of its pairs.

use cugeo_geometry_execution::{
    query_cli::{execute_local_file_query, write_tsv, LocalFileQueryRequest, NativeQueryBootstrap},
    source::LocalFileCatalog,
};
use std::{collections::BTreeMap, path::PathBuf};

fn request(sql: &str) -> LocalFileQueryRequest {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spatialbench-streamed-top-k");
    let mut file_catalog = LocalFileCatalog::new();
    file_catalog
        .insert_file("trip", root.join("trip.parquet"))
        .unwrap();
    file_catalog
        .insert_file("zone", root.join("zone.parquet"))
        .unwrap();
    LocalFileQueryRequest {
        sql: sql.to_owned(),
        sql_path: root.join("observed-join-sides.sql"),
        file_catalog,
    }
}

/// The result rows (header dropped), sorted.
fn rows(bootstrap: &NativeQueryBootstrap, sql: &str) -> Vec<String> {
    let result = execute_local_file_query(&request(sql), bootstrap)
        .unwrap_or_else(|error| panic!("{sql}: {error}"));
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    let mut rows: Vec<String> = String::from_utf8(tsv)
        .unwrap()
        .lines()
        .skip(1)
        .map(str::to_owned)
        .collect();
    rows.sort();
    rows
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn joins_whose_evidence_contradicts_the_data_run_observed() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let pickup = "ST_GeomFromWKB(t.t_pickuploc)";
    let boundary = "ST_GeomFromWKB(z.z_boundary)";
    // Predicate direction names the trip the region side: no pair holds.
    for (predicate, first, second) in [
        ("ST_Contains", pickup, boundary),
        ("ST_Covers", pickup, boundary),
        ("ST_Within", boundary, pickup),
        ("ST_CoveredBy", boundary, pickup),
    ] {
        assert_eq!(
            rows(
                &bootstrap,
                &format!(
                    "SELECT COUNT(*) AS n FROM zone z JOIN trip t ON {predicate}({first}, {second})"
                )
            ),
            ["0"],
            "{predicate}"
        );
        assert!(rows(
            &bootstrap,
            &format!(
                "SELECT t.t_tripkey AS k, z.z_zonekey AS z FROM trip t JOIN zone z \
                 ON {predicate}({first}, {second})"
            )
        )
        .is_empty());
    }
    // Grouping keys of the trip name it the region side. The pairs of the
    // same join (no side evidence) aggregated on the host are the oracle.
    for predicate in ["ST_Intersects", "ST_DWithin"] {
        let radius = if predicate == "ST_DWithin" {
            ", 0.5"
        } else {
            ""
        };
        let on = format!("{predicate}({pickup}, {boundary}{radius})");
        let pairs = rows(
            &bootstrap,
            &format!("SELECT t.t_tripkey AS k, z.z_zonekey AS z FROM trip t JOIN zone z ON {on}"),
        );
        assert!(
            !pairs.is_empty(),
            "{predicate}: the fixture pairs trips and zones"
        );
        let mut expected: BTreeMap<String, u64> = BTreeMap::new();
        for pair in &pairs {
            *expected
                .entry(pair.split('\t').next().unwrap().to_owned())
                .or_default() += 1;
        }
        let mut expected: Vec<String> = expected
            .into_iter()
            .map(|(key, count)| format!("{key}\t{count}"))
            .collect();
        expected.sort();
        assert_eq!(
            rows(
                &bootstrap,
                &format!(
                    "SELECT t.t_tripkey AS k, COUNT(*) AS n FROM trip t JOIN zone z ON {on} \
                     GROUP BY t.t_tripkey"
                )
            ),
            expected,
            "{predicate}"
        );
    }
}
