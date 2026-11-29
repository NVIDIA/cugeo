// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "cudf-request")]

//! Streamed point-input scans of the TopK-terminated SpatialBench shapes over
//! the checked-in `spatialbench-streamed-top-k` fixture: Q4's point-side
//! TopK selection, Q5's grouped hull membership and Q12's KNN AVG TopK.
//!
//! Every forced chunking, down to one-row chunks, must reproduce the complete
//! input result (and Q4 its independent oracle), also when the trip rows
//! arrive in a scrambled order: Q4 and Q12 byte for byte; Q5, whose ORDER BY
//! leaves ties (one customer key with two names), in SQL order with each tie
//! group as a bag, where a tie group the LIMIT cuts may hold any of its rows. Q12's fused KNN TopK keeps the full
//! grouped state across chunks: the checked-in Q12 fixture repeats one trip
//! key at rows 51 and 86, and a chunking that splits them is exact too.
//!
//! The chunking knob is a process environment variable, so the module holds
//! exactly one test, which tools/live_tests.py runs alone in its process, and
//! mutates it sequentially.

use crate::spatialbench_q5_result as q5_result;

use cugeo_geometry_execution::{
    query_cli::{
        execute_local_file_query, write_tsv, LocalFileQueryError, LocalFileQueryRequest,
        NativeQueryBootstrap,
    },
    source::LocalFileCatalog,
};
use std::{fs, path::PathBuf};

const CHUNK_ROWS: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";
const Q4_EXPECTED: &str = include_str!("../fixtures/spatialbench-streamed-top-k/q4-expected.json");

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn request(query: u32, root: &str, tables: &[(&str, &str)]) -> LocalFileQueryRequest {
    let fixtures = fixtures();
    let sql_path = fixtures.join(format!("spatialbench-q{query}/q{query}.sql"));
    let mut file_catalog = LocalFileCatalog::new();
    for (relation, file) in tables {
        file_catalog
            .insert_file(*relation, fixtures.join(root).join(file))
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
    chunk_rows: Option<u64>,
) -> Result<Vec<u8>, LocalFileQueryError> {
    match chunk_rows {
        Some(rows) => std::env::set_var(CHUNK_ROWS, rows.to_string()),
        None => std::env::remove_var(CHUNK_ROWS),
    }
    let result = execute_local_file_query(request, bootstrap);
    std::env::remove_var(CHUNK_ROWS);
    let result = result?;
    let mut tsv = Vec::new();
    write_tsv(&result, &mut tsv).unwrap();
    Ok(tsv)
}

#[test]
#[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
fn streamed_top_k_shapes_match_complete_inputs() {
    let bootstrap = NativeQueryBootstrap::from_process_env().unwrap();
    let root = "spatialbench-streamed-top-k";
    let queries = [(4, "zone"), (5, "customer"), (12, "building")].map(|(query, other)| {
        let other_file = format!("{other}.parquet");
        let ordered = request(
            query,
            root,
            &[("trip", "trip.parquet"), (other, &other_file)],
        );
        let shuffled = request(
            query,
            root,
            &[("trip", "trip-shuffled.parquet"), (other, &other_file)],
        );
        (query, ordered, shuffled)
    });
    // Q5 without its LIMIT: every member of a tie group the LIMIT cuts.
    let q5_limit = 100;
    let mut q5_unlimited = request(
        5,
        root,
        &[("trip", "trip.parquet"), ("customer", "customer.parquet")],
    );
    let limit_clause = format!("LIMIT {q5_limit} ");
    assert_eq!(q5_unlimited.sql.matches(&limit_clause).count(), 1);
    q5_unlimited.sql = q5_unlimited.sql.replace(&limit_clause, "");
    let q5_unlimited = String::from_utf8(run(&q5_unlimited, &bootstrap, None).unwrap()).unwrap();
    for (query, ordered, shuffled) in &queries {
        let complete = run(ordered, &bootstrap, None).unwrap();
        assert!(complete.len() > 40, "Q{query} complete result is too small");
        let check = |actual: Vec<u8>, label: &str| {
            if *query == 5 {
                eprintln!("checking Q5 {label}");
                q5_result::assert_tsv_sql_equivalent(
                    std::str::from_utf8(&actual).unwrap(),
                    std::str::from_utf8(&complete).unwrap(),
                    &q5_unlimited,
                    q5_limit,
                );
            } else {
                assert_eq!(actual, complete, "Q{query} {label}");
            }
        };
        check(
            run(shuffled, &bootstrap, None).unwrap(),
            "over shuffled trips",
        );
        // 1: every row its own chunk; 7 and 64 split every 250-row row group;
        // 999 spans row groups and ends mid-group.
        for rows in [1, 7, 64, 999] {
            check(
                run(ordered, &bootstrap, Some(rows)).unwrap(),
                &format!("with {rows}-row chunks"),
            );
            check(
                run(shuffled, &bootstrap, Some(rows)).unwrap(),
                &format!("over shuffled trips with {rows}-row chunks"),
            );
        }
    }

    // Q4 against the fixture's independent oracle: the LIMIT cutoff falls
    // inside a tip tie that the trip key breaks.
    let expected: serde_json::Value = serde_json::from_str(Q4_EXPECTED).unwrap();
    let mut oracle = String::from("z_zonekey\tz_name\ttrip_count\n");
    for row in expected["rows"].as_array().unwrap() {
        oracle.push_str(&format!(
            "{}\t{}\t{}\n",
            row[0],
            row[1].as_str().unwrap(),
            row[2]
        ));
    }
    let q4 = run(&queries[0].2, &bootstrap, Some(7)).unwrap();
    assert_eq!(String::from_utf8(q4).unwrap(), oracle);

    // Q12 with a group key repeated at rows 51 and 86 (four row groups of 29,
    // 29, 29 and 21 rows): chunkings that split the repeated key (1, 29, 58)
    // and ones that keep it together (87, 108) all give the complete answer.
    let duplicate_key = request(
        12,
        "spatialbench-q12-local-files",
        &[("trip", "trip.parquet"), ("building", "building.parquet")],
    );
    let complete = run(&duplicate_key, &bootstrap, None).unwrap();
    for rows in [1, 29, 58, 87, 108] {
        assert_eq!(
            run(&duplicate_key, &bootstrap, Some(rows)).unwrap(),
            complete,
            "Q12 with {rows}-row chunks"
        );
    }
}
