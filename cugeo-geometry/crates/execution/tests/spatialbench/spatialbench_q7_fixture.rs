// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;
use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q7/q7.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q7/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q7/sf1-expected.tsv");

#[test]
fn canonical_q7_sql_and_complete_sf1_oracle_are_pinned() {
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));
    assert_eq!(
        sql_sha256,
        "d6017214d434fc98592b16d07ee298a33e6a0c5a77dfcea1ef4a7c2925a8a7da"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(
        expected["query_source"],
        "sedona-spatialbench/spatialbench-queries/print_queries.py:SpatialBenchBenchmark.q7"
    );
    assert_eq!(
        expected["source_revision"],
        "2c88536a24b3c34c13cc93a465e9e7c199128833"
    );
    assert_eq!(
        expected["query_source_sha256"],
        "2017ca7e9ca6ad234cfe393782495a015ade8f1ccb5ad34c493bfefb1b9bfc63"
    );
    assert_eq!(expected["canonical_sql_sha256"], sql_sha256);
    assert_eq!(
        expected["source_csv_sha256"],
        "d9f813c416ba27c5fa78efb1f17b7bf669b3c80e7ee55fc28f9b020df606a2d1"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "fbf17e5bb0332db3c750615e3177567bc364630a05c572f07ad98d12a61c8fa5"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "a61e6ae0db47267b3ae063b0e68fc5699b076ff313cfd6f93dfdd31d2d36c515"
    );
    assert_eq!(expected["row_count"], 100);
    assert_eq!(
        expected["rows_artifact"]
            .as_str()
            .unwrap()
            .split(',')
            .next(),
        Some("sf1-expected.tsv")
    );
    assert!(expected["oracle_engine"]
        .as_str()
        .unwrap()
        .starts_with("SedonaDB 0.4.0"));
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert_eq!(EXPECTED_TSV.lines().count(), 101);
    assert_eq!(expected["input"]["row_count"], 6_000_000);
    assert_eq!(
        expected["input"]["projected_columns"],
        json!(["t_tripkey", "t_distance", "t_pickuploc", "t_dropoffloc"])
    );
    assert_eq!(
        expected["columns"],
        json!([
            { "name": "t_tripkey", "type": "int64", "nullable": true, "null_count": 0 },
            { "name": "reported_distance_m", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "line_distance_m", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "detour_ratio", "type": "float64", "nullable": true, "null_count": 0 }
        ])
    );
    assert_eq!(
        expected["first_row"],
        json!([4688563, 0.0001, 11111.126052681648, 8.99998789734414e-09])
    );
    assert_eq!(
        expected["last_row"],
        json!([
            1588183,
            0.00012,
            13333.352692171564,
            8.999_986_932_803_168e-9
        ])
    );
    assert_eq!(
        expected["float_normalization"],
        "All floating fields are finite IEEE-754 binary64 values. CSV and Parquet values decode to identical binary64 values; canonical TSV uses the CSV's lowercase shortest round-trip decimal spelling."
    );
    assert!(expected["product_result_comparison"]["reported_distance_m"]
        .as_str()
        .unwrap()
        .contains("Decimal(15,5)"));
    assert!(expected["historical_artifact_schema_boundary"]
        .as_str()
        .unwrap()
        .contains("Float64 line nonnull"));
}
