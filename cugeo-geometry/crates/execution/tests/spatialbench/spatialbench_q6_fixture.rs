// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q6/q6.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q6/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q6/sf1-expected.tsv");

#[test]
fn canonical_q6_sql_and_complete_sf1_oracle_are_pinned() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));

    assert_eq!(
        sql_sha256,
        "cf516e528149a1f74a67a8e301df080162cd797f1fb3d4acb9bc3c7650183a80"
    );
    assert_eq!(expected["canonical_sql_sha256"], sql_sha256);
    assert_eq!(
        expected["canonical_sql_format"],
        "SpatialBenchBenchmark.q6().strip() plus one trailing LF"
    );
    assert_eq!(expected["schema"], 1);
    assert_eq!(
        expected["query_source"],
        "sedona-spatialbench/spatialbench-queries/print_queries.py"
    );
    assert_eq!(
        expected["query_source_revision"],
        "2c88536a24b3c34c13cc93a465e9e7c199128833"
    );
    assert_eq!(
        expected["query_source_sha256"],
        "2017ca7e9ca6ad234cfe393782495a015ade8f1ccb5ad34c493bfefb1b9bfc63"
    );
    assert_eq!(
        expected["source_sql_sha256"],
        "fc0fb81e0ddc1f69a354a73983e262088965c75fd1d515d07aadbbfe8e14832a"
    );
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(
        expected["source"],
        "sedona-spatialbench/benchmark/answers/sf1/q6.csv"
    );
    assert_eq!(
        expected["source_parquet"],
        "sedona-spatialbench/benchmark/answers/sf1/q6.parquet"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "6a97b6fae54d4d2d0b54a26ce3ba1882f4ba5e7d2042dde8131dfe74cafd1efd"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "a8537963bb59e6f8b3ce0f47d02808daf1fc9ea6b00b6abb76cbdb3e27c5d3a0"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "1c1aec5281378cf6aed21c33bbc37f82eaff543f6f6cdc6bad3364ba0c3d7c35"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"]
    );
    assert_eq!(
        expected["canonical_tsv_format"],
        "UTF-8, LF, header included; decoded CSV fields joined by tabs in source order"
    );
    assert_eq!(expected["row_count"], 3);
    assert_eq!(
        expected["product_result_comparison"]["avg_distance"],
        "Convert exact product Numeric text to float64 only at the comparison boundary; compare with rtol=1e-6 and atol=1e-9."
    );
    assert_eq!(
        expected["product_result_comparison"]["avg_duration_seconds"],
        "Convert exact product Duration(microsecond) to float64 total seconds only at the comparison boundary; compare with rtol=1e-6 and atol=1e-9."
    );
    assert_eq!(
        expected["columns"],
        serde_json::json!([
            { "name": "z_zonekey", "type": "int64", "nullable": true, "null_count": 0 },
            { "name": "z_name", "type": "large_string", "nullable": true, "null_count": 0 },
            { "name": "total_pickups", "type": "int64", "nullable": true, "null_count": 0 },
            { "name": "avg_distance", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "avg_duration_seconds", "type": "float64", "nullable": true, "null_count": 0 }
        ])
    );
    assert_eq!(
        expected["normalization"],
        serde_json::json!([
            {
                "source_name": "avg_distance",
                "canonical_name": "avg_distance",
                "rule": "decimal_to_float64"
            },
            {
                "source_name": "avg_duration",
                "canonical_name": "avg_duration_seconds",
                "rule": "duration_to_total_seconds_float64"
            }
        ])
    );
    assert_eq!(
        expected["first_row"],
        serde_json::json!([149106, "Coconino County", 541, 0.000030406, 6316.591])
    );
    assert_eq!(
        expected["last_row"],
        serde_json::json!([82996, "Gila County", 39, 0.000021282, 4619.769])
    );
}
