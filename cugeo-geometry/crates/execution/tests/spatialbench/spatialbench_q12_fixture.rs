// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;
use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q12/q12.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q12/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q12/sf1-expected.tsv");

#[test]
fn canonical_q12_sql_and_complete_sf1_oracle_are_pinned() {
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));
    assert_eq!(
        sql_sha256,
        "0814efb6495b494547e365ddb375a537d2cc8a8713798fd1ba3a722bbb917ab7"
    );
    assert!(SQL.contains("ON ST_KNN(t.pickup_geom, b.boundary_geom, 5, FALSE)"));
    assert!(SQL.contains("ORDER BY avg_distance_to_5_nearest DESC, t_tripkey ASC"));

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(expected["sql_sha256"], sql_sha256);
    assert_eq!(
        expected["sql_source_sha256"],
        "cef659dd50fef5bab479fe27e6e5af757fc991df6067727cd51b298a73d5e7ab"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "9ce2f06431a4d08120b0df76b714b8fedb378cb0a191d335067fe9f788992eb4"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "1c277a9e8f93360aa5163635d0b96975cf33ab895a9400b0be10da726c8ac993"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "922f6e9788216f05bf6a7ab704ad46e4115ac6b4f86b6868f0d76365e526ce81"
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
    assert!(expected["independent_cross_check"]
        .as_str()
        .unwrap()
        .starts_with("tools/spatialbench_q12_sf1_crosscheck.py, DuckDB"));
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );
    assert_eq!(EXPECTED_TSV.lines().count(), 101);
    assert_eq!(
        expected["columns"],
        json!([
            {
                "name": "t_tripkey",
                "type": "int64",
                "nullable": true,
                "null_count": 0
            },
            {
                "name": "avg_distance_to_5_nearest",
                "type": "float64",
                "nullable": true,
                "null_count": 0
            }
        ])
    );
    assert_eq!(expected["first_row"], json!([1397637, 82.40977530183955]));
    assert_eq!(expected["last_row"], json!([358232, 80.07524631809912]));

    let comparison = expected["comparison"].as_object().unwrap();
    assert_eq!(comparison.len(), 5);
    assert!(comparison["float64"]
        .as_str()
        .unwrap()
        .contains("abs_tol=1e-12"));
    assert!(comparison["knn_bag"]
        .as_str()
        .unwrap()
        .contains("exactly five"));
    assert!(comparison["neighbor_ties"]
        .as_str()
        .unwrap()
        .contains("same observable average"));
    assert!(comparison["result_ties"]
        .as_str()
        .unwrap()
        .contains("t_tripkey ASC"));
}
