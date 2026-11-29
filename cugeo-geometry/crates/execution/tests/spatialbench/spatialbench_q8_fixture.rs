// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q8/q8.sql");
const LOCAL_FILES_SQL: &str = include_str!("../fixtures/spatialbench-q8-local-files/q8.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q8/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q8/sf1-expected.tsv");

#[test]
fn canonical_q8_sql_and_complete_sf1_oracle_are_pinned() {
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));
    assert_eq!(
        sql_sha256,
        "f1c261554eb787824756f1042d8ed8a9eacc2ec4fa58a3c2ccf01c4709162f47"
    );
    assert_eq!(SQL, LOCAL_FILES_SQL);
    assert!(!SQL.contains(".parquet"));

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["sql_sha256"], sql_sha256);
    assert_eq!(
        expected["sql_source_sha256"],
        "2017ca7e9ca6ad234cfe393782495a015ade8f1ccb5ad34c493bfefb1b9bfc63"
    );
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "54dc666c91a40e4daff2641edcb2eff12fa6b32b4bb91def6c3bd22b55e5ac35"
    );
    assert!(expected["oracle_engine"]
        .as_str()
        .unwrap()
        .starts_with("SedonaDB 0.4.0"));
    assert_eq!(expected["rows_artifact"], "sf1-expected.tsv");
    assert_eq!(expected["row_count"], 100);
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );

    let mut lines = EXPECTED_TSV.lines();
    assert_eq!(
        lines.next(),
        Some("b_buildingkey\tb_name\tnearby_pickup_count")
    );
    let rows: Vec<(i64, &str, i64)> = lines
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 3);
            (
                fields[0].parse().unwrap(),
                fields[1],
                fields[2].parse().unwrap(),
            )
        })
        .collect();
    assert_eq!(rows.len(), 100);
    assert_eq!(rows[0], (3779, "linen", 42));
    assert_eq!(rows[99], (1441, "rosy", 1));
    // ORDER BY nearby_pickup_count DESC, b_buildingkey ASC.
    assert!(rows
        .windows(2)
        .all(|pair| (-pair[0].2, pair[0].0) < (-pair[1].2, pair[1].0)));
}
