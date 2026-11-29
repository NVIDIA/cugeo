// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q5/q5.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q5/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q5/sf1-expected.tsv");

#[test]
fn canonical_q5_sql_and_complete_sf1_oracle_are_pinned() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));

    assert_eq!(
        sql_sha256,
        "8b032e2ac8e615a313567ea0ec1889a411415148ca25e400c1b6fe14aad202c6"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED.as_bytes())),
        "e8ee0da15d2ad4b2c7f3f40fe1ff427ef4ba03bb1244f83648dcc6d7d20689b2"
    );
    assert_eq!(expected["query_sql_sha256"], sql_sha256);
    assert_eq!(expected["schema"], 1);
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(
        expected["query_source_sha256"],
        "cef659dd50fef5bab479fe27e6e5af757fc991df6067727cd51b298a73d5e7ab"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "0140c1fa3f520f0f89b72d70845c8b91799cb404472e3cc6648b7553c42e8db4"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "62c949f968c84d5617cc12acc053d0d37b591bc4a8920cd5b68d525eb9ea38c0"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "8272aa4c42a16481dda1452fb6703f3604869e1dda4b674f7e67527fa58981cd"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"]
    );
    assert_eq!(EXPECTED_TSV.lines().count(), 101);
    assert_eq!(expected["row_count"], 100);

    let columns = expected["columns"].as_array().unwrap();
    assert_eq!(columns.len(), 5);
    assert!(columns.iter().all(|column| column["nullable"] == true));
    assert!(columns.iter().all(|column| column["null_count"] == 0));
    assert_eq!(columns[2]["type"], "timestamp[us]");
    assert_eq!(columns[3]["type"], "float64");

    assert_eq!(
        expected["canonical_tsv_format"]["timestamp_normalization"],
        "timezone-naive ISO-8601 YYYY-MM-DDTHH:MM:SS.ffffff"
    );
    assert_eq!(
        expected["canonical_tsv_format"]["float64_normalization"],
        "shortest round-trip decimal (Python repr)"
    );
    assert_eq!(
        expected["first_canonical_tsv_row"],
        "10609\tCustomer#000010609\t1998-05-01T00:00:00.000000\t36943.5600373373\t11"
    );
    assert_eq!(
        expected["last_canonical_tsv_row"],
        "5842\tCustomer#000005842\t1993-09-01T00:00:00.000000\t30614.710538168853\t8"
    );
}
