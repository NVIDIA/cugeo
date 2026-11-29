// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q3/q3.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q3/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q3/sf1-expected.tsv");

#[test]
fn canonical_q3_sql_and_complete_sf1_oracle_are_pinned() {
    assert_eq!(
        format!("{:x}", Sha256::digest(SQL.as_bytes())),
        "e80b59fdfa2612c4e1e50f3bc9de54a53270a6a029f0e17611ba25e9906da2ee"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["row_count"], 22);
    assert_eq!(expected["rows_artifact"], "sf1-expected.tsv");
    assert_eq!(expected["columns"].as_array().unwrap().len(), 5);
    assert_eq!(
        expected["query_source"],
        "sedona-spatialbench/spatialbench-queries/print_queries.py"
    );
    assert_eq!(
        expected["query_source_revision"],
        "68fbe5d648f58b7f1ef3895cbb7a15e87d3097e4"
    );
    assert_eq!(
        expected["query_source_sha256"],
        "2017ca7e9ca6ad234cfe393782495a015ade8f1ccb5ad34c493bfefb1b9bfc63"
    );
    assert_eq!(
        expected["sql_sha256"],
        "e80b59fdfa2612c4e1e50f3bc9de54a53270a6a029f0e17611ba25e9906da2ee"
    );
    assert_eq!(
        expected["source"],
        "sedona-spatialbench/benchmark/answers/sf1/q3.csv"
    );
    assert_eq!(
        expected["source_parquet"],
        "sedona-spatialbench/benchmark/answers/sf1/q3.parquet"
    );
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "6f467fb5ba555cd08c615a472cd02d3afe5e93a1db6c94c99ef64544fb42be45"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "ce13448de504b6a6c4787c3fc4e0ece7edcb8d9f28f65eff8f9732b2ae74ac01"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "0ae91783123c33bddd05c160d9aa96de346fb1570c773bac4ce270d077e88b7f"
    );
    assert_eq!(
        expected["canonical_tsv_format"],
        "UTF-8, LF, header included; decoded CSV fields joined by tabs in source order"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );

    let rows = EXPECTED_TSV.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 23);
    assert_eq!(
        rows[0],
        "pickup_month\ttotal_trips\tavg_distance\tavg_duration_seconds\tavg_fare"
    );
    for (index, row) in rows[1..].iter().enumerate() {
        let fields = row.split('\t').collect::<Vec<_>>();
        assert_eq!(fields.len(), 5, "oracle row {index}");
        assert_eq!(fields[0].len(), 10, "date at oracle row {index}");
        assert!(
            fields[1].parse::<i64>().is_ok(),
            "count at oracle row {index}"
        );
        for field in &fields[2..] {
            let value = field.parse::<f64>().expect("normalized float64 field");
            assert!(value.is_finite(), "float64 at oracle row {index}");
        }
    }

    let columns = expected["columns"].as_array().unwrap();
    let expected_columns = [
        ("pickup_month", "timestamp[us]"),
        ("total_trips", "int64"),
        ("avg_distance", "float64"),
        ("avg_duration_seconds", "float64"),
        ("avg_fare", "float64"),
    ];
    for (column, (name, data_type)) in columns.iter().zip(expected_columns) {
        assert_eq!(column["name"], name);
        assert_eq!(column["type"], data_type);
        assert_eq!(column["nullable"], true);
        assert_eq!(column["null_count"], 0);
    }

    assert_eq!(
        expected["normalization"]["timestamps"],
        "timestamp[us] in Parquet; midnight values rendered as YYYY-MM-DD in CSV"
    );
    assert_eq!(
        expected["normalization"]["durations"],
        "SQL avg_duration intervals converted to float64 total seconds and renamed avg_duration_seconds"
    );
    assert_eq!(
        expected["normalization"]["decimals"],
        "SQL avg_distance and avg_fare decimals converted to float64"
    );
    assert_eq!(
        expected["first_row"],
        serde_json::json!(["1992-04-01T00:00:00.000000", 2, 0.00002, 5027.0, 0.000075])
    );
    assert_eq!(
        expected["last_row"],
        serde_json::json!(["1998-11-01T00:00:00.000000", 1, 0.00002, 4959.0, 0.00006])
    );
}
