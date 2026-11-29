// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};

const SQL: &str = include_str!("../fixtures/spatialbench-q1/q1.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q1/sf1-expected.json");
const EXPECTED_TSV: &str = include_str!("../fixtures/spatialbench-q1/sf1-expected.tsv");

#[test]
fn canonical_q1_sql_and_complete_sf1_oracle_are_pinned() {
    let sql_sha256 = format!("{:x}", Sha256::digest(SQL.as_bytes()));
    assert_eq!(
        sql_sha256,
        "c3e013d4a736b0c462c3bac7d5e0cd349f041b5a5cf2cd280f8f58bbc7e5e962"
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["schema"], 1);
    assert_eq!(expected["sql_sha256"], sql_sha256);
    assert_eq!(
        expected["sql_source_revision"],
        "2c88536a24b3c34c13cc93a465e9e7c199128833"
    );
    assert_eq!(
        expected["sql_source_sha256"],
        "2017ca7e9ca6ad234cfe393782495a015ade8f1ccb5ad34c493bfefb1b9bfc63"
    );
    assert_eq!(
        expected["source_revision"],
        "02572d236839e91a02625ea7c0b0e607452c3556"
    );
    assert_eq!(expected["row_count"], 94);
    assert_eq!(expected["rows_artifact"], "sf1-expected.tsv");
    assert_eq!(expected["input"]["row_count"], 6_000_000);
    assert_eq!(expected["input"]["parquet_files"], 2);
    assert_eq!(
        expected["input"]["rows_per_file"],
        serde_json::json!([3_000_000, 3_000_000])
    );
    assert_eq!(
        expected["columns"],
        serde_json::json!([
            { "name": "t_tripkey", "type": "int64", "nullable": true, "null_count": 0 },
            { "name": "pickup_lon", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "pickup_lat", "type": "float64", "nullable": true, "null_count": 0 },
            { "name": "t_pickuptime", "type": "timestamp[us]", "nullable": true, "null_count": 0 },
            { "name": "distance_to_center", "type": "float64", "nullable": true, "null_count": 0 }
        ])
    );
    assert_eq!(
        expected["source_csv_sha256"],
        "fb8f71673cb229b36f8556f694cdb347bb8b848fa080c6204187bc4501b9b004"
    );
    assert_eq!(
        expected["source_parquet_sha256"],
        "fc8bfa62ee7be780f453591020aef89119a38e404928bc92ed3f256b374cfe59"
    );
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "41fcc135911f9a44cc9f88354f5266140620d98d9602c39686147925fa3f8741"
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(EXPECTED_TSV.as_bytes())),
        expected["canonical_tsv_sha256"].as_str().unwrap()
    );

    let rows = EXPECTED_TSV.lines().collect::<Vec<_>>();
    assert_eq!(rows.len(), 95);
    assert_eq!(
        rows[0],
        "t_tripkey\tpickup_lon\tpickup_lat\tt_pickuptime\tdistance_to_center"
    );
    let mut prior: Option<(f64, i64)> = None;
    for (index, row) in rows[1..].iter().enumerate() {
        let fields = row.split('\t').collect::<Vec<_>>();
        assert_eq!(fields.len(), 5, "oracle row {index}");
        let key = fields[0].parse::<i64>().expect("int64 trip key");
        let longitude = fields[1].parse::<f64>().expect("float64 longitude");
        let latitude = fields[2].parse::<f64>().expect("float64 latitude");
        let distance = fields[4].parse::<f64>().expect("float64 distance");
        assert!(longitude.is_finite() && latitude.is_finite() && distance.is_finite());
        assert_eq!(fields[3].len(), 19, "timestamp at oracle row {index}");
        if let Some((prior_distance, prior_key)) = prior {
            assert!(
                prior_distance < distance || (prior_distance == distance && prior_key <= key),
                "oracle ordering at row {index}"
            );
        }
        prior = Some((distance, key));
    }
    assert_eq!(
        expected["first_row"],
        serde_json::json!([
            1451371,
            -111.791052127,
            34.826733457,
            "1998-08-12 06:47:01",
            0.05243333056935387
        ])
    );
    assert_eq!(
        expected["last_row"],
        serde_json::json!([
            3872732,
            -111.314839774,
            34.844786182,
            "1995-06-15 01:32:30",
            0.4468552848425301
        ])
    );
}
