// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const CANONICAL_SQL: &str = include_str!("../fixtures/spatialbench-q1/q1.sql");
const CATALOG: &str = include_str!("../fixtures/spatialbench-q1-local-files/catalog.json");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q1-local-files/q1-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q1-local-files/renamed-q1-expected.json");
const RENAMED_SQL: &str =
    include_str!("../fixtures/spatialbench-q1-local-files/renamed-nearest-trips.sql");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q1-local-files")
}

#[test]
fn local_file_catalog_keeps_canonical_sql_unchanged_and_paths_out_of_sql() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["schema"], 1);
    assert_eq!(catalog["kind"], "spatialbench-q1-local-files");
    assert_eq!(catalog["sql"], CANONICAL_SQL);
    assert_eq!(
        format!("{:x}", Sha256::digest(CANONICAL_SQL.as_bytes())),
        "c3e013d4a736b0c462c3bac7d5e0cd349f041b5a5cf2cd280f8f58bbc7e5e962"
    );
    assert_eq!(
        fs::read_to_string(fixture_root().join("q1.sql")).unwrap(),
        CANONICAL_SQL
    );
    assert!(!CANONICAL_SQL.contains(".parquet"));
    assert!(!RENAMED_SQL.contains(".parquet"));

    let tables = catalog["tables"].as_object().unwrap();
    assert_eq!(tables.len(), 2);
    assert_eq!(
        tables["trip"]["projected_columns"],
        serde_json::json!(["t_tripkey", "t_pickuploc", "t_pickuptime"])
    );
    assert_eq!(
        tables["journey"]["projected_columns"],
        serde_json::json!(["ride_key", "origin_wkb", "started_at"])
    );
    for source in tables.values() {
        assert_eq!(source["format"], "parquet");
        assert!(fixture_root()
            .join(source["path"].as_str().unwrap())
            .is_file());
    }
    for canonical_name in ["trip", "t_tripkey", "t_pickuploc", "t_pickuptime"] {
        assert!(
            !RENAMED_SQL.contains(canonical_name),
            "renamed query retained {canonical_name}"
        );
    }
}

#[test]
fn checked_in_fixture_proves_global_topk_and_cutoff_tiebreak() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["inputs"]["trip"]["row_count"], 129);
    assert_eq!(catalog["inputs"]["trip"]["qualifying_row_count"], 126);
    assert_eq!(catalog["inputs"]["trip"]["parquet_row_group_size"], 17);
    assert_eq!(catalog["inputs"]["trip"]["parquet_row_group_count"], 8);
    assert_eq!(catalog["parquet_layout"]["data_page_size_bytes"], 256);
    assert_eq!(catalog["parquet_layout"]["write_batch_size"], 8);
    assert_eq!(catalog["expected"]["canonical"]["row_count"], 100);

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 100);
    assert_eq!(expected["qualifying_row_count"], 126);
    let page_counts = expected["selected_rows_per_source_row_group"]
        .as_array()
        .unwrap();
    assert_eq!(page_counts.len(), 8);
    assert!(page_counts.iter().all(|count| count.as_u64().unwrap() > 0));
    assert_eq!(
        expected["cutoff_tie"]["member_tripkeys"],
        serde_json::json!([100, 200, 300, 400, 500, 600])
    );
    assert_eq!(
        expected["cutoff_tie"]["included_tripkeys"],
        serde_json::json!([100, 200])
    );
    assert_eq!(
        expected["cutoff_tie"]["excluded_tripkeys"],
        serde_json::json!([300, 400, 500, 600])
    );
    assert_eq!(rows.last().unwrap()["t_tripkey"], 200);

    let timestamps = rows
        .iter()
        .map(|row| {
            row["t_pickuptime"]["unix_epoch_milliseconds"]
                .as_i64()
                .unwrap()
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        timestamps.len(),
        100,
        "timestamp projection lost row identity"
    );
}

#[test]
fn renamed_under_limit_fixture_makes_each_filter_rejection_observable() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    let input = &catalog["inputs"]["journey"];
    assert_eq!(input["role"], "under-limit spatial filtering");
    assert_eq!(input["row_count"], 10);
    assert_eq!(input["qualifying_row_count"], 7);
    assert_eq!(input["parquet_row_group_size"], 4);
    assert_eq!(input["parquet_row_group_count"], 3);
    assert_eq!(
        input["excluded_cases"],
        serde_json::json!(["NULL geometry", "empty Point", "outside radius"])
    );
    assert_eq!(catalog["expected"]["renamed_under_limit"]["row_count"], 7);

    let expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(expected["input_row_count"], 10);
    assert_eq!(expected["qualifying_row_count"], 7);
    assert_eq!(expected["row_count"], 7);
    assert_eq!(expected["limit"], 100);
    assert_eq!(expected["limit_truncated"], false);
    assert_eq!(
        expected["selected_rows_per_source_row_group"],
        serde_json::json!([2, 3, 2])
    );
    assert_eq!(
        expected["rejected_inputs"],
        serde_json::json!([
            { "source_row": 1, "t_tripkey": 90001, "case": "null-geometry" },
            { "source_row": 3, "t_tripkey": 90002, "case": "empty-point" },
            { "source_row": 5, "t_tripkey": 90003, "case": "outside-radius" }
        ])
    );
    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 7);
    let keys = rows
        .iter()
        .map(|row| row["t_tripkey"].as_i64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(keys, [11, 15, 22, 31, 44, 55, 66]);
    assert!(keys
        .iter()
        .all(|key| ![90_001, 90_002, 90_003].contains(key)));
    let timestamps = rows
        .iter()
        .map(|row| {
            row["t_pickuptime"]["unix_epoch_milliseconds"]
                .as_i64()
                .unwrap()
        })
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        timestamps.len(),
        7,
        "timestamp projection lost row identity"
    );
}
