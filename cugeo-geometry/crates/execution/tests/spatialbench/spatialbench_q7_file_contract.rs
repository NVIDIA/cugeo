// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const CANONICAL_SQL: &str = include_str!("../fixtures/spatialbench-q7/q7.sql");
const CATALOG: &str = include_str!("../fixtures/spatialbench-q7-local-files/catalog.json");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q7-local-files/q7-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q7-local-files/renamed-q7-expected.json");
const RENAMED_SQL: &str =
    include_str!("../fixtures/spatialbench-q7-local-files/renamed-route-detours.sql");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q7-local-files")
}

#[test]
fn local_file_catalog_keeps_canonical_sql_unchanged_and_paths_out_of_sql() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["schema"], 1);
    assert_eq!(catalog["kind"], "spatialbench-q7-local-files");
    assert_eq!(catalog["sql"], CANONICAL_SQL);
    assert_eq!(
        format!("{:x}", Sha256::digest(CANONICAL_SQL.as_bytes())),
        "d6017214d434fc98592b16d07ee298a33e6a0c5a77dfcea1ef4a7c2925a8a7da"
    );
    assert_eq!(
        fs::read_to_string(fixture_root().join("q7.sql")).unwrap(),
        CANONICAL_SQL
    );
    assert!(!CANONICAL_SQL.contains(".parquet"));
    assert!(!RENAMED_SQL.contains(".parquet"));
    assert!(catalog["reference_semantics"]["length"]
        .as_str()
        .unwrap()
        .contains("2D"));
    assert!(catalog["reference_semantics"]["srid"]
        .as_str()
        .unwrap()
        .contains("mixed present SRIDs are an error"));

    let tables = catalog["tables"].as_object().unwrap();
    assert_eq!(tables.len(), 2);
    assert_eq!(
        tables["trip"]["projected_columns"],
        serde_json::json!(["t_tripkey", "t_distance", "t_pickuploc", "t_dropoffloc"])
    );
    assert_eq!(
        tables["journey"]["projected_columns"],
        serde_json::json!([
            "ride_identifier",
            "observed_m",
            "origin_blob",
            "destination_blob"
        ])
    );
    for source in tables.values() {
        assert_eq!(source["format"], "parquet");
        assert!(fixture_root()
            .join(source["path"].as_str().unwrap())
            .is_file());
    }
    for canonical_name in [
        "trip",
        "t_tripkey",
        "t_distance",
        "t_pickuploc",
        "t_dropoffloc",
        "reported_distance_m",
        "line_distance_m",
        "detour_ratio",
    ] {
        assert!(
            !RENAMED_SQL.contains(canonical_name),
            "renamed query retained {canonical_name}"
        );
    }
}

#[test]
fn canonical_fixture_proves_global_topk_and_both_tiebreaks() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["inputs"]["trip"]["row_count"], 128);
    assert_eq!(catalog["inputs"]["trip"]["parquet_row_group_size"], 17);
    assert_eq!(catalog["inputs"]["trip"]["parquet_row_group_count"], 8);
    assert_eq!(catalog["expected"]["canonical"]["row_count"], 100);
    assert_eq!(
        catalog["inputs"]["trip"]["physical_schema"],
        serde_json::json!([
            {"name": "t_tripkey", "type": "int64", "nullable": false},
            {"name": "t_pickuploc", "type": "binary", "nullable": false},
            {"name": "t_dropoffloc", "type": "binary", "nullable": false},
            {"name": "t_distance", "type": "decimal128(15, 5)", "nullable": false},
            {"name": "unprojected_note", "type": "string", "nullable": false}
        ])
    );

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(expected["input_row_count"], 128);
    assert_eq!(rows.len(), 100);
    assert_eq!(expected["limit_truncated"], true);
    assert_eq!(
        expected["result_schema"],
        serde_json::json!([
            {"name": "t_tripkey", "type": "int64", "nullable": false},
            {"name": "reported_distance_m", "type": "numeric(15,5)", "nullable": false},
            {"name": "line_distance_m", "type": "float64", "nullable": false},
            {"name": "detour_ratio", "type": "float64", "nullable": true}
        ])
    );
    let page_counts = expected["selected_rows_per_source_row_group"]
        .as_array()
        .unwrap();
    assert_eq!(page_counts.len(), 8);
    assert!(page_counts.iter().all(|count| count.as_u64().unwrap() > 0));

    // Equal ratio, different reported values: DESC reported wins even though
    // its key is larger.
    let reported_tie = rows
        .iter()
        .filter(|row| row["detour_ratio"]["decimal"] == "304.0")
        .collect::<Vec<_>>();
    assert_eq!(reported_tie.len(), 2);
    assert_eq!(reported_tie[0]["t_tripkey"], 900);
    assert_eq!(reported_tie[1]["t_tripkey"], 100);
    assert!(
        reported_tie[0]["reported_distance_m"]["text"]
            .as_str()
            .unwrap()
            .parse::<f64>()
            .unwrap()
            > reported_tie[1]["reported_distance_m"]["text"]
                .as_str()
                .unwrap()
                .parse::<f64>()
                .unwrap()
    );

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
}

#[test]
fn renamed_under_limit_fixture_exposes_nullable_postgres_ordering() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["inputs"]["journey"]["row_count"], 17);
    assert_eq!(catalog["inputs"]["journey"]["parquet_row_group_size"], 5);
    assert_eq!(catalog["inputs"]["journey"]["parquet_row_group_count"], 4);

    let expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(expected["input_row_count"], 17);
    assert_eq!(expected["row_count"], 17);
    assert_eq!(expected["limit"], 100);
    assert_eq!(expected["limit_truncated"], false);
    assert_eq!(
        expected["selected_rows_per_source_row_group"],
        serde_json::json!([5, 5, 5, 2])
    );
    assert_eq!(
        expected["observable_cases"],
        serde_json::json!([
            "diagonal",
            "z-ignored",
            "reversed-endpoints",
            "reversed-endpoints-duplicate",
            "ratio-four-key",
            "ratio-four-null-key",
            "zero-reported",
            "null-reported",
            "null-dropoff",
            "null-pickup",
            "zero-line-positive",
            "empty-plus-point",
            "both-empty",
            "signed-zero-endpoints",
            "null-line-key",
            "null-line-null-key",
            "zero-line-zero-reported"
        ])
    );

    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(rows[0]["direct_m"]["decimal"], "4.999999999999999");
    assert_eq!(rows[0]["direct_m"]["ieee754_bits"], "4013ffffffffffff");
    assert_eq!(rows[0]["stretch"]["decimal"], "10.000000000000002");
    assert_eq!(rows[0]["stretch"]["ieee754_bits"], "4024000000000001");
    assert_eq!(rows[1]["case"], "z-ignored");
    assert_eq!(rows[1]["direct_m"]["decimal"], "4.999999999999999");
    assert_eq!(rows[1]["direct_m"]["ieee754_bits"], "4013ffffffffffff");
    assert_eq!(rows[1]["stretch"]["decimal"], "9.000000000000002");
    assert_eq!(rows[1]["stretch"]["ieee754_bits"], "4022000000000001");
    assert_eq!(rows[2]["case"], "reversed-endpoints");
    assert_eq!(rows[3]["case"], "reversed-endpoints-duplicate");
    assert_eq!(rows[5]["journey_id"], serde_json::Value::Null);
    assert_eq!(rows[6]["meter_reading"]["text"], "0.00000");
    assert_eq!(rows[7]["meter_reading"], serde_json::Value::Null);
    assert_eq!(rows[8]["direct_m"], serde_json::Value::Null);
    assert_eq!(rows[9]["direct_m"], serde_json::Value::Null);
    for row in &rows[10..14] {
        assert_eq!(row["direct_m"]["ieee754_bits"], "0000000000000000");
        assert_eq!(row["stretch"], serde_json::Value::Null);
    }
    assert_eq!(rows[15]["journey_id"], serde_json::Value::Null);
    assert_eq!(rows[16]["meter_reading"]["text"], "0.00000");
    assert_eq!(rows[16]["stretch"], serde_json::Value::Null);
}
