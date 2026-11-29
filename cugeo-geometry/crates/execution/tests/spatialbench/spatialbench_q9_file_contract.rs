// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const CANONICAL_SQL: &str = include_str!("../fixtures/spatialbench-q9/q9.sql");
const CATALOG: &str = include_str!("../fixtures/spatialbench-q9-local-files/catalog.json");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q9-local-files/q9-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q9-local-files/renamed-q9-expected.json");
const RENAMED_SQL: &str =
    include_str!("../fixtures/spatialbench-q9-local-files/renamed-building-overlap.sql");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q9-local-files")
}

fn digest(path: &str) -> String {
    format!(
        "{:x}",
        Sha256::digest(fs::read(fixture_root().join(path)).unwrap())
    )
}

#[test]
fn q9_catalog_pins_one_projected_scan_and_one_shared_wkb_sidecar() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["schema"], 1);
    assert_eq!(catalog["kind"], "spatialbench-q9-local-files");
    assert_eq!(catalog["sql"], CANONICAL_SQL);
    assert_eq!(
        fs::read_to_string(fixture_root().join("q9.sql")).unwrap(),
        CANONICAL_SQL
    );
    assert!(!CANONICAL_SQL.contains(".parquet"));
    assert!(!RENAMED_SQL.contains(".parquet"));

    let tables = catalog["tables"].as_object().unwrap();
    assert_eq!(tables.len(), 2);
    assert_eq!(
        tables["building"]["projected_columns"],
        serde_json::json!(["b_buildingkey", "b_boundary"])
    );
    assert_eq!(tables["building"]["source_field_ids"]["b_buildingkey"], 0);
    assert_eq!(tables["building"]["source_field_ids"]["b_boundary"], 2);
    assert_eq!(
        tables["structure"]["projected_columns"],
        serde_json::json!(["shape_blob", "shape_key"])
    );
    assert_eq!(tables["structure"]["source_field_ids"]["shape_blob"], 0);
    assert_eq!(tables["structure"]["source_field_ids"]["shape_key"], 2);
    for source in tables.values() {
        assert_eq!(source["format"], "parquet");
        assert!(fixture_root()
            .join(source["path"].as_str().unwrap())
            .is_file());
    }

    assert_eq!(catalog["inputs"]["building"]["row_count"], 17);
    assert_eq!(catalog["inputs"]["building"]["parquet_row_group_count"], 4);
    assert_eq!(catalog["inputs"]["structure"]["row_count"], 19);
    assert_eq!(catalog["inputs"]["structure"]["parquet_row_group_count"], 4);
    assert_eq!(
        digest("building.parquet"),
        catalog["inputs"]["building"]["sha256"]
    );
    assert_eq!(
        digest("structure-renamed.parquet"),
        catalog["inputs"]["structure"]["sha256"]
    );
    assert_eq!(
        digest("q9-expected.json"),
        catalog["expected"]["canonical"]["sha256"]
    );
    assert_eq!(
        digest("renamed-q9-expected.json"),
        catalog["expected"]["renamed"]["sha256"]
    );
    assert_eq!(catalog["geometry_cases"]["polygon_rows"], 13);
    assert_eq!(catalog["geometry_cases"]["multipolygon_rows"], 1);
    assert_eq!(catalog["geometry_cases"]["zero_area_linestring_rows"], 2);
    assert_eq!(catalog["geometry_cases"]["empty_polygon_rows"], 1);
    assert!(catalog["reuse"]["adaptation"]
        .as_str()
        .unwrap()
        .contains("one decoded WKB geometry owner"));

    for canonical_name in [
        "building",
        "b_buildingkey",
        "b_boundary",
        "building_1",
        "building_2",
        "overlap_area",
        "iou",
    ] {
        assert!(
            !RENAMED_SQL.contains(canonical_name),
            "renamed query retained {canonical_name}"
        );
    }
}

#[test]
fn q9_small_oracle_exercises_value_order_bag_semantics_case_priority_and_topk() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["input_row_count"], 17);
    assert_eq!(expected["candidate_row_count"], 119);
    assert_eq!(expected["row_count"], 100);
    assert_eq!(expected["limit"], 100);
    assert_eq!(expected["limit_truncated"], true);
    assert_eq!(
        expected["result_schema"],
        serde_json::json!([
            {"name": "building_1", "type": "int64", "nullable": false},
            {"name": "building_2", "type": "int64", "nullable": false},
            {"name": "area1", "type": "float64", "nullable": false},
            {"name": "area2", "type": "float64", "nullable": false},
            {"name": "overlap_area", "type": "float64", "nullable": false},
            {"name": "iou", "type": "float64", "nullable": false}
        ])
    );

    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 100);
    assert!(rows
        .iter()
        .all(|row| row["building_1"].as_i64() < row["building_2"].as_i64()));
    assert!(rows
        .iter()
        .all(|row| row["building_1"] != 999 && row["building_2"] != 999));
    assert!(rows.iter().any(|row| {
        row["source_rows"] == serde_json::json!([1, 0])
            && row["building_1"] == 10
            && row["building_2"] == 50
    }));
    assert_eq!(
        rows.iter()
            .filter(|row| row["building_1"] == 10 && row["building_2"] == 40)
            .count(),
        2,
        "duplicate source rows with key 40 must remain duplicate bag occurrences"
    );

    let union_zero = rows
        .iter()
        .find(|row| row["building_1"] == 5 && row["building_2"] == 6)
        .unwrap();
    assert_eq!(union_zero["area1"]["ieee754_bits"], "0000000000000000");
    assert_eq!(union_zero["area2"]["ieee754_bits"], "0000000000000000");
    assert_eq!(
        union_zero["overlap_area"]["ieee754_bits"],
        "0000000000000000"
    );
    assert_eq!(union_zero["iou"]["ieee754_bits"], "0000000000000000");

    let count_bits = |bits: &str| {
        rows.iter()
            .filter(|row| row["iou"]["ieee754_bits"] == bits)
            .count()
    };
    assert_eq!(count_bits("3ff0000000000000"), 65);
    assert_eq!(count_bits("3fe999999999999a"), 12);
    assert_eq!(count_bits("3fe0000000000000"), 12);
    assert_eq!(count_bits("3fdc71c71c71c71c"), 1);
    assert_eq!(count_bits("0000000000000000"), 10);
    assert_eq!(expected["observable_cases"]["discarded_after_limit"], 19);
}

#[test]
fn renamed_fixture_reorders_source_and_result_fields_without_changing_rows() {
    let canonical: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let renamed: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(renamed["input_row_count"], 19);
    assert_eq!(renamed["nullable_source_row"], 17);
    assert_eq!(renamed["empty_source_row"], 18);
    assert_eq!(renamed["rows"], canonical["rows"]);
    assert_eq!(
        renamed["result_order"],
        serde_json::json!([
            "common_area",
            "second_id",
            "overlap_ratio",
            "first_id",
            "east_area",
            "west_area"
        ])
    );
    assert_eq!(
        renamed["result_schema"],
        serde_json::json!([
            {"name": "common_area", "type": "float64", "nullable": true},
            {"name": "second_id", "type": "int64", "nullable": true},
            {"name": "overlap_ratio", "type": "float64", "nullable": true},
            {"name": "first_id", "type": "int64", "nullable": true},
            {"name": "east_area", "type": "float64", "nullable": true},
            {"name": "west_area", "type": "float64", "nullable": true}
        ])
    );
}
