// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::ValueType;
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const CANONICAL_SQL: &str = include_str!("../fixtures/spatialbench-q12/q12.sql");
const CATALOG: &str = include_str!("../fixtures/spatialbench-q12-local-files/catalog.json");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q12-local-files/q12-expected.json");
const RENAMED_EXPECTED: &str =
    include_str!("../fixtures/spatialbench-q12-local-files/renamed-q12-expected.json");
const RENAMED_SQL: &str =
    include_str!("../fixtures/spatialbench-q12-local-files/renamed-isolated-rides.sql");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q12-local-files")
}

fn digest(path: &str) -> String {
    format!(
        "{:x}",
        Sha256::digest(fs::read(fixture_root().join(path)).unwrap())
    )
}

fn relation(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
    let columns: Vec<_> = columns.into_iter().collect();
    let source_types = cugeo_geometry_sql::SqlSourceProfile {
        text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
        geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
    }
    .columns(&columns);
    SqlRelationSchema::new(
        "public",
        name,
        format!("local:{name}"),
        format!("local:{name}:rows"),
        columns,
        source_types,
    )
}

fn fixture_catalog(renamed: bool) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    let relations = if renamed {
        vec![
            relation(
                "ride_log",
                [
                    SqlColumnSchema::new("unused_ordinal", ValueType::int64(false)),
                    SqlColumnSchema::new("origin_blob", ValueType::binary(true)),
                    SqlColumnSchema::new("ride_ref", ValueType::int64(true)),
                    SqlColumnSchema::new("row_label", ValueType::text(false)),
                ],
            ),
            relation(
                "structure_dim",
                [
                    SqlColumnSchema::new("unused_label", ValueType::text(false)),
                    SqlColumnSchema::new("footprint_blob", ValueType::binary(true)),
                    SqlColumnSchema::new("source_rank", ValueType::int64(false)),
                ],
            ),
        ]
    } else {
        vec![
            relation(
                "trip",
                [
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(true)),
                    SqlColumnSchema::new("trip_note", ValueType::text(false)),
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                ],
            ),
            relation(
                "building",
                [
                    SqlColumnSchema::new("b_boundary", ValueType::binary(true)),
                    SqlColumnSchema::new("building_note", ValueType::text(false)),
                ],
            ),
        ]
    };
    catalog.register_relations(relations).unwrap();
    catalog
}

#[test]
fn q12_catalog_pins_two_projected_scans_and_reuses_the_sf1_oracle_metadata() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["schema"], 1);
    assert_eq!(catalog["kind"], "spatialbench-q12-local-files");
    assert_eq!(catalog["sql"], CANONICAL_SQL);
    assert_eq!(
        format!("{:x}", Sha256::digest(CANONICAL_SQL.as_bytes())),
        "0814efb6495b494547e365ddb375a537d2cc8a8713798fd1ba3a722bbb917ab7"
    );
    assert_eq!(
        fs::read_to_string(fixture_root().join("q12.sql")).unwrap(),
        CANONICAL_SQL
    );
    assert!(!CANONICAL_SQL.contains(".parquet"));
    assert!(!RENAMED_SQL.contains(".parquet"));

    let tables = catalog["tables"].as_object().unwrap();
    assert_eq!(tables.len(), 4);
    assert_eq!(
        tables["trip"]["projected_columns"],
        serde_json::json!(["t_pickuploc", "t_tripkey"])
    );
    assert_eq!(tables["trip"]["source_field_ids"]["t_pickuploc"], 0);
    assert_eq!(tables["trip"]["source_field_ids"]["t_tripkey"], 2);
    assert_eq!(
        tables["building"]["projected_columns"],
        serde_json::json!(["b_boundary"])
    );
    assert_eq!(
        tables["ride_log"]["projected_columns"],
        serde_json::json!(["origin_blob", "ride_ref"])
    );
    assert_eq!(tables["ride_log"]["source_field_ids"]["origin_blob"], 1);
    assert_eq!(tables["ride_log"]["source_field_ids"]["ride_ref"], 2);
    assert_eq!(
        tables["structure_dim"]["projected_columns"],
        serde_json::json!(["footprint_blob"])
    );
    assert_eq!(
        tables["structure_dim"]["source_field_ids"]["footprint_blob"],
        1
    );

    for (relation, path, rows, row_groups) in [
        ("trip", "trip.parquet", 108, 4),
        ("building", "building.parquet", 10, 3),
        ("ride_log", "ride-log-renamed.parquet", 108, 4),
        ("structure_dim", "structure-renamed.parquet", 10, 2),
    ] {
        assert_eq!(tables[relation]["format"], "parquet");
        assert_eq!(catalog["inputs"][relation]["row_count"], rows);
        assert_eq!(
            catalog["inputs"][relation]["parquet_row_group_count"],
            row_groups
        );
        assert_eq!(digest(path), catalog["inputs"][relation]["sha256"]);
    }
    assert_eq!(digest("q12-expected.json"), catalog["expected"]["sha256"]);
    assert_eq!(
        digest("renamed-q12-expected.json"),
        catalog["expected"]["renamed_sha256"]
    );
    assert_eq!(catalog["expected"]["renamed_row_count"], 37);
    assert_eq!(catalog["sf1_oracle"]["row_count"], 100);
    assert_eq!(
        catalog["sf1_oracle"]["canonical_tsv_sha256"],
        "922f6e9788216f05bf6a7ab704ad46e4115ac6b4f86b6868f0d76365e526ce81"
    );

    for canonical_name in [
        "trip",
        "building",
        "t_tripkey",
        "t_pickuploc",
        "b_boundary",
        "avg_distance_to_5_nearest",
    ] {
        assert!(
            !RENAMED_SQL.contains(canonical_name),
            "renamed query retained {canonical_name}"
        );
    }
}

#[test]
fn q12_oracle_makes_bag_tie_null_empty_and_topk_semantics_observable() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(
        expected["input_rows"],
        serde_json::json!({"trip": 108, "building": 10})
    );
    assert_eq!(
        expected["counts"],
        serde_json::json!({
            "valid_trip_rows": 106,
            "valid_target_rows": 8,
            "groups_before_limit": 105,
            "final_rows": 100
        })
    );
    assert_eq!(expected["limit"], 100);
    assert_eq!(expected["limit_truncated"], true);
    assert_eq!(expected["observable_cases"]["null_query_rows"], 1);
    assert_eq!(expected["observable_cases"]["empty_query_rows"], 1);
    assert_eq!(expected["observable_cases"]["null_target_rows"], 1);
    assert_eq!(expected["observable_cases"]["empty_target_rows"], 1);
    assert_eq!(
        expected["observable_cases"]["duplicate_target_source_rows"],
        serde_json::json!([[0, 5], [3, 7]])
    );
    assert_eq!(
        expected["observable_cases"]["fifth_neighbor_tie_candidate_rows"],
        serde_json::json!([3, 6, 7])
    );
    assert_eq!(
        expected["observable_cases"]["fifth_neighbor_tie_selected_count"],
        2
    );
    assert_eq!(
        expected["observable_cases"]["duplicate_trip_group"]["knn_pair_count"],
        10
    );
    assert_eq!(
        expected["observable_cases"]["cutoff_tie"]["member_tripkeys"],
        serde_json::json!([100, 200, 300, 400, 500, 600])
    );
    assert_eq!(
        expected["observable_cases"]["cutoff_tie"]["included_tripkeys"],
        serde_json::json!([100])
    );
    assert_eq!(
        expected["observable_cases"]["cutoff_tie"]["excluded_tripkeys"],
        serde_json::json!([200, 300, 400, 500, 600])
    );
    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 100);
    assert_eq!(rows[0]["t_tripkey"], 10_050);
    assert_eq!(rows.last().unwrap()["t_tripkey"], 100);
    assert!(rows
        .iter()
        .all(|row| row["t_tripkey"] != 90_001 && row["t_tripkey"] != 90_002));
}

#[test]
fn renamed_fixture_reorders_outputs_and_varies_source_and_result_nullability() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    let renamed_expected: serde_json::Value = serde_json::from_str(RENAMED_EXPECTED).unwrap();
    assert_eq!(
        expected["result_schema"]["canonical"],
        serde_json::json!([
            {"name": "t_tripkey", "type": "int64", "nullable": false},
            {"name": "avg_distance_to_5_nearest", "type": "float64", "nullable": true}
        ])
    );
    assert_eq!(
        expected["result_schema"]["renamed"],
        serde_json::json!([
            {"name": "isolation_score", "type": "float64", "nullable": true},
            {"name": "journey_identifier", "type": "int64", "nullable": true}
        ])
    );
    assert_eq!(renamed_expected["k"], 3);
    assert_eq!(renamed_expected["limit"], 37);
    assert_eq!(renamed_expected["counts"]["final_rows"], 37);
}

#[test]
fn canonical_and_renamed_sql_compile_against_exact_physical_schemas() {
    let compile_fixture =
        |sql, renamed| match compile(sql, &fixture_catalog(renamed), &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled,
            other => panic!("Q12 fixture SQL must compile: {other:?}"),
        };
    let canonical = compile_fixture(CANONICAL_SQL, false);
    let renamed = compile_fixture(RENAMED_SQL, true);
    let canonical_requirements = cugeo_geometry_plan::derive_input_requirements(
        &canonical.plan,
        &canonical.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(canonical_requirements.len(), 2);
    let renamed_requirements = cugeo_geometry_plan::derive_input_requirements(
        &renamed.plan,
        &renamed.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(renamed_requirements.len(), 2);

    let mut canonical_wkb = canonical_requirements
        .iter()
        .flat_map(|projection| &projection.wkb_decodes)
        .map(|decode| decode.source_field.0)
        .collect::<Vec<_>>();
    let mut renamed_wkb = renamed_requirements
        .iter()
        .flat_map(|projection| &projection.wkb_decodes)
        .map(|decode| decode.source_field.0)
        .collect::<Vec<_>>();
    canonical_wkb.sort_unstable();
    renamed_wkb.sort_unstable();
    assert_eq!(canonical_wkb, [0, 0]);
    assert_eq!(renamed_wkb, [1, 1]);
}
