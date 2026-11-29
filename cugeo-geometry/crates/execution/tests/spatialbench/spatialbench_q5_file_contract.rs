// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{TimeUnit, ValueType};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const CANONICAL_SQL: &str = include_str!("../fixtures/spatialbench-q5/q5.sql");
const CATALOG: &str = include_str!("../fixtures/spatialbench-q5-local-files/catalog.json");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q5-local-files/q5-expected.json");
const RENAMED_SQL: &str =
    include_str!("../fixtures/spatialbench-q5-local-files/renamed-monthly-hull.sql");

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spatialbench-q5-local-files")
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
                "journey",
                [
                    SqlColumnSchema::new("destination_blob", ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip_label", ValueType::text(false)),
                    SqlColumnSchema::new(
                        "started_at",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("account_ref", ValueType::int64(true)),
                    SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                ],
            ),
            relation(
                "rider_dim",
                [
                    SqlColumnSchema::new("label_text", ValueType::text(true)),
                    SqlColumnSchema::new("unused_customer_label", ValueType::text(false)),
                    SqlColumnSchema::new("account_id", ValueType::int64(true)),
                    SqlColumnSchema::new("source_rank", ValueType::int64(false)),
                ],
            ),
        ]
    } else {
        vec![
            relation(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, true),
                    ),
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(true)),
                    SqlColumnSchema::new("trip_case", ValueType::text(false)),
                ],
            ),
            relation(
                "customer",
                [
                    SqlColumnSchema::new("c_custkey", ValueType::int64(true)),
                    SqlColumnSchema::new("ignored_rank", ValueType::int64(false)),
                    SqlColumnSchema::new("c_name", ValueType::text(false)),
                    SqlColumnSchema::new("customer_case", ValueType::text(false)),
                ],
            ),
        ]
    };
    catalog.register_relations(relations).unwrap();
    catalog
}

#[test]
fn q5_catalog_pins_two_projected_scans_and_one_wkb_sidecar() {
    let catalog: serde_json::Value = serde_json::from_str(CATALOG).unwrap();
    assert_eq!(catalog["schema"], 1);
    assert_eq!(catalog["kind"], "spatialbench-q5-local-files");
    assert_eq!(catalog["sql"], CANONICAL_SQL);
    assert_eq!(
        fs::read_to_string(fixture_root().join("q5.sql")).unwrap(),
        CANONICAL_SQL
    );
    assert!(!CANONICAL_SQL.contains(".parquet"));
    assert!(!RENAMED_SQL.contains(".parquet"));

    let tables = catalog["tables"].as_object().unwrap();
    assert_eq!(tables.len(), 4);
    assert_eq!(
        tables["trip"]["projected_columns"],
        serde_json::json!(["t_custkey", "t_pickuptime", "t_dropoffloc"])
    );
    assert_eq!(tables["trip"]["source_field_ids"]["t_custkey"], 1);
    assert_eq!(tables["trip"]["source_field_ids"]["t_pickuptime"], 2);
    assert_eq!(tables["trip"]["source_field_ids"]["t_dropoffloc"], 3);
    assert_eq!(
        tables["customer"]["projected_columns"],
        serde_json::json!(["c_custkey", "c_name"])
    );
    assert_eq!(tables["customer"]["source_field_ids"]["c_custkey"], 0);
    assert_eq!(tables["customer"]["source_field_ids"]["c_name"], 2);
    assert_eq!(
        tables["journey"]["projected_columns"],
        serde_json::json!(["destination_blob", "started_at", "account_ref"])
    );
    assert_eq!(tables["journey"]["source_field_ids"]["destination_blob"], 0);
    assert_eq!(tables["journey"]["source_field_ids"]["started_at"], 2);
    assert_eq!(tables["journey"]["source_field_ids"]["account_ref"], 3);
    assert_eq!(
        tables["rider_dim"]["projected_columns"],
        serde_json::json!(["label_text", "account_id"])
    );
    assert_eq!(tables["rider_dim"]["source_field_ids"]["label_text"], 0);
    assert_eq!(tables["rider_dim"]["source_field_ids"]["account_id"], 2);

    for source in tables.values() {
        assert_eq!(source["format"], "parquet");
        assert!(fixture_root()
            .join(source["path"].as_str().unwrap())
            .is_file());
    }
    for (relation, path, rows, row_groups) in [
        ("trip", "trip.parquet", 661, 4),
        ("customer", "customer.parquet", 113, 1),
        ("journey", "journey-renamed.parquet", 661, 4),
        ("rider_dim", "rider-renamed.parquet", 113, 1),
    ] {
        assert_eq!(catalog["inputs"][relation]["row_count"], rows);
        assert_eq!(
            catalog["inputs"][relation]["parquet_row_group_count"],
            row_groups
        );
        assert_eq!(digest(path), catalog["inputs"][relation]["sha256"]);
    }
    assert_eq!(digest("q5-expected.json"), catalog["expected"]["sha256"]);

    for canonical_name in [
        "trip",
        "customer",
        "t_custkey",
        "t_pickuptime",
        "t_dropoffloc",
        "c_custkey",
        "c_name",
        "monthly_travel_hull_area",
        "dropoff_count",
    ] {
        assert!(
            !RENAMED_SQL.contains(canonical_name),
            "renamed query retained {canonical_name}"
        );
    }
}

#[test]
fn q5_small_oracle_covers_bag_having_null_geometry_and_topk_semantics() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(
        expected["input_rows"],
        serde_json::json!({"trip": 661, "customer": 113})
    );
    assert_eq!(expected["counts"]["joined_rows"], 671);
    assert_eq!(expected["counts"]["groups"], 111);
    assert_eq!(expected["counts"]["qualifying_groups"], 110);
    assert_eq!(expected["counts"]["qualifying_members"], 666);
    assert_eq!(expected["counts"]["nonqualifying_rows_elided"], 5);
    assert_eq!(expected["counts"]["final_rows"], 100);
    assert_eq!(expected["observable_cases"]["discarded_after_limit"], 10);

    let rows = expected["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 100);
    assert_eq!(rows[0]["c_custkey"], 1);
    assert!(rows[0]["monthly_travel_hull_area"].is_null());
    assert_eq!(
        rows[rows.len() - 5..]
            .iter()
            .map(|row| row["c_custkey"].as_i64().unwrap())
            .collect::<Vec<_>>(),
        [2, 3, 4, 5, 6]
    );
    assert!(rows[rows.len() - 5..]
        .iter()
        .all(|row| { row["monthly_travel_hull_area"]["ieee754_bits"] == "0000000000000000" }));

    let cases = |key| {
        rows.iter()
            .filter(|row| row["c_custkey"].as_i64() == Some(key))
            .collect::<Vec<_>>()
    };
    assert_eq!(cases(7)[0]["monthly_travel_hull_area"]["text"], "16.0");
    assert!(cases(8)[0]["pickup_month"].is_null());
    assert_eq!(cases(9).len(), 2);
    let mut peer_counts = cases(9)
        .iter()
        .map(|row| row["dropoff_count"].as_i64().unwrap())
        .collect::<Vec<_>>();
    peer_counts.sort_unstable();
    assert_eq!(peer_counts, [6, 12]);
    assert!(cases(5000).is_empty(), "COUNT(*) = 5 must not pass HAVING");
}

#[test]
fn renamed_fixture_reorders_every_result_role_and_varies_nullability() {
    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(
        expected["result_schema"]["canonical"],
        serde_json::json!([
            {"name": "c_custkey", "type": "int64", "nullable": true},
            {"name": "customer_name", "type": "text", "nullable": false},
            {"name": "pickup_month", "type": "timestamp[us]", "nullable": true},
            {"name": "monthly_travel_hull_area", "type": "float64", "nullable": true},
            {"name": "dropoff_count", "type": "int64", "nullable": false}
        ])
    );
    assert_eq!(
        expected["result_schema"]["renamed"],
        serde_json::json!([
            {"name": "geographic_spread", "type": "float64", "nullable": true},
            {"name": "ride_total", "type": "int64", "nullable": false},
            {"name": "account_label", "type": "text", "nullable": true},
            {"name": "month_bucket", "type": "timestamp[us]", "nullable": true},
            {"name": "account_id", "type": "int64", "nullable": true}
        ])
    );
}

#[test]
fn canonical_and_renamed_fixture_sql_compile_against_their_exact_physical_schemas() {
    let compile_fixture =
        |sql, renamed| match compile(sql, &fixture_catalog(renamed), &SqlLimits::default()) {
            CompileOutcome::Compiled(compiled) => compiled,
            other => panic!("Q5 fixture SQL must compile: {other:?}"),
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

    let canonical_wkb = canonical_requirements
        .iter()
        .flat_map(|projection| &projection.wkb_decodes)
        .collect::<Vec<_>>();
    let renamed_wkb = renamed_requirements
        .iter()
        .flat_map(|projection| &projection.wkb_decodes)
        .collect::<Vec<_>>();
    assert_eq!(canonical_wkb.len(), 1);
    assert_eq!(renamed_wkb.len(), 1);
    assert_eq!(canonical_wkb[0].source_field.0, 3);
    assert_eq!(renamed_wkb[0].source_field.0, 0);
}
