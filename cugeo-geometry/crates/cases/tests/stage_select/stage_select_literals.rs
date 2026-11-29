// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::{
    data::c_abi::CugeoGeometryCudfDigest256,
    failure::RefusalClass,
    file_query::{plan_file_query, FileQueryConfig, FileQueryError},
    grouped_request::GroupedSourceCatalog,
    planning::physical::select::{Fusion, SelectOptions, Selection},
};
use cugeo_geometry_sql::{SqlCatalog, SqlRelationSchema};

const SCHEMA: &str = include_str!("../../../../tools/spatialbench_generalization/schema.json");

struct AnySource;

impl GroupedSourceCatalog for AnySource {
    type Source = ();

    fn resolve(&self, _relation: &cugeo_geometry_execution::data::InputId) -> Option<()> {
        Some(())
    }
}

fn selection(sql: &str, fusion: Fusion) -> Result<Selection, FileQueryError> {
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    let mut catalog = SqlCatalog::default();
    catalog.register_relations(relations).unwrap();
    let mut config = FileQueryConfig::new(catalog);
    config.select = SelectOptions::stage_route(fusion);
    plan_file_query(
        sql,
        &config,
        &AnySource,
        CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
    )
    .inspect(|planned| cugeo_geometry_cases::assert_native_admits(sql, planned))
    .map(|planned| planned.selection().clone())
}

#[test]
fn unit_fixture_queries_agree_with_native_admission() {
    use cugeo_geometry_plan::{TimeUnit, ValueType as V};
    use cugeo_geometry_sql::{SqlColumnSchema as C, SqlSourceProfile, SqlTypeKey};
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../execution/tests/fixtures/unit-relations/manifest.json"
    ))
    .unwrap();
    let items = vec![
        C::new("i_key", V::int32(true)),
        C::new("i_owner", V::int32(true)),
        C::new("i_flag", V::boolean(true)),
        C::new("i_count", V::int64(true)),
        C::new("i_score", V::float64(true)),
        C::new("i_label", V::text(true)),
        C::new("i_blob", V::binary(true)),
        C::new("i_seen_us", V::timestamp(TimeUnit::Microsecond, true)),
        C::new("i_seen_ms", V::timestamp(TimeUnit::Millisecond, true)),
    ];
    let identity = SqlSourceProfile {
        text: SqlTypeKey::new("pg_catalog", "text"),
        geometry: SqlTypeKey::new("public", "geometry"),
    };
    let mut catalog = SqlCatalog::default();
    let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
    catalog.register_relations(relations).unwrap();
    catalog
        .register_relations([SqlRelationSchema::new(
            "public",
            "items",
            "items",
            "item_rows",
            items.clone(),
            identity.columns(&items),
        )])
        .unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let sql = case["sql"].as_str().unwrap();
        let source_free = case["inputs"].as_array().unwrap().is_empty();
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let mut config = FileQueryConfig::new(if source_free {
                SqlCatalog::default()
            } else {
                catalog.clone()
            });
            config.select = SelectOptions::stage_route(fusion);
            let result = plan_file_query(
                sql,
                &config,
                &AnySource,
                CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
            );
            let planned = result.unwrap_or_else(|error| panic!("{sql}: {error}"));
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
            assert!(matches!(planned.selection(), Selection::Stage(_)), "{sql}");
        }
    }
}

#[test]
fn typed_parameters_and_repeated_occurrences_are_natively_admitted() {
    for (value_type, name) in [
        (cugeo_geometry_plan::ValueType::boolean(true), "bool"),
        (cugeo_geometry_plan::ValueType::int32(true), "int4"),
        (cugeo_geometry_plan::ValueType::int64(true), "int8"),
        (cugeo_geometry_plan::ValueType::float64(true), "float8"),
        (cugeo_geometry_plan::ValueType::text(true), "text"),
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            for (sql, declarations) in [
                (
                    "SELECT $1, $1, c_custkey FROM customer WHERE $1 IS NOT NULL",
                    1,
                ),
                (
                    "SELECT CASE WHEN $1 IS NOT NULL THEN $1 ELSE $1 END, c_custkey FROM customer",
                    1,
                ),
                (
                    "SELECT ($1 IS NOT NULL AND $1 = $1), c_custkey FROM customer",
                    1,
                ),
                ("SELECT ($1 IS NULL OR $1 = $1), c_custkey FROM customer", 1),
                (
                    "SELECT $1, $1, $2, c_custkey FROM customer WHERE $1 IS NOT NULL",
                    2,
                ),
                (
                    "SELECT CASE WHEN $1 IS NOT NULL THEN $1 ELSE $2 END, c_custkey FROM customer",
                    2,
                ),
                (
                    "SELECT $1, a.c_custkey FROM customer a JOIN customer b ON a.c_custkey = b.c_custkey AND $1 IS NOT NULL",
                    1,
                ),
            ] {
                let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
                let mut catalog = SqlCatalog::default();
                catalog.register_relations(relations).unwrap();
                for parameter in 1..=declarations {
                    catalog.parameters.insert(parameter, value_type.clone());
                    catalog
                        .parameter_types
                        .insert(parameter, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", name));
                }
                let names = catalog
                    .parameters
                    .keys()
                    .map(u32::to_string)
                    .collect::<std::collections::BTreeSet<_>>();
                let mut config = FileQueryConfig::new(catalog);
                config.select = SelectOptions::stage_route(fusion);
                let planned = plan_file_query(
                    sql,
                    &config,
                    &AnySource,
                    CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] },
                )
                .unwrap_or_else(|error| panic!("{name} {fusion:?}: {error}"));
                cugeo_geometry_cases::assert_native_admits(sql, &planned);
                // Program records require unique parameter names (cugeo-geometry/backends/cudf/contracts/expressions.md).
                let parameters = planned
                    .descriptor()
                    .operations()
                    .iter()
                    .filter(|op| {
                        op.operation_kind == cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_PARAMETER
                    })
                    .count();
                assert_eq!(
                    parameters, declarations as usize,
                    "{sql}: one producer per declaration"
                );
                let descriptor_names = planned.descriptor().operation_name_bytes();
                let emitted_names = planned
                    .descriptor()
                    .operations()
                    .iter()
                    .zip(&descriptor_names)
                    .filter(|(operation, _)| {
                        operation.operation_kind
                            == cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_PARAMETER
                    })
                    .map(|(_, name)| std::str::from_utf8(name).unwrap().to_owned())
                    .collect::<std::collections::BTreeSet<_>>();
                assert_eq!(
                    emitted_names, names,
                    "{sql}: declaration identities remain distinct"
                );
                let graph = planned.physical().graph();
                let owners = graph
                    .stages()
                    .iter()
                    .filter(|stage| {
                        matches!(stage.operations(),
                [cugeo_geometry_execution::planning::physical::ir::PhysicalOperation::Parameter { .. }])
                    })
                    .collect::<Vec<_>>();
                assert_eq!(owners.len(), declarations as usize);
                assert!(
                    owners
                        .iter()
                        .any(|stage| stage.owned_occurrences().len() > 1),
                    "{sql}: repeated semantic occurrences retain their owner"
                );
                println!(
                    "{}",
                    serde_json::json!({
                        "parameter_representation":1,"sql":sql,"type":name,"fusion":format!("{fusion:?}"),
                        "declarations":names,
                        "producer_ownership":owners.iter().map(|stage| serde_json::json!({"stage":stage.id().get(),"operation":stage.operations()[0],"occurrences":stage.owned_occurrences()})).collect::<Vec<_>>(),
                        "serialized_parameters":planned.descriptor().operations().iter().zip(&descriptor_names).filter(|(operation,_)| operation.operation_kind == cugeo_geometry_execution::data::c_abi::CUGEO_GEOMETRY_CUDF_OP_PARAMETER).map(|(operation,name)| serde_json::json!({"occurrence":operation.subject_id,"stage":operation.stage_id,"name":std::str::from_utf8(name).unwrap()})).collect::<Vec<_>>()
                    })
                );
                for stage in owners {
                    for occurrence in stage.owned_occurrences() {
                        assert_eq!(
                            graph.dispositions().occurrences().get(occurrence),
                            Some(
                                &cugeo_geometry_execution::planning::physical::ir::Disposition::Assigned {
                                    stage: stage.id()
                                }
                            )
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn typed_null_literals_lower_to_admitted_descriptors() {
    for sql in [
        "SELECT NULL::boolean AS v FROM customer",
        "SELECT NULL::int4 AS v FROM customer",
        "SELECT NULL::int8 AS v FROM customer",
        "SELECT NULL::float8 AS v FROM customer",
        "SELECT NULL::text AS v FROM customer",
        "SELECT NULL::numeric AS v FROM customer",
        "SELECT NULL::timestamp AS v FROM customer",
        "SELECT NULL::interval AS v FROM customer",
        "SELECT NULL::geometry AS v FROM customer",
        "SELECT ST_IsEmpty(NULL::geometry) AS v FROM customer",
        // The implicit ELSE NULL of a CASE over sum(int8): Decimal(38,0).
        "SELECT c_name, CASE WHEN count(*) > 1 THEN sum(c_custkey) END AS v \
         FROM customer GROUP BY c_name",
        "SELECT c_name, coalesce(NULL, sum(c_custkey)) AS v FROM customer GROUP BY c_name",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let selected = selection(sql, fusion);
            assert!(
                matches!(selected, Ok(Selection::Stage(_))),
                "{sql} ({fusion:?}): {selected:?}"
            );
        }
    }
}

/// A constant coerced to a wide aggregate result, such as the `numeric`
/// sum(int8) (Decimal(38,0)) or the sum of a Decimal(15,2) column
/// (Decimal(38,2)), lowers to a descriptor native admission accepts.
#[test]
fn wide_decimal_literals_lower_to_admitted_descriptors() {
    for sql in [
        "SELECT c_name, coalesce(sum(c_custkey), 0) AS v FROM customer GROUP BY c_name",
        "SELECT c_name, CASE WHEN sum(c_custkey) > 0 THEN sum(c_custkey) ELSE -1 END AS v \
         FROM customer GROUP BY c_name",
        "SELECT c_name, coalesce(sum(c_custkey), 0) + 1 AS v FROM customer GROUP BY c_name",
        "SELECT coalesce(sum(c_custkey), 9223372036854775807) AS v FROM customer",
        "SELECT coalesce(sum(t_fare), 0) AS v FROM trip",
        "SELECT 9223372036854775807::numeric(38,0) AS v FROM customer",
        "SELECT (-9223372036854775808)::numeric(38,0) AS v FROM customer",
        "SELECT c_name FROM customer GROUP BY c_name HAVING sum(c_custkey) > 1234567890123456789",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let selected = selection(sql, fusion);
            assert!(
                matches!(selected, Ok(Selection::Stage(_))),
                "{sql} ({fusion:?}): {selected:?}"
            );
        }
    }
}

#[test]
fn literals_without_a_stage_encoding_are_select_refusals() {
    // A Decimal coefficient outside signed 64 bits has no encoding: Select
    // refuses it by name, as a missing capability, before the program is
    // described.
    for sql in [
        "SELECT 12345678901234567890.5 AS v FROM customer",
        "SELECT 9223372036854775808::numeric(38,0) AS v FROM customer",
        "SELECT (9223372036854775807.)::numeric(25,3) AS v FROM customer",
        "SELECT (-9223372036854775808)::numeric(25,3) AS v FROM customer",
        "SELECT c_custkey FROM customer WHERE c_custkey < 12345678901234567890.5",
        "SELECT c_name, coalesce(sum(c_custkey), 12345678901234567890123) AS v \
         FROM customer GROUP BY c_name",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let error = selection(sql, fusion).expect_err(sql);
            let refusal = cugeo_geometry_cases::select_refusal(sql, &error);
            assert_eq!(refusal.subject, "LITERAL", "{sql} ({fusion:?}): {error}");
            assert_eq!(
                error.refusal_class(),
                Some(RefusalClass::MissingCapability),
                "{sql} ({fusion:?}): {error}"
            );
        }
    }
}

#[test]
fn exact_conversion_recipes_reach_native_cpu_admission() {
    for sql in [
        "SELECT 9223372036854775807::numeric AS v FROM customer",
        "SELECT (-9223372036854775808)::numeric AS v FROM customer",
        "SELECT c_custkey FROM customer WHERE 9223372036854775808 = c_custkey::float8",
        "SELECT c_custkey FROM customer WHERE c_custkey::float8 < 9223372036854775808",
        "SELECT c_custkey FROM customer WHERE NULL::numeric = c_custkey::float8",
        "SELECT NULL::int4 < c_custkey FROM customer",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let selected =
                selection(sql, fusion).unwrap_or_else(|error| panic!("{sql}: {error:?}"));
            assert!(
                matches!(selected, Selection::Stage(_)),
                "{sql}: {selected:?}"
            );
        }
    }
}

#[test]
fn boolean_direct_conditions_share_the_native_producer() {
    for sql in [
        "SELECT $1, c_custkey FROM (SELECT c_custkey FROM customer WHERE $1) q WHERE $1",
        "SELECT $1, a.c_custkey FROM customer a JOIN customer b ON a.c_custkey=b.c_custkey AND $1 WHERE $1",
        "SELECT $1, a.c_custkey FROM customer a LEFT JOIN customer b ON a.c_custkey=b.c_custkey AND $1 WHERE $1",
    ] {
        for fusion in [Fusion::Enabled, Fusion::Disabled] {
            let relations: Vec<SqlRelationSchema> = serde_json::from_str(SCHEMA).unwrap();
            let mut catalog = SqlCatalog::default();
            catalog.register_relations(relations).unwrap();
            catalog.parameters.insert(1, cugeo_geometry_plan::ValueType::boolean(true));
            catalog.parameter_types.insert(1, cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "bool"));
            let mut config = FileQueryConfig::new(catalog);
            config.select = SelectOptions::stage_route(fusion);
            let planned = plan_file_query(sql, &config, &AnySource, CugeoGeometryCudfDigest256 { bytes: [0x5b; 32] }).unwrap();
            cugeo_geometry_cases::assert_native_admits(sql, &planned);
        }
    }
}
