// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::planning::physical::{
    capability::{CapabilityLimits, ImplementationIdentity},
    ir::{PhysicalAggregateKind, PhysicalOperation},
    lower,
};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelationKind, DataType, JoinKind, NullPlacement,
    SortDirection, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const SQL: &str = include_str!("../fixtures/spatialbench-q4/q4.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q4/sf1-expected.json");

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

fn catalog() -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    // Q4 orders the discovered DECIMAL64 directly. Its
                    // precision and scale remain part of the physical type.
                    SqlColumnSchema::new("t_tip", ValueType::decimal(15, 5, false)),
                ],
            ),
            relation(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

#[test]
fn q4_inner_top_k_retains_non_output_order_keys() {
    let sql = "SELECT t.t_pickuploc FROM trip t \
               ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000";
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(_) => {}
        CompileOutcome::NeedsBindings(diagnostic) | CompileOutcome::Invalid(diagnostic) => {
            panic!("Q4 inner TopK must retain non-output ordering keys: {diagnostic:?}")
        }
    }
}

#[test]
fn q4_inner_top_k_accepts_the_discovered_sf1_decimal() {
    let sql = "SELECT t.t_pickuploc, t.t_tip, t.t_tripkey FROM trip t \
               ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000";
    match compile(sql, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(_) => {}
        CompileOutcome::NeedsBindings(diagnostic) | CompileOutcome::Invalid(diagnostic) => {
            panic!("Q4 inner TopK must order the discovered SF1 decimal: {diagnostic:?}")
        }
    }
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    let limits = CapabilityLimits::default();
    ImplementationIdentity::try_new(
        "q4-fixture",
        "physical-contracts",
        1,
        "44".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "45".repeat(32))]),
        limits,
    )
    .unwrap()
}

#[test]
fn exact_q4_compiles_and_lowers_bounded_input_before_within() {
    let compiled = match compile(SQL, &catalog(), &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        CompileOutcome::NeedsBindings(diagnostic) | CompileOutcome::Invalid(diagnostic) => {
            panic!("exact SpatialBench Q4 must compile: {diagnostic:?}")
        }
    };
    let graph = compiled.plan.graph();

    assert_eq!(
        graph
            .expressions
            .iter()
            .filter(|expression| matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::Contains,
                    ..
                }
            ))
            .count(),
        1
    );
    assert_eq!(
        graph
            .relations
            .iter()
            .filter(|relation| matches!(relation.kind, BoundRelationKind::Sort { .. }))
            .count(),
        2,
        "Q4 keeps the inner trip TopK and final grouped-result ordering distinct"
    );
    let limits = graph
        .relations
        .iter()
        .filter_map(|relation| match relation.kind {
            BoundRelationKind::Limit { input, count } => Some((input, count)),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(limits.len(), 1);
    assert_eq!(limits[0].1, 1000);
    let inner_sort = graph
        .relations
        .iter()
        .find(|relation| relation.id == limits[0].0)
        .expect("LIMIT input must exist");
    let BoundRelationKind::Sort { keys, .. } = &inner_sort.kind else {
        panic!("Q4's LIMIT must fuse with its inner ordering")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].direction, SortDirection::Descending);
    assert_eq!(keys[0].nulls, NullPlacement::First);
    assert_eq!(keys[1].direction, SortDirection::Ascending);
    assert_eq!(keys[1].nulls, NullPlacement::Last);

    assert_eq!(
        graph
            .relations
            .iter()
            .filter(|relation| matches!(
                relation.kind,
                BoundRelationKind::Join {
                    join: JoinKind::Inner,
                    ..
                }
            ))
            .count(),
        1
    );
    assert_eq!(
        graph
            .relations
            .iter()
            .filter(|relation| matches!(relation.kind, BoundRelationKind::Aggregate { .. }))
            .count(),
        1
    );

    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    let trip = compiled_requirements
        .iter()
        .find(|projection| projection.input == "local:trip")
        .unwrap();
    let zone = compiled_requirements
        .iter()
        .find(|projection| projection.input == "local:zone")
        .unwrap();
    assert_eq!(trip.fields.len(), 3);
    assert_eq!(trip.wkb_decodes.len(), 1);
    assert_eq!(zone.fields.len(), 3);
    assert_eq!(zone.wkb_decodes.len(), 1);

    let implementation = implementation_for(&compiled.plan);
    let physical = lower(&compiled.plan, &implementation).expect("Q4 physical lowering");
    physical.verify(&compiled.plan).unwrap();
    let operations = physical
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations());
    let (mut top_k, mut joins, mut count_rows) = (0, 0, 0);
    for operation in operations {
        match operation {
            PhysicalOperation::TopK { limit, .. } => {
                top_k += 1;
                assert_eq!(*limit, 1000);
            }
            PhysicalOperation::RelationalJoin { .. } => joins += 1,
            PhysicalOperation::Aggregate { aggregates, .. } => {
                count_rows += aggregates
                    .iter()
                    .filter(|aggregate| aggregate.kind() == PhysicalAggregateKind::CountRows)
                    .count();
            }
            _ => {}
        }
    }
    assert_eq!((top_k, joins, count_rows), (1, 1, 1));
    let result_fields = &physical.graph().result().fields;
    assert_eq!(result_fields.len(), 3);
    assert!(matches!(result_fields[0].value_type.data, DataType::Int64));
    assert!(matches!(
        result_fields[1].value_type.data,
        DataType::Text { .. }
    ));
    assert!(matches!(result_fields[2].value_type.data, DataType::Int64));
    assert!(result_fields.iter().all(|field| !field.value_type.nullable));

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["row_count"], 258);
    assert_eq!(
        expected["canonical_tsv_sha256"],
        "a8b961ab13976bda824a6e8d4f458bfdec6004dbd302740cc4f1119fa2c722c0"
    );
}
