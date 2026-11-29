// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_execution::planning::physical::{
    capability::{CapabilityLimits, ImplementationIdentity},
    ir::{PhysicalAggregateKind, PhysicalOperation},
    lower,
};
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelationKind, DataType, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, SqlCatalog, SqlColumnSchema, SqlLimits, SqlRelationSchema,
};
use std::collections::BTreeMap;

const SQL: &str = include_str!("../fixtures/spatialbench-q11/q11.sql");
const EXPECTED: &str = include_str!("../fixtures/spatialbench-q11/sf1-expected.json");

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
                    SqlColumnSchema::new("t_dropoffloc", ValueType::binary(false)),
                ],
            ),
            relation(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn implementation_for(plan: &cugeo_geometry_plan::CanonicalPlan) -> ImplementationIdentity {
    ImplementationIdentity::try_new(
        "q11-fixture",
        "physical-contracts",
        1,
        "11".repeat(32),
        "rust-metadata-only-v1",
        [(plan.semantic_profile(), plan.semantic_profile_digest())],
        BTreeMap::new(),
        BTreeMap::from([("fixture.rs".into(), "22".repeat(32))]),
        CapabilityLimits::default(),
    )
    .unwrap()
}

#[test]
fn exact_q11_compiles_lowers_and_projects_both_trip_geometries() {
    let CompileOutcome::Compiled(compiled) = compile(SQL, &catalog(), &SqlLimits::default()) else {
        panic!("exact SpatialBench Q11 must compile")
    };
    assert_eq!(
        compiled
            .plan
            .graph()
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
        2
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
    assert_eq!(trip.wkb_decodes.len(), 2);
    assert_eq!(zone.wkb_decodes.len(), 1);
    assert_eq!(zone.fields.len(), 2);

    let expression_operation = |id| {
        compiled
            .plan
            .graph()
            .expressions
            .iter()
            .find(|expression| expression.id == id)
            .and_then(|expression| match expression.kind {
                BoundExprKind::Call { operation, .. } => Some(operation),
                _ => None,
            })
    };
    let joins = compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter_map(|relation| match relation.kind {
            BoundRelationKind::Join { condition, .. } => Some(condition),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(joins.len(), 2);
    assert_eq!(expression_operation(joins[0]), Some(Operation::Contains));
    let expression = |id| {
        compiled
            .plan
            .graph()
            .expressions
            .iter()
            .find(|expression| expression.id == id)
            .unwrap()
    };
    let BoundExprKind::Call {
        operation: Operation::And,
        arguments: conjuncts,
        ..
    } = &expression(joins[1]).kind
    else {
        panic!("the second join's condition must be Contains AND the inequality")
    };
    assert_eq!(
        expression_operation(conjuncts[0]),
        Some(Operation::Contains)
    );
    let BoundExprKind::Call {
        operation: Operation::Not,
        arguments,
        ..
    } = &expression(conjuncts[1]).kind
    else {
        panic!("Q11 inequality must lower to Not(Equal(...))")
    };
    assert!(matches!(
        arguments.as_slice(),
        [equal] if expression_operation(*equal) == Some(Operation::Equal)
    ));
    assert!(!compiled
        .plan
        .graph()
        .relations
        .iter()
        .any(|relation| matches!(relation.kind, BoundRelationKind::Filter { .. })));
    let repeated_zone_reads = compiled
        .plan
        .graph()
        .relations
        .iter()
        .filter(|relation| {
            matches!(
                &relation.kind,
                BoundRelationKind::Read { input, .. } if input == "local:zone"
            )
        })
        .count();
    assert_eq!(repeated_zone_reads, 2);

    let physical =
        lower(&compiled.plan, &implementation_for(&compiled.plan)).expect("Q11 physical lowering");
    physical.verify(&compiled.plan).unwrap();
    let operations = physical
        .graph()
        .stages()
        .iter()
        .flat_map(|stage| stage.operations());
    let (mut relational_joins, mut filters, mut count_rows) = (0, 0, 0);
    for operation in operations {
        match operation {
            PhysicalOperation::RelationalJoin { .. } => relational_joins += 1,
            PhysicalOperation::Filter { .. } => filters += 1,
            PhysicalOperation::Aggregate { aggregates, .. } => {
                count_rows += aggregates
                    .iter()
                    .filter(|aggregate| aggregate.kind() == PhysicalAggregateKind::CountRows)
                    .count();
            }
            _ => {}
        }
    }
    assert_eq!((relational_joins, filters, count_rows), (2, 0, 1));
    assert!(matches!(
        physical.graph().result().fields.as_slice(),
        [field] if field.value_type.data == DataType::Int64 && !field.value_type.nullable
    ));

    let expected: serde_json::Value = serde_json::from_str(EXPECTED).unwrap();
    assert_eq!(expected["rows"][0]["cross_zone_trip_count"], 176391);
}
