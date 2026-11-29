// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SpatialBench Q8 core: the compiled canonical plan shape, ordering and
//! TopK binding. Owns: SQL frontend semantics for Q8. Does not own: stage
//! selection (crates/cases/tests/stage_select/stage_select.rs) or execution.
use cugeo_geometry_plan::{
    catalog::Operation, BoundExprKind, BoundRelationKind, DataType, Field, FieldId, InputSchema,
    JoinKind, Literal, NullPlacement, OccurrenceId, Shape, SortDirection, ValueType,
};
use cugeo_geometry_sql::{compile, CompileOutcome, SqlCatalog, SqlLimits, SqlTable};
use std::collections::BTreeMap;

const SQL: &str = "SELECT b.b_buildingkey AS key, count(*) AS nearby_pickup_count FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc),ST_GeomFromWKB(b.b_boundary),0.0045) GROUP BY b.b_buildingkey";
const SQL_TOP_K: &str = "SELECT b.b_buildingkey AS key, count(*) AS nearby_pickup_count FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc),ST_GeomFromWKB(b.b_boundary),0.0045) GROUP BY b.b_buildingkey ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC LIMIT 100";

fn catalog() -> SqlCatalog {
    let field = |id, name: &str, value_type| Field {
        id: FieldId(id),
        name: name.into(),
        value_type,
    };
    let inputs = vec![
        InputSchema {
            name: "trip".into(),
            fields: vec![field(10, "t_pickuploc", ValueType::binary(false))],
            shape: Shape::Relation,
            row_domain: "trip-rows".into(),
            active_geometry: None,
            host: None,
        },
        InputSchema {
            name: "building".into(),
            fields: vec![
                field(20, "b_boundary", ValueType::binary(false)),
                field(21, "b_buildingkey", ValueType::int64(false)),
                field(22, "b_name", ValueType::text(false)),
            ],
            shape: Shape::Relation,
            row_domain: "building-rows".into(),
            active_geometry: None,
            host: None,
        },
    ];
    SqlCatalog {
        version: "spatialbench-q8-core-test:1".into(),
        tables: inputs
            .into_iter()
            .map(|declaration| SqlTable {
                schema: "public".into(),
                name: declaration.name.clone(),
                source_types: cugeo_geometry_sql::SqlSourceProfile {
                    text: cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
                    geometry: cugeo_geometry_sql::SqlTypeKey::new("public", "geometry"),
                }
                .fields(&declaration.fields),
                declaration,
                plain_relation: true,
                geometry_typmods: BTreeMap::new(),
            })
            .collect(),
        ..SqlCatalog::default()
    }
}

#[test]
fn spatialbench_q8_top_k_binds_alias_direction_nulls_and_limit() {
    let CompileOutcome::Compiled(compiled) = compile(SQL_TOP_K, &catalog(), &SqlLimits::default())
    else {
        panic!("SpatialBench Q8 TopK must compile")
    };
    let graph = compiled.plan.graph();
    let root = match graph.root {
        cugeo_geometry_plan::BoundRoot::Relation { relation } => graph
            .relations
            .iter()
            .find(|candidate| candidate.id == relation)
            .expect("root relation"),
        _ => panic!("relational root"),
    };
    let BoundRelationKind::Limit { input, count } = root.kind else {
        panic!("Q8 root must be canonical Limit")
    };
    assert_eq!(count, 100);
    let sort = graph
        .relations
        .iter()
        .find(|candidate| candidate.id == input)
        .expect("Sort input");
    let BoundRelationKind::Sort {
        input: project,
        ref keys,
    } = sort.kind
    else {
        panic!("Limit input must be canonical Sort")
    };
    assert!(matches!(
        graph
            .relations
            .iter()
            .find(|candidate| candidate.id == project)
            .map(|relation| &relation.kind),
        Some(BoundRelationKind::Project { .. })
    ));
    let field_name = |occurrence: OccurrenceId| {
        let BoundExprKind::Field { field } = graph.expressions[occurrence.0 as usize].kind else {
            panic!("Sort key must be a projected field")
        };
        graph
            .result
            .fields
            .iter()
            .find(|candidate| candidate.id == field)
            .map(|candidate| candidate.name.as_str())
            .expect("ordered projected output")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(field_name(keys[0].expression), "nearby_pickup_count");
    assert_eq!(keys[0].direction, SortDirection::Descending);
    assert_eq!(keys[0].nulls, NullPlacement::First);
    assert_eq!(field_name(keys[1].expression), "key");
    assert_eq!(keys[1].direction, SortDirection::Ascending);
    assert_eq!(keys[1].nulls, NullPlacement::Last);
    assert_eq!(
        graph.result.order,
        "relation-defined lexicographic TopK order; ties unspecified"
    );
}

#[test]
fn q8_ordering_distinguishes_unbounded_sort_top_k_and_plain_limit() {
    let unbounded = SQL_TOP_K.replace(" LIMIT 100", "");
    let CompileOutcome::Compiled(unbounded) =
        compile(&unbounded, &catalog(), &SqlLimits::default())
    else {
        panic!("unbounded result ordering is canonical Sort")
    };
    assert!(matches!(
        unbounded
            .plan
            .graph()
            .relations
            .last()
            .map(|relation| &relation.kind),
        Some(BoundRelationKind::Sort { keys, .. }) if keys.len() == 2
    ));
    let no_order = SQL_TOP_K.replace(
        " ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC",
        "",
    );
    let CompileOutcome::Compiled(no_order) = compile(&no_order, &catalog(), &SqlLimits::default())
    else {
        panic!("positive literal LIMIT without ORDER BY is canonical")
    };
    assert!(matches!(
        no_order
            .plan
            .graph()
            .relations
            .last()
            .map(|relation| &relation.kind),
        Some(BoundRelationKind::Limit { count: 100, .. })
    ));
    let ambiguous = SQL_TOP_K
        .replace(
            "b.b_buildingkey AS key, count(*) AS nearby_pickup_count",
            "b.b_buildingkey AS value, count(*) AS value",
        )
        .replace("nearby_pickup_count DESC", "value DESC");
    assert!(matches!(
        compile(&ambiguous, &catalog(), &SqlLimits::default()),
        CompileOutcome::Invalid(_)
    ));
}

#[test]
fn binary_wkb_spatialbench_q8_core_has_the_exact_canonical_shape() {
    let CompileOutcome::Compiled(compiled) = compile(SQL, &catalog(), &SqlLimits::default()) else {
        panic!("SpatialBench Q8 core must compile")
    };
    let graph = compiled.plan.graph();

    assert_eq!(
        graph
            .relations
            .iter()
            .filter(|relation| matches!(relation.kind, BoundRelationKind::Read { .. }))
            .count(),
        2
    );
    assert_eq!(
        graph
            .relations
            .iter()
            .filter(|relation| matches!(relation.kind, BoundRelationKind::Filter { .. }))
            .count(),
        0
    );
    assert!(graph.relations.iter().any(|relation| matches!(
        relation.kind,
        BoundRelationKind::Join {
            join: JoinKind::Inner,
            ..
        }
    )));
    assert!(graph
        .relations
        .iter()
        .any(|relation| matches!(relation.kind, BoundRelationKind::Aggregate { .. })));
    assert!(graph
        .relations
        .iter()
        .any(|relation| matches!(relation.kind, BoundRelationKind::Project { .. })));

    let dwithin = graph
        .expressions
        .iter()
        .find_map(|expression| match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::DWithin,
                arguments,
                ..
            } => Some(arguments),
            _ => None,
        })
        .expect("canonical DWithin call");
    assert_eq!(dwithin.len(), 3);
    for operand in &dwithin[..2] {
        assert!(
            matches!(
                graph.expressions[operand.0 as usize].kind,
                BoundExprKind::Call {
                    operation: Operation::GeomFromWkb,
                    ..
                }
            ),
            "ST_GeomFromWKB must retain the GPU WKB decode occurrence",
        );
    }
    let full_q8 = "SELECT b.b_buildingkey, b.b_name, count(*) AS nearby_pickup_count \
        FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
        ST_GeomFromWKB(b.b_boundary), 0.0045) GROUP BY b.b_buildingkey, b.b_name \
        ORDER BY nearby_pickup_count DESC, b.b_buildingkey ASC LIMIT 100";
    let CompileOutcome::Compiled(full_q8) = compile(full_q8, &catalog(), &SqlLimits::default())
    else {
        panic!("full binary WKB Q8 must compile")
    };
    assert!(full_q8
        .plan
        .graph()
        .expressions
        .iter()
        .any(|expression| matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::DWithin,
                ..
            }
        )));
    assert!(matches!(
        graph.expressions[dwithin[2].0 as usize].kind,
        BoundExprKind::Literal {
            value: Literal::Float64(bits)
        } if bits == 0.0045_f64.to_bits()
    ));
    assert_eq!(
        graph.expressions[dwithin[2].0 as usize].value_type.data,
        DataType::Float64
    );
    assert!(!graph.expressions.iter().any(|expression| matches!(
        expression.kind,
        BoundExprKind::Call {
            operation: Operation::ToFloat64 | Operation::Equal,
            ..
        }
    )));
    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| (field.name.as_str(), field.value_type.clone()))
            .collect::<Vec<_>>(),
        vec![
            ("key", ValueType::int64(false)),
            ("nearby_pickup_count", ValueType::int64(false)),
        ]
    );
}
