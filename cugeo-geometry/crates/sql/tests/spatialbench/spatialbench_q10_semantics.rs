// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    catalog::Operation, restore_json, BindingOutcome, BoundAggregateFunction, BoundExprKind,
    BoundRelation, BoundRelationKind, DataType, FieldLineage, JoinKind, NullPlacement, RelationId,
    SortDirection, TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlColumnSchema, SqlLimits,
    SqlRelationSchema, SqlSubject,
};

// Before this slice, the exact statement stopped at byte 52 with
// `Unsupported(avg): no admitted function/operator contract`.
const Q10: &str = r#"
SELECT
   z.z_zonekey, z.z_name AS pickup_zone,
   AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_distance) AS avg_distance,
   COUNT(t.t_tripkey) AS num_trips
FROM zone z LEFT JOIN trip t
  ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY avg_duration DESC NULLS LAST, z.z_zonekey ASC
LIMIT 100
"#;

fn source(name: &str, columns: impl IntoIterator<Item = SqlColumnSchema>) -> SqlRelationSchema {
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
            source(
                "zone",
                [
                    SqlColumnSchema::new("z_zonekey", ValueType::int64(false)),
                    SqlColumnSchema::new("z_name", ValueType::text(false)),
                    SqlColumnSchema::new("z_boundary", ValueType::binary(true)),
                ],
            ),
            source(
                "trip",
                [
                    SqlColumnSchema::new("t_tripkey", ValueType::int64(false)),
                    SqlColumnSchema::new("t_pickuploc", ValueType::binary(false)),
                    SqlColumnSchema::new(
                        "t_pickuptime",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new(
                        "t_dropofftime",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new("t_distance", ValueType::decimal(15, 5, false)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q10 semantics did not compile: {other:?}"),
    }
}

fn bound_relation(relations: &[BoundRelation], id: RelationId) -> &BoundRelation {
    relations.iter().find(|relation| relation.id == id).unwrap()
}

#[test]
fn canonical_q10_compiles_to_left_grouped_averages_and_terminal_top_k() {
    let catalog = catalog();
    let compiled = compiled(Q10, &catalog);
    let graph = compiled.plan.graph();
    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q10 must return a relation")
    };
    let BoundRelationKind::Limit { input: sort, count } =
        bound_relation(&graph.relations, root).kind
    else {
        panic!("Q10 root must be the terminal limit")
    };
    assert_eq!(count, 100);
    let BoundRelationKind::Sort {
        input: project,
        ref keys,
    } = bound_relation(&graph.relations, sort).kind
    else {
        panic!("Q10 limit must consume an explicit sort")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0].direction, SortDirection::Descending);
    assert_eq!(keys[0].nulls, NullPlacement::Last);
    assert_eq!(keys[1].direction, SortDirection::Ascending);
    assert_eq!(keys[1].nulls, NullPlacement::Last);

    let BoundRelationKind::Project {
        input: aggregate, ..
    } = bound_relation(&graph.relations, project).kind
    else {
        panic!("Q10 sort must consume the selected projection")
    };
    let BoundRelationKind::Aggregate {
        input: join,
        ref keys,
        aggregates: ref aggregate_exprs,
    } = bound_relation(&graph.relations, aggregate).kind
    else {
        panic!("Q10 projection must consume grouped input")
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(aggregate_exprs.len(), 3);
    assert_eq!(
        aggregate_exprs
            .iter()
            .map(|aggregate| aggregate.function)
            .collect::<Vec<_>>(),
        [
            BoundAggregateFunction::Average,
            BoundAggregateFunction::Average,
            BoundAggregateFunction::Count,
        ]
    );
    assert!(aggregate_exprs[2].argument.is_some());

    let BoundRelationKind::Join {
        join: JoinKind::Left,
        ..
    } = bound_relation(&graph.relations, join).kind
    else {
        panic!("Q10 aggregate must preserve the zone side of a left join")
    };
    assert!(matches!(
        bound_relation(&graph.relations, join).row_identity,
        cugeo_geometry_plan::RowIdentity::Join {
            null_extended: true,
            ..
        }
    ));

    assert!(graph.expressions.iter().any(|expression| {
        matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::SubtractTimestamp,
                ..
            }
        ) && expression.value_type == ValueType::duration(TimeUnit::Microsecond, true)
    }));
    assert!(bound_relation(&graph.relations, aggregate)
        .fields
        .iter()
        .any(|field| {
            matches!(field.lineage, FieldLineage::Average { .. })
                && field.field.value_type == ValueType::numeric(true)
        }));
    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        [
            ValueType::int64(false),
            ValueType::text(false),
            ValueType::duration(TimeUnit::Microsecond, true),
            ValueType::numeric(true),
            ValueType::int64(false),
        ]
    );

    let bytes = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let mut wire_json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let aggregate_functions = wire_json["graph"]["relations"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|relation| relation["kind"]["aggregates"].as_array())
        .flatten()
        .map(|aggregate| aggregate["function"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(aggregate_functions, ["Average", "Average", "Count"]);
    let aggregate = wire_json["graph"]["relations"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find_map(|relation| relation["kind"]["aggregates"].as_array_mut())
        .unwrap();
    aggregate[0].as_object_mut().unwrap().remove("function");
    assert!(matches!(
        restore_json(
            &serde_json::to_vec(&wire_json).unwrap(),
            &compiled.declarations,
            &catalog.semantics,
            &SqlLimits::default().compiler,
        ),
        BindingOutcome::Invalid { .. }
    ));
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &bytes,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q10 canonical wire form must restore")
    };
    assert!(compiled.plan.semantically_equivalent(&restored));
    assert_eq!(compiled.plan.graph(), restored.graph());
}

#[test]
fn renamed_q10_shape_uses_the_same_structural_meanings() {
    const RENAMED: &str = r#"
SELECT r.region_id, r.label AS start_region,
       AVG(j.ended_at - j.started_at) AS mean_elapsed,
       AVG(j.length_exact) AS mean_length,
       COUNT(j.journey_id) AS journey_count
FROM region r LEFT JOIN journey j
  ON ST_Within(ST_GeomFromWKB(j.origin_wkb), ST_GeomFromWKB(r.area_wkb))
GROUP BY r.region_id, r.label
ORDER BY mean_elapsed DESC NULLS LAST, r.region_id ASC
LIMIT 100
"#;
    let mut renamed = SqlCatalog::default();
    renamed
        .register_relations([
            source(
                "region",
                [
                    SqlColumnSchema::new("region_id", ValueType::int64(false)),
                    SqlColumnSchema::new("label", ValueType::text(false)),
                    SqlColumnSchema::new("area_wkb", ValueType::binary(true)),
                ],
            ),
            source(
                "journey",
                [
                    SqlColumnSchema::new("journey_id", ValueType::int64(false)),
                    SqlColumnSchema::new("origin_wkb", ValueType::binary(false)),
                    SqlColumnSchema::new(
                        "started_at",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new(
                        "ended_at",
                        ValueType::timestamp(TimeUnit::Millisecond, false),
                    ),
                    SqlColumnSchema::new("length_exact", ValueType::decimal(15, 5, false)),
                ],
            ),
        ])
        .unwrap();

    let canonical = compiled(Q10, &catalog());
    let isomorphic = compiled(RENAMED, &renamed);
    let signature = |compiled: &CompiledSql| {
        let graph = compiled.plan.graph();
        (
            graph
                .relations
                .iter()
                .map(|relation| match &relation.kind {
                    BoundRelationKind::Read { .. } => "read",
                    BoundRelationKind::Join {
                        join: JoinKind::Left,
                        ..
                    } => "left_join",
                    BoundRelationKind::Aggregate { .. } => "aggregate",
                    BoundRelationKind::Project { .. } => "project",
                    BoundRelationKind::Sort { .. } => "sort",
                    BoundRelationKind::Limit { .. } => "limit",
                    _ => "other",
                })
                .collect::<Vec<_>>(),
            graph
                .relations
                .iter()
                .flat_map(|relation| match &relation.kind {
                    BoundRelationKind::Aggregate { aggregates, .. } => aggregates
                        .iter()
                        .map(|aggregate| aggregate.function)
                        .collect(),
                    _ => Vec::new(),
                })
                .collect::<Vec<_>>(),
            graph.expressions.iter().any(|expression| {
                matches!(
                    expression.kind,
                    BoundExprKind::Call {
                        operation: Operation::SubtractTimestamp,
                        ..
                    }
                )
            }),
        )
    };
    assert_eq!(signature(&canonical), signature(&isomorphic));
    assert_eq!(
        isomorphic.plan.graph().result.fields[3].value_type.data,
        DataType::Numeric
    );
}

#[test]
fn q10_temporal_units_and_decimal_contracts() {
    let mut units = catalog();
    let dropoff = units.tables[1]
        .declaration
        .fields
        .iter_mut()
        .find(|field| field.name == "t_dropofftime")
        .unwrap();
    dropoff.value_type = ValueType::timestamp(TimeUnit::Microsecond, false);
    // Mixed units subtract exactly: each instant is scaled to microseconds.
    let CompileOutcome::Compiled(mixed) = compile(Q10, &units, &SqlLimits::default()) else {
        panic!("mixed timestamp units subtract as PostgreSQL timestamps")
    };
    assert!(mixed
        .plan
        .graph()
        .expressions
        .iter()
        .any(|expression| matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::SubtractTimestamp,
                ..
            }
        )));

    let mut non_numeric = catalog();
    let distance = non_numeric.tables[1]
        .declaration
        .fields
        .iter_mut()
        .find(|field| field.name == "t_distance")
        .unwrap();
    distance.value_type = ValueType::text(false);
    let distance_id = distance.id;
    non_numeric.tables[1].source_types.insert(
        distance_id,
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "text"),
    );
    let CompileOutcome::Invalid(diagnostic) = compile(Q10, &non_numeric, &SqlLimits::default())
    else {
        panic!("AVG over an uncontracted type must not compile")
    };
    assert_eq!(
        diagnostic.code,
        cugeo_geometry_sql::SqlCode::UndefinedFunction
    );
    assert_eq!(diagnostic.subject, SqlSubject::Symbol(vec!["avg".into()]));
}
