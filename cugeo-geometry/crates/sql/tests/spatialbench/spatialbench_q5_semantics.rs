// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{
    catalog::Operation, restore_json, BindingOutcome, BoundAggregateFunction, BoundExprKind,
    BoundRelationKind, DataType, Family, FieldId, FieldLineage, JoinKind, NullPlacement,
    PropertyState, SortDirection, TimeUnit, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema,
};

const Q5: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q5/q5.sql");

const RENAMED_Q5: &str = r#"
SELECT
   a.account_id, a.display_label AS label,
   DATE_TRUNC('month', r.started_at) AS month_bucket,
   ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(r.finish_blob))))) AS spread,
   COUNT(*) AS event_total
FROM ride_log r JOIN account_dim a ON r.account_ref = a.account_id
GROUP BY a.account_id, a.display_label, month_bucket
HAVING event_total > 5
ORDER BY spread DESC, a.account_id ASC, month_bucket ASC
LIMIT 100
"#;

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

fn catalog(trip: &str, customer: &str, renamed: bool) -> SqlCatalog {
    let (trip_key, pickup, dropoff, customer_ref, customer_key, customer_name) = if renamed {
        (
            "ride_id",
            "started_at",
            "finish_blob",
            "account_ref",
            "account_id",
            "display_label",
        )
    } else {
        (
            "t_tripkey",
            "t_pickuptime",
            "t_dropoffloc",
            "t_custkey",
            "c_custkey",
            "c_name",
        )
    };
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([
            relation(
                trip,
                [
                    SqlColumnSchema::new(trip_key, ValueType::int64(false)),
                    SqlColumnSchema::new(customer_ref, ValueType::int64(true)),
                    SqlColumnSchema::new(pickup, ValueType::timestamp(TimeUnit::Millisecond, true)),
                    SqlColumnSchema::new(dropoff, ValueType::binary(true)),
                    SqlColumnSchema::new("unused_trip", ValueType::text(true)),
                ],
            ),
            relation(
                customer,
                [
                    SqlColumnSchema::new(customer_key, ValueType::int64(false)),
                    SqlColumnSchema::new(customer_name, ValueType::text(true)),
                    SqlColumnSchema::new("unused_customer", ValueType::int32(true)),
                ],
            ),
        ])
        .unwrap();
    catalog
}

fn compile_q5(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q5 semantics did not compile: {other:?}"),
    }
}

fn reject(sql: &str, catalog: &SqlCatalog) -> cugeo_geometry_sql::SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic
        }
        other => panic!("out-of-contract Q5 mutation compiled: {other:?}"),
    }
}

fn signature(compiled: &CompiledSql) -> (Vec<&'static str>, Vec<Operation>, Vec<ValueType>) {
    let graph = compiled.plan.graph();
    (
        graph
            .relations
            .iter()
            .map(|relation| match relation.kind {
                BoundRelationKind::Read { .. } => "read",
                BoundRelationKind::Join { .. } => "join",
                BoundRelationKind::Aggregate { .. } => "aggregate",
                BoundRelationKind::Filter { .. } => "filter",
                BoundRelationKind::Project { .. } => "project",
                BoundRelationKind::Sort { .. } => "sort",
                BoundRelationKind::Limit { .. } => "limit",
                _ => "other",
            })
            .collect(),
        graph
            .expressions
            .iter()
            .filter_map(|expression| match expression.kind {
                BoundExprKind::Call { operation, .. } => Some(operation),
                _ => None,
            })
            .collect(),
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect(),
    )
}

#[test]
fn canonical_q5_compiles_to_generic_collect_hull_area_and_having_graph() {
    let catalog = catalog("trip", "customer", false);
    let compiled = compile_q5(Q5, &catalog);
    let graph = compiled.plan.graph();

    let join = graph
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Join { .. }))
        .unwrap();
    let BoundRelationKind::Join {
        join: JoinKind::Inner,
        condition,
        ..
    } = join.kind
    else {
        panic!("Q5 requires one ordinary inner equijoin")
    };
    assert!(matches!(
        graph.expressions[condition.0 as usize].kind,
        BoundExprKind::Call {
            operation: Operation::Equal,
            ..
        }
    ));

    let aggregate = graph
        .relations
        .iter()
        .find(|relation| matches!(relation.kind, BoundRelationKind::Aggregate { .. }))
        .unwrap();
    let BoundRelationKind::Aggregate {
        ref keys,
        ref aggregates,
        ..
    } = aggregate.kind
    else {
        unreachable!()
    };
    assert_eq!(keys.len(), 3);
    assert_eq!(aggregates.len(), 2);
    assert_eq!(
        aggregates
            .iter()
            .map(|aggregate| aggregate.function)
            .collect::<Vec<_>>(),
        [
            BoundAggregateFunction::CollectGeometry,
            BoundAggregateFunction::Count,
        ]
    );
    let collected = aggregate
        .fields
        .iter()
        .find(|field| matches!(field.lineage, FieldLineage::CollectGeometry { .. }))
        .unwrap();
    let DataType::Geometry(collection_type) = &collected.field.value_type.data else {
        panic!("ST_Collect output must retain Geometry type")
    };
    assert!(collected.field.value_type.nullable);
    assert!(collection_type.may_be_empty);

    let operations = graph
        .expressions
        .iter()
        .filter_map(|expression| match expression.kind {
            BoundExprKind::Call { operation, .. } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();
    for (operation, count) in [
        (Operation::GeomFromWkb, 1),
        (Operation::DateTrunc, 1),
        (Operation::ConvexHull, 1),
        (Operation::Area, 1),
        (Operation::ToInt64, 1),
        (Operation::LessThan, 1),
    ] {
        assert_eq!(
            operations
                .iter()
                .filter(|candidate| **candidate == operation)
                .count(),
            count,
            "wrong {operation:?} occurrence count"
        );
    }

    let having = graph
        .relations
        .iter()
        .find(|relation| {
            matches!(
                relation.kind,
                BoundRelationKind::Filter { input, .. } if input == aggregate.id
            )
        })
        .unwrap();
    let BoundRelationKind::Filter { condition, .. } = having.kind else {
        unreachable!()
    };
    let BoundExprKind::Call {
        operation: Operation::LessThan,
        ref arguments,
        ..
    } = graph.expressions[condition.0 as usize].kind
    else {
        panic!("HAVING > must canonicalize to LessThan")
    };
    // `dropoff_count > 5` is canonical `int8(5) < dropoff_count`.
    assert!(matches!(
        graph.expressions[arguments[0].0 as usize].kind,
        BoundExprKind::Call {
            operation: Operation::ToInt64,
            ..
        }
    ));
    assert!(matches!(
        graph.expressions[arguments[1].0 as usize].kind,
        BoundExprKind::Field { .. }
    ));

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q5 returns a relation")
    };
    let root = graph
        .relations
        .iter()
        .find(|relation| relation.id == root)
        .unwrap();
    let BoundRelationKind::Limit { input: sort, count } = root.kind else {
        panic!("Q5 root must retain LIMIT")
    };
    assert_eq!(count, 100);
    let sort = graph
        .relations
        .iter()
        .find(|relation| relation.id == sort)
        .unwrap();
    let BoundRelationKind::Sort { ref keys, .. } = sort.kind else {
        panic!("Q5 LIMIT must consume sorting")
    };
    assert_eq!(
        keys.iter()
            .map(|key| (key.direction, key.nulls))
            .collect::<Vec<_>>(),
        [
            (SortDirection::Descending, NullPlacement::First),
            (SortDirection::Ascending, NullPlacement::Last),
            (SortDirection::Ascending, NullPlacement::Last),
        ]
    );

    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(compiled_requirements.len(), 2);
    assert_eq!(compiled_requirements[0].fields.len(), 3);
    assert_eq!(compiled_requirements[1].fields.len(), 2);
    assert_eq!(
        compiled_requirements
            .iter()
            .flat_map(|projection| &projection.wkb_decodes)
            .count(),
        1
    );

    let wire = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q5 catalog wire plan must restore")
    };
    assert_eq!(restored.graph(), graph);

    #[cfg(feature = "reference")]
    {
        let sql =
            cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20).unwrap();
        assert!(sql.contains("\"public\".\"st_collect\""));
        assert!(sql.contains("\"public\".\"st_convexhull\""));
        assert!(sql.contains("OPERATOR(pg_catalog.<)"));
    }
}

#[test]
fn renamed_q5_and_direct_collect_reach_the_same_generic_contract() {
    let canonical = compile_q5(Q5, &catalog("trip", "customer", false));
    let renamed = compile_q5(RENAMED_Q5, &catalog("ride_log", "account_dim", true));
    assert_eq!(signature(&canonical), signature(&renamed));

    let direct = Q5.replace(
        "ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc)))",
        "ST_Collect(ST_GeomFromWKB(t.t_dropoffloc))",
    );
    let direct = compile_q5(&direct, &catalog("trip", "customer", false));
    assert_eq!(signature(&canonical), signature(&direct));
}

#[test]
fn q5_hostile_near_misses_fail_closed() {
    let catalog = catalog("trip", "customer", false);
    for sql in [
        Q5.replace(
            "ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc)))",
            "ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc))",
        ),
        Q5.replace(
            "ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc)))",
            "ST_Collect(ARRAY_AGG(t.t_custkey))",
        ),
        Q5.replace(
            "ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_dropoffloc))))",
            "ST_ConvexHull(COUNT(*))",
        ),
        Q5.replace("COUNT(*) as dropoff_count", "COUNT(*) AS c_custkey"),
        Q5.replace("COUNT(*) as dropoff_count", "COUNT(*) AS t_custkey")
            .replace("dropoff_count > 5", "t_custkey > 5"),
    ] {
        let diagnostic = reject(&sql, &catalog);
        assert!(
            matches!(
                diagnostic.code,
                SqlCode::Unsupported
                    | SqlCode::TypeMismatch
                    | SqlCode::UndefinedFunction
                    | SqlCode::InvalidAggregate
                    | SqlCode::AmbiguousName
                    | SqlCode::InvalidName
                    | SqlCode::Binder
            ),
            "unexpected diagnostic: {diagnostic:?}"
        );
    }

    let negative_literal = Q5.replace("dropoff_count > 5", "dropoff_count > -1");
    compile_q5(&negative_literal, &catalog);
    // `>=` over int8 lowers to the negated strict ordering.
    compile_q5(
        &Q5.replace("dropoff_count > 5", "dropoff_count >= 5"),
        &catalog,
    );

    let mut per_value_geometry = ValueType::geometry([Family::Point], true);
    let DataType::Geometry(geometry) = &mut per_value_geometry.data else {
        unreachable!()
    };
    geometry.properties[0].value = PropertyState::PerValue(FieldId(0));
    let mut per_value_catalog = SqlCatalog::default();
    per_value_catalog
        .register_relations([relation(
            "observations",
            [
                SqlColumnSchema::new("interpretation", ValueType::int32(false)),
                SqlColumnSchema::new("geom", per_value_geometry),
            ],
        )])
        .unwrap();
    let diagnostic = reject(
        "SELECT ST_Collect(geom) FROM observations",
        &per_value_catalog,
    );
    assert_eq!(diagnostic.code, SqlCode::Binder);
}

#[test]
fn having_alias_expansion_is_bounded_before_cloning() {
    let catalog = catalog("trip", "customer", false);
    let casts = "::int8".repeat(16);
    let sql = format!("SELECT COUNT(*){casts} AS trip_total FROM trip HAVING trip_total > 0");
    let limits = SqlLimits {
        ast_nodes: 8,
        ..SqlLimits::default()
    };
    let CompileOutcome::Invalid(diagnostic) = compile(&sql, &catalog, &limits) else {
        panic!("expanded HAVING aliases must honor the pre-clone AST budget")
    };
    assert_eq!(
        diagnostic.code,
        SqlCode::LimitExceeded,
        "unexpected diagnostic: {diagnostic:?}"
    );
}
