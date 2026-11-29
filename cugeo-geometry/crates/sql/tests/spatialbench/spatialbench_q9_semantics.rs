// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::catalog::Operation;
use cugeo_geometry_plan::{
    restore_json, Axes, BindingOutcome, BoundExprKind, BoundRelation, BoundRelationKind, DataType,
    Family, FieldId, NullPlacement, RelationId, RowIdentity, SortDirection, ValueType,
};
use cugeo_geometry_sql::{
    compile, CompileOutcome, CompiledSql, SqlCatalog, SqlCode, SqlColumnSchema, SqlLimits,
    SqlRelationSchema,
};

const Q9: &str = include_str!("../../../execution/tests/fixtures/spatialbench-q9/q9.sql");
const RENAMED_Q9: &str = r#"
WITH left_shapes AS (
   SELECT shape_key AS lhs_id, ST_GeomFromWKB(shape_blob) AS lhs_geom
   FROM structure
),
right_shapes AS (
   SELECT shape_key AS rhs_id, ST_GeomFromWKB(shape_blob) AS rhs_geom
   FROM structure
),
candidate_overlaps AS (
   SELECT l.lhs_id AS first_key,
          r.rhs_id AS second_key,
          ST_Area(l.lhs_geom) AS lhs_area,
          ST_Area(r.rhs_geom) AS rhs_area,
          ST_Area(ST_Intersection(l.lhs_geom, r.rhs_geom)) AS shared_area
   FROM left_shapes l JOIN right_shapes r
     ON l.lhs_id < r.rhs_id AND ST_Intersects(l.lhs_geom, r.rhs_geom)
)
SELECT first_key, second_key, lhs_area, rhs_area, shared_area,
       CASE
         WHEN shared_area = 0 THEN 0.0
         WHEN (lhs_area + rhs_area - shared_area) = 0 THEN 1.0
         ELSE shared_area / (lhs_area + rhs_area - shared_area)
       END AS overlap_ratio
FROM candidate_overlaps
ORDER BY overlap_ratio DESC, first_key ASC, second_key ASC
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

fn catalog(name: &str, key: &str, boundary: &str, nullable: bool) -> SqlCatalog {
    let mut catalog = SqlCatalog::default();
    catalog
        .register_relations([source(
            name,
            [
                SqlColumnSchema::new(key, ValueType::int64(nullable)),
                SqlColumnSchema::new(boundary, ValueType::binary(nullable)),
            ],
        )])
        .unwrap();
    catalog
}

fn canonical_catalog(nullable: bool) -> SqlCatalog {
    catalog("building", "b_buildingkey", "b_boundary", nullable)
}

fn renamed_catalog(nullable: bool) -> SqlCatalog {
    catalog("structure", "shape_key", "shape_blob", nullable)
}

fn compiled(sql: &str, catalog: &SqlCatalog) -> CompiledSql {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Compiled(compiled) => compiled,
        other => panic!("Q9 semantics did not compile: {other:?}"),
    }
}

fn rejected(sql: &str, catalog: &SqlCatalog) -> cugeo_geometry_sql::SqlDiagnostic {
    match compile(sql, catalog, &SqlLimits::default()) {
        CompileOutcome::Invalid(diagnostic) | CompileOutcome::NeedsBindings(diagnostic) => {
            diagnostic
        }
        other => panic!("out-of-contract Q9 mutation compiled: {other:?}"),
    }
}

fn relation(relations: &[BoundRelation], id: RelationId) -> &BoundRelation {
    relations.iter().find(|relation| relation.id == id).unwrap()
}

#[test]
fn canonical_q9_compiles_complete_self_join_iou_top_k() {
    let catalog = canonical_catalog(true);
    let compiled = compiled(Q9, &catalog);
    let graph = compiled.plan.graph();

    let reads = graph
        .relations
        .iter()
        .filter(|relation| matches!(relation.kind, BoundRelationKind::Read { .. }))
        .collect::<Vec<_>>();
    assert_eq!(reads.len(), 2);
    let read_occurrences = reads
        .iter()
        .map(|read| match &read.row_identity {
            RowIdentity::Source {
                input,
                domain,
                occurrence,
            } => (input.as_str(), domain.as_str(), *occurrence),
            other => panic!("Q9 read must retain source row identity: {other:?}"),
        })
        .collect::<Vec<_>>();
    assert_eq!(read_occurrences[0].0, "local:building");
    assert_eq!(read_occurrences[0].0, read_occurrences[1].0);
    assert_eq!(read_occurrences[0].1, read_occurrences[1].1);
    assert_ne!(read_occurrences[0].2, read_occurrences[1].2);

    let operations = graph
        .expressions
        .iter()
        .filter_map(|expression| match expression.kind {
            BoundExprKind::Call { operation, .. } => Some(operation),
            _ => None,
        })
        .collect::<Vec<_>>();
    for (operation, count) in [
        (Operation::GeomFromWkb, 2),
        (Operation::LessThan, 1),
        (Operation::Intersects, 1),
        (Operation::And, 1),
        (Operation::Area, 3),
        (Operation::Intersection, 1),
        (Operation::Add, 2),
        (Operation::Subtract, 2),
        (Operation::Equal, 2),
        (Operation::NullIf, 1),
        (Operation::Divide, 1),
        (Operation::CaseWhen, 2),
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

    let divide = graph
        .expressions
        .iter()
        .find(|expression| {
            matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::Divide,
                    ..
                }
            )
        })
        .unwrap();
    let BoundExprKind::Call {
        arguments: divide_arguments,
        ..
    } = &divide.kind
    else {
        unreachable!()
    };
    assert!(matches!(
        graph.expressions[divide_arguments[1].0 as usize].kind,
        BoundExprKind::Call {
            operation: Operation::NullIf,
            ..
        }
    ));

    let cugeo_geometry_plan::BoundRoot::Relation { relation: root } = graph.root else {
        panic!("Q9 must return a relation")
    };
    let BoundRelationKind::Limit { input: sort, count } = relation(&graph.relations, root).kind
    else {
        panic!("Q9 root must retain LIMIT")
    };
    assert_eq!(count, 100);
    let BoundRelationKind::Sort {
        input: outer_project,
        ref keys,
    } = relation(&graph.relations, sort).kind
    else {
        panic!("Q9 LIMIT must consume explicit sorting")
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
    assert!(matches!(
        relation(&graph.relations, outer_project).kind,
        BoundRelationKind::Project { .. }
    ));
    assert_eq!(
        graph
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        vec![ValueType::int64(true); 2]
            .into_iter()
            .chain(vec![ValueType::float64(true); 4])
            .collect::<Vec<_>>()
    );

    // Each of the two building Reads binds its key and decoded boundary.
    let compiled_requirements = cugeo_geometry_plan::derive_input_requirements(
        &compiled.plan,
        &compiled.declarations,
        &cugeo_geometry_plan::SemanticEnvironment::default(),
    )
    .unwrap();
    assert_eq!(compiled_requirements.len(), 2);
    for projection in compiled_requirements {
        assert_eq!(
            projection
                .fields
                .iter()
                .map(|field| field.id)
                .collect::<Vec<_>>(),
            [FieldId(0), FieldId(1)]
        );
        assert_eq!(projection.wkb_decodes.len(), 1);
        assert_eq!(projection.wkb_decodes[0].source_field, FieldId(1));
    }

    let wire = serde_json::to_vec(&compiled.plan.to_wire()).unwrap();
    let BindingOutcome::Bound { plan: restored, .. } = restore_json(
        &wire,
        &compiled.declarations,
        &catalog.semantics,
        &SqlLimits::default().compiler,
    ) else {
        panic!("Q9 catalog wire plan must restore")
    };
    assert_eq!(restored.graph(), graph);

    #[cfg(feature = "reference")]
    {
        let sql =
            cugeo_geometry_sql::reference::emit_compiled(&compiled, &catalog, 1 << 20).unwrap();
        assert!(sql.contains("\"public\".\"st_intersection\""));
        assert!(sql.contains("\"public\".\"st_area\""));
        assert!(sql.contains("OPERATOR(pg_catalog.<)"));
        assert!(sql.contains("OPERATOR(pg_catalog.+)"));
        assert!(sql.contains("OPERATOR(pg_catalog.-)"));
        assert!(sql.contains("OPERATOR(pg_catalog./)"));
        assert!(sql.contains("CASE WHEN"));
        assert!(sql.contains("NULLIF("));
    }
}

#[test]
fn fully_renamed_q9_retains_the_same_operation_and_relation_shape() {
    let canonical = compiled(Q9, &canonical_catalog(true));
    let renamed = compiled(RENAMED_Q9, &renamed_catalog(true));
    let signature = |compiled: &CompiledSql| {
        let graph = compiled.plan.graph();
        (
            graph
                .relations
                .iter()
                .map(|relation| match relation.kind {
                    BoundRelationKind::Read { .. } => "read",
                    BoundRelationKind::Project { .. } => "project",
                    BoundRelationKind::Join { .. } => "join",
                    BoundRelationKind::Sort { .. } => "sort",
                    BoundRelationKind::Limit { .. } => "limit",
                    _ => "other",
                })
                .collect::<Vec<_>>(),
            graph
                .expressions
                .iter()
                .filter_map(|expression| match expression.kind {
                    BoundExprKind::Call { operation, .. } => Some(operation),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            graph
                .result
                .fields
                .iter()
                .map(|field| field.value_type.clone())
                .collect::<Vec<_>>(),
        )
    };
    assert_eq!(signature(&canonical), signature(&renamed));
}

#[test]
fn q9_checks_unguarded_division_and_rejects_wrong_overloads() {
    let catalog = canonical_catalog(true);
    let missing_guard = Q9.replace(
        "WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0",
        "WHEN (area1 + area2) = 0 THEN 1.0",
    );
    let no_guard = Q9.replace(
        "WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0",
        "WHEN overlap_area = 1 THEN 1.0",
    );
    // Without the guard the division is checked: a present zero divisor
    // raises division by zero, as PostgreSQL float8div.
    for sql in [missing_guard, no_guard] {
        compiled(&sql, &catalog);
    }
    for sql in [
        Q9.replace("ST_Area(b1.geom)", "ST_Area(b1.id)"),
        Q9.replace(
            "ST_Intersection(b1.geom, b2.geom)",
            "ST_Intersection(b1.id, b2.id)",
        ),
        Q9.replace("CASE\n", "CASE overlap_area\n"),
    ] {
        let diagnostic = rejected(&sql, &catalog);
        assert!(
            matches!(
                diagnostic.code,
                SqlCode::Unsupported
                    | SqlCode::TypeMismatch
                    | SqlCode::UndefinedFunction
                    | SqlCode::Binder
            ),
            "unexpected diagnostic: {diagnostic:?}"
        );
    }

    // int4 keys order as int8: both occurrences widen exactly.
    let mut int32_key = canonical_catalog(true);
    int32_key.tables[0].declaration.fields[0].value_type = ValueType::int32(true);
    int32_key.tables[0].source_types.insert(
        FieldId(0),
        cugeo_geometry_sql::SqlTypeKey::new("pg_catalog", "int4"),
    );
    let widened = compiled(Q9, &int32_key);
    assert_eq!(
        widened
            .plan
            .graph()
            .expressions
            .iter()
            .filter(|expression| matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::ToInt64,
                    ..
                }
            ))
            .count(),
        2
    );
}

#[test]
fn q9_overlay_is_planar_and_intersection_may_be_empty() {
    let geometry = |axes| {
        let mut value_type = ValueType::geometry([Family::Polygon], false);
        let DataType::Geometry(geometry) = &mut value_type.data else {
            unreachable!()
        };
        geometry.axes = [axes].into();
        geometry.may_be_empty = false;
        value_type
    };

    let mut xyz = SqlCatalog::default();
    xyz.register_relations([source(
        "shape3d",
        [
            SqlColumnSchema::new("a", geometry(Axes::XYZ)),
            SqlColumnSchema::new("b", geometry(Axes::XYZ)),
        ],
    )])
    .unwrap();
    assert_eq!(
        rejected("SELECT ST_Intersection(a, b) FROM shape3d", &xyz).code,
        SqlCode::Binder
    );
    assert_eq!(
        rejected("SELECT ST_Area(a) FROM shape3d", &xyz).code,
        SqlCode::Unsupported
    );

    let mut xy = SqlCatalog::default();
    xy.register_relations([source(
        "shape2d",
        [
            SqlColumnSchema::new("a", geometry(Axes::XY)),
            SqlColumnSchema::new("b", geometry(Axes::XY)),
        ],
    )])
    .unwrap();
    let intersection = compiled("SELECT ST_Intersection(a, b) FROM shape2d", &xy);
    let DataType::Geometry(result) = &intersection.plan.graph().result.fields[0].value_type.data
    else {
        panic!("Intersection must return Geometry")
    };
    assert!(
        result.may_be_empty,
        "disjoint non-empty inputs may intersect to EMPTY"
    );
    assert_eq!(result.axes, [Axes::XY].into());
    assert_eq!(result.families, Family::all());
}

#[test]
fn q9_priority_predicate_sort_limit_and_nullability_mutations_remain_distinct() {
    let catalog = canonical_catalog(true);
    let canonical = compiled(Q9, &catalog);
    let mutations = [
        Q9.replace(
            "ON b1.id < b2.id\n                          AND ST_Intersects(b1.geom, b2.geom)",
            "ON ST_Intersects(b1.geom, b2.geom)\n                          AND b1.id < b2.id",
        ),
        Q9.replace(
            "WHEN overlap_area = 0 THEN 0.0\n       WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0",
            "WHEN (area1 + area2 - overlap_area) = 0 THEN 1.0\n       WHEN overlap_area = 0 THEN 0.0",
        ),
        Q9.replace(
            "ORDER BY iou DESC, building_1 ASC, building_2 ASC",
            "ORDER BY building_1 ASC, iou DESC, building_2 ASC",
        ),
        Q9.replace("LIMIT 100", "LIMIT 99"),
    ];
    for mutation in mutations {
        let mutation = compiled(&mutation, &catalog);
        assert!(
            !canonical.plan.semantically_equivalent(&mutation.plan),
            "hostile Q9 mutation must not collapse to canonical meaning"
        );
    }

    let nonnull = compiled(Q9, &canonical_catalog(false));
    assert_eq!(
        nonnull
            .plan
            .graph()
            .result
            .fields
            .iter()
            .map(|field| field.value_type.clone())
            .collect::<Vec<_>>(),
        vec![ValueType::int64(false); 2]
            .into_iter()
            .chain(vec![ValueType::float64(false); 4])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        nonnull
            .plan
            .graph()
            .expressions
            .iter()
            .filter(|expression| matches!(
                expression.kind,
                BoundExprKind::Call {
                    operation: Operation::CaseWhen,
                    ref overload,
                    ..
                } if overload == "searched_float64_guarded_nonnull"
            ))
            .count(),
        1,
        "the guarded denominator proof must be explicit in the non-null physical signature"
    );
    assert!(!canonical.plan.semantically_equivalent(&nonnull.plan));

    // PostgreSQL LIMIT is a nonnegative bigint; only a negative bound is
    // refused.
    for (literal, count) in [("0", 0_u64), ("3000000000", 3_000_000_000)] {
        let bounded = compiled(
            &Q9.replace("LIMIT 100", &format!("LIMIT {literal}")),
            &catalog,
        );
        assert!(bounded
            .plan
            .graph()
            .relations
            .iter()
            .any(|relation| matches!(
                relation.kind,
                BoundRelationKind::Limit { count: actual, .. } if actual == count
            )));
    }
    let negative_limit = Q9.replace("LIMIT 100", "LIMIT -1");
    assert_eq!(
        rejected(&negative_limit, &catalog).code,
        SqlCode::Unsupported
    );
}

#[test]
fn multi_use_cte_shares_one_building_scan() {
    let sql = "WITH b AS (SELECT b_buildingkey AS id FROM building) SELECT l.id FROM b l JOIN b r ON l.id < r.id";
    let compiled = compiled(sql, &canonical_catalog(true));
    let graph = compiled.plan.graph();
    let reads = graph
        .relations
        .iter()
        .filter(|relation| matches!(relation.kind, BoundRelationKind::Read { .. }))
        .count();
    assert_eq!(reads, 1);
    let (left, right) = graph
        .relations
        .iter()
        .find_map(|relation| match relation.kind {
            BoundRelationKind::Join { left, right, .. } => Some((left, right)),
            _ => None,
        })
        .unwrap();
    // The second reference renames the shared CTE relation's outputs.
    assert!(matches!(
        relation(&graph.relations, right).kind,
        BoundRelationKind::Project { input, .. } if input == left
    ));
}

#[test]
fn q9_float_contract_preserves_nan_and_signed_zero_without_reassociation() {
    let catalog = SqlCatalog::default();
    let compiled = compiled(
        "SELECT CASE WHEN '-0'::float8 = 0 THEN '-0'::float8 ELSE 'NaN'::float8 END",
        &catalog,
    );
    assert!(compiled.plan.graph().expressions.iter().any(|expression| {
        matches!(
            expression.kind,
            BoundExprKind::Call {
                operation: Operation::CaseWhen,
                ..
            }
        ) && expression.value_type == ValueType::float64(false)
    }));
    assert!(compiled.plan.graph().expressions.iter().any(|expression| {
        matches!(
            expression.kind,
            BoundExprKind::Literal {
                value: cugeo_geometry_plan::Literal::Float64(bits)
            } if bits == (-0.0f64).to_bits()
        )
    }));
    assert!(compiled.plan.graph().expressions.iter().any(|expression| {
        matches!(
            expression.kind,
            BoundExprKind::Literal {
                value: cugeo_geometry_plan::Literal::Float64(bits)
            } if f64::from_bits(bits).is_nan()
        )
    }));
    assert!(compiled
        .plan
        .graph()
        .expressions
        .iter()
        .all(|expression| expression.value_type.data != DataType::Numeric));
}
