// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Normalize rewrites on bound intent. Each
//! test binds a rewritable intent and the intent written in normal form and
//! compares their canonical meaning, or checks a rewrite does not fire.
use crate::common;
use common::*;
use cugeo_geometry_plan::*;

fn trips() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "normalize-fixture:1".into(),
        inputs: vec![
            InputSchema {
                name: "trips".into(),
                fields: vec![
                    field(0, "pickup", ValueType::geometry([Family::Point], false)),
                    field(1, "key", ValueType::int64(false)),
                    field(2, "fare", ValueType::decimal(15, 5, false)),
                ],
                shape: Shape::Relation,
                row_domain: "trip-rows".into(),
                active_geometry: Some(FieldId(0)),
                host: None,
            },
            InputSchema {
                name: "zones".into(),
                fields: vec![
                    field(
                        0,
                        "boundary",
                        ValueType::geometry([Family::Polygon, Family::MultiPolygon], true),
                    ),
                    field(1, "zone", ValueType::int64(false)),
                ],
                shape: Shape::Relation,
                row_domain: "zone-rows".into(),
                active_geometry: Some(FieldId(0)),
                host: None,
            },
        ],
        ..Default::default()
    }
}

fn literal(id: u32, value: Literal, value_type: ValueType) -> Expression {
    expression(id, ExprKind::Literal { value, value_type })
}
fn float(id: u32, value: f64) -> Expression {
    literal(
        id,
        Literal::Float64(value.to_bits()),
        ValueType::float64(false),
    )
}
fn wkt(id: u32, text: &str) -> Expression {
    literal(
        id,
        Literal::GeometryWkt { text: text.into() },
        geometry_wkt_literal_type(text).unwrap(),
    )
}

/// `SELECT count(*) FROM trips WHERE <condition>`, the condition being
/// expression 0 over trips fields 10 (pickup), 11 (key), 12 (fare).
fn filtered_count(mut expressions: Vec<Expression>) -> NormalizedPlan {
    expressions.sort_by_key(|e| e.id);
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(0, 10), (1, 11), (2, 12)]),
            relation(
                1,
                RelationKind::Filter {
                    input: RelationId(0),
                    condition: ExprId(0),
                },
            ),
            relation(
                2,
                RelationKind::Aggregate {
                    input: RelationId(1),
                    keys: vec![],
                    aggregates: vec![count(30, None)],
                },
            ),
        ],
        expressions,
        root: Root::Relation {
            relation: RelationId(2),
        },
    }
}

fn same(left: &NormalizedPlan, right: &NormalizedPlan) {
    let (left, right) = (bound(left, &trips()), bound(right, &trips()));
    assert!(
        left.semantically_equivalent(&right),
        "{}\n  is not bound like\n{}",
        left.explain(),
        right.explain()
    );
    assert_eq!(left.plan_fingerprint(), right.plan_fingerprint());
}

fn different(left: &NormalizedPlan, right: &NormalizedPlan) {
    assert!(!bound(left, &trips()).semantically_equivalent(&bound(right, &trips())));
}

/// The graph is exactly the binding of the normalized intent, so restore
/// (which rebinds the supplied intent and replays Normalize) reproduces it.
fn restores(plan: &NormalizedPlan) {
    let canonical = bound(plan, &trips());
    match restore(
        &canonical.to_wire(),
        &trips(),
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) {
        BindingOutcome::Bound { plan: restored, .. } => {
            assert_eq!(restored.graph(), canonical.graph());
            assert!(restored.semantically_equivalent(&canonical));
        }
        outcome => panic!("restore failed: {outcome:#?}"),
    }
}

fn operations(plan: &CanonicalPlan) -> Vec<catalog::Operation> {
    plan.graph()
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Call { operation, .. } => Some(*operation),
            _ => None,
        })
        .collect()
}

fn condition_fields(graph: &PlanGraph, condition: OccurrenceId) -> Vec<FieldId> {
    let mut pending = vec![condition];
    let mut fields = Vec::new();
    while let Some(id) = pending.pop() {
        match &graph.expressions[id.0 as usize].kind {
            BoundExprKind::Field { field } => fields.push(*field),
            BoundExprKind::Call { arguments, .. } => pending.extend(arguments),
            _ => {}
        }
    }
    fields.sort();
    fields
}

fn join(join: JoinKind, left: u32, right: u32) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(0, 10), (1, 11)]),
            read(1, "zones", &[(0, 20), (1, 21)]),
            relation(
                2,
                RelationKind::Join {
                    left: RelationId(left),
                    right: RelationId(right),
                    join,
                    condition: ExprId(2),
                },
            ),
        ],
        expressions: vec![
            reference(0, 10),
            reference(1, 20),
            call(2, "spatial:within", &[0, 1]),
        ],
        root: Root::Relation {
            relation: RelationId(2),
        },
    }
}

#[test]
fn n1_right_join_is_left_join_with_swapped_inputs() {
    // Under a grouping consumer the column order is not observable.
    let grouped = |mut plan: NormalizedPlan| {
        plan.expressions.push(reference(3, 21));
        plan.relations.push(relation(
            3,
            RelationKind::Aggregate {
                input: RelationId(2),
                keys: vec![named(30, "zone", 3)],
                aggregates: vec![count(31, None), count(32, Some(3))],
            },
        ));
        plan.root = Root::Relation {
            relation: RelationId(3),
        };
        plan
    };
    same(
        &grouped(join(JoinKind::Right, 0, 1)),
        &grouped(join(JoinKind::Left, 1, 0)),
    );
    restores(&grouped(join(JoinKind::Right, 0, 1)));

    // At the root the written column order is restored by a projection, and
    // only the left input is NULL-extended.
    let right = bound(&join(JoinKind::Right, 0, 1), &trips());
    let graph = right.graph();
    let BoundRoot::Relation { relation: root } = graph.root else {
        panic!("relation root")
    };
    let root = graph.relations.iter().find(|r| r.id == root).unwrap();
    let BoundRelationKind::Project { input, .. } = root.kind else {
        panic!("written order is restored by a projection")
    };
    let joined = graph.relations.iter().find(|r| r.id == input).unwrap();
    assert!(matches!(
        joined.kind,
        BoundRelationKind::Join {
            join: JoinKind::Left,
            left: RelationId(1),
            right: RelationId(0),
            ..
        }
    ));
    let names: Vec<_> = graph
        .result
        .fields
        .iter()
        .map(|f| f.name.as_str())
        .collect();
    assert_eq!(names, ["pickup", "key", "boundary", "zone"]);
    let nullable: Vec<_> = graph
        .result
        .fields
        .iter()
        .map(|f| f.value_type.nullable)
        .collect();
    assert_eq!(nullable, [true, true, true, false]);
    assert!(!graph.relations.iter().any(|r| matches!(
        r.kind,
        BoundRelationKind::Join {
            join: JoinKind::Right,
            ..
        }
    )));
    restores(&join(JoinKind::Right, 0, 1));
}

/// Review probe: `(trips RIGHT JOIN zones) JOIN trips`, optionally under a
/// KNN join or a filter, as `cugeo_geometry_plan::bind` receives it directly.
fn nested_right_join(join: JoinKind, outer: &str) -> NormalizedPlan {
    let mut plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(0, 10), (1, 11)]),
            read(1, "zones", &[(0, 20), (1, 21)]),
            relation(
                2,
                RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(1),
                    join,
                    condition: ExprId(2),
                },
            ),
            read(3, "trips", &[(0, 40), (1, 41)]),
        ],
        expressions: vec![
            reference(0, 10),
            reference(1, 20),
            call(2, "spatial:within", &[0, 1]),
        ],
        root: Root::Relation {
            relation: RelationId(4),
        },
    };
    if outer == "knn" {
        plan.expressions
            .extend([reference(3, 40), reference(4, 20)]);
    } else {
        plan.expressions.extend([
            reference(3, 11),
            reference(4, 41),
            call(5, "core:equal", &[3, 4]),
        ]);
    }
    plan.relations.push(relation(
        4,
        match outer {
            "knn" => RelationKind::KnnJoin {
                left: RelationId(3),
                right: RelationId(2),
                query: ExprId(3),
                target: ExprId(4),
                selection: cugeo_geometry_plan::KnnSelection::FixedK(1),
                absent: KnnAbsent::Skip,
                distance: KnnDistanceMode::Planar,
            },
            _ => RelationKind::Join {
                left: RelationId(2),
                right: RelationId(3),
                join: JoinKind::Inner,
                condition: ExprId(5),
            },
        },
    ));
    if outer == "filter" {
        plan.relations.push(relation(
            5,
            RelationKind::Filter {
                input: RelationId(4),
                condition: ExprId(5),
            },
        ));
        plan.root = Root::Relation {
            relation: RelationId(5),
        };
    }
    plan
}

#[test]
fn n1_right_join_under_another_join_keeps_the_result_column_order() {
    let columns = |plan: &CanonicalPlan| {
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| f.name.clone())
            .collect::<Vec<_>>()
    };
    // The RIGHT join's own result fields are renumbered by the restoring
    // projection, as at the root; names and order must match the written join.
    for outer in ["join", "filter", "knn"] {
        let right = bound(&nested_right_join(JoinKind::Right, outer), &trips());
        let inner = bound(&nested_right_join(JoinKind::Inner, outer), &trips());
        assert_eq!(columns(&right), columns(&inner), "{outer}");
        assert!(!right.graph().relations.iter().any(|r| matches!(
            r.kind,
            BoundRelationKind::Join {
                join: JoinKind::Right,
                ..
            }
        )));
        restores(&nested_right_join(JoinKind::Right, outer));
    }
    assert_eq!(
        columns(&bound(
            &nested_right_join(JoinKind::Right, "join"),
            &trips()
        )),
        ["pickup", "key", "boundary", "zone", "pickup", "key"]
    );
}

fn dwithin_literal(point: Expression) -> NormalizedPlan {
    filtered_count(vec![
        reference(1, 10),
        point,
        float(3, 0.5),
        call(0, "spatial:dwithin", &[1, 2, 3]),
    ])
}

#[test]
fn n2_literal_geometry_constructors_fold() {
    let expected = dwithin_literal(wkt(2, "POINT (-111.761 34.8697)"));
    let make_point = |x: f64, y: f64| {
        let mut plan = dwithin_literal(call(2, "spatial:make_point", &[4, 5]));
        plan.expressions.extend([float(4, x), float(5, y)]);
        plan
    };
    same(&make_point(-111.761, 34.8697), &expected);
    restores(&make_point(-111.761, 34.8697));
    let folded = bound(&make_point(-111.761, 34.8697), &trips());
    assert!(!operations(&folded).contains(&catalog::Operation::MakePoint));
    assert_eq!(folded.graph().expressions.len(), 4, "arguments are pruned");

    // A spelling of the same geometry is the same meaning.
    same(
        &dwithin_literal(wkt(2, "POINT(-111.7610 34.86970)")),
        &expected,
    );

    // SetSrid(_, 0) and GeomFromText fold; nesting folds bottom-up.
    let mut nested = dwithin_literal(call(2, "spatial:set_srid", &[4, 5]));
    nested.expressions.extend([
        call(4, "spatial:geom_from_text", &[6]),
        literal(5, Literal::Int32(0), ValueType::int32(false)),
        literal(
            6,
            Literal::Text("POINT (-111.761 34.8697)".into()),
            ValueType::text(false),
        ),
    ]);
    same(&nested, &expected);

    // MakeEnvelope keeps the recorded ST_MakeEnvelope ring order.
    let mut envelope = dwithin_literal(call(2, "spatial:make_envelope", &[4, 5, 6, 7]));
    envelope
        .expressions
        .extend([float(4, 2.0), float(5, 1.0), float(6, 0.0), float(7, -1.0)]);
    same(
        &envelope,
        &dwithin_literal(wkt(2, "POLYGON ((2 1, 2 -1, 0 -1, 0 1, 2 1))")),
    );

    // STRICT constructors: a NULL operand folds to a typed NULL geometry.
    let null_point = || literal(2, Literal::Null, ValueType::geometry([Family::Point], true));
    let mut null_ordinate = dwithin_literal(call(2, "spatial:make_point", &[4, 5]));
    null_ordinate.expressions.extend([
        literal(4, Literal::Null, ValueType::float64(true)),
        float(5, 1.0),
    ]);
    same(&null_ordinate, &dwithin_literal(null_point()));
    let mut null_srid = dwithin_literal(call(2, "spatial:set_srid", &[4, 5]));
    null_srid.expressions.extend([
        wkt(4, "POINT (1 2)"),
        literal(5, Literal::Null, ValueType::int32(true)),
    ]);
    let null_type = ValueType {
        nullable: true,
        ..geometry_wkt_literal_type("POINT (1 2)").unwrap()
    };
    same(
        &null_srid,
        &dwithin_literal(literal(2, Literal::Null, null_type)),
    );

    // A constructor over row values is a catalog call, not a literal.
    let mut per_row = dwithin_literal(call(2, "spatial:make_point", &[4, 5]));
    per_row.expressions.extend([
        call(4, "core:to_float64", &[6]),
        float(5, 1.0),
        reference(6, 11),
    ]);
    let per_row = bound(&per_row, &trips());
    assert!(operations(&per_row).contains(&catalog::Operation::MakePoint));

    // A literal SRID binds; invalid literal WKT still fails binding.
    let mut srid = dwithin_literal(call(2, "spatial:set_srid", &[4, 5]));
    srid.expressions.extend([
        wkt(4, "POINT (1 2)"),
        literal(5, Literal::Int32(4326), ValueType::int32(false)),
    ]);
    assert!(operations(&bound(&srid, &trips())).contains(&catalog::Operation::SetSrid));
    let mut text = dwithin_literal(call(2, "spatial:geom_from_text", &[4]));
    text.expressions.push(literal(
        4,
        Literal::Text("LINESTRING (0 0, 1 1)".into()),
        ValueType::text(false),
    ));
    assert_eq!(reject(&text, &trips()), DiagnosticCode::TypeMismatch);
}

fn key_equals(first: Expression, second: Expression) -> NormalizedPlan {
    filtered_count(vec![first, second, call(0, "core:equal", &[1, 2])])
}

#[test]
fn n4_equality_writes_the_constant_second() {
    let five = |id| literal(id, Literal::Int64(5), ValueType::int64(false));
    same(
        &key_equals(five(1), reference(2, 11)),
        &key_equals(reference(1, 11), five(2)),
    );
    restores(&key_equals(five(1), reference(2, 11)));
    let normalized = bound(&key_equals(five(1), reference(2, 11)), &trips());
    let graph = normalized.graph();
    let equal = graph
        .expressions
        .iter()
        .find_map(|e| match &e.kind {
            BoundExprKind::Call { arguments, .. } => Some(arguments.clone()),
            _ => None,
        })
        .unwrap();
    assert!(matches!(
        graph.expressions[equal[0].0 as usize].kind,
        BoundExprKind::Field { .. }
    ));
    // Two constants keep their written order.
    different(
        &key_equals(
            five(1),
            literal(2, Literal::Int64(6), ValueType::int64(false)),
        ),
        &key_equals(
            literal(1, Literal::Int64(6), ValueType::int64(false)),
            five(2),
        ),
    );
}

fn spatial(operation: &str, first: Expression, second: Expression) -> NormalizedPlan {
    filtered_count(vec![first, second, call(0, operation, &[1, 2])])
}

#[test]
fn n5_symmetric_spatial_operations_write_the_constant_second() {
    const BOX: &str = "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))";
    same(
        &spatial("spatial:intersects", wkt(1, BOX), reference(2, 10)),
        &spatial("spatial:intersects", reference(1, 10), wkt(2, BOX)),
    );
    restores(&spatial(
        "spatial:intersects",
        wkt(1, BOX),
        reference(2, 10),
    ));
    let distance = |first, second| {
        let mut plan = filtered_count(vec![
            first,
            second,
            call(3, "spatial:distance", &[1, 2]),
            float(4, 0.5),
            call(0, "core:less_than", &[3, 4]),
        ]);
        plan.expressions.sort_by_key(|e| e.id);
        plan
    };
    same(
        &distance(wkt(1, "POINT (1 2)"), reference(2, 10)),
        &distance(reference(1, 10), wkt(2, "POINT (1 2)")),
    );
    let dwithin = |first, second| {
        filtered_count(vec![
            first,
            second,
            float(3, 0.5),
            call(0, "spatial:dwithin", &[1, 2, 3]),
        ])
    };
    same(
        &dwithin(wkt(1, "POINT (1 2)"), reference(2, 10)),
        &dwithin(reference(1, 10), wkt(2, "POINT (1 2)")),
    );
    // Converse predicates are never exchanged.
    different(
        &spatial("spatial:contains", wkt(1, BOX), reference(2, 10)),
        &spatial("spatial:contains", reference(1, 10), wkt(2, BOX)),
    );
}

#[test]
fn n19_within_binds_as_contains_with_swapped_operands() {
    const BOX: &str = "POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0))";
    for (first, second) in [
        (reference(1, 10), wkt(2, BOX)),
        (wkt(1, BOX), reference(2, 10)),
        (reference(1, 10), reference(2, 10)),
    ] {
        let within = spatial("spatial:within", first.clone(), second.clone());
        let mut contains = spatial("spatial:contains", first, second);
        let ExprKind::Call { arguments, .. } = &mut contains.expressions[0].kind else {
            unreachable!()
        };
        arguments.swap(0, 1);
        same(&within, &contains);
        restores(&within);
        assert_eq!(
            operations(&bound(&within, &trips())),
            [catalog::Operation::Contains]
        );
    }
    different(
        &spatial("spatial:within", reference(1, 10), wkt(2, BOX)),
        &spatial("spatial:contains", reference(1, 10), wkt(2, BOX)),
    );
}

/// `trips JOIN Scalarize(boundary of zone 7)`, the Intersects operands in the
/// given order: 0 the scalar boundary, 1 the trip pickup.
fn scalar_zone(order: [u32; 2]) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(0, 10)]),
            read(1, "zones", &[(0, 20), (1, 21)]),
            relation(
                2,
                RelationKind::Filter {
                    input: RelationId(1),
                    condition: ExprId(3),
                },
            ),
            relation(
                3,
                RelationKind::Project {
                    input: RelationId(2),
                    expressions: vec![named(40, "boundary", 5)],
                },
            ),
            relation(
                4,
                RelationKind::Scalarize {
                    input: RelationId(3),
                },
            ),
            relation(
                5,
                RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(4),
                    join: JoinKind::Inner,
                    condition: ExprId(6),
                },
            ),
            relation(
                6,
                RelationKind::Filter {
                    input: RelationId(5),
                    condition: ExprId(9),
                },
            ),
            relation(
                7,
                RelationKind::Aggregate {
                    input: RelationId(6),
                    keys: vec![],
                    aggregates: vec![count(50, None)],
                },
            ),
        ],
        expressions: vec![
            reference(1, 21),
            literal(2, Literal::Int64(7), ValueType::int64(false)),
            call(3, "core:equal", &[1, 2]),
            reference(5, 20),
            literal(6, Literal::Boolean(true), ValueType::boolean(false)),
            reference(7, 40),
            reference(8, 10),
            call(
                9,
                "spatial:intersects",
                &order.map(|side| if side == 0 { 7 } else { 8 }),
            ),
        ],
        root: Root::Relation {
            relation: RelationId(7),
        },
    }
}

#[test]
fn n5_single_row_operands_are_written_second() {
    same(&scalar_zone([0, 1]), &scalar_zone([1, 0]));
    restores(&scalar_zone([0, 1]));
    // Two per-row operands keep their written order.
    different(
        &spatial("spatial:intersects", reference(1, 10), reference(2, 10)),
        &spatial(
            "spatial:intersects",
            reference(1, 10),
            wkt(2, "POINT (0 0)"),
        ),
    );
}

fn counted(argument: Expression, aggregate: AggregateKind) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(1, 11)]),
            relation(
                1,
                RelationKind::Aggregate {
                    input: RelationId(0),
                    keys: vec![],
                    aggregates: vec![AggregateExpr {
                        output: FieldId(30),
                        name: "n".into(),
                        aggregate,
                        distinct: false,
                        filter: None,
                        order: vec![],
                    }],
                },
            ),
        ],
        expressions: vec![argument],
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

#[test]
fn n6_count_of_a_non_null_constant_counts_rows() {
    let valid = AggregateKind::CountValid {
        expression: ExprId(0),
    };
    let rows = || {
        let mut plan = counted(reference(0, 11), AggregateKind::CountRows);
        plan.expressions.clear();
        plan
    };
    same(
        &counted(
            literal(0, Literal::Int32(1), ValueType::int32(false)),
            valid.clone(),
        ),
        &rows(),
    );
    restores(&counted(
        literal(0, Literal::Int32(1), ValueType::int32(false)),
        valid.clone(),
    ));
    // COUNT(NULL) counts nothing; COUNT(column) is never rewritten, even
    // over a non-null column.
    different(
        &counted(
            literal(0, Literal::Null, ValueType::int32(true)),
            valid.clone(),
        ),
        &rows(),
    );
    different(&counted(reference(0, 11), valid.clone()), &rows());
    // A successful constant call counts rows; a body error stays in the
    // aggregate input so execution can demand it.
    let constant_call = |a: f64, b: f64| {
        let mut plan = counted(call(0, "core:add", &[1, 2]), valid.clone());
        plan.expressions.extend([float(1, a), float(2, b)]);
        plan
    };
    same(&constant_call(1.5, 2.5), &rows());
    assert_deferred_call(&constant_call(1e308, 1e308), catalog::Operation::Add);
}

#[test]
fn n7_shared_relations_stay_shared() {
    // One zones scan consumed by both sides of a self join (the second side
    // renames its fields), as SQL lowers a CTE referenced twice.
    let plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "zones", &[(0, 20), (1, 21)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(40, "boundary", 0), named(41, "zone", 1)],
                },
            ),
            relation(
                2,
                RelationKind::Join {
                    left: RelationId(0),
                    right: RelationId(1),
                    join: JoinKind::Right,
                    condition: ExprId(4),
                },
            ),
        ],
        expressions: vec![
            reference(0, 20),
            reference(1, 21),
            reference(2, 20),
            reference(3, 40),
            call(4, "spatial:intersects", &[2, 3]),
        ],
        root: Root::Relation {
            relation: RelationId(2),
        },
    };
    let canonical = bound(&plan, &trips());
    let reads = canonical
        .graph()
        .relations
        .iter()
        .filter(|r| matches!(r.kind, BoundRelationKind::Read { .. }))
        .count();
    assert_eq!(reads, 1);
    restores(&plan);
}

#[test]
fn knn_project_keeps_target_and_by_name_quals_above() {
    let plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(10, "trips", &[(0, 110), (1, 111)]),
            read(20, "zones", &[(0, 210), (1, 211)]),
            relation(
                30,
                RelationKind::KnnJoin {
                    left: RelationId(10),
                    right: RelationId(20),
                    query: ExprId(101),
                    target: ExprId(102),
                    selection: cugeo_geometry_plan::KnnSelection::FixedK(2),
                    absent: KnnAbsent::Skip,
                    distance: KnnDistanceMode::Planar,
                },
            ),
            relation(
                40,
                RelationKind::Project {
                    input: RelationId(30),
                    expressions: vec![
                        named(411, "trip_key", 103),
                        named(412, "zone_key", 104),
                        named(413, "zone_named", 105),
                        named(414, "trip_named", 116),
                    ],
                },
            ),
            relation(
                50,
                RelationKind::Filter {
                    input: RelationId(40),
                    condition: ExprId(119),
                },
            ),
        ],
        expressions: vec![
            reference(101, 110),
            reference(102, 210),
            reference(103, 111),
            reference(104, 211),
            expression(
                105,
                ExprKind::Field {
                    reference: FieldRef::Name {
                        relation: Some(RelationId(30)),
                        name: "zone".into(),
                    },
                },
            ),
            expression(
                116,
                ExprKind::Field {
                    reference: FieldRef::Name {
                        relation: Some(RelationId(30)),
                        name: "key".into(),
                    },
                },
            ),
            reference(106, 411),
            reference(107, 412),
            reference(108, 413),
            reference(117, 414),
            literal(109, Literal::Int64(0), ValueType::int64(false)),
            call(112, "core:less_than", &[109, 106]),
            call(113, "core:less_than", &[107, 109]),
            call(114, "core:less_than", &[108, 109]),
            call(110, "core:and", &[112, 113]),
            call(115, "core:and", &[110, 114]),
            call(118, "core:less_than", &[109, 117]),
            call(119, "core:and", &[115, 118]),
        ],
        root: Root::Relation {
            relation: RelationId(50),
        },
    };
    let canonical = bound(&plan, &trips());
    let graph = canonical.graph();
    let knn = graph
        .relations
        .iter()
        .find(|r| matches!(r.kind, BoundRelationKind::KnnJoin { .. }))
        .unwrap();
    let BoundRelationKind::KnnJoin { left, right, .. } = knn.kind else {
        unreachable!()
    };
    assert_eq!(right, RelationId(20));
    let BoundRelationKind::Filter { input, condition } =
        graph.relations.iter().find(|r| r.id == left).unwrap().kind
    else {
        panic!("query predicate must move below KNN")
    };
    assert_eq!(input, RelationId(10));
    assert_eq!(condition_fields(graph, condition), [FieldId(111)]);
    let BoundRelationKind::Filter { input, condition } = graph
        .relations
        .iter()
        .find(|r| r.id == RelationId(50))
        .unwrap()
        .kind
    else {
        panic!("target predicates must stay above KNN")
    };
    assert_eq!(input, RelationId(40));
    assert_eq!(
        condition_fields(graph, condition),
        [FieldId(412), FieldId(413), FieldId(414)]
    );
    restores(&plan);
}

#[test]
fn evaluate_root_keeps_shared_project_properties() {
    let mut schema = trips();
    schema.inputs[0].shape = Shape::Vector;
    let DataType::Geometry(detail) = &mut schema.inputs[0].fields[0].value_type.data else {
        unreachable!()
    };
    detail.properties[0].value = PropertyState::PerValue(FieldId(1));
    let plan = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(10, "trips", &[(0, 110), (1, 111)]),
            relation(
                20,
                RelationKind::Project {
                    input: RelationId(10),
                    expressions: vec![named(210, "geom_alias", 101), named(211, "key_alias", 102)],
                },
            ),
            relation(
                30,
                RelationKind::Filter {
                    input: RelationId(20),
                    condition: ExprId(106),
                },
            ),
            relation(
                40,
                RelationKind::Project {
                    input: RelationId(30),
                    expressions: vec![named(310, "geom_copy", 108), named(311, "key_copy", 109)],
                },
            ),
        ],
        expressions: vec![
            reference(101, 110),
            reference(102, 111),
            reference(103, 210),
            reference(104, 211),
            literal(105, Literal::Int64(0), ValueType::int64(false)),
            call(106, "core:equal", &[104, 105]),
            reference(108, 210),
            reference(109, 211),
            reference(110, 310),
            call(107, "spatial:distance", &[103, 110]),
        ],
        root: Root::Evaluate {
            left: Some(RelationId(20)),
            right: Some(RelationId(40)),
            expression: ExprId(107),
            policy: PairPolicy::Positional,
            nulls: NullConversion::Preserve,
        },
    };
    let canonical = bound(&plan, &schema);
    let graph = canonical.graph();
    assert!(matches!(
        graph.root,
        BoundRoot::Evaluate {
            domain: EvaluationDomain::Pair {
                left: Some(RelationId(20)),
                right: Some(RelationId(40)),
                ..
            },
            ..
        }
    ));
    let projects: Vec<_> = graph
        .relations
        .iter()
        .filter(|r| matches!(r.kind, BoundRelationKind::Project { .. }))
        .collect();
    assert_eq!(projects.len(), 2);
    let project = projects.iter().find(|r| r.id == RelationId(20)).unwrap();
    assert_eq!(project.active_geometry, Some(FieldId(210)));
    let geometry = &project
        .fields
        .iter()
        .find(|f| f.field.id == FieldId(210))
        .unwrap()
        .field
        .value_type;
    let DataType::Geometry(detail) = &geometry.data else {
        unreachable!()
    };
    assert_eq!(
        detail.properties[0].value,
        PropertyState::PerValue(FieldId(211))
    );
    let copied = projects.iter().find(|r| r.id == RelationId(40)).unwrap();
    assert_eq!(copied.active_geometry, Some(FieldId(310)));
    let DataType::Geometry(detail) = &copied.fields[0].field.value_type.data else {
        panic!("copied geometry required")
    };
    assert_eq!(
        detail.properties[0].value,
        PropertyState::PerValue(FieldId(311))
    );
    assert!(matches!(
        graph
            .relations
            .iter()
            .find(|r| r.id == RelationId(30))
            .unwrap()
            .kind,
        BoundRelationKind::Filter {
            input: RelationId(20),
            ..
        }
    ));
    let BindingOutcome::Bound { plan: restored, .. } = restore(
        &canonical.to_wire(),
        &schema,
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) else {
        panic!("restore failed")
    };
    assert_eq!(restored.graph(), graph);
}

#[test]
fn canonical_wkt_is_the_spelling_semantic_identity_compares() {
    assert_eq!(
        canonical_geometry_wkt("point(-111.7610   34.86970)").as_deref(),
        Some("POINT (-111.761 34.8697)")
    );
    assert_eq!(
        canonical_geometry_wkt(
            "POLYGON((0 0,0 1.0,1 1,1 0,0 0),(0.2 0.2,0.2 0.4,0.4 0.4,0.2 0.2))"
        )
        .as_deref(),
        Some("POLYGON ((0 0, 0 1, 1 1, 1 0, 0 0), (0.2 0.2, 0.2 0.4, 0.4 0.4, 0.2 0.2))")
    );
    assert_eq!(canonical_geometry_wkt("LINESTRING (0 0, 1 1)"), None);
}

#[test]
fn geometry_wkt_envelope_bounds_the_admitted_literal() {
    assert_eq!(
        geometry_wkt_envelope("POINT (-111.7610 34.8697)"),
        Some([-111.7610, 34.8697, -111.7610, 34.8697])
    );
    assert_eq!(
        geometry_wkt_envelope(
            "POLYGON((-112.2110 34.4197, -111.3110 34.4197, -111.3110 35.3197, \
             -112.2110 35.3197, -112.2110 34.4197))"
        ),
        Some([-112.2110, 34.4197, -111.3110, 35.3197])
    );
    // Holes stay inside the exterior ring's box.
    assert_eq!(
        geometry_wkt_envelope("POLYGON ((0 0, 10 0, 10 5, 0 5, 0 0), (1 1, 2 1, 2 2, 1 1))"),
        Some([0.0, 0.0, 10.0, 5.0])
    );
    assert_eq!(geometry_wkt_envelope("LINESTRING (0 0, 1 1)"), None);
    assert_eq!(geometry_wkt_envelope("POINT EMPTY"), None);
}

/// The cast occurs before NULL extension in ON and after it in the result.
/// Binding and restore must preserve both domains even with one intent ExprId.
#[test]
fn literal_fields_respect_occurrence_domains_and_rebind() {
    for nullable in [false, true] {
        for join in [JoinKind::Inner, JoinKind::Left] {
            let plan = NormalizedPlan {
                schema_digest: cugeo_geometry_plan::plan_schema_digest(),
                relations: vec![
                    relation(90, RelationKind::Unit),
                    relation(
                        80,
                        RelationKind::Project {
                            input: RelationId(90),
                            expressions: vec![named(20, "d", 0)],
                        },
                    ),
                    read(70, "trips", &[(1, 10)]),
                    relation(
                        60,
                        RelationKind::Join {
                            left: RelationId(70),
                            right: RelationId(80),
                            join,
                            condition: ExprId(4),
                        },
                    ),
                    relation(
                        50,
                        RelationKind::Project {
                            input: RelationId(60),
                            expressions: vec![named(30, "q", 2)],
                        },
                    ),
                ],
                expressions: vec![
                    literal(0, Literal::Int32(7), ValueType::int32(nullable)),
                    reference(1, 20),
                    call(2, "core:to_float64", &[1]),
                    float(3, 7.0),
                    call(4, "core:equal", &[2, 3]),
                ],
                root: Root::Relation {
                    relation: RelationId(50),
                },
            };
            let canonical = bound(&plan, &trips());
            assert_eq!(
                canonical.graph().result.fields[0].value_type,
                ValueType::float64(join == JoinKind::Left)
            );
            assert_eq!(
                operations(&canonical).contains(&catalog::Operation::ToFloat64),
                join == JoinKind::Left
            );
            restores(&plan);
        }
    }
}

fn projected_call(expressions: Vec<Expression>) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(1, 10)]),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(20, "d", 0)],
                },
            ),
            relation(
                2,
                RelationKind::Project {
                    input: RelationId(1),
                    expressions: vec![named(30, "q", 3)],
                },
            ),
        ],
        expressions,
        root: Root::Relation {
            relation: RelationId(2),
        },
    }
}

#[test]
fn literal_field_division_uses_project_proof_without_cardinality() {
    let plan = |value| {
        projected_call(vec![
            value,
            reference(1, 20),
            float(2, 1.0),
            call(3, "core:divide", &[2, 1]),
        ])
    };
    assert_deferred_call(&plan(float(0, 0.0)), catalog::Operation::Divide);
    let null = plan(literal(0, Literal::Null, ValueType::float64(true)));
    let canonical = bound(&null, &trips());
    assert_eq!(
        canonical.graph().result.fields[0].value_type,
        ValueType::float64(true)
    );
    assert!(!operations(&canonical).contains(&catalog::Operation::Divide));
    restores(&null);
}

#[test]
fn literal_field_integer_and_geometry_consumers() {
    // Pinned PostgreSQL truncates -7/2 to -3 for both integer widths.
    for (ty, zero, one, two, negative, expected) in [
        (
            ValueType::int32(false),
            Literal::Int32(0),
            Literal::Int32(1),
            Literal::Int32(2),
            Literal::Int32(-7),
            Literal::Int32(-3),
        ),
        (
            ValueType::int64(false),
            Literal::Int64(0),
            Literal::Int64(1),
            Literal::Int64(2),
            Literal::Int64(-7),
            Literal::Int64(-3),
        ),
    ] {
        for (divisor, numerator, answer) in [
            (zero, one.clone(), None),
            (two, negative, Some(expected)),
            (Literal::Null, one, Some(Literal::Null)),
        ] {
            let mut divisor_ty = ty.clone();
            divisor_ty.nullable = divisor == Literal::Null;
            let input = projected_call(vec![
                literal(0, divisor, divisor_ty),
                reference(1, 20),
                literal(2, numerator, ty.clone()),
                call(3, "core:divide", &[2, 1]),
            ]);
            if let Some(answer) = answer {
                let mut result_ty = ty.clone();
                result_ty.nullable = answer == Literal::Null;
                assert_projected_literal(&input, answer, result_ty);
            } else {
                assert_deferred_call(&input, catalog::Operation::Divide);
            }
        }
    }
    assert_projected_literal(
        &projected_call(vec![
            literal(0, Literal::Null, ValueType::geometry(Family::all(), true)),
            reference(1, 20),
            literal(2, Literal::Int32(0), ValueType::int32(false)),
            call(3, "spatial:transform", &[1, 2]),
        ]),
        Literal::Null,
        ValueType::geometry(Family::all(), true),
    );
    assert_projected_literal(
        &projected_call(vec![
            float(0, 1.5),
            reference(1, 20),
            float(2, 2.0),
            call(3, "spatial:make_point", &[1, 2]),
        ]),
        Literal::GeometryWkt {
            text: "POINT (1.5 2)".into(),
        },
        geometry_wkt_literal_type("POINT (1.5 2)").unwrap(),
    );
}

fn assert_deferred_call(input: &NormalizedPlan, operation: catalog::Operation) {
    assert!(operations(&bound(input, &trips())).contains(&operation));
    restores(input);
}

fn assert_projected_literal(input: &NormalizedPlan, value: Literal, ty: ValueType) {
    let plan = bound(input, &trips());
    assert_eq!(plan.graph().result.fields[0].value_type, ty);
    let root = plan
        .graph()
        .relations
        .iter()
        .find(|r| r.id == RelationId(2))
        .unwrap();
    let FieldLineage::Expression { occurrence } = root.fields[0].lineage else {
        panic!("project lineage")
    };
    assert_eq!(
        plan.graph()
            .expressions
            .iter()
            .find(|e| e.id == occurrence)
            .unwrap()
            .kind,
        BoundExprKind::Literal { value }
    );
    restores(input);
}

#[test]
fn literal_field_pair_root_preserves_consumers_and_missing_row_types() {
    let mut declarations = trips();
    declarations
        .inputs
        .iter_mut()
        .for_each(|i| i.shape = Shape::Vector);
    let mut input = projected_call(vec![
        float(0, 0.0),
        reference(1, 20),
        float(2, 1.0),
        call(3, "core:divide", &[2, 1]),
    ]);
    input.root = Root::Evaluate {
        left: Some(RelationId(1)),
        right: Some(RelationId(2)),
        expression: ExprId(3),
        policy: PairPolicy::Positional,
        nulls: NullConversion::Preserve,
    };
    let plan = bound(&input, &declarations);
    assert!(operations(&plan).contains(&catalog::Operation::Divide));
    assert!(matches!(
        plan.graph().root,
        BoundRoot::Evaluate {
            domain: EvaluationDomain::Pair { .. },
            ..
        }
    ));
    assert_eq!(
        plan.graph().result.scalar_type,
        Some(ValueType::float64(false))
    );
    assert!(plan
        .requirements()
        .iter()
        .any(|r| r.kind == RequirementKind::EqualLength));
    assert!(
        matches!(restore(&plan.to_wire(), &declarations, &SemanticEnvironment::default(), &CompilerLimits::default()), BindingOutcome::Bound { plan: restored, .. } if restored.graph() == plan.graph())
    );

    input.relations[2] = read(2, "zones", &[(1, 30)]);
    input.expressions = vec![
        literal(0, Literal::Int32(7), ValueType::int32(false)),
        reference(1, 20),
        call(3, "core:to_float64", &[1]),
    ];
    external(&mut declarations, "missing");
    declarations.pairing_relations[0].left_row_domain = "trip-rows".into();
    declarations.pairing_relations[0].right_row_domain = "zone-rows".into();
    if let Root::Evaluate { policy, .. } = &mut input.root {
        *policy = PairPolicy::External {
            pairing: "missing".into(),
        };
    }
    let plan = bound(&input, &declarations);
    assert_eq!(
        plan.graph().result.scalar_type,
        Some(ValueType::float64(true))
    );
    assert!(operations(&plan).contains(&catalog::Operation::ToFloat64));
    assert!(
        matches!(restore(&plan.to_wire(), &declarations, &SemanticEnvironment::default(), &CompilerLimits::default()), BindingOutcome::Bound { plan: restored, .. } if restored.graph() == plan.graph())
    );
}

#[test]
fn literal_field_boundary_survives_a_pure_forwarding_project() {
    let mut input = projected_call(vec![
        float(0, 0.0),
        reference(1, 20),
        float(2, 1.0),
        call(3, "core:divide", &[2, 4]),
        reference(4, 40),
    ]);
    input.relations[1].literal_boundary = true;
    input.relations.push(relation(
        3,
        RelationKind::Project {
            input: RelationId(1),
            expressions: vec![named(40, "d", 1)],
        },
    ));
    if let RelationKind::Project { input, .. } = &mut input.relations[2].kind {
        *input = RelationId(3);
    }
    let plan = bound(&input, &trips());
    assert!(operations(&plan).contains(&catalog::Operation::Divide));
    assert!(plan.graph().relations.iter().any(|r| r.literal_boundary));
    restores(&input);
}

fn source_guard_intent(placed: bool, offset: u32, condition: u32) -> NormalizedPlan {
    let r = |id| RelationId(id + offset);
    let e = |id| id + offset;
    let f = |id| id + offset;
    let input = r(if placed { 40 } else { 0 });
    let guard_input = r(if placed { 0 } else { 30 });
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(r(0).0, "trips", &[(0, f(10)), (1, f(11))]),
            relation(
                r(30).0,
                RelationKind::Project {
                    input,
                    expressions: vec![
                        named(f(20), "geom", e(0)),
                        named(f(21), "key", e(1)),
                        named(f(22), "q", e(2)),
                    ],
                },
            ),
            relation(
                r(40).0,
                RelationKind::Filter {
                    input: guard_input,
                    condition: ExprId(e(condition)),
                },
            ),
        ],
        expressions: vec![
            reference(e(0), f(10)),
            reference(e(1), f(11)),
            call(e(2), "core:divide", &[e(1), e(1)]),
            reference(e(3), f(if placed { 11 } else { 21 })),
            literal(e(4), Literal::Int64(0), ValueType::int64(false)),
            call(e(5), "core:less_than", &[e(4), e(3)]),
            call(e(6), "core:is_null", &[e(3)]),
            call(e(7), "core:or", &[e(5), e(6)]),
            call(e(8), "core:and", &[e(7), e(5)]),
            literal(e(9), Literal::Null, ValueType::boolean(true)),
            call(e(10), "core:case_when", &[e(6), e(9), e(8)]),
        ]
        .into_iter()
        .take(condition as usize + 1)
        .collect(),
        root: Root::Relation {
            relation: r(if placed { 30 } else { 40 }),
        },
    }
}

#[test]
fn whole_source_guards_bind_like_independent_intent_with_renamed_ids() {
    for condition in [5, 7, 8, 10] {
        let original = source_guard_intent(false, 0, condition);
        let expected = source_guard_intent(true, 1000, condition);
        same(&original, &expected);
        restores(&original);
        let canonical = bound(&original, &trips());
        let graph = canonical.graph();
        let root = graph
            .relations
            .iter()
            .find(|r| {
                r.id == match graph.root {
                    BoundRoot::Relation { relation } => relation,
                    _ => unreachable!(),
                }
            })
            .unwrap();
        assert_eq!(root.active_geometry, Some(FieldId(20)));
        assert_eq!(
            graph
                .result
                .fields
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>(),
            ["geom", "key", "q"]
        );
    }
}

#[test]
fn source_guard_keeps_immediate_scalar_limit_and_host_barriers() {
    for kind in [
        RelationKind::Limit {
            input: RelationId(0),
            count: 4,
        },
        RelationKind::Scalarize {
            input: RelationId(0),
        },
    ] {
        let mut original = source_guard_intent(false, 0, 5);
        if matches!(kind, RelationKind::Scalarize { .. }) {
            original.relations[0] = read(0, "trips", &[(1, 11)]);
            let RelationKind::Project { expressions, .. } = &mut original.relations[1].kind else {
                unreachable!()
            };
            expressions.remove(0);
            original.expressions.remove(0);
        }
        original.relations.push(relation(5, kind));
        let RelationKind::Project { input, .. } = &mut original.relations[1].kind else {
            unreachable!()
        };
        *input = RelationId(5);
        let canonical = bound(&original, &trips());
        assert!(canonical.graph().relations.iter().any(|r| matches!(
            r.kind,
            BoundRelationKind::Filter {
                input: RelationId(30),
                ..
            }
        )));
        restores(&original);
    }
    for effects in [
        Effects::Pure,
        Effects::Volatile,
        Effects::Effectful,
        Effects::Opaque,
    ] {
        let mut schema = trips();
        schema.inputs[0].host = Some(HostBoundary {
            token: "opaque-token".into(),
            operation: "host:rows".into(),
            dependencies: vec!["source-version".into()],
            effects,
            evaluation_scope: "query".into(),
            cardinality: Cardinality::Unknown,
            parent_row_domains: vec![],
            preservation: None,
            fresh_version_domain: "host-version".into(),
        });
        let original = source_guard_intent(false, 0, 5);
        let canonical = bound(&original, &schema);
        assert!(canonical.graph().relations.iter().any(|r| matches!(
            r.kind,
            BoundRelationKind::Filter {
                input: RelationId(30),
                ..
            }
        )));
    }
}

#[test]
fn source_guard_preserves_shared_and_root_observed_projects() {
    for root_observed in [false, true] {
        let mut original = source_guard_intent(false, 0, 5);
        if root_observed {
            original.relations.push(relation(
                50,
                RelationKind::Project {
                    input: RelationId(40),
                    expressions: vec![named(60, "copy", 12)],
                },
            ));
            original.expressions.extend([
                reference(12, 20),
                reference(13, 60),
                call(14, "spatial:distance", &[12, 13]),
            ]);
            original.root = Root::Evaluate {
                left: Some(RelationId(30)),
                right: Some(RelationId(50)),
                expression: ExprId(14),
                policy: PairPolicy::Positional,
                nulls: NullConversion::Preserve,
            };
        } else {
            original.relations.push(relation(
                50,
                RelationKind::Project {
                    input: RelationId(30),
                    expressions: vec![named(51, "other", 3)],
                },
            ));
            original.relations.push(relation(
                60,
                RelationKind::Join {
                    left: RelationId(40),
                    right: RelationId(50),
                    join: JoinKind::Inner,
                    condition: ExprId(11),
                },
            ));
            original.expressions.push(literal(
                11,
                Literal::Boolean(true),
                ValueType::boolean(false),
            ));
            original.root = Root::Relation {
                relation: RelationId(60),
            };
        }
        let mut schema = trips();
        if root_observed {
            schema.inputs[0].shape = Shape::Vector;
        }
        let canonical = bound(&original, &schema);
        assert!(canonical.graph().relations.iter().any(|r| matches!(
            r.kind,
            BoundRelationKind::Filter {
                input: RelationId(30),
                ..
            }
        )));
    }
}

#[test]
fn source_guard_rebinds_properties_boundaries_and_long_chains() {
    let mut schema = trips();
    let DataType::Geometry(detail) = &mut schema.inputs[0].fields[0].value_type.data else {
        unreachable!()
    };
    detail.properties[0].value = PropertyState::PerValue(FieldId(1));
    let mut original = source_guard_intent(false, 0, 5);
    let mut expected = source_guard_intent(true, 1000, 5);
    original.relations[1].literal_boundary = true;
    expected.relations[1].literal_boundary = true;
    assert!(bound(&original, &schema).semantically_equivalent(&bound(&expected, &schema)));
    let mut chained = source_guard_intent(false, 0, 5);
    let mut input = RelationId(30);
    let mut fields = [20, 21, 22];
    for n in 0..20 {
        let next = 100 + n * 3;
        chained.expressions.extend(
            fields
                .iter()
                .enumerate()
                .map(|(i, f)| reference(next + i as u32, *f)),
        );
        chained.relations.push(relation(
            100 + n,
            RelationKind::Project {
                input,
                expressions: vec![
                    named(next, "geom", next),
                    named(next + 1, "key", next + 1),
                    named(next + 2, "q", next + 2),
                ],
            },
        ));
        fields = [next, next + 1, next + 2];
        input = RelationId(100 + n);
    }
    chained.relations[2].kind = RelationKind::Filter {
        input,
        condition: ExprId(5),
    };
    chained.expressions[3] = reference(3, fields[1]);
    same(&chained, &source_guard_intent(true, 1000, 5));
    restores(&chained);
    for by_name_definition in [false, true] {
        let mut original = source_guard_intent(false, 0, 5);
        let (id, relation) = if by_name_definition { (1, 0) } else { (3, 30) };
        original.expressions[id] = expression(
            id as u32,
            ExprKind::Field {
                reference: FieldRef::Name {
                    relation: Some(RelationId(relation)),
                    name: "key".into(),
                },
            },
        );
        let canonical = bound(&original, &trips());
        assert!(canonical.graph().relations.iter().any(|r| matches!(
            r.kind,
            BoundRelationKind::Filter {
                input: RelationId(30),
                ..
            }
        )));
    }
}

#[test]
fn source_guard_keeps_unit_and_retained_filter_frontiers() {
    let mut unit = source_guard_intent(false, 0, 5);
    unit.relations[0] = relation(0, RelationKind::Unit);
    let RelationKind::Project { expressions, .. } = &mut unit.relations[1].kind else {
        unreachable!()
    };
    expressions.remove(0);
    unit.expressions.remove(0);
    unit.expressions[0] = literal(1, Literal::Int64(1), ValueType::int64(false));
    assert!(bound(&unit, &trips())
        .graph()
        .relations
        .iter()
        .any(|r| matches!(
            r.kind,
            BoundRelationKind::Filter {
                input: RelationId(30),
                ..
            }
        )));
    let mut retained = source_guard_intent(false, 0, 5);
    retained.relations.extend([
        relation(
            6,
            RelationKind::Limit {
                input: RelationId(0),
                count: 4,
            },
        ),
        relation(
            5,
            RelationKind::Filter {
                input: RelationId(6),
                condition: ExprId(12),
            },
        ),
    ]);
    retained
        .expressions
        .push(call(12, "core:less_than", &[4, 1]));
    let RelationKind::Project { input, .. } = &mut retained.relations[1].kind else {
        unreachable!()
    };
    *input = RelationId(5);
    let mut expected = retained.clone();
    let RelationKind::Project { input, .. } = &mut expected.relations[1].kind else {
        unreachable!()
    };
    *input = RelationId(40);
    expected.relations[2].kind = RelationKind::Filter {
        input: RelationId(5),
        condition: ExprId(5),
    };
    expected.expressions[3] = reference(3, 11);
    expected.root = Root::Relation {
        relation: RelationId(30),
    };
    same(&retained, &expected);
    restores(&retained);
}

#[test]
fn source_guard_commutes_only_with_passthrough_sort_keys() {
    let sorted = |placed, offset, key| {
        let mut plan = source_guard_intent(placed, offset, 5);
        plan.expressions.push(reference(13 + offset, key + offset));
        plan.relations.push(relation(
            50 + offset,
            RelationKind::Sort {
                input: RelationId(30 + offset),
                keys: vec![SortExpr {
                    expression: ExprId(13 + offset),
                    direction: SortDirection::Descending,
                    nulls: NullPlacement::First,
                }],
            },
        ));
        if placed {
            plan.root = Root::Relation {
                relation: RelationId(50 + offset),
            };
        } else {
            plan.relations[2].kind = RelationKind::Filter {
                input: RelationId(50 + offset),
                condition: ExprId(5 + offset),
            };
        }
        plan
    };
    let original = sorted(false, 0, 21);
    same(&original, &sorted(true, 1000, 21));
    restores(&original);
}

#[test]
fn source_guard_retargets_qualified_consumers_and_evaluate_occurrences() {
    for evaluate in [false, true] {
        let intent = |placed, offset| {
            let mut plan = source_guard_intent(placed, offset, 5);
            let observed = if placed { 30 } else { 40 } + offset;
            plan.expressions.push(expression(
                12 + offset,
                ExprKind::Field {
                    reference: FieldRef::Name {
                        relation: Some(RelationId(observed)),
                        name: "q".into(),
                    },
                },
            ));
            let guard = if placed {
                plan.expressions.extend([
                    reference(15 + offset, 21 + offset),
                    call(16 + offset, "core:less_than", &[4 + offset, 15 + offset]),
                ]);
                16 + offset
            } else {
                5 + offset
            };
            if evaluate {
                plan.expressions.extend([
                    call(17 + offset, "core:less_than", &[4 + offset, 12 + offset]),
                    call(18 + offset, "core:and", &[guard, 17 + offset]),
                ]);
                plan.root = Root::Evaluate {
                    left: Some(RelationId(observed)),
                    right: None,
                    expression: ExprId(18 + offset),
                    policy: PairPolicy::ScalarBroadcast {
                        scalar: cugeo_geometry_plan::Side::Right,
                    },
                    nulls: NullConversion::Preserve,
                };
            } else {
                plan.relations.push(relation(
                    50 + offset,
                    RelationKind::Project {
                        input: RelationId(observed),
                        expressions: vec![
                            named(70 + offset, "q", 12 + offset),
                            named(71 + offset, "guard", guard),
                        ],
                    },
                ));
                plan.root = Root::Relation {
                    relation: RelationId(50 + offset),
                };
            }
            plan
        };
        let mut schema = trips();
        schema.inputs[0].shape = Shape::Vector;
        let original = intent(false, 0);
        let expected = intent(true, 1000);
        let actual = bound(&original, &schema);
        assert!(actual.semantically_equivalent(&bound(&expected, &schema)));
        let BindingOutcome::Bound { plan: restored, .. } = restore(
            &actual.to_wire(),
            &schema,
            &SemanticEnvironment::default(),
            &CompilerLimits::default(),
        ) else {
            panic!("qualified occurrence restore must bind")
        };
        assert_eq!(actual.graph(), restored.graph());
    }
}

#[test]
fn source_guard_keeps_shared_and_root_observed_sort_rows() {
    for root_observed in [false, true] {
        let mut plan = source_guard_intent(false, 0, 5);
        plan.expressions.push(reference(13, 21));
        plan.relations.push(relation(
            50,
            RelationKind::Sort {
                input: RelationId(30),
                keys: vec![SortExpr {
                    expression: ExprId(13),
                    direction: SortDirection::Ascending,
                    nulls: NullPlacement::Last,
                }],
            },
        ));
        plan.relations[2].kind = RelationKind::Filter {
            input: RelationId(50),
            condition: ExprId(5),
        };
        if root_observed {
            plan.relations.push(relation(
                60,
                RelationKind::Project {
                    input: RelationId(40),
                    expressions: vec![named(70, "copy", 16)],
                },
            ));
            plan.expressions.extend([
                reference(16, 22),
                reference(14, 70),
                call(15, "core:equal", &[13, 14]),
            ]);
            plan.root = Root::Evaluate {
                left: Some(RelationId(50)),
                right: Some(RelationId(60)),
                expression: ExprId(15),
                policy: PairPolicy::Positional,
                nulls: NullConversion::Preserve,
            };
        } else {
            plan.relations.push(relation(
                60,
                RelationKind::Project {
                    input: RelationId(50),
                    expressions: vec![named(70, "copy", 13)],
                },
            ));
            plan.relations.push(relation(
                80,
                RelationKind::Join {
                    left: RelationId(40),
                    right: RelationId(60),
                    join: JoinKind::Inner,
                    condition: ExprId(14),
                },
            ));
            plan.expressions.push(literal(
                14,
                Literal::Boolean(true),
                ValueType::boolean(false),
            ));
            plan.root = Root::Relation {
                relation: RelationId(80),
            };
        }
        let mut schema = trips();
        if root_observed {
            schema.inputs[0].shape = Shape::Vector;
        }
        let canonical = bound(&plan, &schema);
        assert!(
            canonical.graph().relations.iter().any(|r| matches!(
                r.kind,
                BoundRelationKind::Filter {
                    input: RelationId(50),
                    ..
                }
            )),
            "shared Sort must keep all of its original rows"
        );
    }
}

#[test]
fn source_guard_computed_sort_key_placement_gap() {
    let mut plan = source_guard_intent(false, 0, 5);
    plan.expressions.push(reference(13, 22));
    plan.relations.push(relation(
        50,
        RelationKind::Sort {
            input: RelationId(30),
            keys: vec![SortExpr {
                expression: ExprId(13),
                direction: SortDirection::Descending,
                nulls: NullPlacement::First,
            }],
        },
    ));
    plan.relations[2].kind = RelationKind::Filter {
        input: RelationId(50),
        condition: ExprId(5),
    };
    let canonical = bound(&plan, &trips());
    assert!(
        canonical.graph().relations.iter().any(|r| matches!(
            r.kind,
            BoundRelationKind::Filter {
                input: RelationId(50),
                ..
            }
        )),
        "computed sort-key placement gap"
    );
}

#[test]
fn source_guard_checks_every_partition_through_retained_sorts() {
    let stacked = |placed, offset, partitions: &[bool]| {
        let mut plan = source_guard_intent(placed, offset, 5);
        if partitions.contains(&false) {
            plan.relations[0] = read(
                offset,
                "trips",
                &[(0, 10 + offset), (1, 11 + offset), (2, 12 + offset)],
            );
            plan.expressions.push(reference(6 + offset, 12 + offset));
        }
        let mut input = RelationId(offset);
        for (index, key) in partitions.iter().enumerate() {
            let id = 5 + offset + 3 * index as u32;
            plan.relations.push(relation(
                id,
                RelationKind::Window {
                    input,
                    partition: vec![ExprId(if *key { 1 } else { 6 } + offset)],
                    order: vec![],
                    functions: vec![WindowExpr {
                        output: FieldId(200 + offset + index as u32),
                        name: format!("rn{index}"),
                        function: WindowFunction::RowNumber,
                        frame: WindowFrame::default(),
                    }],
                },
            ));
            input = RelationId(id);
            for wrapper in 1..=2 {
                plan.relations.push(relation(
                    id + wrapper,
                    RelationKind::Sort {
                        input,
                        keys: vec![SortExpr {
                            expression: ExprId(1 + offset),
                            direction: SortDirection::Descending,
                            nulls: NullPlacement::First,
                        }],
                    },
                ));
                input = RelationId(id + wrapper);
            }
        }
        let RelationKind::Project {
            input: project_input,
            ..
        } = &mut plan.relations[1].kind
        else {
            unreachable!()
        };
        *project_input = if placed {
            RelationId(40 + offset)
        } else {
            input
        };
        let RelationKind::Filter {
            input: filter_input,
            ..
        } = &mut plan.relations[2].kind
        else {
            unreachable!()
        };
        if placed {
            *filter_input = input;
        }
        plan
    };
    for partitions in [&[true][..], &[true, true], &[false, true], &[true, false]] {
        let original = stacked(false, 0, partitions);
        if partitions.iter().all(|key| *key) {
            same(&original, &stacked(true, 1000, partitions));
        } else {
            let canonical = bound(&original, &trips());
            let graph = canonical.graph();
            let division = graph
                .expressions
                .iter()
                .find(|e| {
                    matches!(
                        e.kind,
                        BoundExprKind::Call {
                            operation: catalog::Operation::Divide,
                            ..
                        }
                    )
                })
                .unwrap();
            let EvaluationDomain::Rows { relation } = division.domain else {
                panic!("row division")
            };
            assert!(!graph.relations.iter().any(|r| r.id == relation && matches!(r.kind, BoundRelationKind::Filter { .. })),
                "retained Sort must not hide a non-partition Window demand");
        }
        restores(&original);
    }
}
