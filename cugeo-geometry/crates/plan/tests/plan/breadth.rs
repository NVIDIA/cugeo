// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! S2 bind breadth: ordered comparisons, value lists, exact literals and
//! SUM/MIN/MAX result types (plan decisions D4, D7-D9).
use crate::common;
use common::*;
use cugeo_geometry_plan::{catalog::Operation, *};

fn schema() -> SchemaSnapshot {
    SchemaSnapshot {
        version: "breadth-fixture:1".into(),
        inputs: vec![InputSchema {
            name: "trips".into(),
            fields: vec![
                field(0, "i4", ValueType::int32(true)),
                field(1, "i8", ValueType::int64(false)),
                field(2, "f8", ValueType::float64(true)),
                field(3, "fare", ValueType::decimal(15, 5, false)),
                field(
                    4,
                    "pickup",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                field(5, "name", ValueType::text(true)),
                field(
                    6,
                    "dropoff",
                    ValueType::timestamp(TimeUnit::Millisecond, false),
                ),
                field(
                    7,
                    "wait_ms",
                    ValueType::duration(TimeUnit::Millisecond, true),
                ),
                field(
                    8,
                    "wait_us",
                    ValueType::duration(TimeUnit::Microsecond, true),
                ),
            ],
            shape: Shape::Relation,
            row_domain: "trip-rows".into(),
            active_geometry: None,
            host: None,
        }],
        ..Default::default()
    }
}

fn literal(id: u32, value: Literal, value_type: ValueType) -> Expression {
    expression(id, ExprKind::Literal { value, value_type })
}

/// `SELECT <expression 0> FROM trips`, reading fields 0..=6 as 10..=16.
fn projected(mut expressions: Vec<Expression>) -> NormalizedPlan {
    expressions.sort_by_key(|e| e.id);
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &(0..9).map(|f| (f, f + 10)).collect::<Vec<_>>()),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![named(30, "value", 0)],
                },
            ),
        ],
        expressions,
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

fn root_call(plan: &CanonicalPlan) -> (Operation, String, ValueType) {
    let graph = plan.graph();
    let BoundRelationKind::Project { expressions, .. } = &graph.relations[1].kind else {
        panic!("projection")
    };
    let root = &graph.expressions[expressions[0].0 as usize];
    let BoundExprKind::Call {
        operation,
        overload,
        ..
    } = &root.kind
    else {
        panic!("call root")
    };
    (*operation, overload.clone(), root.value_type.clone())
}

fn compare(operation: &str, left: Expression, right: Expression) -> NormalizedPlan {
    projected(vec![left, right, call(0, operation, &[1, 2])])
}

#[test]
fn ordered_comparisons_cover_every_total_order_type() {
    let decimal = |id, unscaled: &str, precision, scale| {
        literal(
            id,
            Literal::Decimal(unscaled.into()),
            ValueType::decimal(precision, scale, false),
        )
    };
    for operation in [Operation::LessThan, Operation::LessEqual] {
        for (left, right, overload, nullable) in [
            (reference(1, 11), reference(2, 11), "int64", false),
            (
                reference(1, 12),
                literal(
                    2,
                    Literal::Float64(1.5f64.to_bits()),
                    ValueType::float64(false),
                ),
                "float64",
                true,
            ),
            // Exact numeric order across scales.
            (reference(1, 13), decimal(2, "1", 4, 4), "decimal", false),
            // Exact instants across units.
            (
                reference(1, 14),
                literal(
                    2,
                    Literal::Timestamp(788_918_400_000_000),
                    ValueType::timestamp(TimeUnit::Microsecond, false),
                ),
                "timestamp",
                false,
            ),
        ] {
            let plan = bound(&compare(operation.id(), left, right), &schema());
            assert_eq!(
                root_call(&plan),
                (operation, overload.into(), ValueType::boolean(nullable))
            );
        }
    }
    // Duration: the difference of two timestamps against an interval.
    let duration = projected(vec![
        reference(1, 16),
        reference(2, 14),
        call(3, "core:subtract_timestamp", &[1, 2]),
        literal(
            4,
            Literal::Duration(7_200_000_000),
            ValueType::duration(TimeUnit::Microsecond, false),
        ),
        call(0, "core:less_than", &[4, 3]),
    ]);
    assert_eq!(
        root_call(&bound(&duration, &schema())).1,
        "duration".to_string()
    );
    // No implicit coercion in the binder, and text has no admitted ordering.
    for (left, right) in [
        (reference(1, 11), reference(2, 12)),
        (reference(1, 15), reference(2, 15)),
        (reference(1, 10), reference(2, 10)),
    ] {
        assert_eq!(
            reject(&compare("core:less_equal", left, right), &schema()),
            DiagnosticCode::TypeMismatch
        );
    }
    let contract = catalog::operations()
        .into_iter()
        .find(|c| c.operation == Operation::LessEqual)
        .unwrap();
    assert!(contract.precision.contains("NaN"));
    // int8, float8, Decimal, Numeric with Decimal, date, timestamp, interval.
    assert_eq!(contract.signatures.len(), 7);
}

#[test]
fn value_lists_evaluate_the_left_operand_once() {
    let text = |id, value: &str| literal(id, Literal::Text(value.into()), ValueType::text(false));
    let plan = projected(vec![
        reference(1, 15),
        text(2, "a"),
        text(3, "b"),
        literal(4, Literal::Null, ValueType::text(true)),
        call(0, "core:in_list", &[1, 2, 3, 4]),
    ]);
    let plan = bound(&plan, &schema());
    assert_eq!(
        root_call(&plan),
        (
            Operation::InList,
            "text_binary".into(),
            ValueType::boolean(true)
        )
    );
    let fields = plan
        .graph()
        .expressions
        .iter()
        .filter(|e| matches!(e.kind, BoundExprKind::Field { .. }))
        .count();
    assert_eq!(fields, 1);
    // Every item shares the left operand's equality type.
    let mismatch = projected(vec![
        reference(1, 15),
        literal(2, Literal::Int32(1), ValueType::int32(false)),
        call(0, "core:in_list", &[1, 2]),
    ]);
    assert_eq!(reject(&mismatch, &schema()), DiagnosticCode::TypeMismatch);
    // One operand is not a value list.
    assert_eq!(
        reject(
            &projected(vec![reference(1, 15), call(0, "core:in_list", &[1])]),
            &schema()
        ),
        DiagnosticCode::TypeMismatch
    );
}

#[test]
fn exact_literals_are_validated() {
    let decimal = |unscaled: &str, precision| {
        projected(vec![literal(
            0,
            Literal::Decimal(unscaled.into()),
            ValueType::decimal(precision, 2, false),
        )])
    };
    bound(&decimal("-12345", 5), &schema());
    bound(&decimal("0", 2), &schema());
    for (unscaled, precision) in [("123456", 5), ("007", 5), ("-0", 5), ("+1", 5), ("1.5", 5)] {
        assert_eq!(
            reject(&decimal(unscaled, precision), &schema()),
            DiagnosticCode::TypeMismatch,
            "{unscaled}"
        );
    }
    for (value, value_type) in [
        (
            Literal::Timestamp(0),
            ValueType::duration(TimeUnit::Microsecond, false),
        ),
        (
            Literal::Duration(0),
            ValueType::timestamp(TimeUnit::Microsecond, false),
        ),
        (Literal::Decimal("1".into()), ValueType::float64(false)),
    ] {
        assert_eq!(
            reject(&projected(vec![literal(0, value, value_type)]), &schema()),
            DiagnosticCode::TypeMismatch
        );
    }
}

fn aggregated(aggregate: fn(ExprId) -> AggregateKind, field: u32) -> NormalizedPlan {
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &(0..9).map(|f| (f, f + 10)).collect::<Vec<_>>()),
            relation(
                1,
                RelationKind::Aggregate {
                    input: RelationId(0),
                    keys: vec![],
                    aggregates: vec![AggregateExpr {
                        output: FieldId(30),
                        name: "value".into(),
                        aggregate: aggregate(ExprId(0)),
                        distinct: false,
                        filter: None,
                        order: vec![],
                    }],
                },
            ),
        ],
        expressions: vec![reference(0, field)],
        root: Root::Relation {
            relation: RelationId(1),
        },
    }
}

fn aggregate_type(aggregate: fn(ExprId) -> AggregateKind, field: u32) -> ValueType {
    bound(&aggregated(aggregate, field), &schema())
        .graph()
        .result
        .fields[0]
        .value_type
        .clone()
}

#[test]
fn sum_min_and_max_take_postgresql_result_types() {
    let sum = |expression| AggregateKind::Sum { expression };
    let min = |expression| AggregateKind::Min { expression };
    let max = |expression| AggregateKind::Max { expression };
    // SUM: int4 -> int8, int8 -> numeric, numeric -> numeric (exact
    // Decimal128 at the input scale), float8 -> float8; NULL when empty.
    assert_eq!(aggregate_type(sum, 10), ValueType::int64(true));
    assert_eq!(aggregate_type(sum, 11), ValueType::decimal(38, 0, true));
    assert_eq!(aggregate_type(sum, 12), ValueType::float64(true));
    assert_eq!(aggregate_type(sum, 13), ValueType::decimal(38, 5, true));
    // Duration of any unit sums exactly in that unit (catalog `sum`).
    assert_eq!(
        aggregate_type(sum, 17),
        ValueType::duration(TimeUnit::Millisecond, true)
    );
    assert_eq!(
        aggregate_type(sum, 18),
        ValueType::duration(TimeUnit::Microsecond, true)
    );
    for field in [14, 15] {
        assert_eq!(
            reject(&aggregated(sum, field), &schema()),
            DiagnosticCode::InvalidAggregate
        );
    }
    // MIN/MAX keep the input type, including C-collation text.
    for aggregate in [min, max] {
        assert_eq!(aggregate_type(aggregate, 11), ValueType::int64(true));
        assert_eq!(
            aggregate_type(aggregate, 13),
            ValueType::decimal(15, 5, true)
        );
        assert_eq!(
            aggregate_type(aggregate, 14),
            ValueType::timestamp(TimeUnit::Millisecond, true)
        );
        assert_eq!(aggregate_type(aggregate, 15), ValueType::text(true));
    }
    let plan = bound(&aggregated(sum, 13), &schema());
    assert!(matches!(
        plan.graph().result.fields[0].value_type.data,
        DataType::Decimal { .. }
    ));
    let BoundRelationKind::Aggregate { aggregates, .. } = &plan.graph().relations[1].kind else {
        panic!("aggregate")
    };
    assert_eq!(aggregates[0].function, BoundAggregateFunction::Sum);
}
