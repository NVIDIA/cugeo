// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::common;
use common::*;
use cugeo_geometry_plan::*;

fn trips() -> SchemaSnapshot {
    let mut schema = SchemaSnapshot {
        version: "constant-casts-fixture:1".into(),
        inputs: vec![InputSchema {
            name: "trips".into(),
            fields: vec![
                field(0, "pickup", ValueType::geometry([Family::Point], false)),
                field(1, "key", ValueType::int64(false)),
                field(2, "fare", ValueType::decimal(15, 5, false)),
                field(3, "passengers", ValueType::int32(true)),
            ],
            shape: Shape::Relation,
            row_domain: "trip-rows".into(),
            active_geometry: Some(FieldId(0)),
            host: None,
        }],
        ..Default::default()
    };
    schema
        .parameters
        .insert("radius".into(), ValueType::int32(false));
    schema
}

fn literal(id: u32, value: Literal, value_type: ValueType) -> Expression {
    expression(id, ExprKind::Literal { value, value_type })
}
fn float(id: u32, value: f64) -> Expression {
    float_bits(id, value.to_bits())
}
fn float_bits(id: u32, bits: u64) -> Expression {
    literal(id, Literal::Float64(bits), ValueType::float64(false))
}
fn int32(id: u32, value: i32) -> Expression {
    literal(id, Literal::Int32(value), ValueType::int32(false))
}
fn int64(id: u32, value: i64) -> Expression {
    literal(id, Literal::Int64(value), ValueType::int64(false))
}
fn to_float64(id: u32, argument: u32) -> Expression {
    call(id, "core:to_float64", &[argument])
}

/// `SELECT count(*) FROM trips WHERE ST_DWithin(pickup, 'POINT (1 2)',
/// <radius>)`: expression 3 is the radius; `extra` supplies ids 4 and up.
fn dwithin(radius: Expression, extra: Vec<Expression>) -> NormalizedPlan {
    let mut expressions = vec![
        reference(1, 10),
        literal(
            2,
            Literal::GeometryWkt {
                text: "POINT (1 2)".into(),
            },
            geometry_wkt_literal_type("POINT (1 2)").unwrap(),
        ),
        radius,
        call(0, "spatial:dwithin", &[1, 2, 3]),
    ];
    expressions.extend(extra);
    expressions.sort_by_key(|e| e.id);
    NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            read(0, "trips", &[(0, 10), (1, 11), (2, 12), (3, 13)]),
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

/// A radius cast over the literals in `extra` (expression 3 is the cast).
fn cast_radius(extra: Vec<Expression>) -> NormalizedPlan {
    dwithin(to_float64(3, 4), extra)
}

/// The bound DWithin radius occurrence: its literal and type, or `None` when
/// it is not a literal.
fn radius(plan: &NormalizedPlan) -> Option<(Literal, ValueType)> {
    let canonical = bound(plan, &trips());
    let graph = canonical.graph();
    let argument = graph
        .expressions
        .iter()
        .find_map(|e| match &e.kind {
            BoundExprKind::Call {
                operation: catalog::Operation::DWithin,
                arguments,
                ..
            } => Some(arguments[2]),
            _ => None,
        })
        .expect("DWithin call");
    let occurrence = &graph.expressions[argument.0 as usize];
    match &occurrence.kind {
        BoundExprKind::Literal { value } => Some((value.clone(), occurrence.value_type.clone())),
        _ => None,
    }
}

fn radius_bits(plan: &NormalizedPlan) -> u64 {
    match radius(plan) {
        Some((Literal::Float64(bits), value_type)) => {
            assert_eq!(value_type, ValueType::float64(false));
            bits
        }
        other => panic!("radius did not fold to a Float64 literal: {other:?}"),
    }
}

fn operations(plan: &NormalizedPlan, schema: &SchemaSnapshot) -> Vec<catalog::Operation> {
    bound(plan, schema)
        .graph()
        .expressions
        .iter()
        .filter_map(|e| match &e.kind {
            BoundExprKind::Call { operation, .. } => Some(*operation),
            _ => None,
        })
        .collect()
}

/// Folding is a rewrite, not a new meaning: the cast binds exactly like the
/// literal written directly, with the same fingerprint, and a restored wire
/// plan replays the fold.
fn same(left: &NormalizedPlan, right: &NormalizedPlan) {
    let (left, right) = (bound(left, &trips()), bound(right, &trips()));
    assert!(
        left.semantically_equivalent(&right),
        "{}\n  is not bound like\n{}",
        left.explain(),
        right.explain()
    );
    assert_eq!(left.plan_fingerprint(), right.plan_fingerprint());
    match restore(
        &left.to_wire(),
        &trips(),
        &SemanticEnvironment::default(),
        &CompilerLimits::default(),
    ) {
        BindingOutcome::Bound { plan: restored, .. } => {
            assert_eq!(restored.graph(), left.graph());
        }
        outcome => panic!("restore failed: {outcome:#?}"),
    }
}

#[test]
fn integer_casts_fold_to_exact_float8_bits() {
    for (value, expected) in [
        (0, 0.0f64),
        (1, 1.0),
        (-1, -1.0),
        (i32::MAX, 2_147_483_647.0),
        (i32::MIN, -2_147_483_648.0),
    ] {
        let plan = cast_radius(vec![int32(4, value)]);
        assert_eq!(radius_bits(&plan), expected.to_bits(), "{value}::float8");
        same(&plan, &dwithin(float(3, expected), vec![]));
    }
    // int4 zero is +0, never -0.
    assert_eq!(
        radius_bits(&cast_radius(vec![int32(4, 0)])),
        0.0f64.to_bits()
    );
}

#[test]
fn bigint_casts_round_to_nearest_even_like_postgresql() {
    // PostgreSQL i8tod: `(float8) int64`, round to nearest, ties to even.
    let two53: i64 = 1 << 53;
    for (value, expected) in [
        (two53, 9_007_199_254_740_992.0f64),
        // 2^53 + 1 is a tie between 2^53 and 2^53 + 2: even mantissa wins.
        (two53 + 1, 9_007_199_254_740_992.0),
        (two53 + 2, 9_007_199_254_740_994.0),
        // 2^53 + 3 ties between + 2 and + 4: + 4 has the even mantissa.
        (two53 + 3, 9_007_199_254_740_996.0),
        (-(two53 + 1), -9_007_199_254_740_992.0),
        (-(two53 + 3), -9_007_199_254_740_996.0),
        (i64::MAX, 9_223_372_036_854_775_808.0),
        (i64::MIN, -9_223_372_036_854_775_808.0),
        (-1, -1.0),
    ] {
        let plan = cast_radius(vec![int64(4, value)]);
        assert_eq!(
            radius_bits(&plan),
            expected.to_bits(),
            "{value}::bigint::float8"
        );
        same(&plan, &dwithin(float(3, expected), vec![]));
    }
}

#[test]
fn float8_identity_casts_keep_nan_infinity_and_signed_zero_bits() {
    for bits in [
        f64::NAN.to_bits(),
        // A NaN with a nondefault payload and the sign bit set.
        0xfff8_0000_0000_0001,
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        (-0.0f64).to_bits(),
        f64::MIN_POSITIVE.to_bits(),
        1, // the smallest subnormal
        0.0045f64.to_bits(),
    ] {
        let plan = cast_radius(vec![float_bits(4, bits)]);
        assert_eq!(radius_bits(&plan), bits, "{bits:#x}::float8");
        same(&plan, &dwithin(float_bits(3, bits), vec![]));
    }
}

#[test]
fn decimal_casts_round_like_numeric_float8() {
    // Decimal(15,5) 0.00450 -> float8 is the correctly rounded 0.0045.
    let plan = cast_radius(vec![literal(
        4,
        Literal::Decimal("450".into()),
        ValueType::decimal(15, 5, false),
    )]);
    assert_eq!(radius_bits(&plan), 0.0045f64.to_bits());
    let negative = cast_radius(vec![literal(
        4,
        Literal::Decimal("-9999999999999".into()),
        ValueType::decimal(15, 5, false),
    )]);
    assert_eq!(radius_bits(&negative), (-99_999_999.999_99f64).to_bits());
}

#[test]
fn nested_casts_fold_through_every_level() {
    // (7::bigint)::float8
    let widened = cast_radius(vec![call(4, "core:to_int64", &[5]), int32(5, 7)]);
    assert_eq!(radius_bits(&widened), 7.0f64.to_bits());
    same(&widened, &dwithin(float(3, 7.0), vec![]));
    // ((-3)::float8)::float8
    let twice = cast_radius(vec![to_float64(4, 5), int32(5, -3)]);
    assert_eq!(radius_bits(&twice), (-3.0f64).to_bits());
    // ((2^53 + 1)::bigint::float8)::float8 rounds once.
    let rounded = cast_radius(vec![to_float64(4, 5), int64(5, (1 << 53) + 1)]);
    assert_eq!(radius_bits(&rounded), 9_007_199_254_740_992.0f64.to_bits());
    // No conversion call survives a nested fold.
    for plan in [&widened, &twice, &rounded] {
        let operations = operations(plan, &trips());
        assert!(!operations.contains(&catalog::Operation::ToFloat64));
        assert!(!operations.contains(&catalog::Operation::ToInt64));
    }
}

#[test]
fn null_casts_fold_to_a_typed_null_float8() {
    let typed_null = Some((Literal::Null, ValueType::float64(true)));
    // NULL::int4::float8, NULL::int8::float8, NULL::float8::float8 and a
    // nested NULL::int4::int8::float8 all reach the plan as NULL float8.
    for source in [
        ValueType::int32(true),
        ValueType::int64(true),
        ValueType::float64(true),
    ] {
        let plan = cast_radius(vec![literal(4, Literal::Null, source.clone())]);
        assert_eq!(radius(&plan), typed_null, "NULL::{source:?}::float8");
        same(
            &plan,
            &dwithin(literal(3, Literal::Null, ValueType::float64(true)), vec![]),
        );
    }
    let nested = cast_radius(vec![
        call(4, "core:to_int64", &[5]),
        literal(5, Literal::Null, ValueType::int32(true)),
    ]);
    assert_eq!(radius(&nested), typed_null);
    // A bare typed NULL radius already reaches the plan typed.
    assert_eq!(
        radius(&dwithin(
            literal(3, Literal::Null, ValueType::float64(true)),
            vec![]
        )),
        typed_null
    );
}

#[test]
fn casts_over_rows_parameters_and_non_float8_casts_are_left_alone() {
    // A row value is not a constant: `passengers::float8` stays a call.
    let per_row = cast_radius(vec![reference(4, 13)]);
    assert_eq!(radius(&per_row), None);
    assert!(operations(&per_row, &trips()).contains(&catalog::Operation::ToFloat64));
    // A parameter is bound per execution, not a literal.
    let parameter = cast_radius(vec![expression(
        4,
        ExprKind::Parameter {
            name: "radius".into(),
        },
    )]);
    assert_eq!(radius(&parameter), None);
    // int4 -> int8 outside a float8 conversion is not a float8 cast: the
    // `key = 5::bigint` widening keeps its catalog call.
    let mut widening = dwithin(float(3, 1.0), vec![]);
    widening.expressions.extend([
        reference(40, 11),
        call(41, "core:to_int64", &[42]),
        int32(42, 5),
        call(43, "core:equal", &[40, 41]),
        call(44, "core:and", &[0, 43]),
    ]);
    widening.relations[1].kind = RelationKind::Filter {
        input: RelationId(0),
        condition: ExprId(44),
    };
    assert!(operations(&widening, &trips()).contains(&catalog::Operation::ToInt64));
    // A geometry decode is a conversion too, and is never folded.
    let mut decode = dwithin(float(3, 1.0), vec![]);
    decode.expressions.retain(|e| e.id != ExprId(2));
    decode.expressions.extend([
        call(2, "spatial:geom_from_text", &[50]),
        literal(
            50,
            Literal::Text("LINESTRING (0 0, 1 1)".into()),
            ValueType::text(false),
        ),
    ]);
    assert_eq!(
        common::reject(&decode, &trips()),
        DiagnosticCode::TypeMismatch,
        "non-numeric conversions keep their own contracts"
    );
}

/// Casts fold wherever they appear, not only in radii, and each fold keeps
/// the meaning of the query: a projected constant, an equality comparand,
/// and a constructor ordinate bind like their written literals.
#[test]
fn casts_fold_outside_radii_without_changing_meaning() {
    let project = |value: Expression, extra: Vec<Expression>| {
        let mut expressions = vec![reference(0, 11), value];
        expressions.extend(extra);
        expressions.sort_by_key(|e| e.id);
        NormalizedPlan {
            schema_digest: cugeo_geometry_plan::plan_schema_digest(),
            relations: vec![
                read(0, "trips", &[(0, 10), (1, 11), (2, 12), (3, 13)]),
                relation(
                    1,
                    RelationKind::Project {
                        input: RelationId(0),
                        expressions: vec![named(20, "key", 0), named(21, "one", 1)],
                    },
                ),
            ],
            expressions,
            root: Root::Relation {
                relation: RelationId(1),
            },
        }
    };
    // SELECT key, 1::float8 AS one
    same(
        &project(to_float64(1, 2), vec![int32(2, 1)]),
        &project(float(1, 1.0), vec![]),
    );
    // SELECT key, NULL::int8::float8 AS one: a nullable Float64 column.
    let null = project(
        to_float64(1, 2),
        vec![literal(2, Literal::Null, ValueType::int64(true))],
    );
    same(
        &null,
        &project(literal(1, Literal::Null, ValueType::float64(true)), vec![]),
    );
    let result = bound(&null, &trips());
    let root = result
        .graph()
        .relations
        .iter()
        .find(|r| r.id == RelationId(1))
        .unwrap();
    assert_eq!(root.fields[1].field.value_type, ValueType::float64(true));

    // WHERE fare::float8 = 2::float8: the row cast stays, the constant folds.
    let equality = |comparand: Expression, extra: Vec<Expression>| {
        let mut plan = dwithin(float(3, 1.0), vec![]);
        plan.expressions.extend([
            reference(40, 12),
            to_float64(41, 40),
            comparand,
            call(43, "core:equal", &[41, 42]),
            call(44, "core:and", &[0, 43]),
        ]);
        plan.expressions.extend(extra);
        plan.relations[1].kind = RelationKind::Filter {
            input: RelationId(0),
            condition: ExprId(44),
        };
        plan
    };
    let folded = equality(to_float64(42, 45), vec![int32(45, 2)]);
    same(&folded, &equality(float(42, 2.0), vec![]));
    let remaining = operations(&folded, &trips());
    assert_eq!(
        remaining
            .iter()
            .filter(|op| **op == catalog::Operation::ToFloat64)
            .count(),
        1,
        "only the per-row cast remains"
    );

    // ST_MakePoint(1::float8, (-2)::float8) folds to the same point literal.
    let point = |x: Expression, y: Expression, extra: Vec<Expression>| {
        let mut plan = dwithin(float(3, 1.0), vec![]);
        plan.expressions.retain(|e| e.id != ExprId(2));
        plan.expressions
            .extend([call(2, "spatial:make_point", &[60, 61]), x, y]);
        plan.expressions.extend(extra);
        plan
    };
    same(
        &point(
            to_float64(60, 62),
            to_float64(61, 63),
            vec![int32(62, 1), int32(63, -2)],
        ),
        &point(float(60, 1.0), float(61, -2.0), vec![]),
    );
}

/// `COUNT(1::float8)` counts rows once the cast is a non-null literal.
#[test]
fn counted_constant_casts_count_rows() {
    let counted = |argument: Option<u32>, extra: Vec<Expression>| {
        let mut plan = dwithin(float(3, 1.0), extra);
        plan.relations[2].kind = RelationKind::Aggregate {
            input: RelationId(1),
            keys: vec![],
            aggregates: vec![count(30, argument)],
        };
        plan
    };
    same(
        &counted(Some(70), vec![to_float64(70, 71), int32(71, 1)]),
        &counted(None, vec![]),
    );
    // COUNT(NULL::int4::float8) counts nothing and is not rewritten to rows.
    let null = counted(
        Some(70),
        vec![
            to_float64(70, 71),
            literal(71, Literal::Null, ValueType::int32(true)),
        ],
    );
    assert!(
        !bound(&null, &trips()).semantically_equivalent(&bound(&counted(None, vec![]), &trips()))
    );
}
