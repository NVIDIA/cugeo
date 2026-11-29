// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use cugeo_geometry_plan::{
    arithmetic::DecimalConstructionError as DecimalError, catalog::Operation as Op,
};

fn lit(value: Scalar) -> ColumnExpr {
    ColumnExpr::literal(value).unwrap()
}
fn call(op: Op, args: &[ColumnExpr]) -> ColumnExpr {
    ColumnExpr::call(op, args).unwrap()
}
fn decimal(digits: &str, exponent: i64) -> Scalar {
    Scalar::Decimal {
        negative: false,
        digits: digits.into(),
        exponent,
    }
}

#[test]
fn scalar_types_scale_and_float_bits_are_preserved_without_native_access() {
    let source = source("unopened.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    for (value, expected) in [
        (Scalar::Boolean(true), ValueType::boolean(false)),
        (
            Scalar::Integer("2147483647".into()),
            ValueType::int32(false),
        ),
        (
            Scalar::Integer("2147483648".into()),
            ValueType::int64(false),
        ),
        (
            Scalar::Integer("9223372036854775808".into()),
            ValueType::decimal(19, 0, false),
        ),
        (decimal("0012340", -3), ValueType::decimal(5, 3, false)),
        (decimal("0", 999999), ValueType::decimal(1, 0, false)),
        (Scalar::Text("λ".into()), ValueType::text(false)),
    ] {
        let plan = bound(&read.select(&[lit(value)]).unwrap(), &assignments, &schema);
        assert_eq!(plan.graph().result.fields[0].value_type, expected);
    }
    for bits in [
        0,
        (-0.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
        0x7ff8000000000042,
    ] {
        let plan = bound(
            &read.select(&[lit(Scalar::Float64(bits))]).unwrap(),
            &assignments,
            &schema,
        );
        assert!(plan.graph().expressions.iter().any(|e| matches!(e.kind, BoundExprKind::Literal { value: Literal::Float64(actual), .. } if actual == bits)));
    }
}

#[test]
fn scalar_construction_preserves_typed_bounds_and_malformed_parts() {
    for (value, expected) in [
        (
            decimal("1", i64::MAX),
            DecimalError::PrecisionOrScaleOutOfBounds,
        ),
        (
            decimal("1", i64::MIN),
            DecimalError::PrecisionOrScaleOutOfBounds,
        ),
        (decimal("1", -39), DecimalError::PrecisionOrScaleOutOfBounds),
        (decimal("1.2", 0), DecimalError::MalformedParts),
        (decimal("", 0), DecimalError::MalformedParts),
        (
            Scalar::Integer("100000000000000000000000000000000000000".into()),
            DecimalError::PrecisionOrScaleOutOfBounds,
        ),
    ] {
        let error = ColumnExpr::literal(value).unwrap_err();
        assert_eq!(error, DataFrameError::Decimal(expected));
        assert_eq!(
            error.common_cause(),
            Some(cugeo_geometry_execution::failure::Cause::Decimal(expected))
        );
    }
    assert_eq!(
        ColumnExpr::literal(Scalar::NonFiniteDecimal).unwrap_err(),
        DataFrameError::UnsupportedScalar
    );
    #[cfg(feature = "cudf-request")]
    {
        let failure = cugeo_geometry_execution::file_query::FileQueryError::dataframe(
            DataFrameError::UnsupportedScalar,
        );
        assert_eq!(
            failure.refusal_class(),
            Some(cugeo_geometry_execution::failure::RefusalClass::MissingCapability)
        );
        assert!(failure.cause().is_none());
        assert!(failure.sqlstate().is_none());
    }
}

#[test]
fn exact_comparisons_use_shared_recipes_in_both_directions() {
    let source = source("unopened.parquet");
    let (mut schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    for (value, sql) in [
        ("9007199254740993", "9007199254740993::numeric"),
        ("9223372036854775807", "9223372036854775807::numeric"),
        ("9223372036854775808", "9223372036854775808::numeric"),
    ] {
        for floating in [false, true] {
            schema.inputs[0].fields[0].value_type = if floating {
                ValueType::float64(true)
            } else {
                ValueType::int64(true)
            };
            for reverse in [false, true] {
                let mut args = [read.column("a").unwrap(), lit(decimal(value, 0))];
                if reverse {
                    args.swap(0, 1);
                }
                let filtered = read.filter(&call(Op::LessEqual, &args)).unwrap();
                let root = filtered
                    .select(&[filtered.column("a").unwrap(), filtered.column("b").unwrap()])
                    .unwrap();
                let query = if reverse {
                    format!("SELECT * FROM neutral_42 WHERE {sql} <= a")
                } else {
                    format!("SELECT * FROM neutral_42 WHERE a <= {sql}")
                };
                assert!(bound(&root, &assignments, &schema)
                    .semantically_equivalent(&sql_plan(&query, &schema)));
            }
        }
    }
}

#[test]
fn contextual_null_boolean_calls_and_filter_type_errors_reach_the_binder() {
    let source = source("unopened.parquet");
    let (mut schema, assignments) = fixture(&source);
    schema.inputs[0].fields[0].value_type = ValueType::boolean(true);
    let read = source.read().unwrap();
    let a = read.column("a").unwrap();
    for (condition, sql) in [
        (lit(Scalar::Null), "NULL::boolean"),
        (lit(Scalar::Boolean(false)), "false"),
        (
            call(Op::Equal, &[a.clone(), lit(Scalar::Null)]),
            "a = NULL::boolean",
        ),
        (call(Op::IsNull, &[a.clone()]), "a IS NULL"),
        (
            call(Op::And, &[a.clone(), call(Op::Not, &[lit(Scalar::Null)])]),
            "a AND NOT NULL::boolean",
        ),
        (call(Op::Or, &[lit(Scalar::Boolean(true)), a]), "true OR a"),
    ] {
        let filtered = read.filter(&condition).unwrap();
        let root = filtered
            .select(&[filtered.column("a").unwrap(), filtered.column("b").unwrap()])
            .unwrap();
        assert!(
            bound(&root, &assignments, &schema).semantically_equivalent(&sql_plan(
                &format!("SELECT * FROM neutral_42 WHERE {sql}"),
                &schema
            ))
        );
    }
    let root = read.filter(&lit(Scalar::Integer("1".into()))).unwrap();
    let env = SemanticEnvironment::default();
    let compiled = cugeo_geometry_execution::dataframe::compile(
        &root,
        &assignments,
        &schema,
        &env,
        &CompilerLimits::default(),
    )
    .unwrap();
    assert!(
        matches!(compiled.outcome, BindingOutcome::Invalid { diagnostics } if diagnostics[0].code == DiagnosticCode::TypeMismatch)
    );
    for (name, other, code) in [
        (
            "a",
            Scalar::Boolean(true),
            cugeo_geometry_plan::arithmetic::OperandCoercionCode::Unsupported,
        ),
        (
            "b",
            Scalar::Integer("1".into()),
            cugeo_geometry_plan::arithmetic::OperandCoercionCode::TypeMismatch,
        ),
    ] {
        let root = read
            .filter(&call(
                Op::LessThan,
                &[read.column(name).unwrap(), lit(other)],
            ))
            .unwrap();
        assert!(
            matches!(error(&root, &assignments, &schema), DataFrameError::Coercion(e) if e.code == code)
        );
    }
}

#[test]
fn nested_dependencies_filters_and_computed_lineage_preserve_saved_scope() {
    let source = source("unopened.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let saved = read.column("a").unwrap();
    let predicate = call(
        Op::Equal,
        &[saved.clone(), lit(Scalar::Integer("7".into()))],
    );
    let filtered = read.filter(&predicate).unwrap();
    let selected = filtered.select(&[saved.clone(), saved.clone()]).unwrap();
    assert_eq!(
        bound(&selected, &assignments, &schema)
            .graph()
            .result
            .fields
            .len(),
        2
    );
    let computed = read.select(&[predicate.alias("a").unwrap()]).unwrap();
    assert!(matches!(
        error(&computed.select(&[saved]).unwrap(), &assignments, &schema),
        DataFrameError::DroppedReference { .. }
    ));
    let sibling = source.read().unwrap();
    let bad = read
        .filter(&call(
            Op::And,
            &[
                predicate.clone(),
                call(
                    Op::Equal,
                    &[sibling.column("a").unwrap(), read.column("a").unwrap()],
                ),
            ],
        ))
        .unwrap();
    assert!(matches!(
        reachable_sources(&bad),
        Err(DataFrameError::SiblingReference { .. })
    ));
    let mut deep = predicate;
    while let Ok(next) = ColumnExpr::call(Op::Not, std::slice::from_ref(&deep)) {
        deep = next;
    }
    assert!(ColumnExpr::call(Op::Not, &[deep]).is_err());
    drop(read);
    drop(filtered);
    assert_eq!(
        bound(&selected, &assignments, &schema)
            .graph()
            .result
            .fields
            .len(),
        2
    );
}

#[test]
fn scalar_payload_limits_and_filter_geometry_forwarding_leave_inputs_reusable() {
    let source = source("unopened.parquet");
    let (mut schema, assignments) = fixture(&source);
    schema.inputs[0].fields[1].value_type = ValueType::geometry([Family::Polygon], true);
    let read = source.read().unwrap().set_geometry("b").unwrap();
    let saved = read.geometry().unwrap();
    let filtered = read.filter(&lit(Scalar::Boolean(true))).unwrap();
    let selected = filtered
        .select(&[saved.clone(), filtered.geometry().unwrap()])
        .unwrap();
    let plan = bound(&selected, &assignments, &schema);
    assert_eq!(
        plan.graph().result.fields[0].value_type,
        schema.inputs[0].fields[1].value_type
    );
    assert_eq!(
        plan.graph().result.fields[0].value_type,
        plan.graph().result.fields[1].value_type
    );
    let limit = CompilerLimits::default().payload_bytes;
    assert_eq!(
        ColumnExpr::literal(Scalar::Text("x".repeat(limit + 1))).unwrap_err(),
        DataFrameError::LimitExceeded("payload")
    );
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits {
        nodes: 2,
        ..Default::default()
    };
    assert_eq!(
        cugeo_geometry_execution::dataframe::compile(
            &filtered,
            &assignments,
            &schema,
            &env,
            &limits
        )
        .unwrap_err(),
        DataFrameError::LimitExceeded("nodes")
    );
    assert_eq!(
        bound(&read.select(&[saved]).unwrap(), &assignments, &schema)
            .graph()
            .result
            .fields[0]
            .value_type,
        schema.inputs[0].fields[1].value_type
    );
}

#[test]
fn wide_nested_and_reused_calls_keep_contextual_nulls_and_result_types() {
    let source = source("unopened.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let converted = call(Op::ToFloat64, &[read.column("a").unwrap()]);
    let nullable = call(Op::NullIf, &[converted.clone(), lit(Scalar::Float64(0))]);
    let shared = call(
        Op::Divide,
        &[lit(Scalar::Float64(1.0f64.to_bits())), nullable],
    );
    let mut columns = vec![];
    let mut expected = vec![];
    for i in 0..128 {
        for (column, value_type) in [
            (
                call(
                    Op::LessEqual,
                    &[shared.clone(), lit(Scalar::Float64((i as f64).to_bits()))],
                ),
                ValueType::boolean(true),
            ),
            (
                call(Op::IsNull, &[shared.clone()]),
                ValueType::boolean(false),
            ),
            (
                call(Op::Equal, &[lit(Scalar::Null), converted.clone()]),
                ValueType::boolean(true),
            ),
        ] {
            let name = format!("value_{}", columns.len());
            columns.push(column.alias(&name).unwrap());
            expected.push((name, value_type));
        }
    }
    let root = read.select(&columns).unwrap();
    let plan = bound(&root, &assignments, &schema);
    assert_eq!(
        plan.graph()
            .result
            .fields
            .iter()
            .map(|f| (f.name.clone(), f.value_type.clone()))
            .collect::<Vec<_>>(),
        expected
    );
    for limits in [
        CompilerLimits {
            nodes: 32,
            ..Default::default()
        },
        CompilerLimits {
            fields: 32,
            ..Default::default()
        },
        CompilerLimits {
            payload_bytes: 32,
            ..Default::default()
        },
        CompilerLimits {
            depth: 3,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            cugeo_geometry_execution::dataframe::compile(
                &root,
                &assignments,
                &schema,
                &SemanticEnvironment::default(),
                &limits
            ),
            Err(DataFrameError::LimitExceeded(_))
                | Err(DataFrameError::Engine(EngineError::LimitExceeded(_)))
        ));
    }
    assert_eq!(
        bound(&root, &assignments, &schema)
            .graph()
            .result
            .fields
            .iter()
            .map(|f| (f.name.clone(), f.value_type.clone()))
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn nested_geometry_metadata_and_semantic_refusals_remain_canonical() {
    let source = source("unopened.parquet");
    let (mut schema, assignments) = fixture(&source);
    schema.inputs[0].fields[0].value_type = ValueType::geometry([Family::Polygon], true);
    let read = source.read().unwrap();
    let geometry = call(Op::Centroid, &[read.column("a").unwrap()]);
    let area = call(Op::Area, &[geometry.clone()]);
    let root = read
        .select(&[
            geometry.alias("center").unwrap(),
            call(Op::Equal, &[area, lit(Scalar::Null)])
                .alias("unknown")
                .unwrap(),
        ])
        .unwrap();
    let plan = bound(&root, &assignments, &schema);
    let DataType::Geometry(mut expected) = schema.inputs[0].fields[0].value_type.data.clone()
    else {
        unreachable!()
    };
    expected.families = [Family::Point].into();
    expected.axes = [Axes::XY].into();
    expected.may_be_empty = true;
    assert_eq!(
        plan.graph().result.fields[0].value_type,
        ValueType {
            data: DataType::Geometry(expected),
            nullable: true
        }
    );
    assert_eq!(
        plan.graph().result.fields[1].value_type,
        ValueType::boolean(true)
    );
    let DataType::Geometry(geometry) = &mut schema.inputs[0].fields[0].value_type.data else {
        unreachable!()
    };
    geometry.properties.retain(|p| p.id != "spatial:units");
    let env = SemanticEnvironment::default();
    let compiled = cugeo_geometry_execution::dataframe::compile(
        &root,
        &assignments,
        &schema,
        &env,
        &CompilerLimits::default(),
    )
    .unwrap();
    let BindingOutcome::NeedsBindings {
        missing,
        diagnostics,
    } = compiled.outcome
    else {
        panic!("missing interpretation declaration")
    };
    assert!(!missing.is_empty());
    assert_eq!(diagnostics[0].code, DiagnosticCode::MissingDeclaration);
    assert_eq!(missing[0].name, diagnostics[0].subject.to_string());
    assert_eq!(missing[0].constraint, diagnostics[0].detail);
    assert_eq!(missing[0].source, diagnostics[0].source);
}

#[test]
fn final_binding_keeps_constant_error_demand_and_compilation_retry_isolation() {
    let source = source("unopened.parquet");
    let (schema, assignments) = fixture(&source);
    let read = source.read().unwrap();
    let division = call(
        Op::Divide,
        &[
            lit(Scalar::Float64(1.0f64.to_bits())),
            lit(Scalar::Float64(0)),
        ],
    );
    let env = SemanticEnvironment::default();
    for demanded in [false, true, false] {
        let root = read
            .select(&[call(
                Op::CaseWhen,
                &[
                    lit(Scalar::Boolean(demanded)),
                    division.clone(),
                    lit(Scalar::Float64(3.0f64.to_bits())),
                ],
            )])
            .unwrap();
        let compiled = cugeo_geometry_execution::dataframe::compile(
            &root,
            &assignments,
            &schema,
            &env,
            &CompilerLimits::default(),
        )
        .unwrap();
        let BindingOutcome::Bound { plan, .. } = compiled.outcome else {
            panic!("arithmetic body errors are deferred")
        };
        assert_eq!(
            plan.graph().result.fields[0].value_type,
            ValueType::float64(false)
        );
    }
}
