// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{arithmetic::*, catalog::Operation, *};

#[test]
fn finite_parts_preserve_coefficient_scale_and_checked_bounds() {
    for (negative, digits, exponent, coefficient, precision, scale) in [
        (false, "00012340", -3, "12340", 5, 3),
        (true, "000", -38, "0", 38, 38),
        (true, "123", 2, "-12300", 5, 0),
        (false, "1", -38, "1", 38, 38),
        (
            false,
            "1",
            37,
            "10000000000000000000000000000000000000",
            38,
            0,
        ),
        (true, "0", i64::MAX, "0", 1, 0),
    ] {
        assert_eq!(
            decimal_from_parts(negative, digits, exponent).unwrap(),
            ExactDecimal {
                unscaled: coefficient.into(),
                precision,
                scale,
            }
        );
    }
    for digits in ["", "-1", "+1", "1.0", "1e2", "NaN", "١"] {
        assert_eq!(
            decimal_from_parts(false, digits, 0),
            Err(DecimalConstructionError::MalformedParts)
        );
    }
    for (digits, exponent) in [
        ("1", i64::MAX),
        ("1", i64::MIN),
        ("1", -39),
        ("1", 38),
        ("999999999999999999999999999999999999999", 0),
    ] {
        assert_eq!(
            decimal_from_parts(false, digits, exponent),
            Err(DecimalConstructionError::PrecisionOrScaleOutOfBounds)
        );
    }
    // Independent integer arithmetic model across zero, signs and retained fractional zeros.
    for coefficient in [-1000i128, -1, 0, 1, 1200] {
        for exponent in -4..=4 {
            let decimal =
                decimal_from_parts(coefficient < 0, &coefficient.abs().to_string(), exponent)
                    .unwrap();
            let actual = decimal.unscaled.parse::<i128>().unwrap();
            let denominator = 10i128.pow(u32::from(decimal.scale));
            let expected_coefficient = if exponent >= 0 {
                coefficient * 10i128.pow(exponent as u32)
            } else {
                coefficient
            };
            assert_eq!(
                (actual, denominator),
                (expected_coefficient, 10i128.pow((-exponent).max(0) as u32))
            );
        }
    }
}

#[test]
fn reifier_preserves_declared_width_and_canonical_pairs() {
    for value in [i64::MIN, i64::MAX] {
        let decimal =
            decimal_from_parts(value < 0, value.to_string().trim_start_matches('-'), 0).unwrap();
        let recipe = reify_exact_decimal(&decimal).unwrap();
        assert_eq!(
            recipe,
            OperandRecipe::Call {
                operation: Operation::ToDecimal,
                argument: Some(TypedLiteral {
                    value: Literal::Int64(value),
                    value_type: ValueType::int64(false)
                }),
                result_type: ValueType::decimal(19, 0, false),
                exact: Some(TypedLiteral {
                    value: Literal::Decimal(value.to_string()),
                    value_type: ValueType::decimal(19, 0, false)
                }),
            }
        );
        let wide = ExactDecimal {
            precision: 38,
            ..decimal
        };
        assert_eq!(
            reify_exact_decimal(&wide),
            Ok(OperandRecipe::Replace(TypedLiteral {
                value: Literal::Decimal(value.to_string()),
                value_type: ValueType::decimal(38, 0, false),
            }))
        );
    }
    for coefficient in ["01", "-0", "+1", "", "12.0"] {
        assert_eq!(
            reify_exact_decimal(&ExactDecimal {
                unscaled: coefficient.into(),
                precision: 19,
                scale: 0
            }),
            Err(DecimalConstructionError::MalformedParts)
        );
    }
    assert_eq!(
        reify_exact_decimal(&ExactDecimal {
            unscaled: "1".into(),
            precision: 39,
            scale: 0
        }),
        Err(DecimalConstructionError::PrecisionOrScaleOutOfBounds)
    );
    for (coefficient, precision, scale) in [("123", 2, 0), ("0", 0, 0), ("0", 2, 3)] {
        assert_eq!(
            reify_exact_decimal(&ExactDecimal {
                unscaled: coefficient.into(),
                precision,
                scale,
            }),
            Err(DecimalConstructionError::PrecisionOrScaleOutOfBounds)
        );
    }
}

fn recipes(
    types: &[ValueType],
    mode: CoercionMode,
) -> Result<Vec<OperandRecipe>, OperandCoercionError> {
    operand_coercions(
        &types
            .iter()
            .map(|value_type| TypedOperand {
                value_type,
                literal: None,
            })
            .collect::<Vec<_>>(),
        mode,
    )
}

#[test]
fn modes_separate_common_type_and_comparison_admission() {
    use CoercionMode::*;
    for mode in [CommonType, Equality, Ordering] {
        assert_eq!(
            recipes(&[], mode).unwrap_err().code,
            OperandCoercionCode::ContractViolation
        );
    }
    assert!(recipes(&[ValueType::int32(false)], CommonType).is_ok());
    for mode in [Equality, Ordering] {
        assert_eq!(
            recipes(&[ValueType::int32(false)], mode)
                .unwrap_err()
                .reason,
            OperandCoercionReason::Arity
        );
    }
    let three = vec![ValueType::int32(false); 3];
    assert_eq!(
        recipes(&three, Ordering).unwrap_err().reason,
        OperandCoercionReason::Arity
    );
    assert!(recipes(&three, Equality).is_ok());
    let i4 = [ValueType::int32(false), ValueType::int32(true)];
    assert_eq!(
        recipes(&i4, Equality).unwrap(),
        vec![OperandRecipe::Identity; 2]
    );
    assert!(recipes(&i4, Ordering).unwrap().iter().all(|r| matches!(
        r,
        OperandRecipe::Call {
            operation: Operation::ToInt64,
            ..
        }
    )));
    for ty in [
        ValueType::binary(false),
        ValueType {
            data: DataType::Opaque {
                namespace: "pg_catalog".into(),
                name: "uuid".into(),
                version: 1,
            },
            nullable: false,
        },
    ] {
        let types = [ty.clone(), ty.clone()];
        assert_eq!(
            recipes(&types, CommonType).unwrap(),
            vec![OperandRecipe::Identity; 2]
        );
        assert_eq!(
            recipes(&types, Equality).unwrap_err().code,
            OperandCoercionCode::Unsupported
        );
        assert_eq!(
            recipes(&types, Ordering).unwrap_err().code,
            if matches!(ty.data, DataType::Opaque { .. }) {
                OperandCoercionCode::UnadmittedType
            } else {
                OperandCoercionCode::Unsupported
            }
        );
        let mixed = [ValueType::boolean(false), ty];
        let error = recipes(&mixed, CommonType).unwrap_err();
        assert_eq!(
            error.code,
            if matches!(mixed[1].data, DataType::Opaque { .. }) {
                OperandCoercionCode::UnadmittedType
            } else {
                OperandCoercionCode::TypeMismatch
            }
        );
        assert_eq!(
            error.types,
            mixed.iter().map(|t| t.data.clone()).collect::<Vec<_>>()
        );
    }
    assert_eq!(
        recipes(
            &[
                ValueType::decimal(10, 2, true),
                ValueType::decimal(20, 5, false)
            ],
            Equality
        )
        .unwrap(),
        vec![OperandRecipe::Identity; 2]
    );
    assert!(matches!(
        recipes(
            &[ValueType::int64(true), ValueType::numeric(true)],
            Equality
        )
        .unwrap()[0],
        OperandRecipe::Call {
            operation: Operation::ToNumeric,
            ..
        }
    ));
}

#[test]
fn exact_source_survives_recipe_emission_and_borrows() {
    let owned = {
        let literal = Literal::Decimal("9223372036854775808".into());
        let decimal = ValueType::decimal(19, 0, false);
        let float = ValueType::float64(false);
        operand_coercions(
            &[
                TypedOperand {
                    value_type: &decimal,
                    literal: Some(&literal),
                },
                TypedOperand {
                    value_type: &float,
                    literal: None,
                },
            ],
            CoercionMode::Equality,
        )
        .unwrap()
    };
    assert_eq!(
        owned[0],
        OperandRecipe::Replace(TypedLiteral {
            value: Literal::Float64((9223372036854775808.0f64).to_bits()),
            value_type: ValueType::float64(false)
        })
    );
    for (literal, ty) in [
        (Literal::Int64(1), ValueType::int32(false)),
        (Literal::Null, ValueType::float64(false)),
        (
            Literal::Decimal("01".into()),
            ValueType::decimal(2, 0, false),
        ),
    ] {
        assert!(literal_to_float64(&literal, &ty).is_err());
        let error = operand_coercions(
            &[TypedOperand {
                value_type: &ty,
                literal: Some(&literal),
            }],
            CoercionMode::CommonType,
        )
        .unwrap_err();
        assert_eq!(
            (error.code, error.index),
            (OperandCoercionCode::ContractViolation, Some(0))
        );
    }
    for bits in [
        0,
        (-0.0f64).to_bits(),
        f64::INFINITY.to_bits(),
        0x7ff8_0000_0000_1234,
    ] {
        assert_eq!(
            literal_to_float64(&Literal::Float64(bits), &ValueType::float64(false))
                .unwrap()
                .value,
            Literal::Float64(bits)
        );
    }
    assert_eq!(
        literal_to_float64(&Literal::Null, &ValueType::numeric(true))
            .unwrap()
            .value,
        Literal::Null
    );
    assert_eq!(
        literal_to_float64(&Literal::Int64(9007199254740993), &ValueType::int64(false))
            .unwrap()
            .value,
        Literal::Float64(9007199254740992.0f64.to_bits())
    );
}

#[test]
fn a_sql_free_consumer_emits_binds_and_restores_owned_recipes() {
    let recipe = {
        let decimal = decimal_from_parts(false, "9223372036854775807", 0).unwrap();
        reify_exact_decimal(&decimal).unwrap()
    };
    let OperandRecipe::Call {
        operation,
        argument: Some(argument),
        result_type,
        exact,
    } = recipe
    else {
        panic!("int8 Decimal recipe")
    };
    assert_eq!(exact.unwrap().value, Literal::Decimal(i64::MAX.to_string()));
    let expression = |id, kind| Expression {
        id: ExprId(id),
        kind,
        presentation: Presentation::default(),
    };
    let relation = |id, kind| Relation {
        literal_boundary: false,
        id: RelationId(id),
        kind,
        presentation: Presentation::default(),
    };
    let input = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations: vec![
            relation(0, RelationKind::Unit),
            relation(
                1,
                RelationKind::Project {
                    input: RelationId(0),
                    expressions: vec![NamedExpr {
                        output: FieldId(0),
                        name: "v".into(),
                        expression: ExprId(1),
                    }],
                },
            ),
        ],
        expressions: vec![
            expression(
                0,
                ExprKind::Literal {
                    value: argument.value,
                    value_type: argument.value_type,
                },
            ),
            expression(
                1,
                ExprKind::Call {
                    operation: operation.id().into(),
                    arguments: vec![ExprId(0)],
                },
            ),
        ],
        root: Root::Relation {
            relation: RelationId(1),
        },
    };
    let schema = SchemaSnapshot::default();
    let env = SemanticEnvironment::default();
    let limits = CompilerLimits::default();
    let BindingOutcome::Bound { plan, .. } = bind(&input, &schema, &env, &limits) else {
        panic!("direct recipe binding")
    };
    assert_eq!(plan.graph().result.fields[0].value_type, result_type);
    let BindingOutcome::Bound { plan: restored, .. } =
        restore(&plan.to_wire(), &schema, &env, &limits)
    else {
        panic!("direct recipe restore")
    };
    assert!(plan.semantically_equivalent(&restored));
}

#[test]
fn exact_null_promotion_replaces_with_a_typed_null() {
    let types = [ValueType::int32(true), ValueType::numeric(false)];
    let policy = operand_coercions(
        &[
            TypedOperand {
                value_type: &types[0],
                literal: Some(&Literal::Null),
            },
            TypedOperand {
                value_type: &types[1],
                literal: None,
            },
        ],
        CoercionMode::Equality,
    )
    .unwrap();
    assert_eq!(
        policy[0],
        OperandRecipe::Replace(TypedLiteral {
            value: Literal::Null,
            value_type: ValueType::decimal(1, 0, true),
        })
    );
}
