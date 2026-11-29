// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use cugeo_geometry_plan::{arithmetic::*, catalog::Operation, *};
use cugeo_geometry_sql::{reference, SqlCatalog};
use serde_json::{json, Value};

fn push(expressions: &mut Vec<Expression>, kind: ExprKind) -> ExprId {
    let id = ExprId(expressions.len() as u32);
    expressions.push(Expression {
        id,
        kind,
        presentation: Presentation::default(),
    });
    id
}
fn literal(expressions: &mut Vec<Expression>, value: TypedLiteral) -> ExprId {
    push(
        expressions,
        ExprKind::Literal {
            value: value.value,
            value_type: value.value_type,
        },
    )
}
fn emit(
    expressions: &mut Vec<Expression>,
    source: Option<ExprId>,
    recipe: OperandRecipe,
) -> ExprId {
    match recipe {
        OperandRecipe::Identity => source.unwrap(),
        OperandRecipe::Replace(value) => literal(expressions, value),
        OperandRecipe::Call {
            operation,
            argument,
            ..
        } => {
            let argument = argument
                .map(|v| literal(expressions, v))
                .or(source)
                .unwrap();
            push(
                expressions,
                ExprKind::Call {
                    operation: operation.id().into(),
                    arguments: vec![argument],
                },
            )
        }
    }
}
fn decimal(negative: bool, digits: &str, exponent: i64) -> ExactDecimal {
    decimal_from_parts(negative, digits, exponent).unwrap()
}
fn run(
    catalog: &SqlCatalog,
    expressions: Vec<Expression>,
    condition: Option<ExprId>,
    value: Option<ExprId>,
) -> Value {
    let mut relations = if condition.is_some() {
        vec![Relation {
            literal_boundary: false,
            id: RelationId(0),
            kind: RelationKind::Read {
                input: "points".into(),
                fields: (0..5)
                    .map(|i| ReadField {
                        source: FieldId(i),
                        output: FieldId(i + 10),
                    })
                    .collect(),
            },
            presentation: Presentation::default(),
        }]
    } else {
        vec![Relation {
            literal_boundary: false,
            id: RelationId(0),
            kind: RelationKind::Unit,
            presentation: Presentation::default(),
        }]
    };
    let input = if let Some(condition) = condition {
        relations.push(Relation {
            literal_boundary: false,
            id: RelationId(1),
            kind: RelationKind::Filter {
                input: RelationId(0),
                condition,
            },
            presentation: Presentation::default(),
        });
        RelationId(1)
    } else {
        RelationId(0)
    };
    let fields = if let Some(value) = value {
        vec![NamedExpr {
            output: FieldId(30),
            name: "v".into(),
            expression: value,
        }]
    } else {
        ["id", "n", "flag", "label", "id"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| NamedExpr {
                output: FieldId(30 + i as u32),
                name: name.into(),
                expression: ExprId(if i == 4 { 0 } else { i as u32 }),
            })
            .collect()
    };
    let root = RelationId(relations.len() as u32);
    relations.push(Relation {
        literal_boundary: false,
        id: root,
        kind: RelationKind::Project {
            input,
            expressions: fields,
        },
        presentation: Presentation::default(),
    });
    let intent = NormalizedPlan {
        schema_digest: cugeo_geometry_plan::plan_schema_digest(),
        relations,
        expressions,
        root: Root::Relation { relation: root },
    };
    let schema = SchemaSnapshot {
        version: catalog.version.clone(),
        inputs: catalog
            .tables
            .iter()
            .map(|table| table.declaration.clone())
            .collect(),
        parameters: catalog
            .parameters
            .iter()
            .map(|(key, ty)| (key.to_string(), ty.clone()))
            .collect(),
        ..Default::default()
    };
    let BindingOutcome::Bound { plan, .. } = bind(
        &intent,
        &schema,
        &catalog.semantics,
        &CompilerLimits::default(),
    ) else {
        panic!("fixed direct intent did not bind: {intent:?}")
    };
    let sql = reference::emit(&plan, catalog, &schema, 4 * 1024 * 1024).unwrap();
    json!({"status":"Compiled", "reference_sql":sql, "result":plan.graph().result})
}

/// Fixed typed inputs exercise shared policy without SQL parsing; expected SQL lives in the qualifier.
pub fn cases(catalog: &SqlCatalog) -> Value {
    let mut cases = Vec::new();
    for (name, op, constant, float, reverse) in [
        (
            "exact-eq",
            Operation::Equal,
            decimal(false, "9007199254740993", 0),
            false,
            false,
        ),
        (
            "exact-eq-reverse",
            Operation::Equal,
            decimal(false, "9007199254740993", 0),
            false,
            true,
        ),
        (
            "exact-lt",
            Operation::LessThan,
            decimal(false, "9007199254740993", 0),
            false,
            false,
        ),
        (
            "exact-lt-reverse",
            Operation::LessThan,
            decimal(false, "9007199254740993", 0),
            false,
            true,
        ),
        (
            "exact-le",
            Operation::LessEqual,
            decimal(false, "9007199254740993", 0),
            false,
            false,
        ),
        (
            "exact-le-reverse",
            Operation::LessEqual,
            decimal(false, "9007199254740993", 0),
            false,
            true,
        ),
        (
            "int64-max",
            Operation::Equal,
            decimal(false, "9223372036854775807", 0),
            false,
            false,
        ),
        (
            "int64-min",
            Operation::Equal,
            decimal(true, "9223372036854775808", 0),
            false,
            true,
        ),
        (
            "fractional-scale",
            Operation::LessThan,
            decimal(false, "12340", -3),
            false,
            false,
        ),
        (
            "float-round",
            Operation::Equal,
            decimal(false, "9007199254740993", 0),
            true,
            false,
        ),
        (
            "float-wide",
            Operation::LessThan,
            decimal(false, "9223372036854775808", 0),
            true,
            false,
        ),
    ] {
        let mut expressions = Vec::new();
        for i in 0..4 {
            push(
                &mut expressions,
                ExprKind::Field {
                    reference: FieldRef::Id {
                        field: FieldId(i + 10),
                    },
                },
            );
        }
        let source = if float {
            push(
                &mut expressions,
                ExprKind::Call {
                    operation: Operation::ToFloat64.id().into(),
                    arguments: vec![ExprId(0)],
                },
            )
        } else {
            ExprId(0)
        };
        let source_type = if float {
            ValueType::float64(true)
        } else {
            ValueType::int64(true)
        };
        let exact = Literal::Decimal(constant.unscaled.clone());
        let exact_type = ValueType::decimal(constant.precision, constant.scale, false);
        let recipes = operand_coercions(
            &[
                TypedOperand {
                    value_type: &source_type,
                    literal: None,
                },
                TypedOperand {
                    value_type: &exact_type,
                    literal: Some(&exact),
                },
            ],
            if op == Operation::Equal {
                CoercionMode::Equality
            } else {
                CoercionMode::Ordering
            },
        )
        .unwrap();
        let right = if recipes[1] == OperandRecipe::Identity {
            emit(
                &mut expressions,
                None,
                reify_exact_decimal(&constant).unwrap(),
            )
        } else {
            emit(&mut expressions, None, recipes[1].clone())
        };
        let mut args = vec![
            emit(&mut expressions, Some(source), recipes[0].clone()),
            right,
        ];
        if reverse {
            args.reverse();
        }
        let condition = push(
            &mut expressions,
            ExprKind::Call {
                operation: op.id().into(),
                arguments: args,
            },
        );
        cases
            .push(json!({"name":name,"compiled":run(catalog, expressions, Some(condition), None)}));
    }
    for (name, pair, reverse) in [
        ("int4-int8", 0, false),
        ("int4-int8-reverse", 0, true),
        ("int4-numeric", 1, false),
        ("int4-numeric-reverse", 1, true),
        ("mixed-scale", 2, false),
        ("mixed-scale-reverse", 2, true),
    ] {
        let mut expressions = Vec::new();
        for i in 0..4 {
            push(
                &mut expressions,
                ExprKind::Field {
                    reference: FieldRef::Id {
                        field: FieldId(i + 10),
                    },
                },
            );
        }
        let (left, left_type, left_value, right, right_type, right_value, operation) = match pair {
            0 => (
                ExprId(1),
                ValueType::int32(true),
                None,
                ExprId(0),
                ValueType::int64(true),
                None,
                Operation::Equal,
            ),
            1 => {
                let value = TypedLiteral {
                    value: Literal::Decimal("12340".into()),
                    value_type: ValueType::decimal(5, 3, false),
                };
                let right = literal(&mut expressions, value.clone());
                (
                    ExprId(1),
                    ValueType::int32(true),
                    None,
                    right,
                    value.value_type,
                    Some(value.value),
                    Operation::LessThan,
                )
            }
            _ => {
                let left_value = Literal::Decimal("123".into());
                let right_value = Literal::Decimal("12300".into());
                let left_type = ValueType::decimal(5, 2, false);
                let right_type = ValueType::decimal(7, 4, false);
                let left = literal(
                    &mut expressions,
                    TypedLiteral {
                        value: left_value.clone(),
                        value_type: left_type.clone(),
                    },
                );
                let right = literal(
                    &mut expressions,
                    TypedLiteral {
                        value: right_value.clone(),
                        value_type: right_type.clone(),
                    },
                );
                (
                    left,
                    left_type,
                    Some(left_value),
                    right,
                    right_type,
                    Some(right_value),
                    Operation::Equal,
                )
            }
        };
        let (ids, types, values) = if reverse {
            (
                [right, left],
                [right_type, left_type],
                [right_value, left_value],
            )
        } else {
            (
                [left, right],
                [left_type, right_type],
                [left_value, right_value],
            )
        };
        let recipes = operand_coercions(
            &[
                TypedOperand {
                    value_type: &types[0],
                    literal: values[0].as_ref(),
                },
                TypedOperand {
                    value_type: &types[1],
                    literal: values[1].as_ref(),
                },
            ],
            if operation == Operation::Equal {
                CoercionMode::Equality
            } else {
                CoercionMode::Ordering
            },
        )
        .unwrap();
        let arguments = ids
            .into_iter()
            .zip(recipes)
            .map(|(id, recipe)| emit(&mut expressions, Some(id), recipe))
            .collect();
        let condition = push(
            &mut expressions,
            ExprKind::Call {
                operation: operation.id().into(),
                arguments,
            },
        );
        cases
            .push(json!({"name":name,"compiled":run(catalog, expressions, Some(condition), None)}));
    }
    for (name, value) in [
        ("decimal-trailing", decimal(true, "0012340", -3)),
        ("decimal-zero", decimal(true, "000", -4)),
        (
            "decimal38",
            decimal(false, "12345678901234567890123456789012345678", 0),
        ),
        ("decimal19", decimal(false, "9223372036854775807", 0)),
    ] {
        let mut expressions = Vec::new();
        let value = emit(&mut expressions, None, reify_exact_decimal(&value).unwrap());
        cases.push(json!({"name":name,"compiled":run(catalog, expressions, None, Some(value))}));
    }
    for (name, value, ty) in [
        (
            "float-null",
            Literal::Null,
            ValueType::decimal(38, 10, true),
        ),
        (
            "float-negative-zero",
            Literal::Float64((-0.0f64).to_bits()),
            ValueType::float64(false),
        ),
        (
            "float-nan",
            Literal::Float64(f64::NAN.to_bits()),
            ValueType::float64(false),
        ),
        (
            "float-halfway",
            Literal::Int64(9007199254740993),
            ValueType::int64(false),
        ),
    ] {
        let mut expressions = Vec::new();
        let value = literal(&mut expressions, literal_to_float64(&value, &ty).unwrap());
        cases.push(json!({"name":name,"compiled":run(catalog, expressions, None, Some(value))}));
    }
    for (name, result) in [
        ("malformed-parts", decimal_from_parts(false, "x", 0)),
        ("construction-bound", decimal_from_parts(false, "1", 38)),
    ] {
        cases.push(json!({"name":name,"error":result.unwrap_err()}));
    }
    let types = [ValueType::boolean(false), ValueType::int64(false)];
    let error = operand_coercions(
        &types
            .iter()
            .map(|ty| TypedOperand {
                value_type: ty,
                literal: None,
            })
            .collect::<Vec<_>>(),
        CoercionMode::Equality,
    )
    .unwrap_err();
    cases.push(json!({"name":"category-mismatch","error":error}));
    json!(cases)
}
