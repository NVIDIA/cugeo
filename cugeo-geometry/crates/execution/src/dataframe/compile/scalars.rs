// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::dataframe::intent::Expression;
use crate::engine::ScalarTypes;
use cugeo_geometry_plan::{arithmetic::*, Literal, ValueType};

pub(super) enum Failure {
    Intent(E),
    Binding(BindingOutcome),
}
impl From<E> for Failure {
    fn from(value: E) -> Self {
        Self::Intent(value)
    }
}
impl From<EngineError> for Failure {
    fn from(value: EngineError) -> Self {
        Self::Intent(value.into())
    }
}
type ScalarResult<T> = std::result::Result<T, Failure>;
#[derive(Clone)]
struct Operand {
    handle: ExprHandle,
    value_type: ValueType,
    literal: Option<Literal>,
}

pub(super) struct Context<'a> {
    types: ScalarTypes<'a>,
    // The retained intent owns these expressions for the whole row scope.
    // Contextual NULLs are emitted at each use and never enter this map.
    operands: HashMap<*const Expression, Operand>,
}

pub(super) fn expression<'a>(
    column: &ColumnExpr,
    input: &LazyFrame,
    lowered: &HashMap<ScopeId, Lowered>,
    builder: &mut EngineBuilder<'a>,
    context: &mut Option<Context<'a>>,
) -> ScalarResult<ExprHandle> {
    if context.is_none() {
        let types = builder
            .scalar_types(&lowered[input.scope()].handle)?
            .map_err(Failure::Binding)?;
        *context = Some(Context {
            types,
            operands: HashMap::new(),
        });
    }
    let types = context.as_mut().expect("input types");
    operand(column, input, lowered, builder, types)?
        .unwrap_or_else(null)
        .handle(builder)
}
fn null() -> OperandValue {
    OperandValue::Null(ValueType::boolean(true))
}
enum OperandValue {
    Bound(Operand),
    Null(ValueType),
}
impl OperandValue {
    fn handle(self, builder: &mut EngineBuilder<'_>) -> ScalarResult<ExprHandle> {
        Ok(self.bound(builder)?.handle)
    }
    fn bound(self, builder: &mut EngineBuilder<'_>) -> ScalarResult<Operand> {
        match self {
            Self::Bound(o) => Ok(o),
            Self::Null(value_type) => Ok(Operand {
                handle: builder.literal(&Literal::Null, &value_type)?,
                value_type,
                literal: Some(Literal::Null),
            }),
        }
    }
}
fn emit(
    recipe: OperandRecipe,
    original: Option<Operand>,
    builder: &mut EngineBuilder<'_>,
) -> ScalarResult<Operand> {
    Ok(match recipe {
        OperandRecipe::Identity => original.expect("identity requires an operand"),
        OperandRecipe::Replace(TypedLiteral { value, value_type }) => Operand {
            handle: builder.literal(&value, &value_type)?,
            value_type,
            literal: Some(value),
        },
        OperandRecipe::Call {
            operation,
            argument,
            result_type,
            exact,
        } => {
            let argument = match argument {
                Some(TypedLiteral { value, value_type }) => builder.literal(&value, &value_type)?,
                None => original.expect("conversion requires an operand").handle,
            };
            Operand {
                handle: builder.call(operation, &[&argument])?,
                value_type: result_type,
                literal: exact.map(|v| v.value),
            }
        }
    })
}
fn operand(
    column: &ColumnExpr,
    input: &LazyFrame,
    lowered: &HashMap<ScopeId, Lowered>,
    builder: &mut EngineBuilder<'_>,
    context: &mut Context<'_>,
) -> ScalarResult<Option<OperandValue>> {
    let key = std::sync::Arc::as_ptr(&column.kind);
    if let Some(operand) = context.operands.get(&key) {
        return Ok(Some(OperandValue::Bound(operand.clone())));
    }
    let parent = &lowered[input.scope()];
    let result = match column.kind.as_ref() {
        Expression::Field(field) => {
            let ordinal = resolve(field, input.scope(), lowered)?;
            let handle = parent.field(builder, ordinal)?;
            Operand {
                handle,
                value_type: context.types.fields[ordinal].clone(),
                literal: None,
            }
        }
        Expression::Literal(None) => return Ok(None),
        Expression::Literal(Some(recipe)) => emit(recipe.clone(), None, builder)?,
        Expression::Call(operation, args) => {
            let mut values = args
                .iter()
                .map(|arg| operand(arg, input, lowered, builder, context))
                .collect::<ScalarResult<Vec<_>>>()?;
            let comparison = match operation {
                Operation::Equal => Some(CoercionMode::Equality),
                Operation::LessThan | Operation::LessEqual => Some(CoercionMode::Ordering),
                _ => None,
            };
            let null_context = if comparison.is_some() {
                values
                    .iter()
                    .flatten()
                    .find_map(|v| match v {
                        OperandValue::Bound(o) => Some(o.value_type.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| ValueType::boolean(true))
            } else {
                ValueType::boolean(true)
            };
            let mut operands = values
                .drain(..)
                .map(|v| {
                    v.unwrap_or_else(|| {
                        let mut ty = null_context.clone();
                        ty.nullable = true;
                        OperandValue::Null(ty)
                    })
                    .bound(builder)
                })
                .collect::<ScalarResult<Vec<_>>>()?;
            if let Some(mode) = comparison {
                let recipes = operand_coercions(
                    &operands
                        .iter()
                        .map(|o| TypedOperand {
                            value_type: &o.value_type,
                            literal: o.literal.as_ref(),
                        })
                        .collect::<Vec<_>>(),
                    mode,
                )
                .map_err(|e| Failure::Intent(E::Coercion(e)))?;
                operands = operands
                    .into_iter()
                    .zip(recipes)
                    .map(|(o, r)| emit(r, Some(o), builder))
                    .collect::<ScalarResult<Vec<_>>>()?;
            }
            let handle = builder.call(
                *operation,
                &operands.iter().map(|o| &o.handle).collect::<Vec<_>>(),
            )?;
            let value_type = match builder.expression_type(&handle, &mut context.types)? {
                Ok(value_type) => value_type,
                Err(_) => {
                    // Occurrence identities and diagnostic carriers belong to
                    // complete binding, including on metadata-resolution failure.
                    let probe = builder.project(&parent.handle, &[("value", &handle)])?;
                    match builder.inspect(&probe)? {
                        BindingOutcome::Bound { plan, .. } => {
                            plan.graph().result.fields[0].value_type.clone()
                        }
                        outcome => return Err(Failure::Binding(outcome)),
                    }
                }
            };
            Operand {
                handle,
                value_type,
                literal: None,
            }
        }
    };
    context.operands.insert(key, result.clone());
    Ok(Some(OperandValue::Bound(result)))
}
