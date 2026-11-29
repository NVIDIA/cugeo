// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Constant int4/int8 expressions under PostgreSQL planning semantics.
//!
//! Parameters and fields without proven literal provenance are not constants.
//! Arithmetic is exact at its result width; a strict NULL operand yields typed NULL. Constant CASE
//! selects one arm and constant COALESCE its first non-NULL operand, while the parent fold filters
//! errors in unselected arms and unreached operands.
use super::{constants, float8, Facts, Fold};
use crate::{catalog::Operation, dto::*, plan::*};
use std::collections::BTreeMap;

pub(super) fn fold(
    occurrence: &BoundExpression,
    operation: Operation,
    arguments: &[OccurrenceId],
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
) -> Option<Fold> {
    let data = &occurrence.value_type.data;
    if !matches!(data, DataType::Int32 | DataType::Int64) {
        return None;
    }
    let result = match operation {
        Operation::CaseWhen => {
            let [condition, then, otherwise] = arguments else {
                return None;
            };
            let selected = if float8::constant_bool(facts, folded, *condition)? == Some(true) {
                then
            } else {
                otherwise
            };
            constant_integer(facts, folded, *selected)?
        }
        Operation::Coalesce => {
            let mut selected = None;
            for argument in arguments {
                if let Some(value) = constant_integer(facts, folded, *argument)? {
                    selected = Some(value);
                    break;
                }
            }
            selected
        }
        Operation::Add
        | Operation::Subtract
        | Operation::Multiply
        | Operation::Divide
        | Operation::Modulo => {
            let [left, right] = arguments else {
                return None;
            };
            let left = constant_integer(facts, folded, *left);
            let right = constant_integer(facts, folded, *right);
            if left == Some(None) || right == Some(None) {
                None
            } else {
                let (Some(Some(left)), Some(Some(right))) = (left, right) else {
                    return None;
                };
                if matches!(operation, Operation::Divide | Operation::Modulo) && right == 0 {
                    return Some(Err((
                        operation,
                        crate::DiagnosticCode::DivisionByZero,
                        "division by zero",
                    )));
                }
                let value = match operation {
                    Operation::Add => left.checked_add(right),
                    Operation::Subtract => left.checked_sub(right),
                    Operation::Multiply => left.checked_mul(right),
                    Operation::Divide => left.checked_div(right),
                    Operation::Modulo if left == i64::MIN && right == -1 => Some(0),
                    Operation::Modulo => left.checked_rem(right),
                    _ => unreachable!(),
                };
                let error = match data {
                    DataType::Int32 => "integer out of range",
                    DataType::Int64 => "bigint out of range",
                    _ => unreachable!(),
                };
                let Some(value) = value else {
                    return Some(Err((
                        operation,
                        crate::DiagnosticCode::NumericValueOutOfRange,
                        error,
                    )));
                };
                if *data == DataType::Int32 && i32::try_from(value).is_err() {
                    return Some(Err((
                        operation,
                        crate::DiagnosticCode::NumericValueOutOfRange,
                        error,
                    )));
                }
                Some(value)
            }
        }
        _ => return None,
    };
    Some(Ok(match (data, result) {
        (DataType::Int32, Some(value)) => (
            Literal::Int32(i32::try_from(value).ok()?),
            ValueType::int32(false),
        ),
        (DataType::Int64, Some(value)) => (Literal::Int64(value), ValueType::int64(false)),
        (DataType::Int32, None) => (Literal::Null, ValueType::int32(true)),
        (DataType::Int64, None) => (Literal::Null, ValueType::int64(true)),
        _ => unreachable!(),
    }))
}

fn constant_integer(
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
    id: OccurrenceId,
) -> Option<Option<i64>> {
    let expression = facts.expression(id);
    if !matches!(
        expression.value_type.data,
        DataType::Int32 | DataType::Int64
    ) {
        return None;
    }
    if let Some((literal, _)) = folded.get(&id) {
        return integer_literal(literal);
    }
    if let Some((value, _)) = constants::literal(facts, id) {
        return integer_literal(&value);
    }
    match &expression.kind {
        BoundExprKind::Call {
            operation: Operation::ToInt64,
            arguments,
            ..
        } => constant_integer(facts, folded, arguments[0]),
        _ => None,
    }
}

fn integer_literal(value: &Literal) -> Option<Option<i64>> {
    match value {
        Literal::Null => Some(None),
        Literal::Int32(value) => Some(Some(i64::from(*value))),
        Literal::Int64(value) => Some(Some(*value)),
        _ => None,
    }
}
