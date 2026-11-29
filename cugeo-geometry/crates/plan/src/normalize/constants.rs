// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Constant evidence is limited to each occurrence's evaluation domain;
//! admitted numeric conversions here cannot raise.

use super::Facts;
use crate::{catalog::Operation, dto::*, plan::*};
use std::borrow::Cow;

/// An immutable typed literal in this occurrence's exact domain. Only Project
/// definitions and INNER forwarding of unshared relations carry this proof.
/// Query-output boundaries retain WITH and original textual sharing semantics.
/// Lossless int4 widening preserves the typed proof; cardinality supplies none.
pub(super) fn literal<'a>(
    facts: &Facts<'a>,
    mut id: OccurrenceId,
) -> Option<(Cow<'a, Literal>, &'a ValueType)> {
    let value_type = &facts.expression(id).value_type;
    let mut expected = value_type;
    let mut widened = false;
    loop {
        let expression = facts.expression(id);
        if &expression.value_type != expected {
            return None;
        }
        let field = match &expression.kind {
            BoundExprKind::Literal { value } => {
                let value = match (widened, value) {
                    (true, Literal::Int32(value)) => Cow::Owned(Literal::Int64(i64::from(*value))),
                    _ => Cow::Borrowed(value),
                };
                return Some((value, value_type));
            }
            BoundExprKind::Call {
                operation: Operation::ToInt64,
                arguments,
                ..
            } if expected.data == DataType::Int64 => {
                let operand = facts.expression(arguments[0]);
                if operand.value_type != ValueType::int32(expected.nullable) {
                    return None;
                }
                expected = &operand.value_type;
                widened = true;
                id = arguments[0];
                continue;
            }
            BoundExprKind::Field { field } => *field,
            _ => return None,
        };
        let inputs = match expression.domain {
            EvaluationDomain::Rows { relation } => [Some(relation), None],
            EvaluationDomain::JoinPairs { left, right, .. } => [Some(left), Some(right)],
            EvaluationDomain::Pair { left, right, .. } => [left, right],
            EvaluationDomain::Scalar => return None,
        };
        let mut relation = inputs
            .into_iter()
            .flatten()
            .find(|r| facts.has_field(*r, field))?;
        loop {
            if facts.shared.contains(&relation) {
                return None;
            }
            let bound = facts.relations[&relation];
            if bound.literal_boundary {
                return None;
            }
            match &bound.kind {
                BoundRelationKind::Project { .. } => {
                    let source = bound.fields.iter().find(|f| f.field.id == field)?;
                    let FieldLineage::Expression { occurrence } = source.lineage else {
                        return None;
                    };
                    id = occurrence;
                    break;
                }
                BoundRelationKind::Join {
                    left,
                    right,
                    join: JoinKind::Inner,
                    ..
                } => {
                    relation = if facts.has_field(*left, field) {
                        *left
                    } else {
                        *right
                    };
                }
                _ => return None,
            }
        }
    }
}

/// Constant conversion matches the reference float8 bits; NULL becomes typed NULL.
pub(super) fn fold_to_float64(
    facts: &Facts,
    argument: OccurrenceId,
) -> Option<(Literal, ValueType)> {
    Some(match constant_float(facts, argument)? {
        Some(value) => (Literal::Float64(value.to_bits()), ValueType::float64(false)),
        None => (Literal::Null, ValueType::float64(true)),
    })
}

/// A constant numeric operand as PostgreSQL converts it to float8:
/// `Some(None)` is NULL; `None` is not a constant.
///
/// Every conversion rounds to nearest, ties to even, as PostgreSQL's do:
/// int4 is exact; int8 is the C `(double)` conversion (`i8tod`), which Rust's
/// `as` matches, so 2^53 + 1 becomes 2^53; Decimal goes through its decimal
/// text and correctly rounded `strtod` (`numeric_float8`), which Rust's float
/// parsing matches; float8 keeps its bits, NaN payloads and signed zero
/// included.
pub(super) fn constant_float(facts: &Facts, id: OccurrenceId) -> Option<Option<f64>> {
    let expression = facts.expression(id);
    if let Some((value, value_type)) = literal(facts, id) {
        let literal = crate::arithmetic::literal_to_float64(&value, value_type).ok()?;
        return match literal.value {
            Literal::Null => Some(None),
            Literal::Float64(bits) => Some(Some(f64::from_bits(bits))),
            _ => None,
        };
    }
    match &expression.kind {
        BoundExprKind::Call {
            operation: Operation::ToFloat64,
            arguments,
            ..
        } => constant_float(facts, arguments[0]),
        // Integer widening is exact, so the nested value converts once.
        BoundExprKind::Call {
            operation: Operation::ToInt64,
            arguments,
            ..
        } if matches!(
            facts.expression(arguments[0]).value_type.data,
            DataType::Int32 | DataType::Int64
        ) =>
        {
            constant_float(facts, arguments[0])
        }
        _ => None,
    }
}
