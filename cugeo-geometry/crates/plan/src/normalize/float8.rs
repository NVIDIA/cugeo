// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Constant arithmetic preserves strict NULL propagation and leaves faults
//! for execution when row demand decides whether they matter.

use super::{constants, Facts};
use crate::{catalog::Operation, dto::*, plan::*, DiagnosticCode};
use std::collections::{BTreeMap, BTreeSet};

/// A data exception: PostgreSQL's condition and message.
type Error = (DiagnosticCode, &'static str);

/// A folded float8 value: `Ok(None)` is NULL, `Err` a data exception.
pub(super) type Float8 = Result<Option<f64>, Error>;

const OVERFLOW: Error = (
    DiagnosticCode::NumericValueOutOfRange,
    "value out of range: overflow",
);
const UNDERFLOW: Error = (
    DiagnosticCode::NumericValueOutOfRange,
    "value out of range: underflow",
);
const DIVISION_BY_ZERO: Error = (DiagnosticCode::DivisionByZero, "division by zero");

/// The folded value of a float8 arithmetic call, when PostgreSQL folds it:
/// every operand constant, or a strict call with a constant NULL operand.
/// `float` gives each operand's constant float8 (`None`: not constant).
pub(super) fn fold_arithmetic(
    operation: Operation,
    arguments: &[OccurrenceId],
    float: impl Fn(OccurrenceId) -> Option<Option<f64>>,
) -> Option<Float8> {
    let values: Vec<Option<Option<f64>>> = arguments.iter().map(|a| float(*a)).collect();
    match operation {
        Operation::Add | Operation::Subtract | Operation::Multiply | Operation::Divide => {
            // Strict: a constant NULL operand makes the call NULL.
            if values.iter().any(|value| *value == Some(None)) {
                return Some(Ok(None));
            }
            let (Some(Some(a)), Some(Some(b))) = (values[0], values[1]) else {
                return None;
            };
            Some(match operation {
                Operation::Add | Operation::Subtract => {
                    let r = if operation == Operation::Add {
                        a + b
                    } else {
                        a - b
                    };
                    if r.is_infinite() && !a.is_infinite() && !b.is_infinite() {
                        Err(OVERFLOW)
                    } else {
                        Ok(Some(r))
                    }
                }
                Operation::Multiply => {
                    let r = a * b;
                    if r.is_infinite() && !a.is_infinite() && !b.is_infinite() {
                        Err(OVERFLOW)
                    } else if r == 0.0 && a != 0.0 && b != 0.0 {
                        Err(UNDERFLOW)
                    } else {
                        Ok(Some(r))
                    }
                }
                _ => {
                    if b == 0.0 && !a.is_nan() {
                        return Some(Err(DIVISION_BY_ZERO));
                    }
                    let r = a / b;
                    if r.is_infinite() && !a.is_infinite() {
                        Err(OVERFLOW)
                    } else if r == 0.0 && a != 0.0 && !b.is_infinite() {
                        Err(UNDERFLOW)
                    } else {
                        Ok(Some(r))
                    }
                }
            })
        }
        Operation::NullIf => match values[..] {
            [Some(None), _] => Some(Ok(None)),
            [Some(Some(a)), Some(None)] => Some(Ok(Some(a))),
            [Some(Some(a)), Some(Some(b))] => Some(Ok((!float8_eq(a, b)).then_some(a))),
            _ => None,
        },
        _ => None,
    }
}

/// float8 equality: NaN equals NaN, -0 equals +0.
fn float8_eq(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a == b
}

/// float8 ordering: NaN sorts above every other value and equals NaN.
fn float8_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => a.partial_cmp(&b).expect("not NaN"),
    }
}

/// A constant scalar the condition evaluator compares.
#[derive(Clone, PartialEq)]
enum Scalar {
    Float(f64),
    Int(i64),
    Text(String),
    Bool(bool),
}

/// Which occurrences are evaluated only where a constant condition never
/// selects them, so the planner does not fold them (PostgreSQL's
/// `eval_const_expressions`): the THEN arm of a WHEN whose condition is
/// constant FALSE or NULL, the ELSE arm (the later WHENs) after a constant
/// TRUE WHEN, and the operands after a constant FALSE in AND or a constant
/// TRUE in OR, and the COALESCE operands after a constant non-NULL operand. A
/// condition (or COALESCE operand) reading neither fields nor parameters whose
/// value is not computed here is treated as possibly deciding, so its arms
/// (or later AND/OR or COALESCE operands) are left to the per-row evaluator,
/// whose CASE and COALESCE are lazy.
pub(super) fn unfolded(
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
) -> BTreeSet<OccurrenceId> {
    let condition = |id: OccurrenceId| constant_bool(facts, folded, id);
    let mut roots = Vec::new();
    for occurrence in &facts.graph.expressions {
        let BoundExprKind::Call {
            operation,
            arguments,
            ..
        } = &occurrence.kind
        else {
            continue;
        };
        match operation {
            Operation::CaseWhen => match condition(arguments[0]) {
                Some(Some(true)) => roots.push(arguments[2]),
                Some(_) => roots.push(arguments[1]),
                None if column_free(facts, arguments[0]) => {
                    roots.extend([arguments[1], arguments[2]]);
                }
                None => {}
            },
            Operation::Coalesce => {
                for (position, argument) in arguments.iter().enumerate() {
                    match constant_present(facts, folded, *argument) {
                        Some(false) => {}
                        Some(true) => {
                            roots.extend(&arguments[position + 1..]);
                            break;
                        }
                        None if column_free(facts, *argument) => {
                            roots.extend(&arguments[position + 1..]);
                            break;
                        }
                        None => {}
                    }
                }
            }
            Operation::And | Operation::Or => {
                let stop = *operation == Operation::Or;
                if let Some(position) =
                    arguments
                        .iter()
                        .position(|argument| match condition(*argument) {
                            Some(value) => value == Some(stop),
                            None => column_free(facts, *argument),
                        })
                {
                    roots.extend(&arguments[position + 1..]);
                }
            }
            _ => {}
        }
    }
    let mut unfolded = BTreeSet::new();
    while let Some(id) = roots.pop() {
        if unfolded.insert(id) {
            if let BoundExprKind::Call { arguments, .. } = &facts.expression(id).kind {
                roots.extend(arguments.iter().copied());
            }
        }
    }
    unfolded
}

/// Whether a constant occurrence is present (`Some(false)`: NULL), when it is
/// a literal or folds to one.
fn constant_present(
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
    id: OccurrenceId,
) -> Option<bool> {
    if let Some((literal, _)) = folded.get(&id) {
        return Some(*literal != Literal::Null);
    }
    constants::literal(facts, id).map(|(literal, _)| *literal != Literal::Null)
}

/// Whether `id` reads only literals or fields with literal provenance:
/// parameters are not constants under force_generic_plan.
fn column_free(facts: &Facts, id: OccurrenceId) -> bool {
    let mut pending = vec![id];
    while let Some(id) = pending.pop() {
        match &facts.expression(id).kind {
            BoundExprKind::Field { .. } if constants::literal(facts, id).is_some() => {}
            BoundExprKind::Field { .. } | BoundExprKind::Parameter { .. } => return false,
            BoundExprKind::Call { arguments, .. } => pending.extend(arguments.iter().copied()),
            BoundExprKind::Literal { .. } => {}
        }
    }
    true
}

/// The constant value of a Boolean occurrence (`Some(None)` is NULL), when
/// PostgreSQL's planner folds it to one.
pub(super) fn constant_bool(
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
    id: OccurrenceId,
) -> Option<Option<bool>> {
    let expression = facts.expression(id);
    let BoundExprKind::Call {
        operation,
        arguments,
        ..
    } = &expression.kind
    else {
        return match scalar(facts, folded, id)? {
            None => Some(None),
            Some(Scalar::Bool(value)) => Some(Some(value)),
            Some(_) => None,
        };
    };
    let operand = |index: usize| constant_bool(facts, folded, arguments[index]);
    match operation {
        Operation::Not => operand(0).map(|value| value.map(|v| !v)),
        Operation::And | Operation::Or => {
            let stop = *operation == Operation::Or;
            let values: Vec<Option<Option<bool>>> = (0..arguments.len()).map(operand).collect();
            if values.contains(&Some(Some(stop))) {
                return Some(Some(stop));
            }
            if values.iter().any(Option::is_none) {
                return None;
            }
            Some(if values.contains(&Some(None)) {
                None
            } else {
                Some(!stop)
            })
        }
        Operation::IsNull => Some(Some(scalar(facts, folded, arguments[0])?.is_none())),
        Operation::Equal | Operation::LessThan | Operation::LessEqual => {
            let a = scalar(facts, folded, arguments[0]);
            let b = scalar(facts, folded, arguments[1]);
            if a == Some(None) || b == Some(None) {
                return Some(None);
            }
            let (Some(Some(a)), Some(Some(b))) = (a, b) else {
                return None;
            };
            let ordering = scalar_cmp(&a, &b, *operation)?;
            Some(Some(match operation {
                Operation::Equal => ordering.is_eq(),
                Operation::LessThan => ordering.is_lt(),
                _ => ordering.is_le(),
            }))
        }
        Operation::InList => {
            let values: Vec<_> = arguments
                .iter()
                .map(|id| scalar(facts, folded, *id))
                .collect::<Option<_>>()?;
            let Some(left) = &values[0] else {
                return Some(None);
            };
            let mut null = false;
            for right in &values[1..] {
                match right {
                    Some(right) if scalar_cmp(left, right, Operation::Equal)?.is_eq() => {
                        return Some(Some(true));
                    }
                    None => null = true,
                    _ => {}
                }
            }
            Some((!null).then_some(false))
        }
        _ => None,
    }
}

fn scalar_cmp(a: &Scalar, b: &Scalar, operation: Operation) -> Option<std::cmp::Ordering> {
    Some(match (a, b) {
        (Scalar::Float(a), Scalar::Float(b)) => float8_cmp(*a, *b),
        (Scalar::Int(a), Scalar::Int(b)) => a.cmp(b),
        (Scalar::Bool(a), Scalar::Bool(b)) => a.cmp(b),
        // Text order is collation-defined; only equality folds.
        (Scalar::Text(a), Scalar::Text(b)) if operation == Operation::Equal => a.cmp(b),
        _ => return None,
    })
}

/// A constant scalar operand (`Some(None)` is NULL): a literal, a folded
/// call, or a numeric conversion over a constant.
fn scalar(
    facts: &Facts,
    folded: &BTreeMap<OccurrenceId, (Literal, ValueType)>,
    id: OccurrenceId,
) -> Option<Option<Scalar>> {
    let expression = facts.expression(id);
    let (literal, value_type) = match folded
        .get(&id)
        .map(|(value, ty)| (std::borrow::Cow::Borrowed(value), ty))
        .or_else(|| constants::literal(facts, id))
    {
        Some(value) => value,
        None => match &expression.kind {
            BoundExprKind::Call {
                operation: Operation::ToInt64,
                arguments,
                ..
            } => return scalar(facts, folded, arguments[0]),
            _ if expression.value_type.data == DataType::Float64 => {
                return constants::constant_float(facts, id).map(|v| v.map(Scalar::Float));
            }
            _ => return None,
        },
    };
    Some(match (literal.as_ref(), &value_type.data) {
        (Literal::Null, _) => None,
        (Literal::Float64(bits), _) => Some(Scalar::Float(f64::from_bits(*bits))),
        (Literal::Int32(value), _) => Some(Scalar::Int(i64::from(*value))),
        (Literal::Int64(value), _) => Some(Scalar::Int(*value)),
        (Literal::Boolean(value), _) => Some(Scalar::Bool(*value)),
        (Literal::Text(value), _) => Some(Scalar::Text(value.clone())),
        _ => return None,
    })
}
