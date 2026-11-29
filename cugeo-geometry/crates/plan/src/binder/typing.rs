// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Type, overload and equivalence helpers shared by expression and relation
//! binding: comparability, exact-numeric overloads, CASE nullability and bound
//! expression equivalence.
//!
//! Does not own: binding itself (`expressions`, `relations`) or plan validation.

use super::*;

pub(super) fn remap_properties(
    ty: &mut ValueType,
    mapping: &BTreeMap<FieldId, FieldId>,
) -> Result<()> {
    if let DataType::Geometry(g) | DataType::Geography(g) = &mut ty.data {
        for p in &mut g.properties {
            if let PropertyState::PerValue(id) = &mut p.value {
                *id = *mapping.get(id).ok_or_else(|| {
                    err(
                        Code::UnsupportedConstruct,
                        *id,
                        "per-value property source must survive projection/Read",
                    )
                })?;
            }
        }
    }
    Ok(())
}

/// Operand types whose values a comparison relates exactly: equal types, or
/// the same exact domain at a different scale or unit.
pub(super) fn comparable(left: &DataType, right: &DataType) -> bool {
    left == right
        || (exact_numeric(left) && exact_numeric(right))
        || matches!(
            (left, right),
            (DataType::Timestamp { .. }, DataType::Timestamp { .. })
                | (DataType::Duration { .. }, DataType::Duration { .. })
        )
}

/// PostgreSQL's numeric: a declared Decimal(p,s) or an unconstrained Numeric.
fn exact_numeric(data: &DataType) -> bool {
    matches!(data, DataType::Decimal { .. } | DataType::Numeric)
}

/// The `numeric` comparison overload when any operand is an unconstrained
/// Numeric: it compares exact values across Decimal scales and Numeric.
/// Decimal-only comparisons keep the `decimal` overload.
pub(super) fn exact_numeric_overload(args: &[&BoundExpression]) -> Option<&'static str> {
    args.iter()
        .any(|argument| argument.value_type.data == DataType::Numeric)
        .then_some("numeric")
}

pub(super) fn equality_overload(data: &DataType) -> Option<&'static str> {
    Some(match data {
        DataType::Boolean => "boolean",
        DataType::Int32 => "int32",
        DataType::Text { .. } => "text_binary",
        _ => return ordering_overload(data),
    })
}

pub(super) fn ordering_overload(data: &DataType) -> Option<&'static str> {
    Some(match data {
        DataType::Int64 => "int64",
        DataType::Float64 => "float64",
        DataType::Decimal { .. } => "decimal",
        DataType::Numeric => "numeric",
        DataType::Date => "date",
        DataType::Timestamp { .. } => "timestamp",
        DataType::Duration { .. } => "duration",
        _ => return None,
    })
}

pub(super) fn bound_float_constant(
    expressions: &[BoundExpression],
    occurrence: OccurrenceId,
) -> Option<f64> {
    match &expressions[occurrence.0 as usize].kind {
        BoundExprKind::Literal {
            value: Literal::Float64(bits),
        } => Some(f64::from_bits(*bits)),
        BoundExprKind::Literal {
            value: Literal::Int32(value),
        } => Some(f64::from(*value)),
        BoundExprKind::Literal {
            value: Literal::Int64(value),
        } => Some(*value as f64),
        BoundExprKind::Call {
            operation: Operation::ToFloat64 | Operation::ToInt64,
            arguments,
            ..
        } => bound_float_constant(expressions, arguments[0]),
        _ => None,
    }
}

pub(super) fn bound_expression_fields(
    expressions: &[BoundExpression],
    root: OccurrenceId,
) -> BTreeSet<FieldId> {
    let mut fields = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(occurrence) = stack.pop() {
        if !seen.insert(occurrence) {
            continue;
        }
        match &expressions[occurrence.0 as usize].kind {
            BoundExprKind::Field { field } => {
                fields.insert(*field);
            }
            BoundExprKind::Call { arguments, .. } => stack.extend(arguments.iter().copied()),
            BoundExprKind::Literal { .. } | BoundExprKind::Parameter { .. } => {}
        }
    }
    fields
}

/// The geometry type a searched CASE over two geometry arms yields
/// ([`crate::functions::case_geometry_type`]).
pub(super) fn case_geometry_type(
    then_value: &BoundExpression,
    else_value: &BoundExpression,
) -> std::result::Result<DataType, &'static str> {
    let is_null = |value: &BoundExpression| {
        matches!(
            value.kind,
            BoundExprKind::Literal {
                value: Literal::Null
            }
        )
    };
    let (DataType::Geometry(then_type), DataType::Geometry(else_type)) =
        (&then_value.value_type.data, &else_value.value_type.data)
    else {
        unreachable!("both arms are Geometry")
    };
    crate::functions::case_geometry_type(
        then_type,
        is_null(then_value),
        else_type,
        is_null(else_value),
    )
    .map(DataType::Geometry)
}

/// The geometry type a COALESCE over geometry operands yields: the CASE
/// geometry rule ([`crate::functions::case_geometry_type`]) folded over the
/// operands in order, a NULL literal operand contributing no type.
pub(super) fn coalesce_geometry_type(
    operands: &[&BoundExpression],
) -> std::result::Result<DataType, &'static str> {
    let null = |value: &BoundExpression| {
        matches!(
            value.kind,
            BoundExprKind::Literal {
                value: Literal::Null
            }
        )
    };
    let geometry = |value: &BoundExpression| match &value.value_type.data {
        DataType::Geometry(geometry) => geometry.clone(),
        _ => unreachable!("every operand is Geometry"),
    };
    let mut result = geometry(operands[0]);
    let mut result_null = null(operands[0]);
    for operand in &operands[1..] {
        result = crate::functions::case_geometry_type(
            &result,
            result_null,
            &geometry(operand),
            null(operand),
        )?;
        result_null = result_null && null(operand);
    }
    Ok(DataType::Geometry(result))
}

pub(super) fn case_when_nullable(
    expressions: &[BoundExpression],
    arguments: &[OccurrenceId],
) -> bool {
    let then_value = &expressions[arguments[1].0 as usize];
    let else_value = &expressions[arguments[2].0 as usize];
    if then_value.value_type.nullable {
        return true;
    }
    if !else_value.value_type.nullable {
        return false;
    }

    let condition = &expressions[arguments[0].0 as usize];
    let BoundExprKind::Call {
        operation: Operation::Equal,
        arguments: equality,
        ..
    } = &condition.kind
    else {
        return true;
    };
    let guarded_value =
        if bound_float_constant(expressions, equality[1]).is_some_and(|value| value == 0.0) {
            equality[0]
        } else if bound_float_constant(expressions, equality[0]).is_some_and(|value| value == 0.0) {
            equality[1]
        } else {
            return true;
        };
    if expressions[guarded_value.0 as usize].value_type.nullable {
        return true;
    }

    let BoundExprKind::Call {
        operation: Operation::Divide,
        arguments: division,
        ..
    } = &else_value.kind
    else {
        return true;
    };
    if expressions[division[0].0 as usize].value_type.nullable {
        return true;
    }
    let BoundExprKind::Call {
        operation: Operation::NullIf,
        arguments: nullif,
        ..
    } = &expressions[division[1].0 as usize].kind
    else {
        return true;
    };
    if !bound_float_constant(expressions, nullif[1]).is_some_and(|value| value == 0.0)
        || !bound_expression_equivalent(expressions, guarded_value, nullif[0])
    {
        return true;
    }
    false
}

fn bound_expression_equivalent(
    expressions: &[BoundExpression],
    left: OccurrenceId,
    right: OccurrenceId,
) -> bool {
    let mut pending = vec![(left, right)];
    let mut visited = BTreeSet::new();
    while let Some((left, right)) = pending.pop() {
        if !visited.insert((left, right)) {
            continue;
        }
        let left = &expressions[left.0 as usize];
        let right = &expressions[right.0 as usize];
        if left.value_type != right.value_type {
            return false;
        }
        match (&left.kind, &right.kind) {
            (BoundExprKind::Field { field: left }, BoundExprKind::Field { field: right })
                if left == right => {}
            (BoundExprKind::Literal { value: left }, BoundExprKind::Literal { value: right })
                if left == right => {}
            (BoundExprKind::Parameter { name: left }, BoundExprKind::Parameter { name: right })
                if left == right => {}
            (
                BoundExprKind::Call {
                    operation: left_operation,
                    overload: left_overload,
                    arguments: left_arguments,
                    variant: left_variant,
                },
                BoundExprKind::Call {
                    operation: right_operation,
                    overload: right_overload,
                    arguments: right_arguments,
                    variant: right_variant,
                },
            ) if left_operation == right_operation
                && left_overload == right_overload
                && left_variant == right_variant
                && left_arguments.len() == right_arguments.len() =>
            {
                pending.extend(
                    left_arguments
                        .iter()
                        .copied()
                        .zip(right_arguments.iter().copied()),
                );
            }
            _ => return false,
        }
    }
    true
}
