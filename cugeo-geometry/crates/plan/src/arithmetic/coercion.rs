// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    decimal_from_parts, literal_to_float64, reify_exact_decimal, OperandRecipe, TypedLiteral,
};
use crate::{catalog::Operation, DataType, Literal, ValueType};
use serde::Serialize;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum CoercionMode {
    CommonType,
    Equality,
    Ordering,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum OperandCoercionCode {
    UnadmittedType,
    TypeMismatch,
    Unsupported,
    ContractViolation,
    ResourceLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum OperandCoercionReason {
    Opaque,
    NoCommonType,
    Equality,
    Ordering,
    Arity,
    LiteralType,
    Allocation,
    Construction,
}

/// Complete policy rejection: source operand positions/types, entry mode and deciding reason.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct OperandCoercionError {
    pub code: OperandCoercionCode,
    pub mode: CoercionMode,
    pub reason: OperandCoercionReason,
    pub index: Option<usize>,
    pub types: Vec<DataType>,
    /// Original finite construction/reification cause, when that operation rejects.
    pub construction: Option<super::DecimalConstructionError>,
}
impl fmt::Display for OperandCoercionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?}: {:?} {:?} at {:?}",
            self.code, self.mode, self.reason, self.index
        )
    }
}
impl std::error::Error for OperandCoercionError {}

/// A canonical operand and its exact source literal, even when its emitted form is a call.
#[derive(Clone, Copy)]
pub struct TypedOperand<'a> {
    pub value_type: &'a ValueType,
    pub literal: Option<&'a Literal>,
}

/// PostgreSQL type category; opaque types have no admitted category.
pub fn type_category(data: &DataType) -> Option<char> {
    Some(match data {
        DataType::Boolean => 'B',
        DataType::Int32
        | DataType::Int64
        | DataType::Float64
        | DataType::Decimal { .. }
        | DataType::Numeric => 'N',
        DataType::Text { .. } => 'S',
        DataType::Date | DataType::Timestamp { .. } => 'D',
        DataType::Duration { .. } => 'T',
        DataType::Binary | DataType::Geometry(_) | DataType::Geography(_) => 'U',
        DataType::Opaque { .. } => return None,
    })
}

/// Opaque admission precedes category mismatch when common types disagree.
pub fn unadmitted_type(types: &[&DataType], mode: CoercionMode) -> Option<OperandCoercionError> {
    let index = types
        .iter()
        .position(|data| type_category(data).is_none())?;
    Some(error(
        types,
        mode,
        OperandCoercionCode::UnadmittedType,
        OperandCoercionReason::Opaque,
        Some(index),
    ))
}

/// Classify a failed common-type selection, independently of frontend presentation.
pub fn no_common_type(types: &[&DataType], mode: CoercionMode) -> OperandCoercionError {
    if types.is_empty() {
        return error(
            types,
            mode,
            OperandCoercionCode::ContractViolation,
            OperandCoercionReason::Arity,
            None,
        );
    }
    if let Some(error) = unadmitted_type(types, mode) {
        return error;
    }
    let category = types.first().and_then(|data| type_category(data));
    let code = if types.iter().any(|data| type_category(data) != category) {
        OperandCoercionCode::TypeMismatch
    } else {
        OperandCoercionCode::Unsupported
    };
    error(types, mode, code, OperandCoercionReason::NoCommonType, None)
}

fn error(
    types: &[&DataType],
    mode: CoercionMode,
    code: OperandCoercionCode,
    reason: OperandCoercionReason,
    index: Option<usize>,
) -> OperandCoercionError {
    OperandCoercionError {
        code,
        mode,
        reason,
        index,
        types: types.iter().map(|data| (*data).clone()).collect(),
        construction: None,
    }
}
fn construction_error(
    types: &[&DataType],
    mode: CoercionMode,
    index: usize,
    cause: super::DecimalConstructionError,
) -> OperandCoercionError {
    use super::DecimalConstructionError as C;
    let (code, reason) = match cause {
        C::ResourceLimit => (
            OperandCoercionCode::ResourceLimit,
            OperandCoercionReason::Allocation,
        ),
        C::PrecisionOrScaleOutOfBounds => (
            OperandCoercionCode::Unsupported,
            OperandCoercionReason::Construction,
        ),
        C::MalformedParts => (
            OperandCoercionCode::ContractViolation,
            OperandCoercionReason::Construction,
        ),
    };
    OperandCoercionError {
        construction: Some(cause),
        ..error(types, mode, code, reason, Some(index))
    }
}

pub(super) fn literal_type_error(data: &DataType) -> OperandCoercionError {
    error(
        &[data],
        CoercionMode::CommonType,
        OperandCoercionCode::ContractViolation,
        OperandCoercionReason::LiteralType,
        Some(0),
    )
}

/// The PostgreSQL numeric promotion order used by coercion and frontend type hints.
pub fn numeric_rank(data: &DataType) -> Option<u8> {
    Some(match data {
        DataType::Int32 => 0,
        DataType::Int64 => 1,
        DataType::Decimal { .. } | DataType::Numeric => 2,
        DataType::Float64 => 3,
        _ => return None,
    })
}

/// Select owned coercions after frontend-local temporal/geometry preprocessing. CommonType
/// needs at least one operand, Equality at least two, Ordering exactly two. Plain CommonType
/// imposes no comparison admission; exact scales/temporal units are never rescaled here.
///
/// # Errors
/// Returns typed arity/literal contract violations, incompatible common-type
/// errors, unsupported comparison types or conversions, or decimal construction
/// failures. The error retains the operand index and construction cause where applicable.
pub fn operand_coercions(
    operands: &[TypedOperand<'_>],
    mode: CoercionMode,
) -> Result<Vec<OperandRecipe>, OperandCoercionError> {
    use OperandCoercionCode::*;
    use OperandCoercionReason as Reason;
    let types: Vec<_> = operands.iter().map(|o| &o.value_type.data).collect();
    let fail = |code, reason, index| error(&types, mode, code, reason, index);
    if match mode {
        CoercionMode::CommonType => operands.is_empty(),
        CoercionMode::Equality => operands.len() < 2,
        CoercionMode::Ordering => operands.len() != 2,
    } {
        return Err(fail(ContractViolation, Reason::Arity, None));
    }
    for (index, operand) in operands.iter().enumerate() {
        if let Some(literal) = operand.literal {
            let valid = crate::validation::literal_matches_type(literal, operand.value_type);
            if !valid {
                return Err(fail(ContractViolation, Reason::LiteralType, Some(index)));
            }
        }
    }
    let numeric = types.iter().all(|data| numeric_rank(data).is_some());
    if !numeric
        && !types.iter().all(|data| {
            *data == types[0]
                || matches!(
                    (types[0], *data),
                    (DataType::Timestamp { .. }, DataType::Timestamp { .. })
                        | (DataType::Duration { .. }, DataType::Duration { .. })
                )
        })
    {
        return Err(no_common_type(&types, mode));
    }
    let target = if numeric {
        types.iter().filter_map(|data| numeric_rank(data)).max()
    } else {
        None
    };
    if mode == CoercionMode::Ordering {
        if let Some(error) = unadmitted_type(&types, mode) {
            return Err(error);
        }
        if !numeric
            && !matches!(
                types[0],
                DataType::Date | DataType::Timestamp { .. } | DataType::Duration { .. }
            )
        {
            return Err(fail(Unsupported, Reason::Ordering, Some(0)));
        }
    } else if mode == CoercionMode::Equality
        && !numeric
        && !matches!(
            types[0],
            DataType::Boolean
                | DataType::Text { .. }
                | DataType::Date
                | DataType::Timestamp { .. }
                | DataType::Duration { .. }
        )
    {
        return Err(fail(Unsupported, Reason::Equality, Some(0)));
    }
    let mut recipes = Vec::new();
    recipes
        .try_reserve_exact(operands.len())
        .map_err(|_| fail(ResourceLimit, Reason::Allocation, None))?;
    for (index, operand) in operands.iter().enumerate() {
        let own = numeric_rank(&operand.value_type.data);
        let call = |operation, result_type: ValueType| {
            let exact = match (operation, operand.literal) {
                (Operation::ToInt64, Some(Literal::Int32(value))) => Some(TypedLiteral {
                    value: Literal::Int64(i64::from(*value)),
                    value_type: result_type.clone(),
                }),
                (_, Some(Literal::Null)) => Some(TypedLiteral {
                    value: Literal::Null,
                    value_type: result_type.clone(),
                }),
                _ => None,
            };
            OperandRecipe::Call {
                operation,
                argument: None,
                result_type,
                exact,
            }
        };
        let recipe = if target == own && !(mode == CoercionMode::Ordering && own == Some(0)) {
            OperandRecipe::Identity
        } else {
            match target {
                Some(0 | 1) => call(
                    Operation::ToInt64,
                    ValueType::int64(operand.value_type.nullable),
                ),
                Some(2) => match operand.literal {
                    Some(Literal::Null) => OperandRecipe::Replace(TypedLiteral {
                        value: Literal::Null,
                        value_type: ValueType::decimal(1, 0, true),
                    }),
                    Some(Literal::Int32(_) | Literal::Int64(_)) => {
                        let text = match operand.literal.unwrap() {
                            Literal::Int32(v) => v.to_string(),
                            Literal::Int64(v) => v.to_string(),
                            _ => unreachable!(),
                        };
                        let decimal = decimal_from_parts(
                            text.starts_with('-'),
                            text.trim_start_matches('-'),
                            0,
                        )
                        .map_err(|cause| construction_error(&types, mode, index, cause))?;
                        reify_exact_decimal(&decimal)
                            .map_err(|cause| construction_error(&types, mode, index, cause))?
                    }
                    _ => call(
                        Operation::ToNumeric,
                        ValueType::numeric(operand.value_type.nullable),
                    ),
                },
                Some(3) => match operand.literal {
                    Some(literal) => OperandRecipe::Replace(
                        literal_to_float64(literal, operand.value_type).map_err(|mut error| {
                            error.mode = mode;
                            error.index = Some(index);
                            error.types = types.iter().map(|data| (*data).clone()).collect();
                            error
                        })?,
                    ),
                    None => call(
                        Operation::ToFloat64,
                        ValueType::float64(operand.value_type.nullable),
                    ),
                },
                _ => return Err(no_common_type(&types, mode)),
            }
        };
        recipes.push(recipe);
    }
    Ok(recipes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructor_errors_retain_cause_and_policy_context() {
        use super::super::DecimalConstructionError as C;
        for (cause, code) in [
            (C::ResourceLimit, OperandCoercionCode::ResourceLimit),
            (
                C::PrecisionOrScaleOutOfBounds,
                OperandCoercionCode::Unsupported,
            ),
            (C::MalformedParts, OperandCoercionCode::ContractViolation),
        ] {
            let types = [&DataType::Int64, &DataType::Numeric];
            let error = construction_error(&types, CoercionMode::Equality, 0, cause);
            assert_eq!(error.code, code);
            assert_eq!(error.construction, Some(cause));
            assert_eq!((error.mode, error.index), (CoercionMode::Equality, Some(0)));
            assert_eq!(error.types, vec![DataType::Int64, DataType::Numeric]);
        }
    }
}
