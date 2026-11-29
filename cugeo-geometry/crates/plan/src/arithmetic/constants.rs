// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{catalog::Operation, DataType, Literal, ValueType};
use serde::Serialize;
use std::fmt;

/// Finite decimal construction failures, independent of SQL spelling or execution admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum DecimalConstructionError {
    MalformedParts,
    PrecisionOrScaleOutOfBounds,
    ResourceLimit,
}
impl fmt::Display for DecimalConstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MalformedParts => "invalid finite decimal parts",
            Self::PrecisionOrScaleOutOfBounds => "decimal precision or scale exceeds 38",
            Self::ResourceLimit => "decimal construction allocation exhausted",
        })
    }
}
impl std::error::Error for DecimalConstructionError {}

/// Canonical signed coefficient and retained fractional scale, with precision at most 38.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactDecimal {
    pub unscaled: String,
    pub precision: u8,
    pub scale: u8,
}

/// Owned canonical literal, including its declared type; no frontend or graph identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedLiteral {
    pub value: Literal,
    pub value_type: ValueType,
}

/// One operand's emission: keep it, replace it, or call one canonical conversion.
/// A call with an argument replaces the source with that literal before conversion.
/// Its optional exact descriptor survives emission for subsequent typed promotion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OperandRecipe {
    Identity,
    Replace(TypedLiteral),
    Call {
        operation: Operation,
        argument: Option<TypedLiteral>,
        result_type: ValueType,
        exact: Option<TypedLiteral>,
    },
}

/// Normalize finite `digits * 10^decimal_exponent`, applying `negative` only to nonzero.
/// Digits are nonempty ASCII digits without tokens. Fractional trailing scale is retained;
/// precision is max(coefficient digits, scale, 1). Expansion is checked before allocation.
///
/// # Errors
/// Returns `MalformedParts` for empty/non-digit input, `PrecisionOrScaleOutOfBounds`
/// when precision or scale exceeds 38, and `ResourceLimit` if allocation fails.
pub fn decimal_from_parts(
    negative: bool,
    digits: &str,
    decimal_exponent: i64,
) -> Result<ExactDecimal, DecimalConstructionError> {
    use DecimalConstructionError::*;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(MalformedParts);
    }
    let digits = digits.trim_start_matches('0');
    let zero = digits.is_empty();
    let scale = if decimal_exponent < 0 {
        decimal_exponent
            .checked_neg()
            .ok_or(PrecisionOrScaleOutOfBounds)?
    } else {
        0
    };
    let expansion = if zero { 0 } else { decimal_exponent.max(0) };
    let length = i64::try_from(digits.len().max(1))
        .map_err(|_| PrecisionOrScaleOutOfBounds)?
        .checked_add(expansion)
        .ok_or(PrecisionOrScaleOutOfBounds)?;
    let precision = length.max(scale);
    if precision > i64::from(super::MAX_DECIMAL_PRECISION) {
        return Err(PrecisionOrScaleOutOfBounds);
    }
    let mut unscaled = String::new();
    unscaled
        .try_reserve_exact(length as usize + usize::from(negative && !zero))
        .map_err(|_| ResourceLimit)?;
    if negative && !zero {
        unscaled.push('-');
    }
    unscaled.push_str(if zero { "0" } else { digits });
    unscaled.extend(std::iter::repeat_n('0', expansion as usize));
    Ok(ExactDecimal {
        unscaled,
        precision: precision as u8,
        scale: scale as u8,
    })
}

/// Validate the canonical coefficient against the requested Decimal type. Only Decimal(19,0)
/// inside int8 uses ToDecimal(Int64); wider declared types retain their exact literal type.
///
/// # Errors
/// Returns `MalformedParts` for a noncanonical coefficient or
/// `PrecisionOrScaleOutOfBounds` when the coefficient does not fit its declared type.
pub fn reify_exact_decimal(
    decimal: &ExactDecimal,
) -> Result<OperandRecipe, DecimalConstructionError> {
    let ExactDecimal {
        unscaled,
        precision,
        scale,
    } = decimal;
    validate_decimal_literal(unscaled, *precision, *scale)?;
    let result_type = ValueType::decimal(*precision, *scale, false);
    if *precision == 19 && *scale == 0 {
        if let Ok(value) = unscaled.parse::<i64>() {
            return Ok(OperandRecipe::Call {
                operation: Operation::ToDecimal,
                argument: Some(TypedLiteral {
                    value: Literal::Int64(value),
                    value_type: ValueType::int64(false),
                }),
                exact: Some(TypedLiteral {
                    value: Literal::Decimal(unscaled.clone()),
                    value_type: result_type.clone(),
                }),
                result_type,
            });
        }
    }
    Ok(OperandRecipe::Replace(TypedLiteral {
        value: Literal::Decimal(unscaled.clone()),
        value_type: result_type,
    }))
}

/// Convert a validated numeric literal to float8, nearest/ties-even. Float64 preserves every
/// IEEE bit, including NaN payloads and signed zero. NULL stays typed NULL; no lexical parsing
/// of unknown strings or execution admission occurs here.
///
/// # Errors
/// Returns a `ContractViolation`/`LiteralType` coercion error when the literal
/// does not match its numeric type or cannot be converted.
pub fn literal_to_float64(
    value: &Literal,
    ty: &ValueType,
) -> Result<TypedLiteral, super::OperandCoercionError> {
    let invalid = || super::coercion::literal_type_error(&ty.data);
    if !numeric_literal_valid(value, ty) {
        return Err(invalid());
    }
    let value = match value {
        Literal::Null => Literal::Null,
        Literal::Float64(bits) => Literal::Float64(*bits),
        Literal::Int32(value) => Literal::Float64(f64::from(*value).to_bits()),
        Literal::Int64(value) => Literal::Float64((*value as f64).to_bits()),
        Literal::Decimal(unscaled) => {
            let DataType::Decimal { scale, .. } = ty.data else {
                return Err(invalid());
            };
            Literal::Float64(
                format!("{unscaled}e-{scale}")
                    .parse::<f64>()
                    .map_err(|_| invalid())?
                    .to_bits(),
            )
        }
        _ => return Err(invalid()),
    };
    Ok(TypedLiteral {
        value,
        value_type: ValueType::float64(ty.nullable),
    })
}

pub(super) fn numeric_literal_valid(value: &Literal, ty: &ValueType) -> bool {
    let numeric = matches!(
        ty.data,
        DataType::Int32
            | DataType::Int64
            | DataType::Float64
            | DataType::Decimal { .. }
            | DataType::Numeric
    );
    numeric && crate::validation::literal_matches_type(value, ty)
}

/// Digits of a canonical unscaled decimal coefficient: no plus sign, no
/// leading zeros, and no sign on zero.
fn decimal_coefficient_digits(unscaled: &str) -> Option<usize> {
    let digits = unscaled.strip_prefix('-').unwrap_or(unscaled);
    let canonical = !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
        && (digits == "0" || !digits.starts_with('0'))
        && !(digits == "0" && unscaled.starts_with('-'));
    canonical.then_some(digits.len())
}

pub(crate) fn validate_decimal_literal(
    unscaled: &str,
    precision: u8,
    scale: u8,
) -> Result<(), DecimalConstructionError> {
    use DecimalConstructionError::*;
    if !crate::validation::decimal_type_valid(precision, scale) {
        return Err(PrecisionOrScaleOutOfBounds);
    }
    let digits = decimal_coefficient_digits(unscaled).ok_or(MalformedParts)?;
    if digits > usize::from(precision) {
        return Err(PrecisionOrScaleOutOfBounds);
    }
    Ok(())
}
