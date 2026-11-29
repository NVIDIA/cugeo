// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact arithmetic overloads: PostgreSQL's int4/int8 and numeric `+`, `-`,
//! `*`, `/` and `%`, and the int4/int8 to numeric conversions they use.
//!
//! Owns: the overload name and result type of an exact arithmetic call from
//! its operand types, shared by the binder and the SQL frontend.
//! Does not own: Float64 arithmetic or its zero-divisor proof (binder),
//! SQL token parsing, frontend-local preprocessing, arithmetic conversion emission, or evaluation.
//! Typed common-type/comparison policy and finite numeric constants are shared here.
//!
//! A Decimal(p,s) holds PostgreSQL numeric values of display scale s and at
//! most 38 digits; a Numeric holds values whose display scale is per value
//! (AVG, numeric division) and whose coefficient has at most 154 decimal
//! digits. A Decimal result is chosen only when its precision, which bounds
//! every value it can hold, is at most 38; otherwise the result is Numeric:
//! - `+`, `-`: the larger operand scale; Decimal operands give
//!   Decimal(max(p1-s1, p2-s2) + max(s1, s2) + 1, max(s1, s2)).
//! - `*`: the sum of the operand scales; Decimal operands give
//!   Decimal(p1 + p2, s1 + s2).
//! - `%`: the larger operand scale; Decimal operands give
//!   Decimal(min(p1-s1, p2-s2) + max(s1, s2), max(s1, s2)).
//! - `/`: PostgreSQL select_div_scale, which depends on the operand values,
//!   so always Numeric.
//!
//! An operand that is Numeric makes the result Numeric. A Numeric result
//! whose coefficient does not fit 154 digits raises at evaluation.
use crate::{catalog::Operation, dto::DataType};

/// The largest Decimal precision (and coefficient digit count).
pub const MAX_DECIMAL_PRECISION: u8 = 38;

/// The overload of an exact arithmetic call over two integers of one width.
pub const INT32: &str = "int32_int32";
pub const INT64: &str = "int64_int64";
/// Two Decimals with a Decimal result.
pub const DECIMAL: &str = "decimal_decimal";
/// Two exact numerics (Decimal or Numeric) with a Numeric result.
pub const NUMERIC: &str = "numeric_numeric";

/// Whether `operation` has exact overloads.
pub fn is_exact_operation(operation: Operation) -> bool {
    matches!(
        operation,
        Operation::Add
            | Operation::Subtract
            | Operation::Multiply
            | Operation::Divide
            | Operation::Modulo
    )
}

/// The exact overload of `operation` over `left` and `right` and its result
/// type, or `None` when the operands are not two integers of one width or two
/// exact numerics.
pub fn exact_overload(
    operation: Operation,
    left: &DataType,
    right: &DataType,
) -> Option<(&'static str, DataType)> {
    if !is_exact_operation(operation) {
        return None;
    }
    match (left, right) {
        (DataType::Int32, DataType::Int32) => return Some((INT32, DataType::Int32)),
        (DataType::Int64, DataType::Int64) => return Some((INT64, DataType::Int64)),
        _ => {}
    }
    let numeric = |data: &DataType| matches!(data, DataType::Decimal { .. } | DataType::Numeric);
    if !numeric(left) || !numeric(right) {
        return None;
    }
    let (
        DataType::Decimal {
            precision: p1,
            scale: s1,
        },
        DataType::Decimal {
            precision: p2,
            scale: s2,
        },
    ) = (left, right)
    else {
        return Some((NUMERIC, DataType::Numeric));
    };
    let (p1, s1, p2, s2) = (
        u32::from(*p1),
        u32::from(*s1),
        u32::from(*p2),
        u32::from(*s2),
    );
    let scale = s1.max(s2);
    let (precision, scale) = match operation {
        Operation::Add | Operation::Subtract => ((p1 - s1).max(p2 - s2) + scale + 1, scale),
        Operation::Multiply => (p1 + p2, s1 + s2),
        Operation::Modulo => ((p1 - s1).min(p2 - s2) + scale, scale),
        _ => return Some((NUMERIC, DataType::Numeric)),
    };
    if precision > u32::from(MAX_DECIMAL_PRECISION) {
        return Some((NUMERIC, DataType::Numeric));
    }
    Some((
        DECIMAL,
        DataType::Decimal {
            precision: precision as u8,
            scale: scale as u8,
        },
    ))
}

/// The type of PostgreSQL's SUM over a Decimal(p,s): Decimal(38,s) when the
/// summands have at most 18 digits (no row count can carry such a sum past
/// 38 digits), else Numeric, whose coefficient may grow past 38 digits.
pub fn decimal_sum_type(precision: u8, scale: u8) -> DataType {
    if precision > 18 {
        DataType::Numeric
    } else {
        DataType::Decimal {
            precision: MAX_DECIMAL_PRECISION,
            scale,
        }
    }
}

/// PostgreSQL's implicit int4/int8 to numeric cast as a Decimal of scale 0
/// wide enough for every value of the type: Decimal(10,0) or Decimal(19,0).
pub fn integer_decimal(data: &DataType) -> Option<DataType> {
    let precision = match data {
        DataType::Int32 => 10,
        DataType::Int64 => 19,
        _ => return None,
    };
    Some(DataType::Decimal {
        precision,
        scale: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decimal(precision: u8, scale: u8) -> DataType {
        DataType::Decimal { precision, scale }
    }

    #[test]
    fn decimal_results_follow_postgresql_scales() {
        let fare = decimal(15, 5);
        assert_eq!(
            exact_overload(Operation::Add, &fare, &decimal(2, 0)),
            Some((DECIMAL, decimal(16, 5)))
        );
        assert_eq!(
            exact_overload(Operation::Multiply, &fare, &fare),
            Some((DECIMAL, decimal(30, 10)))
        );
        assert_eq!(
            exact_overload(Operation::Multiply, &decimal(38, 20), &decimal(30, 19)),
            Some((NUMERIC, DataType::Numeric))
        );
        assert_eq!(
            exact_overload(Operation::Subtract, &decimal(38, 0), &decimal(38, 2)),
            Some((NUMERIC, DataType::Numeric))
        );
        assert_eq!(
            exact_overload(Operation::Subtract, &decimal(36, 0), &decimal(36, 1)),
            Some((DECIMAL, decimal(38, 1)))
        );
        assert_eq!(
            exact_overload(Operation::Multiply, &decimal(30, 10), &fare),
            Some((NUMERIC, DataType::Numeric))
        );
        assert_eq!(
            exact_overload(Operation::Multiply, &decimal(23, 10), &fare),
            Some((DECIMAL, decimal(38, 15)))
        );
        assert_eq!(
            exact_overload(Operation::Modulo, &fare, &decimal(2, 1)),
            Some((DECIMAL, decimal(6, 5)))
        );
        assert_eq!(
            exact_overload(Operation::Divide, &fare, &fare),
            Some((NUMERIC, DataType::Numeric))
        );
        assert_eq!(
            exact_overload(Operation::Add, &DataType::Numeric, &fare),
            Some((NUMERIC, DataType::Numeric))
        );
    }

    #[test]
    fn integers_keep_their_width_and_mixed_operands_have_no_overload() {
        for operation in [
            Operation::Add,
            Operation::Subtract,
            Operation::Multiply,
            Operation::Divide,
            Operation::Modulo,
        ] {
            assert_eq!(
                exact_overload(operation, &DataType::Int32, &DataType::Int32),
                Some((INT32, DataType::Int32))
            );
            assert_eq!(
                exact_overload(operation, &DataType::Int64, &DataType::Int64),
                Some((INT64, DataType::Int64))
            );
            assert_eq!(
                exact_overload(operation, &DataType::Int32, &DataType::Int64),
                None
            );
            assert_eq!(
                exact_overload(operation, &DataType::Int64, &decimal(15, 5)),
                None
            );
            assert_eq!(
                exact_overload(operation, &DataType::Float64, &DataType::Float64),
                None
            );
        }
        assert_eq!(integer_decimal(&DataType::Int64), Some(decimal(19, 0)));
    }
}

mod coercion;
mod constants;
pub use coercion::*;
pub use constants::*;
