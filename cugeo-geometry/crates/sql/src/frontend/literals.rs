// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact PostgreSQL input of numeric, date, timestamp and interval constants.
//!
//! Each parser admits a bounded subset of the PostgreSQL input syntax whose
//! value it represents exactly, and rejects the rest instead of rounding.
//! Date and timestamp input lives in `literals/datetime.rs`; interval input
//! in `literals/interval.rs`; integer input and numerals rounded to integers
//! in `literals/integers.rs`; the verdict of the numeric and float8 input
//! functions, which tells invalid and out-of-range text from text a parser
//! does not admit, in `literals/input_verdict.rs`.
use super::ast::sql_trim;

mod datetime;
mod input_verdict;
mod integers;
mod interval;

pub(super) use datetime::{date_constant, timestamp_constant, DateTimeError};
pub(super) use input_verdict::{float8_verdict, numeric_verdict, InputVerdict};
pub(super) use integers::{exact_numeral, integer_input, rounded_numeral, IntegerInputError};
pub(super) use interval::{duration_micros, interval_constant};

use cugeo_geometry_plan::arithmetic::{decimal_from_parts, DecimalConstructionError, ExactDecimal};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DecimalInputError {
    Lexical(&'static str),
    Construction(DecimalConstructionError),
}

/// PostgreSQL `numeric_in` for finite values with at most 38 digits and a
/// scale of at most 38: `[+-]digits[.digits][e[+-]digits]`.
pub(super) fn decimal_constant(text: &str) -> Result<ExactDecimal, DecimalInputError> {
    const SYNTAX: DecimalInputError = DecimalInputError::Lexical(
        "numeric input must be [+-]digits[.digits][e[+-]digits] with an exponent within 1000",
    );
    let text = sql_trim(text);
    let (negative, text) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let (mantissa, exponent) = match text.find(['e', 'E']) {
        Some(index) => (&text[..index], Some(&text[index + 1..])),
        None => (text, None),
    };
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if integer.len() + fraction.len() == 0
        || !integer
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return Err(SYNTAX);
    }
    let exponent = match exponent {
        None => 0i64,
        Some(exponent) => exponent.parse::<i64>().map_err(|_| SYNTAX)?,
    };
    if !(-1000..=1000).contains(&exponent) {
        return Err(SYNTAX);
    }
    let exponent = exponent
        .checked_sub(i64::try_from(fraction.len()).map_err(|_| SYNTAX)?)
        .ok_or(SYNTAX)?;
    decimal_from_parts(negative, &format!("{integer}{fraction}"), exponent)
        .map_err(DecimalInputError::Construction)
}

const MICROS_PER_SECOND: i128 = 1_000_000;
const MICROS_PER_DAY: i128 = 86_400 * MICROS_PER_SECOND;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimal_constants_are_exact() {
        let d = |text| decimal_constant(text).map(|d| (d.unscaled, d.precision, d.scale));
        assert_eq!(d("0.0001"), Ok(("1".into(), 4, 4)));
        assert_eq!(d("-12.340"), Ok(("-12340".into(), 5, 3)));
        assert_eq!(d("5"), Ok(("5".into(), 1, 0)));
        assert_eq!(d("-0.0"), Ok(("0".into(), 1, 1)));
        assert_eq!(d("1.5e2"), Ok(("150".into(), 3, 0)));
        assert_eq!(d("25e-3"), Ok(("25".into(), 3, 3)));
        assert_eq!(d(" +7 "), Ok(("7".into(), 1, 0)));
        for bad in ["", ".", "NaN", "1e", "1.2.3", "Infinity", &"9".repeat(39)] {
            assert!(decimal_constant(bad).is_err(), "{bad}");
        }
    }
}
