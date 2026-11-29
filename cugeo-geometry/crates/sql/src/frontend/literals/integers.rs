// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL 17 integer input and numeric-to-integer rounding of constant
//! text.
//!
//! Owns: `integer_input` (`int4in`/`int8in`, `pg_strtoint32/64_safe`:
//! blanks, a sign, decimal digits or 0x/0o/0b digits with single
//! underscores between them) and `rounded_numeral` (a `numeric_in` numeral
//! rounded half away from zero to an integer, as the numeric to int8 cast
//! does). Does not own: deciding which input a constant takes (its callers).
use super::super::ast::sql_trim;

/// Why integer text has no value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend) enum IntegerInputError {
    /// `invalid input syntax for type ...` (22P02).
    Syntax,
    /// `value "..." is out of range for type ...` (22003).
    Range,
}

/// `text` read as PostgreSQL's integer input of a `bits`-bit integer (32
/// or 64): surrounding blanks, an optional sign, then decimal digits or
/// 0x/0o/0b and digits of that base, single underscores between digits. As
/// PostgreSQL, a value past the range while its digits are read is out of
/// range even when invalid text follows.
pub(in crate::frontend) fn integer_input(text: &str, bits: u32) -> Result<i64, IntegerInputError> {
    use IntegerInputError::{Range, Syntax};
    debug_assert!(bits == 32 || bits == 64);
    let bytes = text.as_bytes();
    let blank = |b: u8| b == b' ' || (b'\t'..=b'\r').contains(&b);
    let mut at = 0;
    while at < bytes.len() && blank(bytes[at]) {
        at += 1;
    }
    let negative = match bytes.get(at) {
        Some(b'-') => {
            at += 1;
            true
        }
        Some(b'+') => {
            at += 1;
            false
        }
        _ => false,
    };
    let prefixed = |letter: u8| {
        bytes.get(at) == Some(&b'0')
            && bytes.get(at + 1).map(u8::to_ascii_lowercase) == Some(letter)
    };
    let base: u64 = if prefixed(b'x') {
        16
    } else if prefixed(b'o') {
        8
    } else if prefixed(b'b') {
        2
    } else {
        10
    };
    if base != 10 {
        at += 2;
    }
    let digit = |b: Option<&u8>| -> Option<u64> {
        let value = (*b? as char).to_digit(16)? as u64;
        (value < base).then_some(value)
    };
    let first = at;
    let limit = (1u64 << (bits - 1)) / base;
    let mut value: u64 = 0;
    loop {
        if let Some(d) = digit(bytes.get(at)) {
            if value > limit {
                return Err(Range);
            }
            value = value * base + d;
            at += 1;
        } else if bytes.get(at) == Some(&b'_') {
            // Decimal digits may not start with an underscore; any
            // underscore must be followed by a digit.
            if base == 10 && at == first {
                return Err(Syntax);
            }
            at += 1;
            if digit(bytes.get(at)).is_none() {
                return Err(Syntax);
            }
        } else {
            break;
        }
    }
    if at == first {
        return Err(Syntax);
    }
    while at < bytes.len() && blank(bytes[at]) {
        at += 1;
    }
    if at != bytes.len() {
        return Err(Syntax);
    }
    let bound = 1u64 << (bits - 1);
    if negative {
        if value > bound {
            return Err(Range);
        }
        Ok((value as i128).wrapping_neg() as i64)
    } else if value >= bound {
        Err(Range)
    } else {
        Ok(value as i64)
    }
}

/// Digits with single underscores between them (`numeric_in`), without
/// the underscores; `None` for any other text. Empty text is `Some("")`.
fn numeral_digits(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut digits = String::with_capacity(bytes.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_digit() {
            digits.push(b as char);
        } else if b == b'_'
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
        {
        } else {
            return None;
        }
    }
    Some(digits)
}

/// A decimal numeral `[+-]digits[.digits][e[+-]digits]` (blanks around it,
/// single underscores between digits), exactly: (negative, significant
/// digits without leading zeros, exponent), the value being digits ×
/// 10^exponent (zero has no digits). `None` for any other text or an
/// exponent beyond numeric's 1000.
pub(in crate::frontend) fn exact_numeral(text: &str) -> Option<(bool, String, i64)> {
    let (negative, whole_digits, fraction_digits, exponent) = numeral_parts(text)?;
    let digits = format!("{whole_digits}{fraction_digits}");
    let digits = digits.trim_start_matches('0').to_owned();
    Some((negative, digits, exponent - fraction_digits.len() as i64))
}

/// The sign, whole digits, fraction digits and exponent of a numeral.
fn numeral_parts(text: &str) -> Option<(bool, String, String, i64)> {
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
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let whole_digits = numeral_digits(whole)?;
    let fraction_digits = numeral_digits(fraction)?;
    if whole_digits.is_empty() && fraction_digits.is_empty() {
        return None;
    }
    let exponent = match exponent {
        None => 0i64,
        Some(exponent) => {
            let (sign, digits) = match exponent.as_bytes().first() {
                Some(b'-') => (-1, &exponent[1..]),
                Some(b'+') => (1, &exponent[1..]),
                _ => (1, exponent),
            };
            let digits = numeral_digits(digits).filter(|d| !d.is_empty())?;
            let value = digits.parse::<i64>().ok().filter(|v| *v <= 1000)?;
            sign * value
        }
    };
    Some((negative, whole_digits, fraction_digits, exponent))
}

/// A decimal numeral `[+-]digits[.digits][e[+-]digits]` (blanks around it,
/// single underscores between digits) rounded half away from zero to an
/// integer: `None` when the text has another form (or an exponent beyond
/// numeric's 1000), `Some(Err(()))` beyond the bigint range.
pub(in crate::frontend) fn rounded_numeral(text: &str) -> Option<Result<i64, ()>> {
    let (negative, whole_digits, fraction_digits, exponent) = numeral_parts(text)?;
    let digits = format!("{whole_digits}{fraction_digits}");
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return Some(Ok(0));
    }
    // value = digits * 10^shift; `integers` digits lie before the point.
    let shift = exponent - fraction_digits.len() as i64;
    let integers = digits.len() as i64 + shift;
    if integers > 19 {
        return Some(Err(()));
    }
    let mut magnitude: i128 = if shift >= 0 {
        format!("{digits}{}", "0".repeat(shift as usize))
            .parse()
            .expect("at most 19 digits")
    } else if integers > 0 {
        digits[..integers as usize]
            .parse()
            .expect("at most 19 digits")
    } else {
        0
    };
    let first_dropped = match integers {
        i if shift >= 0 || i < 0 => b'0',
        i => digits.as_bytes()[i as usize],
    };
    if first_dropped >= b'5' {
        magnitude += 1;
    }
    Some(i64::try_from(if negative { -magnitude } else { magnitude }).map_err(|_| ()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use IntegerInputError::{Range, Syntax};

    /// PostgreSQL 17.5: `'text'::int8` and `'text'::int4`.
    #[test]
    fn integer_input_matches_postgresql() {
        // (text, as int8, as int4)
        type Read = Result<i64, IntegerInputError>;
        let cases: &[(&str, Read, Read)] = &[
            ("5", Ok(5), Ok(5)),
            (" 5 ", Ok(5), Ok(5)),
            ("+5", Ok(5), Ok(5)),
            ("-5", Ok(-5), Ok(-5)),
            ("0x10", Ok(16), Ok(16)),
            ("0X1f", Ok(31), Ok(31)),
            ("0o17", Ok(15), Ok(15)),
            ("0b101", Ok(5), Ok(5)),
            ("1_000", Ok(1000), Ok(1000)),
            ("1__0", Err(Syntax), Err(Syntax)),
            ("_1", Err(Syntax), Err(Syntax)),
            ("1_", Err(Syntax), Err(Syntax)),
            ("0x_1", Ok(1), Ok(1)),
            ("0x", Err(Syntax), Err(Syntax)),
            ("0x1_", Err(Syntax), Err(Syntax)),
            ("-0x10", Ok(-16), Ok(-16)),
            ("+0b1", Ok(1), Ok(1)),
            ("", Err(Syntax), Err(Syntax)),
            (" ", Err(Syntax), Err(Syntax)),
            ("-", Err(Syntax), Err(Syntax)),
            ("+", Err(Syntax), Err(Syntax)),
            ("1.5", Err(Syntax), Err(Syntax)),
            ("1e3", Err(Syntax), Err(Syntax)),
            ("abc", Err(Syntax), Err(Syntax)),
            ("5x", Err(Syntax), Err(Syntax)),
            ("\t7\n", Ok(7), Ok(7)),
            ("9223372036854775807", Ok(i64::MAX), Err(Range)),
            ("9223372036854775808", Err(Range), Err(Range)),
            ("-9223372036854775808", Ok(i64::MIN), Err(Range)),
            ("-9223372036854775809", Err(Range), Err(Range)),
            ("99999999999999999999abc", Err(Range), Err(Range)),
            ("0x7FFFFFFFFFFFFFFF", Ok(i64::MAX), Err(Range)),
            ("0x8000000000000000", Err(Range), Err(Range)),
            ("-0x8000000000000000", Ok(i64::MIN), Err(Range)),
            ("0o777777777777777777777", Ok(i64::MAX), Err(Range)),
            ("0o1000000000000000000000", Err(Range), Err(Range)),
            ("2147483647", Ok(2147483647), Ok(2147483647)),
            ("2147483648", Ok(2147483648), Err(Range)),
            ("-2147483648", Ok(-2147483648), Ok(-2147483648)),
            ("-2147483649", Ok(-2147483649), Err(Range)),
            ("0_5", Ok(5), Ok(5)),
            ("00012", Ok(12), Ok(12)),
            ("1 2", Err(Syntax), Err(Syntax)),
            ("0b", Err(Syntax), Err(Syntax)),
            ("0b2", Err(Syntax), Err(Syntax)),
            ("1_000_000", Ok(1000000), Ok(1000000)),
            ("0x1__2", Err(Syntax), Err(Syntax)),
            ("\u{661}", Err(Syntax), Err(Syntax)),
        ];
        for (text, bigint, integer) in cases {
            assert_eq!(integer_input(text, 64), *bigint, "int8 {text:?}");
            assert_eq!(integer_input(text, 32), *integer, "int4 {text:?}");
        }
    }

    /// PostgreSQL 17.5: `'text'::numeric::int8` (`None`: not a numeral
    /// `numeric_in` reads, or one this parser leaves to the caller).
    #[test]
    fn rounded_numerals_match_postgresql() {
        let cases: &[(&str, Option<Result<i64, ()>>)] = &[
            ("1_000.5", Some(Ok(1001))),
            ("1.0_5", Some(Ok(1))),
            ("1_e3", None),
            ("1e1_0", Some(Ok(10_000_000_000))),
            (".5", Some(Ok(1))),
            ("5.", Some(Ok(5))),
            ("+.5e1", Some(Ok(5))),
            ("-2.5", Some(Ok(-3))),
            (" 2.5 ", Some(Ok(3))),
            ("1e-1", Some(Ok(0))),
            ("0.5e0", Some(Ok(1))),
            ("25e-1", Some(Ok(3))),
            ("-0.5", Some(Ok(-1))),
            ("-0.4", Some(Ok(0))),
            ("1.5e", None),
            ("e5", None),
            (".", None),
            ("1._5", None),
            ("1_.5", None),
            ("9223372036854775807.4999", Some(Ok(i64::MAX))),
            ("9223372036854775807.5", Some(Err(()))),
            ("-9223372036854775808.4", Some(Ok(i64::MIN))),
            ("-9223372036854775808.5", Some(Err(()))),
            ("1e19", Some(Err(()))),
            ("1e100", Some(Err(()))),
            ("0e999", Some(Ok(0))),
            ("5e-1", Some(Ok(1))),
            ("4.9999e-1", Some(Ok(0))),
            ("1E+2", Some(Ok(100))),
            ("1e1.5", None),
            ("-0", Some(Ok(0))),
            ("00.50", Some(Ok(1))),
            ("0x10", None),
            ("NaN", None),
        ];
        for (text, expected) in cases {
            assert_eq!(rounded_numeral(text), *expected, "{text:?}");
        }
    }
}
