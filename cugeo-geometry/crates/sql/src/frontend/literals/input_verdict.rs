// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The verdict PostgreSQL's `numeric_in` and `float8in` give a text:
//! accepted, invalid syntax (22P02) or out of range (22003), in the order
//! those functions decide them.
//!
//! Owns: telling text these input functions reject, and why, from text they
//! accept, which a literal parser may still not admit. Does not own: reading
//! values (`literals.rs`, `scalar/constants.rs`).
use super::sql_trim;

/// What an input function makes of a text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::frontend) enum InputVerdict {
    /// The function returns a value.
    Accepted,
    /// The function raises invalid input syntax (22P02).
    Invalid,
    /// The function raises a value out of range (22003).
    OutOfRange,
}

/// The largest exponent `numeric_in` reads before raising 22003, whatever
/// follows it.
const NUMERIC_EXPONENT_MAX: i64 = i32::MAX as i64 / 2;
/// The largest display scale and base-10000 weight a numeric holds.
const NUMERIC_DSCALE_MAX: i64 = 0x3FFF;
const NUMERIC_WEIGHT_RANGE: std::ops::RangeInclusive<i64> = -32768..=32767;

/// `numeric_in`'s verdict on `text`. It accepts blanks around `NaN`,
/// `[+-]Infinity` or `[+-]inf` (any case), or around a sign and either
/// `0x`/`0o`/`0b` and digits of that base or decimal digits with an optional
/// point and exponent, with single underscores between digits (a
/// non-decimal underscore may also follow the prefix). Reading the exponent
/// raises 22003 once its value passes 1073741823, before any later syntax
/// error; a decimal value whose display scale passes 16383 or whose leading
/// digit is at 10^131072 or beyond is 22003. Non-decimal text is
/// `Accepted` whatever its magnitude.
pub(in crate::frontend) fn numeric_verdict(text: &str) -> InputVerdict {
    use InputVerdict::{Accepted, Invalid, OutOfRange};
    let text = sql_trim(text);
    if matches!(
        text.to_ascii_lowercase().as_str(),
        "nan" | "infinity" | "+infinity" | "-infinity" | "inf" | "+inf" | "-inf"
    ) {
        return Accepted;
    }
    let bytes = text.as_bytes();
    let mut at = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let radix = match (bytes.get(at), bytes.get(at + 1).map(u8::to_ascii_lowercase)) {
        (Some(b'0'), Some(b'x')) => 16,
        (Some(b'0'), Some(b'o')) => 8,
        (Some(b'0'), Some(b'b')) => 2,
        _ => 10,
    };
    if radix != 10 {
        at += 2;
        if bytes.get(at) == Some(&b'_') {
            at += 1;
        }
        return if digits(bytes, at, radix) == Some(bytes.len()) {
            Accepted
        } else {
            Invalid
        };
    }
    let start = at;
    let Some(point) = (match bytes.get(at) {
        Some(b'.') => Some(at),
        _ => digits(bytes, at, 10),
    }) else {
        return Invalid;
    };
    let mantissa_end = match bytes.get(point) {
        Some(b'.') => match digits(bytes, point + 1, 10) {
            Some(end) => end,
            None if point > start => point + 1,
            None => return Invalid,
        },
        _ => point,
    };
    let mut at = mantissa_end;
    let mut exponent: i64 = 0;
    if matches!(bytes.get(at), Some(b'e' | b'E')) {
        at += 1;
        let negative = match bytes.get(at) {
            Some(b'+') => {
                at += 1;
                false
            }
            Some(b'-') => {
                at += 1;
                true
            }
            _ => false,
        };
        if !bytes.get(at).is_some_and(u8::is_ascii_digit) {
            return Invalid;
        }
        loop {
            match bytes.get(at) {
                Some(digit @ b'0'..=b'9') => {
                    exponent = exponent * 10 + i64::from(digit - b'0');
                    if exponent > NUMERIC_EXPONENT_MAX {
                        return OutOfRange;
                    }
                    at += 1;
                }
                Some(b'_') if bytes.get(at + 1).is_some_and(u8::is_ascii_digit) => at += 1,
                Some(b'_') => return Invalid,
                _ => break,
            }
        }
        if negative {
            exponent = -exponent;
        }
    }
    if at != bytes.len() {
        return Invalid;
    }
    let digit = |b: &&u8| b.is_ascii_digit();
    let whole = bytes[start..point].iter().filter(digit).count() as i64;
    let fraction = bytes[point..mantissa_end].iter().filter(digit).count() as i64;
    let leading = bytes[start..mantissa_end]
        .iter()
        .filter(digit)
        .position(|b| *b != b'0');
    let weight = leading.map(|leading| (whole - 1 - leading as i64 + exponent).div_euclid(4));
    if (fraction - exponent).max(0) > NUMERIC_DSCALE_MAX
        || weight.is_some_and(|weight| !NUMERIC_WEIGHT_RANGE.contains(&weight))
    {
        return OutOfRange;
    }
    Accepted
}

/// The end of the digits of `radix` at `at`, with single underscores
/// between them; `None` when no digit is at `at`.
fn digits(bytes: &[u8], mut at: usize, radix: u32) -> Option<usize> {
    let digit = |at: usize| bytes.get(at).is_some_and(|b| (*b as char).is_digit(radix));
    if !digit(at) {
        return None;
    }
    while digit(at) || (bytes.get(at) == Some(&b'_') && digit(at + 1)) {
        at += 1;
    }
    Some(at)
}

/// `float8in`'s verdict on `text`: blanks around the longest prefix C
/// `strtod` converts, which must be all of it. `strtod` reads a sign, then
/// `inf`, `infinity`, `nan` or `nan(` letters, digits and underscores `)`,
/// any case; or `0x` and hexadecimal digits with an optional point and `p`
/// binary exponent; or decimal digits with an optional point and `e`
/// exponent. An exponent without digits is not part of the prefix. A
/// numeral prefix that rounds to an infinity, or to zero with a nonzero
/// digit, is 22003 whatever follows it; a subnormal result is accepted.
pub(in crate::frontend) fn float8_verdict(text: &str) -> InputVerdict {
    let bytes = sql_trim(text).as_bytes();
    let prefix = strtod_prefix(bytes);
    if prefix.end == 0 {
        InputVerdict::Invalid
    } else if prefix
        .numeral
        .is_some_and(|numeral| numeral.out_of_range(bytes))
    {
        InputVerdict::OutOfRange
    } else if prefix.end == bytes.len() {
        InputVerdict::Accepted
    } else {
        InputVerdict::Invalid
    }
}

/// The prefix C `strtod` converts.
struct Prefix {
    /// Its length; 0 when `strtod` converts none.
    end: usize,
    /// Its digits, when it is a numeral rather than an infinity or NaN.
    numeral: Option<Numeral>,
}

/// The spans of a numeral prefix: optional sign, `0x`, digits with an
/// optional point, and an optional exponent.
#[derive(Clone, Copy)]
struct Numeral {
    hex: bool,
    /// The mantissa digits, with any point.
    mantissa: (usize, usize),
    /// The exponent's sign and digits; empty when there is none.
    exponent: (usize, usize),
}

impl Numeral {
    /// Whether the value rounds to an infinity, or to zero though a mantissa
    /// digit is nonzero.
    fn out_of_range(self, bytes: &[u8]) -> bool {
        if !self.hex {
            let text = std::str::from_utf8(&bytes[..self.exponent.1]).expect("ASCII numeral");
            let value: f64 = text
                .parse()
                .expect("a strtod decimal prefix is Rust float syntax");
            let nonzero = bytes[self.mantissa.0..self.mantissa.1]
                .iter()
                .any(|b| matches!(b, b'1'..=b'9'));
            return value.is_infinite() || (value == 0.0 && nonzero);
        }
        let mantissa = &bytes[self.mantissa.0..self.mantissa.1];
        let whole = mantissa.iter().take_while(|b| **b != b'.').count() as i64;
        let nibbles: Vec<u32> = mantissa
            .iter()
            .filter_map(|b| (*b as char).to_digit(16))
            .collect();
        let Some(leading) = nibbles.iter().position(|nibble| *nibble != 0) else {
            return false;
        };
        let exponent = binary_exponent(&bytes[self.exponent.0..self.exponent.1]);
        let bits = nibbles[leading..]
            .iter()
            .flat_map(|nibble| (0..4).rev().map(move |bit| (nibble >> bit) & 1 == 1))
            .skip_while(|bit| !bit);
        let skipped = nibbles[leading].leading_zeros() as i64 - 28;
        // The power of two of the leading set bit.
        let top = (whole - 1 - leading as i64) * 4 + 3 - skipped + exponent;
        match top {
            // 2^1024 - 2^970 and above round to infinity: the leading 53 bits
            // are all set and the rest are at least half a unit in the last
            // place, a tie rounding up to even.
            1023 => bits.take(54).filter(|bit| *bit).count() == 54,
            // Exactly 2^-1075 ties between zero and the least subnormal and
            // rounds to even zero; anything above it rounds up.
            -1075 => bits.skip(1).all(|bit| !bit),
            top => !(-1075..=1023).contains(&top),
        }
    }
}

/// The value of a `p` exponent's optional sign and decimal digits,
/// saturating far past any finite float8 exponent; 0 when empty.
fn binary_exponent(exponent: &[u8]) -> i64 {
    let (negative, digits) = match exponent.first() {
        Some(b'-') => (true, &exponent[1..]),
        Some(b'+') => (false, &exponent[1..]),
        _ => (false, exponent),
    };
    let magnitude = digits.iter().fold(0_i64, |value, digit| {
        (value * 10 + i64::from(digit - b'0')).min(1 << 40)
    });
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// The prefix of `bytes` C `strtod` converts.
fn strtod_prefix(bytes: &[u8]) -> Prefix {
    let at = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let word = |at: usize, word: &str| {
        bytes
            .get(at..at + word.len())
            .is_some_and(|text| text.eq_ignore_ascii_case(word.as_bytes()))
    };
    let special = |end: usize| Prefix { end, numeral: None };
    if word(at, "infinity") {
        return special(at + 8);
    }
    if word(at, "inf") {
        return special(at + 3);
    }
    if word(at, "nan") {
        let open = at + 3;
        if bytes.get(open) == Some(&b'(') {
            let mut close = open + 1;
            while bytes
                .get(close)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            {
                close += 1;
            }
            if bytes.get(close) == Some(&b')') {
                return special(close + 1);
            }
        }
        return special(open);
    }
    let hex = bytes.get(at) == Some(&b'0') && matches!(bytes.get(at + 1), Some(b'x' | b'X'));
    let (radix, start, marker) = if hex {
        (16, at + 2, [b'p', b'P'])
    } else {
        (10, at, [b'e', b'E'])
    };
    let run = |mut at: usize| {
        let first = at;
        while bytes.get(at).is_some_and(|b| (*b as char).is_digit(radix)) {
            at += 1;
        }
        (at, at > first)
    };
    let (mut end, whole) = run(start);
    let mut fraction = false;
    if bytes.get(end) == Some(&b'.') {
        (end, fraction) = run(end + 1);
    }
    if !whole && !fraction {
        // `0x` without a hexadecimal digit converts the `0` alone, to zero.
        return if hex {
            Prefix {
                end: at + 1,
                numeral: None,
            }
        } else {
            special(0)
        };
    }
    let mantissa = (start, end);
    let mut exponent = (end, end);
    if bytes.get(end).is_some_and(|b| marker.contains(b)) {
        let sign = usize::from(matches!(bytes.get(end + 1), Some(b'+' | b'-')));
        let first = end + 1 + sign;
        let mut last = first;
        while bytes.get(last).is_some_and(u8::is_ascii_digit) {
            last += 1;
        }
        if last > first {
            exponent = (end + 1, last);
            end = last;
        }
    }
    Prefix {
        end,
        numeral: Some(Numeral {
            hex,
            mantissa,
            exponent,
        }),
    }
}
