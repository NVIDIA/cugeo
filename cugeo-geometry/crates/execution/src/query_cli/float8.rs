// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PostgreSQL `float8` text output.
//!
//! `float8_text` prints what `float8out` prints under the default
//! `extra_float_digits`: the shortest decimal digits that identify the double,
//! chosen like PostgreSQL's Ryu implementation. Rust's own shortest formatting
//! differs from it in two places: it accepts the exact midpoint to a
//! neighbouring double as identifying a value with an even mantissa, and it
//! rounds an exact tie between two shortest candidates upward. PostgreSQL does
//! neither (the midpoint is excluded; a tie goes to the even digit), so a value
//! at risk of either is generated exactly with big-integer arithmetic.

use std::{cmp::Ordering, fmt::Write as _};

const LIMBS: usize = 40;

/// The bytes `float8_text` needs at most: `-1.7976931348623157e+308` is 24.
pub const FLOAT8_TEXT_BYTES: usize = 32;

/// Shortest-digit capacity: 17 digits identify any double.
const DIGIT_BYTES: usize = 24;

/// PostgreSQL's `float8` text for `value`, written into `buffer`: `NaN`,
/// `Infinity` and `-Infinity`; otherwise the shortest identifying decimal in
/// positional notation for decimal exponents -4 through 14 and as `d.ddde+XX`
/// (sign and at least two exponent digits) outside them. Negative zero prints
/// `-0`. Allocates nothing.
pub fn float8_text(value: f64, buffer: &mut [u8; FLOAT8_TEXT_BYTES]) -> &str {
    let mut out = Cursor {
        buffer: &mut *buffer,
        len: 0,
    };
    if value.is_nan() {
        out.push_str("NaN");
    } else if value.is_infinite() {
        out.push_str(if value > 0.0 { "Infinity" } else { "-Infinity" });
    } else {
        if value.is_sign_negative() {
            out.push(b'-');
        }
        if value == 0.0 {
            out.push(b'0');
        } else {
            let digits = shortest_digits(value.abs());
            out.push_decimal(digits.bytes(), digits.exponent);
        }
    }
    let len = out.len;
    std::str::from_utf8(&buffer[..len]).expect("float text is ASCII")
}

struct Cursor<'a> {
    buffer: &'a mut [u8; FLOAT8_TEXT_BYTES],
    len: usize,
}

impl Cursor<'_> {
    fn push(&mut self, byte: u8) {
        self.buffer[self.len] = byte;
        self.len += 1;
    }

    fn push_str(&mut self, text: &str) {
        text.bytes().for_each(|byte| self.push(byte));
    }

    fn push_zeros(&mut self, count: usize) {
        (0..count).for_each(|_| self.push(b'0'));
    }

    /// `digits` (first digit at decimal exponent `exponent`) in PostgreSQL's
    /// positional or scientific layout.
    fn push_decimal(&mut self, digits: &[u8], exponent: i32) {
        if (-4..15).contains(&exponent) {
            if exponent < 0 {
                self.push_str("0.");
                self.push_zeros((-exponent - 1) as usize);
                digits.iter().for_each(|byte| self.push(*byte));
            } else {
                let integer_digits = exponent as usize + 1;
                let (integer, fraction) = digits.split_at(integer_digits.min(digits.len()));
                integer.iter().for_each(|byte| self.push(*byte));
                self.push_zeros(integer_digits - integer.len());
                if !fraction.is_empty() {
                    self.push(b'.');
                    fraction.iter().for_each(|byte| self.push(*byte));
                }
            }
        } else {
            self.push(digits[0]);
            if digits.len() > 1 {
                self.push(b'.');
                digits[1..].iter().for_each(|byte| self.push(*byte));
            }
            self.push(b'e');
            self.push(if exponent < 0 { b'-' } else { b'+' });
            let magnitude = exponent.unsigned_abs();
            if magnitude >= 100 {
                self.push(b'0' + (magnitude / 100) as u8);
            }
            self.push(b'0' + (magnitude / 10 % 10) as u8);
            self.push(b'0' + (magnitude % 10) as u8);
        }
    }
}

/// Decimal digits without trailing zeros, and the decimal exponent of the
/// first digit.
struct Digits {
    bytes: [u8; DIGIT_BYTES],
    len: usize,
    exponent: i32,
}

impl Digits {
    fn new() -> Self {
        Self {
            bytes: [0; DIGIT_BYTES],
            len: 0,
            exponent: 0,
        }
    }

    fn push(&mut self, digit: u8) {
        self.bytes[self.len] = b'0' + digit;
        self.len += 1;
    }

    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    fn trim_trailing_zeros(&mut self) {
        while self.len > 1 && self.bytes[self.len - 1] == b'0' {
            self.len -= 1;
        }
    }

    /// The digits as an integer.
    fn value(&self) -> u128 {
        self.bytes()
            .iter()
            .fold(0u128, |acc, byte| acc * 10 + u128::from(byte - b'0'))
    }
}

/// The digits of a finite positive double as PostgreSQL prints them.
fn shortest_digits(value: f64) -> Digits {
    let bits = value.to_bits();
    let biased = (bits >> 52) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let (mantissa, exponent) = if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1 << 52), biased - 1075)
    };
    let lower_closer = biased > 1 && fraction == 0;
    let candidate = rust_shortest(value);
    if exponent <= 0 {
        // A tie needs the exact expansion, odd * 5^fractional_bits for an odd
        // part `odd`, to have at most 18 significant digits. At most 15 digits
        // identify one value alone. The excluded midpoint has at least 17
        // digits below 2^53.
        let fractional_bits = (-exponent - mantissa.trailing_zeros() as i32).max(0);
        if candidate.len <= 15
            || fractional_bits == 0
            || fractional_bits > 25
            || u128::from(mantissa >> mantissa.trailing_zeros()) * 5u128.pow(fractional_bits as u32)
                >= 10u128.pow(18)
        {
            return candidate;
        }
    } else if !is_midpoint(&candidate, mantissa, exponent, lower_closer)
        && !tie_possible(&candidate, mantissa, exponent)
    {
        return candidate;
    }
    exact_shortest(value, mantissa, exponent, lower_closer)
}

fn rust_shortest(value: f64) -> Digits {
    let mut text = StackText {
        bytes: [0; DIGIT_BYTES + 8],
        len: 0,
    };
    write!(text, "{value:e}").expect("LowerExp output fits");
    let scientific = &text.bytes[..text.len];
    let split = scientific
        .iter()
        .position(|byte| *byte == b'e')
        .expect("LowerExp output has an exponent");
    let mut digits = Digits::new();
    for byte in &scientific[..split] {
        if *byte != b'.' {
            digits.push(byte - b'0');
        }
    }
    let exponent = std::str::from_utf8(&scientific[split + 1..]).expect("ASCII exponent");
    digits.exponent = exponent.parse().expect("LowerExp exponent is an integer");
    digits
}

struct StackText {
    bytes: [u8; DIGIT_BYTES + 8],
    len: usize,
}

impl std::fmt::Write for StackText {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let end = self.len + text.len();
        self.bytes
            .get_mut(self.len..end)
            .ok_or(std::fmt::Error)?
            .copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// Whether `candidate` equals the exact midpoint between the double
/// `mantissa * 2^exponent` and a neighbour, for an exponent above 0. A
/// midpoint is `odd * 2^shift` for an odd `odd` below 2^55, and the candidate
/// is `digits * 2^q * 5^q`, so equality needs `5^q | odd`, which bounds `q` by
/// 23; both sides then fit in 128 bits.
fn is_midpoint(candidate: &Digits, mantissa: u64, exponent: i32, lower_closer: bool) -> bool {
    let q = candidate.exponent - (candidate.len as i32 - 1);
    if !(0..=23).contains(&q) {
        return false;
    }
    let rhs = candidate.value() * 5u128.pow(q as u32);
    let upper = (u128::from(mantissa) * 2 + 1, exponent - 1);
    let lower = if lower_closer {
        (u128::from(mantissa) * 4 - 1, exponent - 2)
    } else {
        (u128::from(mantissa) * 2 - 1, exponent - 1)
    };
    [upper, lower].into_iter().any(|(odd, shift)| {
        let shift = shift - q;
        if shift >= 0 {
            shifted(odd, shift as u32) == Some(rhs)
        } else {
            shifted(rhs, (-shift) as u32) == Some(odd)
        }
    })
}

fn shifted(value: u128, bits: u32) -> Option<u128> {
    (bits < value.leading_zeros()).then(|| value << bits)
}

/// Whether the integer `mantissa * 2^exponent` (exponent above 0) can be an
/// exact tie between two shortest candidates. A tie needs the integer's last
/// significant digit to be 5, which holds when its factor 5 outnumbers its
/// factor 2 (the trailing zeros are then `exponent + v2(mantissa)` and the
/// rest is odd and divisible by 5), at most 18 significant digits, and a
/// candidate of at least 16 digits (a shorter one is alone in the interval).
fn tie_possible(candidate: &Digits, mantissa: u64, exponent: i32) -> bool {
    if candidate.len < 16 {
        return false;
    }
    let mut rest = mantissa;
    let mut fives = 0;
    while rest % 5 == 0 {
        rest /= 5;
        fives += 1;
    }
    let zeros = exponent + mantissa.trailing_zeros() as i32;
    fives > zeros && candidate.exponent - zeros <= 18
}

/// Shortest digits strictly inside the rounding interval of
/// `mantissa * 2^exponent`, closest to it, with an exact tie going to the even
/// digit (Burger and Dybvig's free-format algorithm over big integers).
/// `value` is `mantissa * 2^exponent`; `lower_closer` is set for a power of two
/// whose lower neighbour is nearer.
fn exact_shortest(value: f64, mantissa: u64, exponent: i32, lower_closer: bool) -> Digits {
    let (mut r, mut s, mut upper, mut lower);
    if exponent >= 0 {
        r = Big::from_u64(mantissa);
        r.shift_left(exponent as u32 + 1 + u32::from(lower_closer));
        s = Big::from_u64(if lower_closer { 4 } else { 2 });
        upper = Big::from_u64(1);
        upper.shift_left(exponent as u32 + u32::from(lower_closer));
        lower = Big::from_u64(1);
        lower.shift_left(exponent as u32);
    } else {
        r = Big::from_u64(mantissa);
        r.shift_left(1 + u32::from(lower_closer));
        s = Big::from_u64(1);
        s.shift_left((-exponent) as u32 + 1 + u32::from(lower_closer));
        upper = Big::from_u64(if lower_closer { 2 } else { 1 });
        lower = Big::from_u64(1);
    }
    let mut k = value.log10().ceil() as i32;
    if k >= 0 {
        s.multiply_power_of_ten(k as u32);
    } else {
        for big in [&mut r, &mut upper, &mut lower] {
            big.multiply_power_of_ten((-k) as u32);
        }
    }
    // The first digit's place is the smallest 10^k above the rounding
    // interval: r + upper <= s.
    while Big::sum_exceeds(&r, &upper, &s) {
        s.multiply_small(10);
        k += 1;
    }
    while Big::sum_times_ten_within(&r, &upper, &s) {
        for big in [&mut r, &mut upper, &mut lower] {
            big.multiply_small(10);
        }
        k -= 1;
    }
    let mut digits = Digits::new();
    loop {
        for big in [&mut r, &mut upper, &mut lower] {
            big.multiply_small(10);
        }
        let mut digit = 0u8;
        while r.compare(&s) != Ordering::Less {
            r.subtract(&s);
            digit += 1;
        }
        let low = r.compare(&lower) == Ordering::Less;
        let high = Big::sum_exceeds(&r, &upper, &s);
        let rounded = match (low, high) {
            (false, false) => {
                digits.push(digit);
                continue;
            }
            (true, false) => digit,
            (false, true) => digit + 1,
            (true, true) => {
                let mut twice = r.clone();
                twice.multiply_small(2);
                match twice.compare(&s) {
                    Ordering::Less => digit,
                    Ordering::Greater => digit + 1,
                    Ordering::Equal if digit % 2 == 0 => digit,
                    Ordering::Equal => digit + 1,
                }
            }
        };
        digits.push(rounded);
        break;
    }
    digits.trim_trailing_zeros();
    digits.exponent = k - 1;
    digits
}

/// An unsigned integer of up to `LIMBS * 32` bits, little-endian.
#[derive(Clone)]
struct Big {
    limbs: [u32; LIMBS],
    len: usize,
}

impl Big {
    fn from_u64(value: u64) -> Self {
        let mut big = Self {
            limbs: [0; LIMBS],
            len: 0,
        };
        big.limbs[0] = value as u32;
        big.limbs[1] = (value >> 32) as u32;
        big.len = 2;
        big.trim();
        big
    }

    fn trim(&mut self) {
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    fn shift_left(&mut self, bits: u32) {
        let (limbs, bits) = ((bits / 32) as usize, bits % 32);
        if self.len == 0 {
            return;
        }
        assert!(self.len + limbs < LIMBS);
        if bits != 0 {
            let mut carry = 0u32;
            for limb in &mut self.limbs[..self.len] {
                let next = *limb >> (32 - bits);
                *limb = (*limb << bits) | carry;
                carry = next;
            }
            if carry != 0 {
                self.limbs[self.len] = carry;
                self.len += 1;
            }
        }
        if limbs != 0 {
            self.limbs.copy_within(..self.len, limbs);
            self.limbs[..limbs].fill(0);
            self.len += limbs;
        }
    }

    fn multiply_small(&mut self, factor: u32) {
        let mut carry = 0u64;
        for limb in &mut self.limbs[..self.len] {
            let product = u64::from(*limb) * u64::from(factor) + carry;
            *limb = product as u32;
            carry = product >> 32;
        }
        if carry != 0 {
            assert!(self.len < LIMBS);
            self.limbs[self.len] = carry as u32;
            self.len += 1;
        }
    }

    fn multiply_power_of_ten(&mut self, mut power: u32) {
        while power >= 9 {
            self.multiply_small(1_000_000_000);
            power -= 9;
        }
        self.multiply_small(10u32.pow(power));
    }

    fn compare(&self, other: &Self) -> Ordering {
        self.len.cmp(&other.len).then_with(|| {
            self.limbs[..self.len]
                .iter()
                .rev()
                .cmp(other.limbs[..other.len].iter().rev())
        })
    }

    fn subtract(&mut self, other: &Self) {
        let mut borrow = 0i64;
        for index in 0..self.len {
            let difference = i64::from(self.limbs[index]) - i64::from(other.limbs[index]) - borrow;
            self.limbs[index] = difference as u32;
            borrow = i64::from(difference < 0);
        }
        self.trim();
    }

    fn sum(a: &Self, b: &Self) -> Self {
        let mut sum = a.clone();
        let mut carry = 0u64;
        let len = a.len.max(b.len);
        for index in 0..len {
            let total = u64::from(a.limbs[index]) + u64::from(b.limbs[index]) + carry;
            sum.limbs[index] = total as u32;
            carry = total >> 32;
        }
        sum.len = len;
        if carry != 0 {
            assert!(len < LIMBS);
            sum.limbs[len] = carry as u32;
            sum.len += 1;
        }
        sum
    }

    /// `a + b > limit`.
    fn sum_exceeds(a: &Self, b: &Self, limit: &Self) -> bool {
        Self::sum(a, b).compare(limit) == Ordering::Greater
    }

    /// `10 * (a + b) <= limit`.
    fn sum_times_ten_within(a: &Self, b: &Self, limit: &Self) -> bool {
        let mut sum = Self::sum(a, b);
        sum.multiply_small(10);
        sum.compare(limit) != Ordering::Greater
    }
}
