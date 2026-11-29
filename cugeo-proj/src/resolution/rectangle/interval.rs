// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real intervals enclosed with IEEE binary64 basic operations and gradual
//! underflow. Transcendental bounds use inequalities and a Taylor remainder;
//! no runtime transcendental evaluation supplies a proof bound.

use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug)]
pub(super) struct Interval {
    pub lo: f64,
    pub hi: f64,
}

fn up(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        value
    } else if value == 0.0 {
        f64::from_bits(1)
    } else {
        f64::from_bits(if value > 0.0 {
            value.to_bits() + 1
        } else {
            value.to_bits() - 1
        })
    }
}

fn down(value: f64) -> f64 {
    -up(-value)
}

impl Interval {
    pub const fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }

    pub const fn symmetric(radius: f64) -> Self {
        Self {
            lo: -radius,
            hi: radius,
        }
    }

    fn rounded(lo: f64, hi: f64) -> Self {
        if lo.is_nan() || hi.is_nan() {
            Self::symmetric(f64::INFINITY)
        } else {
            Self {
                lo: down(lo),
                hi: up(hi),
            }
        }
    }

    pub fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && self.lo <= self.hi
    }

    pub fn magnitude(self) -> f64 {
        self.lo.abs().max(self.hi.abs())
    }

    pub fn hull(self, other: Self) -> Self {
        if !self.finite() || !other.finite() {
            return Self::symmetric(f64::INFINITY);
        }
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Consecutive binary64 numbers bracketing mathematical pi.
    pub fn pi() -> Self {
        Self {
            lo: std::f64::consts::PI,
            hi: up(std::f64::consts::PI),
        }
    }

    pub fn half_pi() -> Self {
        Self::pi() / Self::point(2.0)
    }

    pub fn arithmetic_supported() -> bool {
        let subnormal = f64::from_bits(1 << 51);
        // Operand flushing can also zero a floating expected value.
        (std::hint::black_box(f64::MIN_POSITIVE) * 0.5).to_bits() == subnormal.to_bits()
            && (std::hint::black_box(subnormal) * 2.0).to_bits() == f64::MIN_POSITIVE.to_bits()
    }
}

impl Neg for Interval {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }
}

impl Add for Interval {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        if rhs.lo == 0.0 && rhs.hi == 0.0 {
            return self;
        }
        if self.lo == 0.0 && self.hi == 0.0 {
            return rhs;
        }
        Self::rounded(self.lo + rhs.lo, self.hi + rhs.hi)
    }
}

impl Sub for Interval {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        if !self.finite() || !rhs.finite() {
            return Self::symmetric(f64::INFINITY);
        }
        if self.lo == self.hi && self.lo == rhs.lo && self.hi == rhs.hi {
            return Self::point(0.0);
        }
        self + -rhs
    }
}

impl Mul for Interval {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        if !self.finite() || !rhs.finite() {
            return Self::symmetric(f64::INFINITY);
        }
        if self.lo == 0.0 && self.hi == 0.0 || rhs.lo == 0.0 && rhs.hi == 0.0 {
            return Self::point(0.0);
        }
        if rhs.lo == 1.0 && rhs.hi == 1.0 {
            return self;
        }
        if self.lo == 1.0 && self.hi == 1.0 {
            return rhs;
        }
        let products = [
            self.lo * rhs.lo,
            self.lo * rhs.hi,
            self.hi * rhs.lo,
            self.hi * rhs.hi,
        ];
        Self::rounded(
            products.into_iter().fold(f64::INFINITY, f64::min),
            products.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }
}

impl Div for Interval {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        if !rhs.finite() || rhs.lo <= 0.0 && rhs.hi >= 0.0 {
            return Self::symmetric(f64::INFINITY);
        }
        if rhs.lo == 1.0 && rhs.hi == 1.0 {
            return self;
        }
        if !self.finite() {
            return Self::symmetric(f64::INFINITY);
        }
        if self.lo == 0.0 && self.hi == 0.0 {
            return self;
        }
        let quotients = [
            self.lo / rhs.lo,
            self.lo / rhs.hi,
            self.hi / rhs.lo,
            self.hi / rhs.hi,
        ];
        Self::rounded(
            quotients.into_iter().fold(f64::INFINITY, f64::min),
            quotients.into_iter().fold(f64::NEG_INFINITY, f64::max),
        )
    }
}

/// For 0 <= t < pi/2, concavity gives cos(t) >= 1 - 2t/pi.
/// Returns zero (no positive bound) at or beyond pi/2.
pub(super) fn cosine_lower(magnitude: f64) -> f64 {
    if !magnitude.is_finite() || magnitude < 0.0 || magnitude >= Interval::half_pi().lo {
        return 0.0;
    }
    (Interval::point(1.0) - Interval::point(magnitude) / Interval::point(Interval::half_pi().lo)).lo
}

/// Upper bound on exp(t), t >= 0. After term n=24, each subsequent term's
/// ratio is <= t/26. The geometric tail is valid only when that ratio < 1.
pub(super) fn exp_upper(magnitude: f64) -> f64 {
    if !magnitude.is_finite() || magnitude < 0.0 {
        return f64::INFINITY;
    }
    let t = Interval::point(magnitude);
    let mut term = Interval::point(1.0);
    let mut sum = term;
    for n in 1..=24 {
        term = term * t / Interval::point(f64::from(n));
        sum = sum + term;
    }
    let ratio = t / Interval::point(26.0);
    if ratio.hi >= 1.0 {
        return f64::INFINITY;
    }
    let first = term * t / Interval::point(25.0);
    (sum + first / (Interval::point(1.0) - ratio)).hi
}

/// atan(t) <= min(t, pi/2 - t/(1+t*t)), t >= 0. The second bound follows
/// from atan(1/t) >= t/(1+t*t), by integrating 1/(1+x*x).
pub(super) fn atan_upper(magnitude: f64) -> f64 {
    if magnitude == 0.0 {
        return 0.0;
    }
    if !magnitude.is_finite() || magnitude < 0.0 {
        return Interval::half_pi().hi;
    }
    let t = Interval::point(magnitude);
    let fraction = t / (Interval::point(1.0) + t * t);
    if !fraction.finite() {
        return Interval::half_pi().hi;
    }
    magnitude.min((Interval::half_pi() - fraction).hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Arithmetic {
        operation: String,
        left: [f64; 2],
        right: [f64; 2],
        expected: Option<[f64; 2]>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Function {
        input: f64,
        expected: [f64; 2],
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Oracle {
        arithmetic: Vec<Arithmetic>,
        exp: Vec<Function>,
        cos: Vec<Function>,
        atan: Vec<Function>,
        pi: [f64; 2],
    }

    /// Merge-tier exact Fraction arithmetic, alternating rational series and
    /// correctly rounded Decimal exponential values, generated independently.
    #[test]
    fn enclosures_contain_the_independent_rational_and_decimal_oracles() {
        let oracle: Oracle = serde_json::from_str(include_str!(
            "../../../tests/fixtures/rectangle_intervals.json"
        ))
        .unwrap();
        assert!(
            !oracle.arithmetic.is_empty()
                && !oracle.exp.is_empty()
                && !oracle.cos.is_empty()
                && !oracle.atan.is_empty()
        );
        for case in oracle.arithmetic {
            let left = Interval {
                lo: case.left[0],
                hi: case.left[1],
            };
            let right = Interval {
                lo: case.right[0],
                hi: case.right[1],
            };
            let actual = match case.operation.as_str() {
                "add" => left + right,
                "subtract" => left - right,
                "multiply" => left * right,
                "divide" => left / right,
                other => panic!("unknown arithmetic oracle {other}"),
            };
            if let Some([lo, hi]) = case.expected {
                assert!(
                    actual.lo <= lo && actual.hi >= hi,
                    "{actual:?} does not enclose {lo}..{hi}"
                );
            } else {
                assert!(!actual.finite());
            }
        }
        assert!(Interval::pi().lo <= oracle.pi[0] && Interval::pi().hi >= oracle.pi[1]);
        for case in oracle.exp {
            assert!(
                exp_upper(case.input) >= case.expected[1],
                "exp({})",
                case.input
            );
        }
        for case in oracle.cos {
            assert!(
                cosine_lower(case.input) <= case.expected[0],
                "cos({})",
                case.input
            );
        }
        for case in oracle.atan {
            assert!(
                atan_upper(case.input) >= case.expected[1],
                "atan({})",
                case.input
            );
        }
        assert!(exp_upper(26.0).is_infinite());
    }
}
