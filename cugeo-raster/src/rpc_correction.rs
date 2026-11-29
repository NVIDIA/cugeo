// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::{Error, Result};

/// Native image-plane correction in `(a0,a1,a2,b0,b1,b2)` order.
/// Maps raw RPC centers to corrected centers before the single corner shift.
/// Finite singular matrices support forward evaluation; inverse admission is
/// separate. This executable state has no plain RPC00B serialization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RpcImageCorrection {
    parameters: [f64; 6],
}

impl Default for RpcImageCorrection {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl RpcImageCorrection {
    pub const IDENTITY: Self = Self {
        parameters: [0., 1., 0., 0., 0., 1.],
    };

    /// Require six finite parameters; neither invertibility nor conditioning
    /// restricts a meaningful forward operation.
    pub fn new(parameters: [f64; 6]) -> Result<Self> {
        if parameters.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidArgument(
                "RPC image correction must be finite".into(),
            ));
        }
        Ok(Self { parameters })
    }

    pub const fn parameters(&self) -> &[f64; 6] {
        &self.parameters
    }

    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    pub(crate) fn apply(&self, line: f64, sample: f64) -> Option<(f64, f64)> {
        if !line.is_finite() || !sample.is_finite() {
            return None;
        }
        let [a0, a1, a2, b0, b1, b2] = self.parameters;
        let (line, sample) = if self.is_identity() {
            (line, sample)
        } else {
            (a0 + a1 * line + a2 * sample, b0 + b1 * line + b2 * sample)
        };
        (line.is_finite() && sample.is_finite()).then_some((line, sample))
    }

    /// Inverse linear coefficients in line/sample order. A singular matrix or
    /// nonrepresentable inverse is unsupported (2), without a condition cutoff.
    pub fn inverse_linear(&self) -> Result<[f64; 4]> {
        let [_, a, b, _, c, d] = self.parameters;
        let fail = || {
            Error::Unsupported(
                "unsupported meaning: singular or nonrepresentable RPC image correction inverse"
                    .into(),
            )
        };
        let (am, ae) = split(a);
        let (bm, be) = split(b);
        let (cm, ce) = split(c);
        let (dm, de) = split(d);
        let pe = (a != 0. && d != 0.).then_some(ae + de);
        let qe = (b != 0. && c != 0.).then_some(be + ce);
        let exponent = pe.max(qe).unwrap_or(0);
        let ap = pe.map_or(0., |e| scale(am, e - exponent));
        let bp = qe.map_or(0., |e| scale(bm, e - exponent));
        let p = ap * dm;
        let q = bp * cm;
        // Scaling the products separately avoids losing a small row or column;
        // FMA residuals distinguish cancellation without a conditioning cutoff.
        let determinant = ((p - q) + ap.mul_add(dm, -p)) - bp.mul_add(cm, -q);
        if determinant == 0. || !determinant.is_finite() {
            return Err(fail());
        }
        let (den, den_exp) = split(determinant);
        let divide = |value| {
            let (num, num_exp) = split(value);
            let (ratio, ratio_exp) = split(num / den);
            scale(ratio, num_exp - exponent - den_exp + ratio_exp)
        };
        let result = [divide(d), divide(-b), divide(-c), divide(a)];
        if result.iter().any(|v| !v.is_finite()) {
            return Err(fail());
        }
        Ok(result)
    }

    pub(crate) fn undo(&self, column: f64, row: f64) -> Result<Option<(f64, f64)>> {
        let [a, b, c, d] = self.inverse_linear()?;
        if self.is_identity() {
            return Ok(Some((column, row)));
        }
        let line = row - 0.5 - self.parameters[0];
        let sample = column - 0.5 - self.parameters[3];
        let raw_line = a * line + b * sample + 0.5;
        let raw_sample = c * line + d * sample + 0.5;
        Ok((line.is_finite()
            && sample.is_finite()
            && raw_line.is_finite()
            && raw_sample.is_finite())
        .then_some((raw_sample, raw_line)))
    }
}

fn split(value: f64) -> (f64, i32) {
    if value == 0. {
        return (value, 0);
    }
    let (value, adjust) = if value.abs() < f64::MIN_POSITIVE {
        (value * 2f64.powi(52), -52)
    } else {
        (value, 0)
    };
    let bits = value.to_bits();
    (
        f64::from_bits((bits & ((1u64 << 63) | ((1u64 << 52) - 1))) | (1023u64 << 52)),
        ((bits >> 52) & 2047) as i32 - 1023 + adjust,
    )
}

fn scale(value: f64, exponent: i32) -> f64 {
    if value == 0. {
        return value;
    }
    if exponent > 1023 {
        return scale(value * 2f64.powi(1023), exponent - 1023);
    }
    if exponent < -1022 {
        return (value * 2f64.powi((exponent + 1022).max(-1075))) * f64::MIN_POSITIVE;
    }
    value * 2f64.powi(exponent)
}
