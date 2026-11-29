// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
use super::Identity;
use super::{Branch, VALUE};
use crate::geolocation::numeric::{
    components, quotient, Enclosure, Expansion, Numeric, PointCertificate, SourceAxis,
    SourceBoundary, Unresolved,
};
use std::cmp::Ordering;

#[derive(Debug)]
pub(in crate::geolocation) struct Point {
    branch: Branch,
    co: [Expansion<4>; 4],
    alternative: [Expansion<4>; 4],
    denominator_sign: Ordering,
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Certificates use bounded stack storage."
)]
pub(in crate::geolocation) enum Recovered {
    Point(Point),
    Extraneous,
    ZeroVector,
}

/// Moves the identified branch, including all spent work, into a point only
/// after a nonzero denominator and both original equations are proved exactly.
pub(in crate::geolocation) fn recover(
    branch: Branch,
    nodes: [[f64; 2]; 4],
    query: [f64; 2],
) -> Numeric<Recovered> {
    let xy = [0, 1].map(|k| components::<4>(nodes.map(|p| p[k]), query[k]));
    let [x, y] = xy;
    let xy = [x?, y?];
    let mut pivot = None;
    for (k, co) in xy.iter().enumerate() {
        let sign = branch.sign_linear(&co[2], &co[3])?;
        if sign != Ordering::Equal {
            pivot = Some((k, co, sign));
            break;
        }
    }
    let Some((k, co, denominator_sign)) = pivot else {
        return Ok(Recovered::ZeroVector);
    };
    // For the polynomial constructed from these exact inputs, elimination and
    // the proved nonzero pivot imply both original equations identically.
    // A branch supplied with different inputs requires explicit substitution.
    for row in xy.iter().filter(|_| !branch.has_origin(nodes, query)) {
        // Cleared original equation: (E+B*u)*(Cp+Dp*u)
        // -(C+D*u)*(Ep+Bp*u). Coefficients need 16/48/32 terms.
        let c = row[0]
            .mul::<4, 16>(&co[2])?
            .sub::<16, 16>(&row[2].mul::<4, 16>(&co[0])?)?;
        let b = row[0]
            .mul::<4, 16>(&co[3])?
            .add::<8, 24>(&row[1].mul::<4, 8>(&co[2])?)?
            .sub::<8, 32>(&row[2].mul::<4, 8>(&co[1])?)?
            .sub::<16, 48>(&row[3].mul::<4, 16>(&co[0])?)?;
        let a = row[1]
            .mul::<4, 16>(&co[3])?
            .sub::<16, 32>(&row[3].mul::<4, 16>(&co[1])?)?;
        // Reduce a_p*q-q_a*p to a linear form at this retained root.
        // Unreduced alpha/beta bounds are 2048/6144 terms; checked VALUE
        // storage permits compaction, returning Capacity if it cannot fit.
        let p = &branch.polynomial;
        let alpha =
            p.a.mul::<16, VALUE>(&c)?
                .sub::<VALUE, VALUE>(&a.mul::<16, VALUE>(&p.c)?)?;
        let beta =
            p.a.mul::<48, VALUE>(&b)?
                .sub::<VALUE, VALUE>(&a.mul::<48, VALUE>(&p.b)?)?;
        if branch.sign_linear(&alpha, &beta)? != Ordering::Equal {
            return Ok(Recovered::Extraneous);
        }
    }
    Ok(Recovered::Point(Point {
        branch,
        co: co.clone(),
        alternative: xy[1 - k].clone(),
        denominator_sign,
    }))
}

impl Point {
    pub(in crate::geolocation) fn parameter_hint(&self, parameter: usize) -> Option<f64> {
        let u = self.branch.hint?;
        if parameter == 0 {
            return Some(u);
        }
        let co = self
            .co
            .each_ref()
            .map(|e| e.round::<5>().map(|v| v[0] * 0.5 + v[1] * 0.5));
        let [a, b, c, d] = co.map(Result::ok);
        let v = -(a? + b? * u) / (c? + d? * u);
        v.is_finite().then_some(v)
    }
    #[cfg(test)]
    pub(in crate::geolocation) fn identity(&self) -> Identity {
        self.branch.identity()
    }
    #[cfg(test)]
    pub(in crate::geolocation) fn updates(&self) -> u8 {
        self.branch.updates()
    }
    #[cfg(test)]
    pub(in crate::geolocation) fn refine(&mut self) -> Numeric<Enclosure> {
        self.branch.refine()
    }
    pub(in crate::geolocation) fn refine_with_hint(&mut self) -> Numeric<Enclosure> {
        self.branch.refine_with_hint()
    }

    /// Outward finite parameters. Denominator overlap spends only the retained
    /// branch's remaining updates; stalls and exhaustion supply no enclosure.
    pub(in crate::geolocation) fn enclosures(&mut self) -> Numeric<[Enclosure; 2]> {
        let interval = |e: &Expansion<4>| {
            let [lo, hi] = e.round::<5>()?;
            Enclosure::new(lo, hi)
        };
        loop {
            let u = self.branch.enclosure();
            // Both original equations were certified at the primary quotient.
            // Any other proved-nonzero component therefore recovers the same v.
            let mut recovered: Option<Enclosure> = None;
            for co in [&self.co, &self.alternative] {
                if self.branch.sign_linear(&co[2], &co[3])? == Ordering::Equal {
                    continue;
                }
                let den = interval(&co[2])?.add(interval(&co[3])?.mul(u)?)?;
                if den.lo > 0.0 || den.hi < 0.0 {
                    // A pole-free linear quotient is monotone or constant.
                    // Endpoint numerators/denominators need 6/10 terms; the
                    // exact quotient residual needs 6+2*10=26.
                    let endpoint = |u| -> Numeric<Enclosure> {
                        let u = Expansion::<1>::scalar(u)?;
                        let num: Expansion<6> = co[0].neg().add(&co[1].neg().mul::<1, 4>(&u)?)?;
                        let den: Expansion<10> = co[2].add(&co[3].mul::<1, 8>(&u)?)?;
                        quotient::<6, 10, 26>(&num, &den)
                    };
                    let (a, b) = (endpoint(u.lo)?, endpoint(u.hi)?);
                    let candidate = Enclosure::new(a.lo.min(b.lo), a.hi.max(b.hi))?;
                    recovered = Some(match recovered {
                        Some(previous) => Enclosure::new(
                            previous.lo.max(candidate.lo),
                            previous.hi.min(candidate.hi),
                        )?,
                        None => candidate,
                    });
                }
            }
            if let Some(v) = recovered {
                return Ok([u, v]);
            }
            if self.branch.refine()? == u {
                return Err(Unresolved::Rounding);
            }
        }
    }

    fn quotient_sign<const A: usize, const B: usize>(
        &self,
        alpha: &Expansion<A>,
        beta: &Expansion<B>,
    ) -> Numeric<Ordering> {
        let order = self.branch.sign_linear(alpha, beta)?;
        Ok(if self.denominator_sign == Ordering::Less {
            order.reverse()
        } else {
            order
        })
    }
}

impl PointCertificate for Point {
    fn compare_parameter(&self, axis: usize, edge: f64) -> Numeric<Ordering> {
        if axis == 0 {
            return self.branch.compare(edge);
        }
        let edge = Expansion::<1>::scalar(edge)?;
        let alpha = self.co[0]
            .add::<4, 6>(&edge.mul::<4, 4>(&self.co[2])?)?
            .neg();
        let beta = self.co[1]
            .add::<8, 10>(&edge.mul::<4, 8>(&self.co[3])?)?
            .neg();
        self.quotient_sign(&alpha, &beta)
    }

    fn compare_source(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: SourceBoundary,
    ) -> Numeric<Ordering> {
        self.source_sign(parameter, axis.step, axis.difference(edge)?)
    }

    fn compare_source_coordinate(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: f64,
    ) -> Numeric<Ordering> {
        self.source_sign(parameter, axis.step, axis.coordinate_difference(edge)?)
    }
}

impl Point {
    fn source_sign(&self, parameter: usize, step: f64, g: Expansion<10>) -> Numeric<Ordering> {
        let step = Expansion::<1>::scalar(step)?;
        if parameter == 0 {
            return self.branch.sign_linear(&g, &step);
        }
        let alpha = g
            .mul::<4, 40>(&self.co[2])?
            .sub::<4, 44>(&step.mul::<4, 4>(&self.co[0])?)?;
        let beta = g
            .mul::<4, 80>(&self.co[3])?
            .sub::<4, 84>(&step.mul::<4, 4>(&self.co[1])?)?;
        self.quotient_sign(&alpha, &beta)
    }
}

#[cfg(test)]
mod completion_state_tests;
