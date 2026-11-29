// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact real branches of the u eliminant, without cell membership.

pub(in crate::geolocation) mod recovery;

use super::{
    polynomial, rank, unrank, Enclosure, Expansion, LinearRoot, Numeric, Polynomial, Unresolved,
    CONSTANT, LINEAR, QUADRATIC,
};
use std::cmp::Ordering;

#[cfg(test)]
mod quadratic_tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::geolocation) enum Deferred {
    Zero,
    Repeated,
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Certificates use bounded stack storage."
)]
pub(in crate::geolocation) enum Roots {
    Deferred(Deferred),
    Absent,
    Linear(LinearRoot),
    Distinct([Branch; 2]),
}

/// Orders roots of the retained polynomial; labels across polynomials do not
/// establish equality. Even touching enclosures retain distinct branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::geolocation) enum Identity {
    Lower,
    Upper,
}

/// Exact polynomial with positive leading coefficient and an immutable branch.
/// Local bounds require proved cell membership; overlap never implies equality.
/// Moving the certificate retains all spent refinement work. No reset or clone.
#[derive(Debug)]
pub(in crate::geolocation) struct Branch {
    polynomial: Polynomial,
    identity: Identity,
    bounds: Enclosure,
    updates: u8,
    hint: Option<f64>,
    origin: Option<([[f64; 2]; 4], [f64; 2])>,
}

#[cfg(test)]
pub(in crate::geolocation) fn classify(nodes: [[f64; 2]; 4], query: [f64; 2]) -> Numeric<Roots> {
    classify_domain(nodes, query, None, &mut super::Scratch::try_new().unwrap())
}

pub(in crate::geolocation) fn classify_domain(
    nodes: [[f64; 2]; 4],
    query: [f64; 2],
    domain: Option<Enclosure>,
    scratch: &mut super::Scratch,
) -> Numeric<Roots> {
    let mut p = polynomial(nodes, query)?;
    if p.a.sign() == Ordering::Equal {
        return Ok(if p.b.sign() != Ordering::Equal {
            Roots::Linear(LinearRoot {
                numerator: p.c.neg(),
                denominator: p.b,
            })
        } else if p.c.sign() != Ordering::Equal {
            Roots::Absent
        } else {
            Roots::Deferred(Deferred::Zero)
        });
    }
    let (discriminant, extended) = p.discriminant_with(scratch)?;
    match discriminant {
        Ordering::Less => return Ok(Roots::Absent),
        Ordering::Equal => return Ok(Roots::Deferred(Deferred::Repeated)),
        Ordering::Greater => (),
    }
    if p.a.sign() == Ordering::Less {
        p = Polynomial {
            a: p.a.neg(),
            b: p.b.neg(),
            c: p.c.neg(),
        };
    }
    let (bounds, coefficients) = if let Some(bounds) =
        domain.filter(|_| extended || p.a.is_extended() || p.b.is_extended() || p.c.is_extended())
    {
        let power =
            p.a.leading_power()
                .max(p.b.leading_power())
                .max(p.c.leading_power());
        (
            bounds,
            [
                p.a.approximate(power),
                p.b.approximate(power),
                p.c.approximate(power),
            ],
        )
    } else {
        let a = p.a.round::<{ QUADRATIC + 1 }>()?;
        let b = p.b.round::<{ LINEAR + 1 }>()?;
        let c = p.c.round::<{ CONSTANT + 1 }>()?;
        let numerator = b.into_iter().chain(c).map(f64::abs).fold(0.0, f64::max);
        let magnitude = Enclosure::new(numerator, numerator)?
            .div(Enclosure::new(a[0], a[1])?)?
            .add(Enclosure::new(1.0, 1.0)?)?
            .hi;
        // Cauchy: every root satisfies |u| <= 1 + max(|b/a|, |c/a|).
        let bounds = Enclosure::new(-magnitude, magnitude)?;
        // Floating roots propose trial edges only. Every retained endpoint still
        // requires the immutable exact polynomial and branch predicate below.
        (bounds, [a, b, c].map(|v| v[0] * 0.5 + v[1] * 0.5))
    };
    let scale = coefficients.into_iter().map(f64::abs).fold(0.0, f64::max);
    let [aa, bb, cc] = coefficients.map(|v| v / scale);
    let discriminant = bb * bb - 4.0 * aa * cc;
    let q = -0.5 * (bb + discriminant.sqrt().copysign(bb));
    let mut hints = [q / aa, cc / q];
    if hints[0] > hints[1] {
        hints.swap(0, 1);
    }
    Ok(Roots::Distinct([Identity::Lower, Identity::Upper].map(
        |identity| Branch {
            polynomial: p.clone(),
            identity,
            bounds,
            updates: 0,
            hint: {
                let value = hints[usize::from(identity == Identity::Upper)];
                (value.is_finite() && !value.is_subnormal()).then_some(value)
            },
            origin: Some((nodes, query)),
        },
    )))
}

// Horner: a(32)*x(1) -> 64; +b(48) ->112; *x ->224; +c(16) ->240.
// Derivative: ax(64)+ax(64)+b(48) ->176. No discriminant products here.
const AX: usize = 2 * QUADRATIC;
const HORNER: usize = AX + LINEAR;
const VALUE: usize = 2 * HORNER + CONSTANT;
const DERIVATIVE: usize = 2 * AX + LINEAR;

// For alpha(m), beta(n): a*alpha <=64m, b*beta <=96n terms;
// derivative <=128m+96n; left <=128m^2+192mn; right <=64n^2.
// Physical-v coefficients (44,84) give 1,409,024 pre-compaction value terms.
// Projective intermediates use checked VALUE storage instead of arrays sized
// for those unreduced products. This bounds storage, not completion or stack.

impl Branch {
    fn has_origin(&self, nodes: [[f64; 2]; 4], query: [f64; 2]) -> bool {
        self.origin.is_some_and(|(original, point)| {
            original.map(|p| p.map(f64::to_bits)) == nodes.map(|p| p.map(f64::to_bits))
                && point.map(f64::to_bits) == query.map(f64::to_bits)
        })
    }
    #[cfg(test)]
    pub(in crate::geolocation) fn identity(&self) -> Identity {
        self.identity
    }
    pub(in crate::geolocation) fn enclosure(&self) -> Enclosure {
        self.bounds
    }
    #[cfg(test)]
    pub(in crate::geolocation) fn updates(&self) -> u8 {
        self.updates
    }

    /// Exact order of this root relative to a finite binary64 edge.
    /// Arithmetic inability supplies no order and cannot establish absence.
    pub(in crate::geolocation) fn compare(&self, edge: f64) -> Numeric<Ordering> {
        let p = &self.polynomial;
        let edge = Expansion::<1>::scalar(edge)?;
        let ax: Expansion<AX> = p.a.mul(&edge)?;
        let linear: Expansion<HORNER> = ax.add(&p.b)?;
        let value: Expansion<VALUE> = linear.mul::<1, { 2 * HORNER }>(&edge)?.add(&p.c)?;
        let derivative: Expansion<DERIVATIVE> = ax.add::<AX, { 2 * AX }>(&ax)?.add(&p.b)?;
        Ok(self.order_at(value.sign(), derivative.sign()))
    }

    fn order_at(&self, value: Ordering, derivative: Ordering) -> Ordering {
        // For a>0, p decreases left of the vertex and increases right.
        // D>0 puts the vertex strictly between the identified roots.
        match (self.identity, derivative) {
            (Identity::Lower, Ordering::Less) => value,
            (Identity::Upper, Ordering::Greater) => value.reverse(),
            (Identity::Lower, _) => Ordering::Less,
            (Identity::Upper, _) => Ordering::Greater,
        }
    }

    /// Exact sign of alpha+beta*u at this identified root, or typed uncertainty.
    /// Neither bounds nor spent refinement work change, including on failure.
    /// Recovery C+D*u needs 2/4 coefficient terms; -(E+e*C)-(B+e*D)*u
    /// needs 6/10. With g=offset+step*(index+center)-edge (10 terms),
    /// g*(C+D*u)-step*(E+B*u) needs 44/84. Integer/half edges retain
    /// both exact 32-bit limbs.
    /// Direct parameter/source-u forms need 1/1 and 10/1 terms respectively.
    /// Scratch is capped at the scalar Horner capacity, independently of input
    /// capacities; an intermediate exceeding it returns Capacity, never a sign.
    pub(super) fn sign_linear<const A: usize, const B: usize>(
        &self,
        alpha: &Expansion<A>,
        beta: &Expansion<B>,
    ) -> Numeric<Ordering> {
        self.linear_with_capacity::<A, B, VALUE>(alpha, beta)
    }

    fn linear_with_capacity<const A: usize, const B: usize, const W: usize>(
        &self,
        alpha: &Expansion<A>,
        beta: &Expansion<B>,
    ) -> Numeric<Ordering> {
        let direction = beta.sign();
        if direction == Ordering::Equal {
            return Ok(alpha.sign());
        }
        let reverse = |order: Ordering| {
            if direction == Ordering::Less {
                order.reverse()
            } else {
                order
            }
        };
        if alpha.sign() == Ordering::Equal {
            return Ok(reverse(self.compare(0.0)?));
        }
        let p = &self.polynomial;
        let aa: Expansion<W> = p.a.mul(alpha)?;
        let bb: Expansion<W> = p.b.mul(beta)?;
        let derivative = bb.sub::<W, W>(&aa)?.sub::<W, W>(&aa)?;
        // At x=-alpha/beta, beta^2*p(x) = (a*alpha-b*beta)*alpha
        // + (c*beta)*beta, and sign(p'(x)) = sign((b*beta-2*a*alpha)/beta).
        // Keeping this projective form preserves rational boundary equality.
        let left: Expansion<W> = aa.sub::<W, W>(&bb)?.mul(alpha)?;
        let right: Expansion<W> = p.c.mul::<B, W>(beta)?.mul(beta)?;
        let value = left.add::<W, W>(&right)?;
        Ok(reverse(
            self.order_at(value.sign(), reverse(derivative.sign())),
        ))
    }

    /// One bracketing attempt consumes one of 128 updates, even on arithmetic
    /// failure. A point enclosure needs no update. Stalls return Rounding;
    /// exhaustion returns WorkLimit. Neither failure supplies a tighter bound.
    pub(in crate::geolocation) fn refine(&mut self) -> Numeric<Enclosure> {
        self.refine_trial(false)
    }

    pub(in crate::geolocation) fn refine_with_hint(&mut self) -> Numeric<Enclosure> {
        self.refine_trial(true)
    }

    fn refine_trial(&mut self, use_hint: bool) -> Numeric<Enclosure> {
        if self.bounds.lo == self.bounds.hi {
            return Ok(self.bounds);
        }
        if self.updates == 128 {
            return Err(Unresolved::WorkLimit);
        }
        self.updates += 1;
        if let Some(hint) = self.hint.filter(|_| use_hint) {
            let distance = 1u64 << (self.updates - 1).min(62);
            let before = self.bounds;
            let low = rank(before.lo);
            let high = rank(before.hi);
            for edge in [
                rank(hint).saturating_sub(distance),
                rank(hint).saturating_add(distance),
            ] {
                let edge = unrank(edge.clamp(low, high));
                if edge <= self.bounds.lo || edge >= self.bounds.hi || edge.is_subnormal() {
                    continue;
                }
                match self.compare(edge)? {
                    Ordering::Less => self.bounds.hi = edge,
                    Ordering::Equal => self.bounds = Enclosure::new(edge, edge)?,
                    Ordering::Greater => self.bounds.lo = edge,
                }
            }
            if before != self.bounds {
                return Ok(self.bounds);
            }
        }
        let middle = self.bounds.lo * 0.5 + self.bounds.hi * 0.5;
        if middle <= self.bounds.lo || middle >= self.bounds.hi {
            return Err(Unresolved::Rounding);
        }
        match self.compare(middle)? {
            Ordering::Less => self.bounds.hi = middle,
            Ordering::Equal => self.bounds = Enclosure::new(middle, middle)?,
            Ordering::Greater => self.bounds.lo = middle,
        }
        Ok(self.bounds)
    }
}
