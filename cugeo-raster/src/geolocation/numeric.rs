// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded exact predicates on encoded binary64 values and outward source bounds.
//! Requires round-to-nearest ties-to-even with gradual underflow, without fast math.
//! Numeric uncertainty is distinct from the caller's global workspace failure.
//! Discriminant scratch is admitted by the host workspace; predicate evaluation
//! allocates nothing. No device addresses, coordinate views or sampling decisions.

mod expansion;
pub(super) mod quadratic;
#[cfg(test)]
mod tests;

use expansion::Expansion;
pub(super) use expansion::{extended, with_extended, Scratch};
use std::cmp::Ordering;

pub(super) type Numeric<T> = Result<T, Unresolved>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Unresolved {
    InvalidPrecondition,
    NonFinite,
    Underflow,
    Overflow,
    Capacity,
    Unsupported,
    Rounding,
    WorkLimit,
}

fn checked(value: f64) -> Numeric<f64> {
    if !value.is_finite() {
        Err(Unresolved::Overflow)
    } else if value.is_subnormal() && !expansion::extended() {
        Err(Unresolved::Underflow)
    } else {
        Ok(value)
    }
}

pub(super) fn adjacent(value: f64, direction: Ordering) -> Numeric<f64> {
    let bits = value.to_bits();
    let next = if value == 0.0 {
        if direction == Ordering::Less {
            (1 << 63) | 1
        } else {
            1
        }
    } else if (value > 0.0) == (direction == Ordering::Greater) {
        bits + 1
    } else {
        bits - 1
    };
    checked(f64::from_bits(next))
}

// Sum/subtraction use m+n terms; products use at most 2mn terms. E, B, C
// are differences (2), D is a difference of differences (4). A cross product
// has two products. For cross(E+B*u,C+D*u), the coefficient bounds are:
const CONSTANT: usize = 4 * 2 * 2;
const LINEAR: usize = 4 * 2 * 4 + 4 * 2 * 2;
const QUADRATIC: usize = 4 * 2 * 4;
// b*b - 4*a*c; scaling by four is exact and does not add components.
const DISCRIMINANT: usize = 2 * LINEAR * LINEAR + 2 * QUADRATIC * CONSTANT;
// u64 index splits into two exact 32-bit limbs; +center+parameter gives 4,
// multiplication by step gives 8, and addition of offset gives 9.
const AFFINE: usize = 2 * (2 + 1 + 1) + 1;
// E + B*u + C*v + (D*u)*v has 2 + 4 + 4 + 16 terms.
const BOUNDARY: usize = 2 + 2 * 2 + 2 * 2 + 2 * (2 * 4);

fn components<const N: usize>(p: [f64; 4], q: f64) -> Numeric<[Expansion<N>; 4]> {
    let a = Expansion::<1>::scalar(p[0])?;
    let b: Expansion<N> = Expansion::<1>::scalar(p[1])?.sub(&a)?;
    let c: Expansion<N> = Expansion::<1>::scalar(p[2])?.sub(&a)?;
    let last: Expansion<N> = Expansion::<1>::scalar(p[3])?.sub(&Expansion::<1>::scalar(p[1])?)?;
    let d = last.sub(&c)?;
    Ok([a.sub(&Expansion::<1>::scalar(q)?)?, b, c, d])
}

fn cross<const N: usize>(a: [&Expansion<N>; 2], b: [&Expansion<N>; 2]) -> Numeric<Expansion<N>> {
    let left: Expansion<N> = a[0].mul(b[1])?;
    let right: Expansion<N> = a[1].mul(b[0])?;
    left.sub(&right)
}

/// Exact coefficients of cross(E+B*u,C+D*u), with E=P00-Q and B,C,D
/// as in the pixel contract.
/// Nodes are [P00,P10,P01,P11], each in literal X/Y order.
fn polynomial(nodes: [[f64; 2]; 4], query: [f64; 2]) -> Numeric<Polynomial> {
    let x = components::<LINEAR>(nodes.map(|p| p[0]), query[0])?;
    let y = components::<LINEAR>(nodes.map(|p| p[1]), query[1])?;
    let a: Expansion<QUADRATIC> =
        cross([&x[1], &y[1]], [&x[3], &y[3]])?.add(&Expansion::<1>::scalar(0.0)?)?;
    let ed = cross([&x[0], &y[0]], [&x[3], &y[3]])?;
    let bc = cross([&x[1], &y[1]], [&x[2], &y[2]])?;
    let b: Expansion<LINEAR> = ed.add(&bc)?;
    let c: Expansion<CONSTANT> =
        cross([&x[0], &y[0]], [&x[2], &y[2]])?.add(&Expansion::<1>::scalar(0.0)?)?;
    Ok(Polynomial { a, b, c })
}

#[derive(Clone, Debug)]
struct Polynomial {
    a: Expansion<QUADRATIC>,
    b: Expansion<LINEAR>,
    c: Expansion<CONSTANT>,
}

impl Polynomial {
    #[cfg(test)]
    fn discriminant(&self) -> Numeric<Ordering> {
        Ok(self.discriminant_with(&mut Scratch::try_new().unwrap())?.0)
    }

    fn discriminant_with(&self, scratch: &mut Scratch) -> Numeric<(Ordering, bool)> {
        scratch.discriminant(&self.a, &self.b, &self.c)
    }
}

/// Exact signs of [quadratic, linear, constant, discriminant].
#[cfg(test)]
fn polynomial_signs(nodes: [[f64; 2]; 4], query: [f64; 2]) -> Numeric<[Ordering; 4]> {
    let p = polynomial(nodes, query)?;
    Ok([p.a.sign(), p.b.sign(), p.c.sign(), p.discriminant()?])
}

/// Exact signs of F(u,v)-Q, including exact boundary equality; no domain test.
#[cfg(test)]
fn boundary_signs(nodes: [[f64; 2]; 4], query: [f64; 2], uv: [f64; 2]) -> Numeric<[Ordering; 2]> {
    let u = Expansion::<1>::scalar(uv[0])?;
    let v = Expansion::<1>::scalar(uv[1])?;
    let evaluate = |axis| -> Numeric<Ordering> {
        let [e, b, c, d] = components::<BOUNDARY>(nodes.map(|p| p[axis]), query[axis])?;
        let bu: Expansion<BOUNDARY> = b.mul(&u)?;
        let cv: Expansion<BOUNDARY> = c.mul(&v)?;
        let du: Expansion<BOUNDARY> = d.mul(&u)?;
        let duv: Expansion<BOUNDARY> = du.mul(&v)?;
        let linear: Expansion<BOUNDARY> = e.add::<BOUNDARY, BOUNDARY>(&bu)?.add(&cv)?;
        Ok(linear.add::<BOUNDARY, BOUNDARY>(&duv)?.sign())
    };
    evaluate(0).and_then(|x| Ok([x, evaluate(1)?]))
}

/// Encloses F on a closed parameter rectangle, including extended bands.
/// Bilinear scalar extrema occur at its four corners. Each exact corner sum
/// uses at most 1+4+4+16=25 terms; BOUNDARY has 26 and rounding needs 27.
/// Arithmetic declines retain uncertainty; no successful endpoint is infinite.
pub(super) fn world_bounds(
    nodes: [[f64; 2]; 4],
    parameters: [Enclosure; 2],
) -> Numeric<[Enclosure; 2]> {
    let [u, v] = parameters;
    Enclosure::new(u.lo, u.hi)?;
    Enclosure::new(v.lo, v.hi)?;
    let evaluate = |axis| -> Numeric<Enclosure> {
        let [a, b, c, d] = components::<BOUNDARY>(nodes.map(|p| p[axis]), 0.0)?;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for u in [u.lo, u.hi] {
            let u = Expansion::<1>::scalar(u)?;
            let bu: Expansion<BOUNDARY> = b.mul(&u)?;
            let du: Expansion<BOUNDARY> = d.mul(&u)?;
            for v in [v.lo, v.hi] {
                let v = Expansion::<1>::scalar(v)?;
                let cv: Expansion<BOUNDARY> = c.mul(&v)?;
                let duv: Expansion<BOUNDARY> = du.mul(&v)?;
                let linear: Expansion<BOUNDARY> = a.add::<BOUNDARY, BOUNDARY>(&bu)?.add(&cv)?;
                let value: Expansion<BOUNDARY> = linear.add(&duv)?;
                let rounded = value.round::<{ BOUNDARY + 1 }>()?;
                lo = lo.min(rounded[0]);
                hi = hi.max(rounded[1]);
            }
        }
        Enclosure::new(lo, hi)
    };
    Ok([evaluate(0)?, evaluate(1)?])
}

#[cfg(test)]
fn cross_sign(a: [f64; 2], b: [f64; 2]) -> Numeric<Ordering> {
    let ax = Expansion::<4>::scalar(a[0])?;
    let ay = Expansion::<4>::scalar(a[1])?;
    let bx = Expansion::<4>::scalar(b[0])?;
    let by = Expansion::<4>::scalar(b[1])?;
    Ok(cross([&ax, &ay], [&bx, &by])?.sign())
}

#[cfg(test)]
fn compare(a: f64, b: f64) -> Numeric<Ordering> {
    let difference: Expansion<2> = Expansion::<1>::scalar(a)?.sub(&Expansion::<1>::scalar(b)?)?;
    Ok(difference.sign())
}

/// Exact cell-local affine classification, before domain or sampling decisions.
#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Certificates use bounded stack storage."
)]
pub(super) enum AffineBranch {
    NonAffine,
    Singular,
    Root(RationalPoint),
}

/// Opaque exact parameter ratios with independently positive denominators.
/// Identity is retained without reduction; enclosures do not define equality.
#[derive(Debug)]
pub(super) struct RationalPoint<
    const N: usize = CONSTANT,
    const D: usize = CONSTANT,
    const W: usize = 352,
> {
    numerators: [Expansion<N>; 2],
    denominators: [Expansion<D>; 2],
}

pub(super) trait PointCertificate {
    fn compare_parameter(&self, axis: usize, edge: f64) -> Numeric<Ordering>;
    fn compare_source(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: SourceBoundary,
    ) -> Numeric<Ordering>;
    fn compare_source_coordinate(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: f64,
    ) -> Numeric<Ordering>;
}

impl<const N: usize, const D: usize, const W: usize> PointCertificate for RationalPoint<N, D, W> {
    fn compare_parameter(&self, axis: usize, edge: f64) -> Numeric<Ordering> {
        self.compare_parameter(axis, edge)
    }

    fn compare_source(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: SourceBoundary,
    ) -> Numeric<Ordering> {
        self.compare_source(parameter, axis, edge)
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

pub(super) fn affine(nodes: [[f64; 2]; 4], query: [f64; 2]) -> Numeric<AffineBranch> {
    let x = components::<CONSTANT>(nodes.map(|p| p[0]), query[0])?;
    let y = components::<CONSTANT>(nodes.map(|p| p[1]), query[1])?;
    if x[3].sign() != Ordering::Equal || y[3].sign() != Ordering::Equal {
        return Ok(AffineBranch::NonAffine);
    }
    let mut denominator = cross([&x[1], &y[1]], [&x[2], &y[2]])?;
    if denominator.sign() == Ordering::Equal {
        return Ok(AffineBranch::Singular);
    }
    let mut numerators = [
        cross([&x[0], &y[0]], [&x[2], &y[2]])?.neg(),
        cross([&x[1], &y[1]], [&x[0], &y[0]])?.neg(),
    ];
    if denominator.sign() == Ordering::Less {
        denominator = denominator.neg();
        numerators = numerators.map(|n| n.neg());
    }
    // Each coefficient has at most two terms. Three products with a 16-term
    // certificate need at most 3*(2*2*16)=192 terms for exact substitution.
    for co in [&x, &y] {
        let e: Expansion<64> = co[0].mul(&denominator)?;
        let b: Expansion<64> = co[1].mul(&numerators[0])?;
        let c: Expansion<64> = co[2].mul(&numerators[1])?;
        if e.add::<64, 128>(&b)?.add::<64, 192>(&c)?.sign() != Ordering::Equal {
            return Err(Unresolved::InvalidPrecondition);
        }
    }
    Ok(AffineBranch::Root(RationalPoint {
        numerators,
        denominators: [denominator.clone(), denominator],
    }))
}

impl<const N: usize, const D: usize, const W: usize> RationalPoint<N, D, W> {
    pub(super) fn compare_parameter(&self, axis: usize, edge: f64) -> Numeric<Ordering> {
        // N + 2D terms before compaction; W is checked scratch.
        let product: Expansion<W> = Expansion::<1>::scalar(edge)?.mul(&self.denominators[axis])?;
        Ok(self.numerators[axis].sub::<W, W>(&product)?.sign())
    }

    pub(super) fn compare_source(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: SourceBoundary,
    ) -> Numeric<Ordering> {
        self.source_sign(parameter, axis.step, axis.difference(edge)?)
    }

    fn source_sign(&self, parameter: usize, step: f64, base: Expansion<10>) -> Numeric<Ordering> {
        // base(10)*denominator(D) + step(1)*numerator(N): 20D+2N.
        let scaled_base: Expansion<W> = base.mul(&self.denominators[parameter])?;
        let local: Expansion<W> = Expansion::<1>::scalar(step)?.mul(&self.numerators[parameter])?;
        Ok(scaled_base.add::<W, W>(&local)?.sign())
    }

    /// Outward finite parameters, or numerical uncertainty. No tightness promise.
    pub(super) fn enclosures(&self) -> Numeric<[Enclosure; 2]> {
        Ok([
            quotient::<N, D, W>(&self.numerators[0], &self.denominators[0])?,
            quotient::<N, D, W>(&self.numerators[1], &self.denominators[1])?,
        ])
    }
}

// u=(-c)/b: n<=16,d<=48. E/B/C<=2,D<=4 gives e<=256,h<=320.
// Retained ratios use 256/320 terms each. Substitution e*h-h*e needs
// <=327680 unreduced terms; parameter comparison <=896, source <=6912.
// Checked 640-term scratch caps every grow/product/sum, including temporaries;
// compaction can decline Capacity. It is not a completion or stack guarantee.
// Negation adds no terms; round residuals need <=321. Quotient endpoints use
// the existing two-term product/three-term residual and directed division.
pub(super) type LinearPoint = RationalPoint<256, 320, 640>;

#[derive(Debug)]
pub(super) struct LinearRoot {
    numerator: Expansion<CONSTANT>,
    denominator: Expansion<LINEAR>,
}

impl LinearRoot {
    pub(super) fn recover(
        self,
        nodes: [[f64; 2]; 4],
        query: [f64; 2],
    ) -> Numeric<Option<LinearPoint>> {
        linear_point(self.numerator, self.denominator, nodes, query)
    }
}

/// Recovers a linear candidate from a nonzero original-row denominator.
/// None retains zero-vector deferral; failed substitution supplies no point.
fn linear_point(
    numerator: Expansion<CONSTANT>,
    denominator: Expansion<LINEAR>,
    nodes: [[f64; 2]; 4],
    query: [f64; 2],
) -> Numeric<Option<LinearPoint>> {
    if denominator.sign() == Ordering::Equal {
        return Err(Unresolved::InvalidPrecondition);
    }
    let row = |k| -> Numeric<_> {
        let [e, b, c, d] = components::<4>(nodes.map(|p| p[k]), query[k])?;
        let e = e
            .mul::<LINEAR, 256>(&denominator)?
            .add::<256, 256>(&b.mul(&numerator)?)?;
        let h = c
            .mul::<LINEAR, 320>(&denominator)?
            .add::<320, 320>(&d.mul(&numerator)?)?;
        Ok((e, h))
    };
    let rows = [row(0)?, row(1)?];
    let Some((e, h)) = rows.iter().find(|(_, h)| h.sign() != Ordering::Equal) else {
        return Ok(None);
    };
    let mut point = LinearPoint {
        numerators: [numerator.add(&Expansion::<0>::scalar(0.0)?)?, e.neg()],
        denominators: [denominator.add(&Expansion::<0>::scalar(0.0)?)?, h.clone()],
    };
    for k in 0..2 {
        if point.denominators[k].sign() == Ordering::Less {
            point.numerators[k] = point.numerators[k].neg();
            point.denominators[k] = point.denominators[k].neg();
        }
    }
    point.verify_rows(&rows)?;
    Ok(Some(point))
}

impl LinearPoint {
    fn verify_rows(&self, rows: &[(Expansion<256>, Expansion<320>); 2]) -> Numeric<()> {
        for (e, h) in rows {
            let left: Expansion<640> = e.mul(&self.denominators[1])?;
            let right: Expansion<640> = h.mul(&self.numerators[1])?;
            if left.add::<640, 640>(&right)?.sign() != Ordering::Equal {
                return Err(Unresolved::InvalidPrecondition);
            }
        }
        Ok(())
    }
}

fn rank(v: f64) -> u64 {
    let b = v.to_bits();
    if b >> 63 == 0 {
        b ^ (1 << 63)
    } else {
        !b
    }
}
fn unrank(r: u64) -> f64 {
    f64::from_bits(if r >> 63 == 0 { !r } else { r ^ (1 << 63) })
}

fn finite_bracket(
    sign: Ordering,
    compare: impl Fn(f64) -> Numeric<Ordering>,
) -> Numeric<Enclosure> {
    if sign == Ordering::Equal {
        return Enclosure::new(0.0, 0.0);
    }
    let mut lo = if sign == Ordering::Less {
        -f64::MAX
    } else {
        0.0
    };
    let mut hi = if sign == Ordering::Greater {
        f64::MAX
    } else {
        0.0
    };
    if compare(lo)? == Ordering::Less || compare(hi)? == Ordering::Greater {
        return Err(Unresolved::Overflow);
    }
    loop {
        for edge in [lo, hi] {
            if compare(edge)? == Ordering::Equal {
                return Enclosure::new(edge, edge);
            }
        }
        let (l, h) = (rank(lo), rank(hi));
        if h - l <= 1 {
            return Enclosure::new(lo, hi);
        }
        let edge = unrank(l + (h - l) / 2);
        match compare(edge)? {
            Ordering::Less => hi = edge,
            Ordering::Equal => return Enclosure::new(edge, edge),
            Ordering::Greater => lo = edge,
        }
    }
}

/// Tight directed expansion quotient, or typed uncertainty. Residuals use
/// N+2D terms; W also bounds numerator/denominator rounding (N+1,D+1).
fn quotient<const N: usize, const D: usize, const W: usize>(
    numerator: &Expansion<N>,
    denominator: &Expansion<D>,
) -> Numeric<Enclosure> {
    let sign = denominator.sign();
    if sign == Ordering::Equal {
        return Err(Unresolved::Unsupported);
    }
    let residual = |value| -> Numeric<Ordering> {
        let product: Expansion<W> = Expansion::<1>::scalar(value)?.mul(denominator)?;
        let residual: Expansion<W> = numerator.sub(&product)?;
        Ok(if sign == Ordering::Less {
            residual.neg().sign()
        } else {
            residual.sign()
        })
    };
    if numerator.is_extended() || denominator.is_extended() {
        let direction = if sign == Ordering::Less {
            numerator.neg().sign()
        } else {
            numerator.sign()
        };
        return finite_bracket(direction, residual);
    }
    let n = numerator.round::<W>()?;
    let d = denominator.round::<W>()?;
    let mut range = Enclosure::new(n[0], n[1])?.div(Enclosure::new(d[0], d[1])?)?;
    loop {
        for value in [range.lo, range.hi] {
            if residual(value)? == Ordering::Equal {
                return Enclosure::new(value, value);
            }
        }
        let (lo, hi) = (rank(range.lo), rank(range.hi));
        if hi - lo <= 1 {
            return Ok(range);
        }
        let middle = unrank(lo + (hi - lo) / 2);
        match residual(middle)? {
            Ordering::Less => range.hi = middle,
            Ordering::Equal => return Enclosure::new(middle, middle),
            Ordering::Greater => range.lo = middle,
        }
    }
}

/// Closed finite ordered binary64 interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Enclosure {
    pub(super) lo: f64,
    pub(super) hi: f64,
}

impl Enclosure {
    pub(super) fn new(lo: f64, hi: f64) -> Numeric<Self> {
        Expansion::<1>::scalar(lo)?;
        Expansion::<1>::scalar(hi)?;
        if lo > hi {
            return Err(Unresolved::InvalidPrecondition);
        }
        Ok(Self { lo, hi })
    }

    fn add(self, other: Self) -> Numeric<Self> {
        let endpoint = |a, b| -> Numeric<[f64; 2]> {
            let sum: Expansion<2> = Expansion::<1>::scalar(a)?.add(&Expansion::<1>::scalar(b)?)?;
            sum.round::<3>()
        };
        Self::new(
            endpoint(self.lo, other.lo)?[0],
            endpoint(self.hi, other.hi)?[1],
        )
    }

    pub(super) fn sub(self, other: Self) -> Numeric<Self> {
        self.add(Self::new(-other.hi, -other.lo)?)
    }

    fn corners(
        self,
        other: Self,
        operation: impl Fn(f64, f64) -> Numeric<[f64; 2]>,
    ) -> Numeric<Self> {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for a in [self.lo, self.hi] {
            for b in [other.lo, other.hi] {
                let bounds = operation(a, b)?;
                lo = lo.min(bounds[0]);
                hi = hi.max(bounds[1]);
            }
        }
        Self::new(lo, hi)
    }

    fn mul(self, other: Self) -> Numeric<Self> {
        self.corners(other, |a, b| {
            let product: Expansion<2> =
                Expansion::<1>::scalar(a)?.mul(&Expansion::<1>::scalar(b)?)?;
            product.round::<3>()
        })
    }

    fn div(self, other: Self) -> Numeric<Self> {
        if other.lo <= 0.0 && other.hi >= 0.0 {
            return Err(Unresolved::Unsupported);
        }
        self.corners(other, |a, b| {
            let quotient = checked(a / b)?;
            if quotient == 0.0 && a != 0.0 && !expansion::extended() {
                return Err(Unresolved::Underflow);
            }
            let product: Expansion<2> =
                Expansion::<1>::scalar(quotient)?.mul(&Expansion::<1>::scalar(b)?)?;
            let residual: Expansion<3> = Expansion::<1>::scalar(a)?.sub(&product)?;
            let sign = if b > 0.0 {
                residual.sign()
            } else {
                residual.neg().sign()
            };
            Ok(match sign {
                Ordering::Less => [adjacent(quotient, sign)?, quotient],
                Ordering::Equal => [quotient, quotient],
                Ordering::Greater => [quotient, adjacent(quotient, sign)?],
            })
        })
    }
}

fn source_value(
    offset: f64,
    step: f64,
    index: u64,
    center: bool,
    parameter: f64,
) -> Numeric<Expansion<AFFINE>> {
    let offset = Expansion::<1>::scalar(offset)?;
    let step_value = Expansion::<1>::scalar(step)?;
    if step == 0.0 {
        return Err(Unresolved::InvalidPrecondition);
    }
    let integer = integer(index)?;
    let shifted: Expansion<AFFINE> =
        integer.add(&Expansion::<1>::scalar(if center { 0.5 } else { 0.0 })?)?;
    let local: Expansion<AFFINE> = shifted.add(&Expansion::<1>::scalar(parameter)?)?;
    let scaled: Expansion<AFFINE> = step_value.mul(&local)?;
    offset.add(&scaled)
}

fn integer(value: u64) -> Numeric<Expansion<2>> {
    let high = Expansion::<1>::scalar((value >> 32) as f64 * 4294967296.0)?;
    high.add(&Expansion::<1>::scalar((value & 0xffff_ffff) as f64)?)
}

/// Exact nonnegative source-pixel boundary, including (u64::MAX + 1/2).
#[derive(Clone, Copy, Debug)]
pub(super) struct SourceBoundary {
    pub(super) integer: u64,
    pub(super) half: bool,
}

impl From<u64> for SourceBoundary {
    fn from(integer: u64) -> Self {
        Self {
            integer,
            half: false,
        }
    }
}

impl SourceBoundary {
    pub(super) fn representable(self) -> Numeric<f64> {
        let value: Expansion<3> = integer(self.integer)?
            .add(&Expansion::<1>::scalar(if self.half { 0.5 } else { 0.0 })?)?;
        let [lo, hi] = value.round::<4>()?;
        if lo == hi {
            Ok(lo)
        } else {
            Err(Unresolved::Rounding)
        }
    }
}

/// Exact physical constraints retained independently of outward parameter bounds.
#[derive(Clone, Copy, Debug)]
pub(super) struct SourceAxis {
    pub(super) offset: f64,
    pub(super) step: f64,
    pub(super) index: u64,
    pub(super) center: bool,
    pub(super) extent: u64,
}

impl SourceAxis {
    fn coordinate_difference(self, edge: f64) -> Numeric<Expansion<10>> {
        source_value(self.offset, self.step, self.index, self.center, 0.0)?
            .sub(&Expansion::<1>::scalar(edge)?)
    }
    /// Exact parameter-zero physical coordinate minus an integer/half edge.
    /// (index(2)+center(1))*step(1)+offset(1)-integer(2)-half(1): 10 terms.
    fn difference(self, edge: SourceBoundary) -> Numeric<Expansion<10>> {
        source_value(self.offset, self.step, self.index, self.center, 0.0)?
            .sub::<2, 10>(&integer(edge.integer)?)?
            .sub(&Expansion::<1>::scalar(if edge.half { 0.5 } else { 0.0 })?)
    }

    pub(super) fn compare(self, parameter: f64, edge: SourceBoundary) -> Numeric<Ordering> {
        // Parameter adds one term before multiplication: 12 terms in total.
        let difference: Expansion<{ AFFINE + 3 }> =
            source_value(self.offset, self.step, self.index, self.center, parameter)?
                .sub::<2, { AFFINE + 3 }>(&integer(edge.integer)?)?
                .sub(&Expansion::<1>::scalar(if edge.half { 0.5 } else { 0.0 })?)?;
        Ok(difference.sign())
    }

    pub(super) fn bounds(self, parameter: Enclosure) -> Numeric<Enclosure> {
        source_bounds(self.offset, self.step, self.index, self.center, parameter)
    }

    /// Tight outward preimage of an edge bracketed by finite parameters.
    /// At most 64 rank bisections; an arithmetic failure supplies no endpoint.
    fn preimage(self, edge: u64, mut range: Enclosure) -> Numeric<Enclosure> {
        loop {
            for p in [range.lo, range.hi] {
                if self.compare(p, edge.into())? == Ordering::Equal {
                    return Enclosure::new(p, p);
                }
            }
            let (lo, hi) = (rank(range.lo), rank(range.hi));
            if hi - lo <= 1 {
                return Ok(range);
            }
            let p = if range.lo < 0.0 && range.hi > 0.0 {
                0.0
            } else {
                unrank(lo + (hi - lo) / 2)
            };
            if (self.compare(p, edge.into())? == Ordering::Less) == (self.step > 0.0) {
                range.lo = p;
            } else {
                range.hi = p;
            }
        }
    }

    /// Intersects a closed band with the exact preimage of [0,extent].
    /// None proves emptiness; rounding uncertainty cannot establish absence.
    pub(super) fn clip(self, band: Enclosure) -> Numeric<Option<Enclosure>> {
        let (lower, upper) = if self.step > 0.0 {
            (0, self.extent)
        } else {
            (self.extent, 0)
        };
        let direction = if self.step > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        };
        if self.compare(band.hi, lower.into())? == direction
            || self.compare(band.lo, upper.into())? == direction.reverse()
        {
            return Ok(None);
        }
        let lo = if self.compare(band.lo, lower.into())? == direction {
            self.preimage(lower, band)?.lo
        } else {
            band.lo
        };
        let hi = if self.compare(band.hi, upper.into())? == direction.reverse() {
            self.preimage(upper, band)?.hi
        } else {
            band.hi
        };
        Ok(Some(Enclosure::new(lo, hi)?))
    }
}

/// Exact comparison of a reconstructed physical source coordinate to an edge.
#[cfg(test)]
fn source_compare(
    offset: f64,
    step: f64,
    index: u64,
    center: bool,
    parameter: f64,
    edge: f64,
) -> Numeric<Ordering> {
    let difference: Expansion<{ AFFINE + 1 }> =
        source_value(offset, step, index, center, parameter)?
            .sub(&Expansion::<1>::scalar(edge)?)?;
    Ok(difference.sign())
}

/// Tight directed range of offset+step*(index+center+parameter), in physical
/// source pixels. Integer index is exact even above 2^53; center is 0 or 1/2.
/// Negative steps exchange parameter endpoints. Step zero declines completion.
fn source_bounds(
    offset: f64,
    step: f64,
    index: u64,
    center: bool,
    parameter: Enclosure,
) -> Numeric<Enclosure> {
    let endpoint = |p| source_value(offset, step, index, center, p)?.round::<{ AFFINE + 1 }>();
    let (lo, hi) = if step > 0.0 {
        (parameter.lo, parameter.hi)
    } else {
        (parameter.hi, parameter.lo)
    };
    Enclosure::new(endpoint(lo)?[0], endpoint(hi)?[1])
}
