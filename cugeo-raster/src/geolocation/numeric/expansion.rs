// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{adjacent, checked, Numeric, Unresolved};
use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::TryReserveError;
use std::mem::MaybeUninit;

thread_local! { static EXTENDED: Cell<bool> = const { Cell::new(false) }; }

pub(in crate::geolocation) fn extended() -> bool {
    EXTENDED.with(Cell::get)
}

pub(in crate::geolocation) fn with_extended<T>(operation: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            EXTENDED.with(|mode| mode.set(self.0));
        }
    }
    let _restore = Restore(EXTENDED.with(|mode| mode.replace(true)));
    operation()
}

/// Nonoverlapping components with optional separate binary exponents and no zeros.
/// Every successful operation preserves the exact real sum. No heap storage.
pub(super) struct Expansion<const N: usize> {
    terms: [MaybeUninit<f64>; N],
    powers: [MaybeUninit<i32>; N],
    len: usize,
    wide: bool,
}

impl<const N: usize> Clone for Expansion<N> {
    fn clone(&self) -> Self {
        let mut result = Self {
            terms: [MaybeUninit::uninit(); N],
            powers: [MaybeUninit::uninit(); N],
            len: self.len,
            wide: self.wide,
        };
        result.terms[..self.len].copy_from_slice(&self.terms[..self.len]);
        if self.wide {
            result.powers[..self.len].copy_from_slice(&self.powers[..self.len]);
        }
        result
    }
}

impl<const N: usize> std::fmt::Debug for Expansion<N> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.wide {
            return f
                .debug_list()
                .entries((0..self.len).map(|i| {
                    let term = self.term(i);
                    (term.value, term.power)
                }))
                .finish();
        }
        f.debug_tuple("Expansion").field(&self.values()).finish()
    }
}

impl<const N: usize> Expansion<N> {
    fn view(&self) -> View<'_> {
        View {
            terms: &self.terms,
            powers: &self.powers,
            len: self.len,
            wide: self.wide,
        }
    }

    fn buffer(&mut self) -> Buffer<'_> {
        Buffer {
            terms: &mut self.terms,
            powers: &mut self.powers,
            len: &mut self.len,
            wide: &mut self.wide,
        }
    }

    fn values(&self) -> &[f64] {
        // SAFETY: push writes before advancing len; clone and grow copy only
        // initialized prefixes. No other operation increases len.
        unsafe { std::slice::from_raw_parts(self.terms.as_ptr().cast(), self.len) }
    }
    pub(super) fn scalar(value: f64) -> Numeric<Self> {
        if extended() && value.is_subnormal() {
            return Self::extended_scalar(value);
        }
        if !value.is_finite() {
            return Err(Unresolved::NonFinite);
        }
        let mut result = Self {
            terms: [MaybeUninit::uninit(); N],
            powers: [MaybeUninit::uninit(); N],
            len: 0,
            wide: false,
        };
        result.push(normal(value)?)?;
        Ok(result)
    }

    pub(super) fn extended_scalar(value: f64) -> Numeric<Self> {
        if !value.is_finite() {
            return Err(Unresolved::NonFinite);
        }
        let mut result = Self {
            terms: [MaybeUninit::uninit(); N],
            powers: [MaybeUninit::uninit(); N],
            len: 0,
            wide: true,
        };
        result.push_term(Term::new(value, 0))?;
        Ok(result)
    }

    fn push(&mut self, value: f64) -> Numeric<()> {
        if value != 0.0 {
            if self.len == N {
                return Err(Unresolved::Capacity);
            }
            self.terms[self.len].write(value);
            self.len += 1;
        }
        Ok(())
    }

    pub(super) fn add<const M: usize, const O: usize>(
        &self,
        other: &Expansion<M>,
    ) -> Numeric<Expansion<O>> {
        let mut result = Expansion::scalar(0.0)?;
        result.buffer().sum(self.view(), other.view(), false)?;
        Ok(result)
    }

    pub(super) fn neg(&self) -> Self {
        let mut result = self.clone();
        for (i, &term) in self.values().iter().enumerate() {
            result.terms[i].write(-term);
        }
        result
    }

    pub(super) fn sub<const M: usize, const O: usize>(
        &self,
        other: &Expansion<M>,
    ) -> Numeric<Expansion<O>> {
        let mut result = Expansion::scalar(0.0)?;
        result.buffer().sum(self.view(), other.view(), true)?;
        Ok(result)
    }

    pub(super) fn mul<const M: usize, const O: usize>(
        &self,
        other: &Expansion<M>,
    ) -> Numeric<Expansion<O>> {
        let mut result = Expansion::scalar(0.0)?;
        result.buffer().product(self.view(), other.view())?;
        Ok(result)
    }

    pub(super) fn sign(&self) -> Ordering {
        self.values()
            .last()
            .unwrap_or(&0.0)
            .partial_cmp(&0.0)
            .unwrap()
    }

    /// Returns the tight finite binary64 enclosure, or declines completion.
    /// Both endpoints are checked against the exact sum; estimation is no proof.
    pub(super) fn round<const O: usize>(&self) -> Numeric<[f64; 2]> {
        if self.wide {
            let compare = |value| -> Numeric<Ordering> {
                Ok(self.sub::<1, O>(&Expansion::<1>::scalar(value)?)?.sign())
            };
            return super::finite_bracket(self.sign(), compare).map(|r| [r.lo, r.hi]);
        }
        let estimate = self.values().iter().try_fold(0.0, |a, b| checked(a + b))?;
        let scalar = Expansion::<1>::scalar(estimate)?;
        let difference: Expansion<O> = self.sub(&scalar)?;
        let direction = difference.sign();
        if direction == Ordering::Equal {
            return Ok([estimate, estimate]);
        }
        let neighbor = adjacent(estimate, direction)?;
        let remainder: Expansion<O> = self.sub(&Expansion::<1>::scalar(neighbor)?)?;
        if remainder.sign() == direction {
            return Err(Unresolved::Rounding);
        }
        Ok(if direction == Ordering::Less {
            [neighbor, estimate]
        } else {
            [estimate, neighbor]
        })
    }

    fn term(&self, i: usize) -> Term {
        self.view().term(i)
    }

    fn push_term(&mut self, term: Term) -> Numeric<()> {
        if term.value != 0.0 {
            if self.len == N {
                return Err(Unresolved::Capacity);
            }
            self.terms[self.len].write(term.value);
            self.powers[self.len].write(term.power);
            self.len += 1;
        }
        Ok(())
    }

    pub(super) fn leading_power(&self) -> i32 {
        if self.len == 0 {
            i32::MIN
        } else {
            self.term(self.len - 1).power
        }
    }

    pub(super) fn is_extended(&self) -> bool {
        self.wide
    }

    pub(super) fn approximate(&self, power: i32) -> f64 {
        (0..self.len)
            .map(|i| {
                let t = self.term(i);
                t.value * 2.0_f64.powi(t.power.saturating_sub(power))
            })
            .sum()
    }
}

#[derive(Clone, Copy)]
struct View<'a> {
    terms: &'a [MaybeUninit<f64>],
    powers: &'a [MaybeUninit<i32>],
    len: usize,
    wide: bool,
}

impl<'a> View<'a> {
    fn values(self) -> &'a [f64] {
        // SAFETY: every push initializes the term before advancing len.
        unsafe { std::slice::from_raw_parts(self.terms.as_ptr().cast(), self.len) }
    }

    fn term(self, i: usize) -> Term {
        if !self.wide {
            return Term::new(self.values()[i], 0);
        }
        // SAFETY: wide pushes initialize both parallel prefixes before len.
        unsafe {
            Term {
                value: self.terms[i].assume_init(),
                power: self.powers[i].assume_init(),
            }
        }
    }

    fn sign(self) -> Ordering {
        self.values()
            .last()
            .unwrap_or(&0.0)
            .partial_cmp(&0.0)
            .unwrap()
    }
}

struct Buffer<'a> {
    terms: &'a mut [MaybeUninit<f64>],
    powers: &'a mut [MaybeUninit<i32>],
    len: &'a mut usize,
    wide: &'a mut bool,
}

impl Buffer<'_> {
    fn view(&self) -> View<'_> {
        View {
            terms: self.terms,
            powers: self.powers,
            len: *self.len,
            wide: *self.wide,
        }
    }

    fn clear(&mut self, wide: bool) {
        *self.len = 0;
        *self.wide = wide;
    }

    fn push(&mut self, value: f64, power: i32) -> Numeric<()> {
        if value != 0.0 {
            if *self.len == self.terms.len() {
                return Err(Unresolved::Capacity);
            }
            self.terms[*self.len].write(value);
            if *self.wide {
                self.powers[*self.len].write(power);
            }
            *self.len += 1;
        }
        Ok(())
    }

    fn grow(&mut self, mut value: f64) -> Numeric<()> {
        let mut written = 0;
        // Every error replaces an already-read component.
        for i in 0..*self.len {
            let (sum, error) = two_sum(value, self.view().values()[i])?;
            if error != 0.0 {
                self.terms[written].write(error);
                written += 1;
            }
            value = sum;
        }
        *self.len = written;
        self.push(value, 0)
    }

    fn grow_term(&mut self, mut value: Term) -> Numeric<()> {
        let mut written = 0;
        for i in 0..*self.len {
            let (sum, error) = value.add(self.view().term(i));
            if error.value != 0.0 {
                self.terms[written].write(error.value);
                self.powers[written].write(error.power);
                written += 1;
            }
            value = sum;
        }
        *self.len = written;
        self.push(value.value, value.power)
    }

    fn sum(&mut self, a: View<'_>, b: View<'_>, subtract: bool) -> Numeric<()> {
        if !a.wide && !b.wide {
            self.clear(false);
            let fast = (|| -> Numeric<()> {
                for &value in a.values() {
                    self.grow(value)?;
                }
                for &value in b.values() {
                    self.grow(if subtract { -value } else { value })?;
                }
                Ok(())
            })();
            match fast {
                Err(Unresolved::Underflow) if extended() => (),
                result => return result,
            }
        }
        self.clear(true);
        for i in 0..a.len {
            self.grow_term(a.term(i))?;
        }
        for i in 0..b.len {
            let mut value = b.term(i);
            if subtract {
                value.value = -value.value;
            }
            self.grow_term(value)?;
        }
        Ok(())
    }

    fn product(&mut self, a: View<'_>, b: View<'_>) -> Numeric<()> {
        if !a.wide && !b.wide {
            self.clear(false);
            let fast = (|| -> Numeric<()> {
                for &x in a.values() {
                    for &y in b.values() {
                        let (product, error) = two_product(x, y)?;
                        self.grow(error)?;
                        self.grow(product)?;
                    }
                }
                Ok(())
            })();
            match fast {
                Err(Unresolved::Underflow) if extended() => (),
                result => return result,
            }
        }
        self.clear(true);
        for i in 0..a.len {
            for j in 0..b.len {
                let x = a.term(i);
                let y = b.term(j);
                let product = x.value * y.value;
                let error = x.value.mul_add(y.value, -product);
                let power = x.power.checked_add(y.power).ok_or(Unresolved::Overflow)?;
                self.grow_term(Term::new(error, power))?;
                self.grow_term(Term::new(product, power))?;
            }
        }
        Ok(())
    }

    fn times_four(&mut self) -> Numeric<()> {
        for i in 0..*self.len {
            if *self.wide {
                // SAFETY: the wide initialized prefix includes every exponent.
                let power = unsafe { self.powers[i].assume_init() };
                self.powers[i].write(power.checked_add(2).ok_or(Unresolved::Overflow)?);
            } else {
                self.terms[i].write(checked(self.view().values()[i] * 4.0)?);
            }
        }
        Ok(())
    }
}

struct Storage {
    terms: Vec<MaybeUninit<f64>>,
    powers: Vec<MaybeUninit<i32>>,
    len: usize,
    wide: bool,
}

impl Storage {
    fn try_new(capacity: usize) -> Result<Self, TryReserveError> {
        let mut terms = Vec::new();
        terms.try_reserve_exact(capacity)?;
        terms.resize_with(capacity, MaybeUninit::uninit);
        let mut powers = Vec::new();
        powers.try_reserve_exact(capacity)?;
        powers.resize_with(capacity, MaybeUninit::uninit);
        Ok(Self {
            terms,
            powers,
            len: 0,
            wide: false,
        })
    }

    fn view(&self) -> View<'_> {
        View {
            terms: &self.terms,
            powers: &self.powers,
            len: self.len,
            wide: self.wide,
        }
    }

    fn buffer(&mut self) -> Buffer<'_> {
        Buffer {
            terms: &mut self.terms,
            powers: &mut self.powers,
            len: &mut self.len,
            wide: &mut self.wide,
        }
    }

    fn retained_bytes(&self) -> Option<usize> {
        self.terms
            .capacity()
            .checked_mul(std::mem::size_of::<f64>())?
            .checked_add(
                self.powers
                    .capacity()
                    .checked_mul(std::mem::size_of::<i32>())?,
            )
    }
}

/// Reusable discriminant buffers; capacities follow b*b, a*c and their difference.
pub(in crate::geolocation) struct Scratch {
    square: Storage,
    product: Storage,
    difference: Storage,
}

impl Scratch {
    const SQUARE: usize = 2 * super::LINEAR * super::LINEAR;
    const PRODUCT: usize = 2 * super::QUADRATIC * super::CONSTANT;

    pub(in crate::geolocation) const fn requested_bytes() -> usize {
        (Self::SQUARE + Self::PRODUCT + super::DISCRIMINANT)
            * (std::mem::size_of::<f64>() + std::mem::size_of::<i32>())
    }

    pub(in crate::geolocation) fn try_new() -> Result<Self, TryReserveError> {
        Ok(Self {
            square: Storage::try_new(Self::SQUARE)?,
            product: Storage::try_new(Self::PRODUCT)?,
            difference: Storage::try_new(super::DISCRIMINANT)?,
        })
    }

    pub(in crate::geolocation) fn retained_bytes(&self) -> Option<usize> {
        self.square
            .retained_bytes()?
            .checked_add(self.product.retained_bytes()?)?
            .checked_add(self.difference.retained_bytes()?)
    }

    pub(super) fn discriminant(
        &mut self,
        a: &Expansion<{ super::QUADRATIC }>,
        b: &Expansion<{ super::LINEAR }>,
        c: &Expansion<{ super::CONSTANT }>,
    ) -> Numeric<(Ordering, bool)> {
        self.square.buffer().product(b.view(), b.view())?;
        self.product.buffer().product(a.view(), c.view())?;
        self.product.buffer().times_four()?;
        self.difference
            .buffer()
            .sum(self.square.view(), self.product.view(), true)?;
        Ok((self.difference.view().sign(), self.difference.wide))
    }
}

// Nonoverlapping normalized significands keep the floating expansion's term
// bounds, while an integer exponent preserves products below binary64 range.
#[derive(Clone, Copy)]
struct Term {
    value: f64,
    power: i32,
}

impl Term {
    fn new(value: f64, power: i32) -> Self {
        if value == 0.0 {
            return Self { value, power: 0 };
        }
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 2047) as i32;
        let fraction = bits & ((1 << 52) - 1);
        let (significand, shift) = if exponent == 0 {
            let high = 63 - fraction.leading_zeros();
            (
                (fraction << (52 - high)) & ((1 << 52) - 1),
                high as i32 - 1074,
            )
        } else {
            (fraction, exponent - 1023)
        };
        Self {
            value: f64::from_bits((bits & (1 << 63)) | (1023 << 52) | significand),
            power: power + shift,
        }
    }

    fn add(mut self, mut other: Self) -> (Self, Self) {
        if self.value == 0.0 {
            return (other, self);
        }
        if other.value == 0.0 {
            return (self, other);
        }
        if self.power < other.power {
            std::mem::swap(&mut self, &mut other);
        }
        let distance = self.power - other.power;
        if distance >= 54 {
            return (self, other);
        }
        let b = other.value * f64::from_bits(((1023 - distance) as u64) << 52);
        let sum = self.value + b;
        let bv = sum - self.value;
        let av = sum - bv;
        let error = (self.value - av) + (b - bv);
        (Self::new(sum, self.power), Self::new(error, self.power))
    }
}

fn normal(value: f64) -> Numeric<f64> {
    if value.is_subnormal() {
        Err(Unresolved::Underflow)
    } else {
        checked(value)
    }
}

fn two_sum(a: f64, b: f64) -> Numeric<(f64, f64)> {
    let sum = normal(a + b)?;
    let bv = normal(sum - a)?;
    let av = normal(sum - bv)?;
    let br = normal(b - bv)?;
    let ar = normal(a - av)?;
    Ok((sum, normal(ar + br)?))
}

fn least_bit(value: f64) -> i32 {
    let bits = value.to_bits() & !(1 << 63);
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let significand = (bits & ((1 << 52) - 1)) | (1 << 52);
    exponent - 52 + significand.trailing_zeros() as i32
}

fn two_product(a: f64, b: f64) -> Numeric<(f64, f64)> {
    if a == 0.0 || b == 0.0 {
        return Ok((0.0, 0.0));
    }
    // The exact product and its FMA residual lie on this dyadic grid. Requiring
    // its least bit to be normal prevents an unrepresentable residual rounding
    // silently to zero, including when the rounded product itself is normal.
    if least_bit(a) + least_bit(b) < -1022 {
        return Err(Unresolved::Underflow);
    }
    let product = normal(a * b)?;
    Ok((product, normal(a.mul_add(b, -product))?))
}
