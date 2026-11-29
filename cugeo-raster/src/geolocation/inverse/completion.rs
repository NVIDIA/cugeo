// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded completion of an original unique search witness for a bound sampler.
//! Source intervals and signed map-minus-source errors are in source pixels.
//! No imagery, public inverse, dtype accuracy promise, or additional work budget.

use super::bilinear::Point;
use super::search::{Certificate, SearchResult, Witness};
use crate::geolocation::numeric::{
    adjacent, Enclosure, Numeric, PointCertificate, SourceAxis, SourceBoundary, Unresolved,
};
use crate::warp::{bilinear_axis, AffinePlan, Interpolation};
use std::cmp::Ordering;

#[cfg(test)]
mod completion_tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::geolocation) struct AxisSample {
    pub(in crate::geolocation) coordinate: f64,
    pub(in crate::geolocation) source: Enclosure,
    /// Directed signed map-minus-exact-source error; sampler rounding is separate.
    pub(in crate::geolocation) error: Enclosure,
    pub(in crate::geolocation) lower: u64,
    pub(in crate::geolocation) upper: u64,
    pub(in crate::geolocation) weight: f64,
}

#[derive(Debug, PartialEq)]
pub(in crate::geolocation) enum State {
    Absent,
    Ambiguous,
    Outside,
    Sample([AxisSample; 2]),
    Unresolved(Unresolved),
}

#[derive(Debug)]
pub(in crate::geolocation) struct Completion {
    pub(in crate::geolocation) state: State,
    /// Original nodes/domain/certificate, including spent work and last valid (u,v).
    pub(in crate::geolocation) witness: Option<Witness>,
}

impl Certificate {
    fn advance(&mut self) -> Numeric<[Enclosure; 2]> {
        match self {
            Self::Bilinear(Point::Quadratic(p)) => {
                p.refine_with_hint()?;
                p.enclosures()
            }
            _ => Err(Unresolved::Rounding),
        }
    }
}

type Footprint = ([u64; 2], Option<SourceBoundary>, u64);

fn footprint(
    certificate: &impl PointCertificate,
    k: usize,
    axis: SourceAxis,
    sampling: Interpolation,
    hint: Option<f64>,
) -> Numeric<Footprint> {
    let compare = |edge| certificate.compare_source(k, axis, edge);
    // Binary search uses exact boundaries, never a rounded source estimate.
    let (mut lo, mut hi) = (0, axis.extent);
    if let Some(hint) = hint.filter(|v| v.is_finite() && *v >= 0.) {
        let candidate = hint.floor() as u64;
        if candidate < hi
            && matches!(
                compare(candidate.into()),
                Ok(Ordering::Equal | Ordering::Greater)
            )
            && compare((candidate + 1).into()) == Ok(Ordering::Less)
        {
            lo = candidate;
            hi = candidate + 1;
        }
    }
    while hi - lo > 1 {
        let middle = lo + (hi - lo) / 2;
        if compare(middle.into())? == Ordering::Less {
            hi = middle;
        } else {
            lo = middle;
        }
    }
    if sampling == Interpolation::Nearest {
        let edge = lo.into();
        return Ok((
            [lo; 2],
            (compare(edge)? == Ordering::Equal).then_some(edge),
            lo,
        ));
    }
    let integer = (compare(lo.into())? == Ordering::Equal).then_some(lo.into());
    let edge = SourceBoundary {
        integer: lo,
        half: true,
    };
    let (neighbors, equality) = match compare(edge)? {
        Ordering::Equal => ([lo; 2], Some(edge)),
        Ordering::Less => ([lo.saturating_sub(1), lo], integer),
        Ordering::Greater => ([lo, (lo + 1).min(axis.extent - 1)], integer),
    };
    Ok((neighbors, equality, lo))
}

fn materialize(
    mut source: Enclosure,
    (footprint, mapped_pixel): ([u64; 2], u64),
    extent: u64,
    sampling: Interpolation,
    hint: Option<f64>,
    can_search: bool,
    prove: impl Fn(f64) -> Numeric<Ordering>,
) -> Numeric<AxisSample> {
    for _ in 0..64 {
        let middle = source.lo * 0.5 + source.hi * 0.5;
        for (trial, coordinate) in [
            (true, hint),
            (false, Some(middle)),
            (false, Some(source.lo)),
            (false, Some(source.hi)),
        ]
        .into_iter()
        .filter_map(|(trial, coordinate)| coordinate.map(|v| (trial, v)))
        {
            let mut source = source;
            if coordinate < 0.0 || coordinate >= extent as f64 {
                continue;
            }
            if sampling == Interpolation::Nearest && coordinate >= 2.0_f64.powi(63) {
                continue;
            }
            // The source error fits the local binary64 representation quantum.
            // This is a finite representation criterion, not exact RN attribution.
            if coordinate == 0.0 && source.lo != source.hi {
                continue;
            }
            if source.lo == source.hi {
                if coordinate != source.lo {
                    continue;
                }
            } else {
                let lo = adjacent(coordinate, Ordering::Less)?;
                let hi = adjacent(coordinate, Ordering::Greater)?;
                if source.lo < lo || source.hi > hi {
                    if !trial && !can_search {
                        continue;
                    }
                    // Cancellation in parameter recovery can widen a source range
                    // after the parameter is already adjacent. Immutable source
                    // predicates can prove this representation quantum directly.
                    match (prove(lo), prove(hi)) {
                        (
                            Ok(Ordering::Equal | Ordering::Greater),
                            Ok(Ordering::Equal | Ordering::Less),
                        ) => (),
                        _ => continue,
                    }
                    source = Enclosure::new(source.lo.max(lo), source.hi.min(hi))?;
                }
            }
            let (lower, upper, weight) = if sampling == Interpolation::Nearest {
                let lower = coordinate.floor() as u64;
                (lower, lower, 0.0)
            } else {
                let (lo, hi, weight) =
                    bilinear_axis(coordinate, extent as usize).ok_or(Unresolved::Rounding)?;
                (lo as u64, hi as u64, weight)
            };
            if [lower, upper] == footprint && coordinate.floor() as u64 == mapped_pixel {
                return Ok(AxisSample {
                    coordinate,
                    source,
                    lower,
                    upper,
                    weight,
                    error: Enclosure::new(coordinate, coordinate)?.sub(source)?,
                });
            }
        }
        // Nonnegative finite binary64 ranks are ordered integers. A representation
        // search asks immutable exact source predicates; it neither updates nor
        // restarts the retained parameter root or its refinement budget.
        if !can_search {
            break;
        }
        let lo = source.lo.to_bits();
        let hi = source.hi.to_bits();
        if source.lo < 0.0 || hi <= lo + 1 {
            break;
        }
        let edge = f64::from_bits(lo + (hi - lo) / 2);
        match prove(edge)? {
            Ordering::Less => source.hi = edge,
            Ordering::Equal => source = Enclosure::new(edge, edge)?,
            Ordering::Greater => source.lo = edge,
        }
    }
    Err(Unresolved::Rounding)
}

#[derive(Default)]
struct Decisions {
    coverage: Option<Numeric<bool>>,
    footprints: [Option<Numeric<Footprint>>; 2],
    hints: Option<[Option<f64>; 2]>,
}

fn assess(witness: &Witness, plan: &AffinePlan, decisions: &mut Decisions) -> Numeric<State> {
    let root = &witness.root;
    let extents = [plan.source_width as u64, plan.source_height as u64];
    if root.domain.axes.map(|a| a.extent) != extents {
        return Err(Unresolved::InvalidPrecondition);
    }
    // These predicates depend on the immutable root, not its refining enclosure.
    let covered = decisions.coverage.get_or_insert_with(|| {
        for (k, axis) in root.domain.axes.into_iter().enumerate() {
            if root.certificate.compare_source(k, axis, 0.into())? == Ordering::Less
                || root
                    .certificate
                    .compare_source(k, axis, axis.extent.into())?
                    != Ordering::Less
            {
                return Ok(false);
            }
        }
        Ok(true)
    });
    if !(*covered)? {
        return Ok(State::Outside);
    }
    let sampling = plan.sampling();
    let hints = *decisions.hints.get_or_insert_with(|| {
        [0, 1].map(|k| {
            if let Certificate::Bilinear(Point::Quadratic(p)) = &root.certificate {
                p.parameter_hint(k).and_then(|v| {
                    let b = root.domain.axes[k]
                        .bounds(Enclosure::new(v, v).ok()?)
                        .ok()?;
                    Some(b.lo * 0.5 + b.hi * 0.5)
                })
            } else {
                None
            }
        })
    });
    let mut axis_sample = |k: usize| -> Numeric<AxisSample> {
        let axis = root.domain.axes[k];
        let (neighbors, equality, mapped_pixel) = (*decisions.footprints[k]
            .get_or_insert_with(|| footprint(&root.certificate, k, axis, sampling, hints[k])))?;
        let source = if let Some(edge) = equality {
            let exact = edge.representable()?;
            Enclosure::new(exact, exact)?
        } else {
            let source = axis.bounds(root.parameters[k])?;
            Enclosure::new(source.lo.max(0.0), source.hi.min(axis.extent as f64))?
        };
        let can_prove = match &root.certificate {
            Certificate::Bilinear(Point::Quadratic(_)) => {
                let u = root.parameters[0];
                u.lo == u.hi || adjacent(u.lo, Ordering::Greater).is_ok_and(|next| next >= u.hi)
            }
            _ => true,
        };
        materialize(
            source,
            (neighbors, mapped_pixel),
            axis.extent,
            sampling,
            hints[k],
            can_prove,
            |edge| root.certificate.compare_source_coordinate(k, axis, edge),
        )
    };
    Ok(State::Sample([axis_sample(0)?, axis_sample(1)?]))
}

/// Consumes a classified search, never filters candidates or repeats a solve.
/// Arithmetic failure retains the last valid two-parameter enclosure. Its map
/// error alone is not an image tolerance: qualification propagates it through
/// the fixed sampler graph and the destination dtype's actual conversion.
pub(in crate::geolocation) fn complete(search: SearchResult, plan: &AffinePlan) -> Completion {
    let mut witness = match search {
        SearchResult::Unique(witness) => witness,
        other => {
            return Completion {
                witness: None,
                state: match other {
                    SearchResult::Absent => State::Absent,
                    SearchResult::Ambiguous => State::Ambiguous,
                    SearchResult::Unresolved(reason) => State::Unresolved(reason),
                    SearchResult::Unique(_) => unreachable!(),
                },
            }
        }
    };
    let mut decisions = Decisions::default();
    let state = loop {
        // Assess before attempting any further work, including at exhaustion.
        let reason = match assess(&witness, plan, &mut decisions) {
            Ok(state) => break state,
            Err(reason) => reason,
        };
        if reason != Unresolved::Rounding {
            break State::Unresolved(reason);
        }
        match witness.root.certificate.advance() {
            Ok(parameters) => {
                let previous = witness.root.parameters;
                let intersect = |k: usize| {
                    Enclosure::new(
                        previous[k].lo.max(parameters[k].lo),
                        previous[k].hi.min(parameters[k].hi),
                    )
                };
                match intersect(0).and_then(|u| Ok([u, intersect(1)?])) {
                    Ok(valid) if valid != previous => witness.root.parameters = valid,
                    Ok(_) => break State::Unresolved(Unresolved::Rounding),
                    Err(reason) => break State::Unresolved(reason),
                }
            }
            Err(reason) => break State::Unresolved(reason),
        }
    };
    Completion {
        state,
        witness: Some(witness),
    }
}
