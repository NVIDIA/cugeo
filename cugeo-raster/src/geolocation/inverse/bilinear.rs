// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Cell, CellOutcome, Isolated};
use crate::geolocation::numeric::{
    quadratic, Enclosure, LinearPoint, Numeric, PointCertificate, SourceAxis, SourceBoundary,
    Unresolved,
};
use quadratic::recovery::{self, Recovered};
use std::cmp::Ordering;

#[cfg(test)]
mod bilinear_tests;

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Exact certificates retain bounded inline storage."
)]
pub(in crate::geolocation) enum Point {
    Rational(LinearPoint),
    Quadratic(recovery::Point),
}

impl Point {
    fn enclosures(&mut self) -> Numeric<[Enclosure; 2]> {
        match self {
            Self::Rational(p) => p.enclosures(),
            Self::Quadratic(p) => p.enclosures(),
        }
    }
}

impl PointCertificate for Point {
    fn compare_source_coordinate(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: f64,
    ) -> Numeric<Ordering> {
        match self {
            Self::Rational(p) => p.compare_source_coordinate(parameter, axis, edge),
            Self::Quadratic(p) => p.compare_source_coordinate(parameter, axis, edge),
        }
    }
    fn compare_parameter(&self, axis: usize, edge: f64) -> Numeric<Ordering> {
        match self {
            Self::Rational(p) => p.compare_parameter(axis, edge),
            Self::Quadratic(p) => p.compare_parameter(axis, edge),
        }
    }
    fn compare_source(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: SourceBoundary,
    ) -> Numeric<Ordering> {
        match self {
            Self::Rational(p) => p.compare_source(parameter, axis, edge),
            Self::Quadratic(p) => p.compare_source(parameter, axis, edge),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::geolocation) enum Deferred {
    Eliminant(quadratic::Deferred),
    ZeroRecovery,
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Certificates use bounded stack storage."
)]
pub(in crate::geolocation) enum Outcome {
    Empty,
    Hole,
    Deferred(Deferred),
    Absent,
    Finite([Option<Isolated<Point>>; 2]),
    Unresolved(Unresolved),
}

pub(in crate::geolocation) fn solve(
    cell: &Cell,
    query: [f64; 2],
    scratch: &mut crate::geolocation::numeric::Scratch,
) -> Outcome {
    let mut classify = || -> Numeric<Outcome> {
        match cell.outcome {
            CellOutcome::Empty => return Ok(Outcome::Empty),
            CellOutcome::Hole => return Ok(Outcome::Hole),
            CellOutcome::Unresolved(reason) => return Err(reason),
            CellOutcome::Finite => (),
        }
        let nodes = cell.nodes.ok_or(Unresolved::InvalidPrecondition)?;
        let domain = if crate::geolocation::numeric::extended() {
            cell.domain.bounds?.map(|d| d[0])
        } else {
            None
        };
        let branches = match quadratic::classify_domain(nodes, query, domain, scratch)? {
            quadratic::Roots::Absent => return Ok(Outcome::Absent),
            quadratic::Roots::Linear(candidate) => {
                let Some(certificate) = candidate.recover(nodes, query)? else {
                    return Ok(Outcome::Deferred(Deferred::ZeroRecovery));
                };
                return Ok(if cell.domain.contains_point(&certificate)? {
                    Outcome::Finite([
                        Some(Isolated {
                            index: cell.index,
                            domain: cell.domain,
                            parameters: certificate.enclosures()?,
                            certificate: Point::Rational(certificate),
                        }),
                        None,
                    ])
                } else {
                    Outcome::Absent
                });
            }
            quadratic::Roots::Deferred(reason) => {
                return Ok(Outcome::Deferred(Deferred::Eliminant(reason)))
            }
            quadratic::Roots::Distinct(branches) => branches,
        };
        let Some(domain) = cell.domain.bounds? else {
            return Ok(Outcome::Absent);
        };
        let mut roots = [None, None];
        for (slot, branch) in roots.iter_mut().zip(branches) {
            // An eliminant root outside this closed band cannot contribute,
            // even when its other parameter has no recovery denominator.
            if branch.compare(domain[0].lo)? == Ordering::Less
                || branch.compare(domain[0].hi)? == Ordering::Greater
            {
                continue;
            }
            let mut certificate = match recovery::recover(branch, nodes, query)? {
                Recovered::Extraneous => continue,
                Recovered::ZeroVector => return Ok(Outcome::Deferred(Deferred::ZeroRecovery)),
                Recovered::Point(point) => Point::Quadratic(point),
            };
            if cell.domain.contains_point(&certificate)? {
                *slot = Some(Isolated {
                    index: cell.index,
                    domain: cell.domain,
                    parameters: certificate.enclosures()?,
                    certificate,
                });
            }
        }
        Ok(if roots.iter().any(Option::is_some) {
            Outcome::Finite(roots)
        } else {
            Outcome::Absent
        })
    };
    classify().unwrap_or_else(Outcome::Unresolved)
}
