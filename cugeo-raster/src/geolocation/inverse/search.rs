// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete private lattice queries; multiplicity precedes imagery coverage.
//! Pair proofs require verified roots of the same immutable lattice and query,
//! from different cells. Certificates and their spent work move without refinement.

use super::{affine, bilinear, Isolated, Outcome};
use crate::geolocation::cell::{bounds, Cell, Cells};
use crate::geolocation::numeric::{
    Numeric, PointCertificate, RationalPoint, SourceAxis, SourceBoundary, Unresolved,
};
use crate::geolocation::GeolocationGrid;
use crate::Result;
use std::cmp::Ordering;

#[cfg(test)]
mod search_tests;

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Certificates retain bounded inline storage."
)]
pub(in crate::geolocation) enum Certificate {
    Affine(RationalPoint),
    Bilinear(bilinear::Point),
}

impl PointCertificate for Certificate {
    fn compare_source_coordinate(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: f64,
    ) -> Numeric<Ordering> {
        match self {
            Self::Affine(p) => p.compare_source_coordinate(parameter, axis, edge),
            Self::Bilinear(p) => p.compare_source_coordinate(parameter, axis, edge),
        }
    }
    fn compare_parameter(&self, axis: usize, edge: f64) -> Numeric<Ordering> {
        match self {
            Self::Affine(p) => p.compare_parameter(axis, edge),
            Self::Bilinear(p) => p.compare_parameter(axis, edge),
        }
    }
    fn compare_source(
        &self,
        parameter: usize,
        axis: SourceAxis,
        edge: SourceBoundary,
    ) -> Numeric<Ordering> {
        match self {
            Self::Affine(p) => p.compare_source(parameter, axis, edge),
            Self::Bilinear(p) => p.compare_source(parameter, axis, edge),
        }
    }
}

#[derive(Debug)]
pub(in crate::geolocation) struct Witness<T = Certificate> {
    pub(in crate::geolocation) root: Isolated<T>,
    pub(in crate::geolocation) nodes: [[f64; 2]; 4],
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::geolocation) enum Relation {
    Same,
    Distinct,
}

fn node(index: [usize; 2], corner: [usize; 2]) -> Numeric<[usize; 2]> {
    Ok([
        index[0]
            .checked_add(corner[0])
            .ok_or(Unresolved::Overflow)?,
        index[1]
            .checked_add(corner[1])
            .ok_or(Unresolved::Overflow)?,
    ])
}

/// Exact identity on closed cell bands, including extended free parameters.
/// Equal-index pairs require single-solve provenance outside this relation.
pub(in crate::geolocation) fn relation<A: PointCertificate, B: PointCertificate>(
    a: &Witness<A>,
    b: &Witness<B>,
) -> Numeric<Relation> {
    let mut corners = [[0; 2]; 2];
    let mut differing = 0;
    let mut fixed_axis = None;
    let mut difficulty = None;
    for k in 0..2 {
        let (early, late, ai, bi) = match a.root.index[k].cmp(&b.root.index[k]) {
            Ordering::Less => (
                &a.root.certificate as &dyn PointCertificate,
                &b.root.certificate as &dyn PointCertificate,
                0,
                1,
            ),
            Ordering::Greater => (
                &b.root.certificate as &dyn PointCertificate,
                &a.root.certificate as &dyn PointCertificate,
                1,
                0,
            ),
            Ordering::Equal => continue,
        };
        let gap = a.root.index[k].abs_diff(b.root.index[k]);
        if gap >= 2 {
            return Ok(Relation::Distinct);
        }
        corners[ai][k] = 1;
        corners[bi][k] = 0;
        differing += 1;
        fixed_axis = Some(k);
        let tests = [
            early.compare_parameter(k, 1.0),
            late.compare_parameter(k, 0.0),
        ];
        if tests
            .iter()
            .any(|t| matches!(t, Ok(o) if *o != Ordering::Equal))
        {
            return Ok(Relation::Distinct);
        }
        for test in tests {
            if let Err(reason) = test {
                difficulty.get_or_insert(reason);
            }
        }
    }
    if let Some(reason) = difficulty {
        return Err(reason);
    }
    let Some(fixed) = fixed_axis else {
        return Err(Unresolved::InvalidPrecondition);
    };
    if differing == 2 {
        return if node(a.root.index, corners[0])? == node(b.root.index, corners[1])? {
            Ok(Relation::Same)
        } else {
            Err(Unresolved::InvalidPrecondition)
        };
    }
    let free = 1 - fixed;
    let mut endpoints = [[0.0; 2]; 2];
    for (end, endpoint) in endpoints.iter_mut().enumerate() {
        corners[0][free] = end;
        corners[1][free] = end;
        if node(a.root.index, corners[0])? != node(b.root.index, corners[1])? {
            return Err(Unresolved::InvalidPrecondition);
        }
        let p = a.nodes[corners[0][0] + 2 * corners[0][1]];
        let q = b.nodes[corners[1][0] + 2 * corners[1][1]];
        if p != q || p.iter().any(|v| !v.is_finite()) {
            return Err(Unresolved::InvalidPrecondition);
        }
        *endpoint = p;
    }
    if endpoints[0] != endpoints[1] {
        return Ok(Relation::Same);
    }
    // A constant edge has no injectivity proof; exact shared corners still identify a point.
    for end in [0.0, 1.0] {
        let tests = [
            a.root.certificate.compare_parameter(free, end),
            b.root.certificate.compare_parameter(free, end),
        ];
        if tests == [Ok(Ordering::Equal); 2] {
            return Ok(Relation::Same);
        }
        for test in tests {
            if let Err(reason) = test {
                difficulty.get_or_insert(reason);
            }
        }
    }
    Err(difficulty.unwrap_or(Unresolved::Unsupported))
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "The unique certificate moves into completion."
)]
pub(in crate::geolocation) enum SearchResult {
    Absent,
    Unique(Witness),
    Ambiguous,
    Unresolved(Unresolved),
}

#[derive(Default)]
struct Aggregate {
    representative: Option<Witness>,
    uncertainty: Option<Unresolved>,
}

impl Aggregate {
    fn add(&mut self, witness: Witness) -> bool {
        if let Some(first) = &self.representative {
            match relation(first, &witness) {
                Ok(Relation::Distinct) => return true,
                Ok(Relation::Same) => (),
                Err(reason) => {
                    self.uncertainty.get_or_insert(reason);
                }
            }
        } else {
            self.representative = Some(witness);
        }
        false
    }

    fn finish(self) -> SearchResult {
        if let Some(reason) = self.uncertainty {
            SearchResult::Unresolved(reason)
        } else if let Some(witness) = self.representative {
            SearchResult::Unique(witness)
        } else {
            SearchResult::Absent
        }
    }
}

fn witness<T>(
    root: Isolated<T>,
    nodes: [[f64; 2]; 4],
    wrap: impl FnOnce(T) -> Certificate,
) -> Witness {
    Witness {
        root: Isolated {
            index: root.index,
            domain: root.domain,
            certificate: wrap(root.certificate),
            parameters: root.parameters,
        },
        nodes,
    }
}

/// Literal query in the lattice chart. Structural geometry admission precedes
/// numerical query classification; nonfinite components are Unresolved(NonFinite).
pub(in crate::geolocation) fn query(
    geometry: GeolocationGrid<'_>,
    point: [f64; 2],
    scratch: &mut crate::geolocation::numeric::Scratch,
) -> Result<SearchResult> {
    scan(Cells::new(geometry)?, point, scratch)
}

fn scan(
    cells: impl Iterator<Item = Result<Cell>>,
    point: [f64; 2],
    scratch: &mut crate::geolocation::numeric::Scratch,
) -> Result<SearchResult> {
    scan_bounded(
        cells.map(|cell| cell.map(|cell| (cell, bounds::Bounds::new(&cell)))),
        point,
        scratch,
    )
}

/// Owned immutable cell data and query-independent conservative bounds.
/// Preparation admits every cell; numerical uncertainty remains a query outcome.
#[cfg(test)]
pub(in crate::geolocation) struct Prepared {
    cells: Vec<(Cell, bounds::Bounds)>,
}

#[cfg(test)]
impl Prepared {
    pub(in crate::geolocation) fn new(geometry: GeolocationGrid<'_>) -> Result<Self> {
        let mut cells = Vec::new();
        for cell in Cells::new(geometry)? {
            let cell = cell?;
            cells.try_reserve(1).map_err(|_| {
                crate::Error::ResourceLimit(
                    "resource limit: prepared geolocation cells allocation failed".into(),
                )
            })?;
            cells.push((cell, bounds::Bounds::new(&cell)));
        }
        Ok(Self { cells })
    }

    pub(in crate::geolocation) fn query(
        &self,
        point: [f64; 2],
        scratch: &mut crate::geolocation::numeric::Scratch,
    ) -> Result<SearchResult> {
        scan_bounded(self.cells.iter().copied().map(Ok), point, scratch)
    }
}

fn scan_bounded(
    cells: impl Iterator<Item = Result<(Cell, bounds::Bounds)>>,
    point: [f64; 2],
    scratch: &mut crate::geolocation::numeric::Scratch,
) -> Result<SearchResult> {
    if point.iter().any(|v| !v.is_finite()) {
        return Ok(SearchResult::Unresolved(Unresolved::NonFinite));
    }
    let mut aggregate = Aggregate::default();
    for cell in cells {
        let (cell, bounds) = cell?;
        if matches!(
            bounds.query(point),
            bounds::Query::Empty | bounds::Query::Hole | bounds::Query::Miss
        ) {
            continue;
        }
        let reason = match affine(&cell, point) {
            Outcome::Empty | Outcome::Hole | Outcome::Absent => continue,
            Outcome::Isolated(root) => {
                if aggregate.add(witness(root, cell.nodes.unwrap(), Certificate::Affine)) {
                    return Ok(SearchResult::Ambiguous);
                }
                continue;
            }
            Outcome::Unresolved(reason) => reason,
            Outcome::Singular => Unresolved::Unsupported,
            Outcome::NonAffine => match bilinear::solve(&cell, point, scratch) {
                bilinear::Outcome::Empty | bilinear::Outcome::Hole | bilinear::Outcome::Absent => {
                    continue
                }
                bilinear::Outcome::Deferred(reason) => match reason {
                    bilinear::Deferred::Eliminant(
                        crate::geolocation::numeric::quadratic::Deferred::Zero
                        | crate::geolocation::numeric::quadratic::Deferred::Repeated,
                    )
                    | bilinear::Deferred::ZeroRecovery => Unresolved::Unsupported,
                },
                bilinear::Outcome::Unresolved(reason) => reason,
                bilinear::Outcome::Finite(roots) => {
                    if roots.iter().all(Option::is_some) {
                        return Ok(SearchResult::Ambiguous);
                    }
                    for root in roots.into_iter().flatten() {
                        if aggregate.add(witness(root, cell.nodes.unwrap(), Certificate::Bilinear))
                        {
                            return Ok(SearchResult::Ambiguous);
                        }
                    }
                    continue;
                }
            },
        };
        aggregate.uncertainty.get_or_insert(reason);
    }
    Ok(aggregate.finish())
}
