// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Cell, Enclosure, Outcome, Unresolved};
use crate::geolocation::numeric::world_bounds;

/// Conservative world-coordinate box of the outward closed parameter rectangle.
/// A finite box is a superset, never a certificate of exact domain membership.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::geolocation) enum Bounds {
    Empty,
    Hole,
    Finite([Enclosure; 2]),
    Unresolved(Unresolved),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::geolocation) enum Query {
    Empty,
    Hole,
    Miss,
    Candidate,
    Unresolved(Unresolved),
}

impl Bounds {
    pub(in crate::geolocation) fn new(cell: &Cell) -> Self {
        let (nodes, parameters) = match Self::input(cell) {
            Ok(input) => input,
            Err(outcome) => return outcome,
        };
        match world_bounds(nodes, parameters) {
            Ok(bounds) => Self::Finite(bounds),
            Err(reason) => Self::Unresolved(reason),
        }
    }

    pub(in crate::geolocation) fn input(
        cell: &Cell,
    ) -> Result<([[f64; 2]; 4], [Enclosure; 2]), Self> {
        match cell.outcome {
            Outcome::Empty => return Err(Self::Empty),
            Outcome::Hole => return Err(Self::Hole),
            _ => (),
        }
        let parameters = match (cell.domain.bounds, cell.outcome) {
            (Ok(None), _) => return Err(Self::Empty),
            (_, Outcome::Unresolved(reason)) => return Err(Self::Unresolved(reason)),
            (Err(reason), _) => return Err(Self::Unresolved(reason)),
            (Ok(Some(parameters)), _) => parameters,
        };
        let Some(nodes) = cell.nodes else {
            return Err(Self::Unresolved(Unresolved::InvalidPrecondition));
        };
        Ok((nodes, parameters))
    }

    /// Literal query in the same chart and units; closed-boundary hits only
    /// select candidates. Nonfinite queries cannot establish exclusion.
    pub(in crate::geolocation) fn query(self, query: [f64; 2]) -> Query {
        let bounds = match self {
            Self::Empty => return Query::Empty,
            Self::Hole => return Query::Hole,
            Self::Unresolved(reason) => return Query::Unresolved(reason),
            Self::Finite(bounds) => bounds,
        };
        if query.iter().any(|q| !q.is_finite()) {
            return Query::Unresolved(Unresolved::NonFinite);
        }
        if query
            .into_iter()
            .zip(bounds)
            .any(|(q, b)| q < b.lo || q > b.hi)
        {
            Query::Miss
        } else {
            Query::Candidate
        }
    }
}
