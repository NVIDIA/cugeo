// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private inverse certificates and complete lattice search; no pixel status.

use super::cell::{Cell, Domain, Outcome as CellOutcome};
use super::numeric::{self, AffineBranch, Enclosure, Numeric, RationalPoint, Unresolved};

#[cfg(test)]
mod affine_tests;
pub(super) mod bilinear;
pub(super) mod completion;
pub(super) mod search;

#[derive(Debug)]
pub(super) struct Isolated<T = RationalPoint> {
    pub(super) index: [usize; 2],
    pub(super) domain: Domain,
    pub(super) certificate: T,
    pub(super) parameters: [Enclosure; 2],
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "Certificates use bounded stack storage."
)]
pub(super) enum Outcome {
    Empty,
    Hole,
    NonAffine,
    Singular,
    Absent,
    Isolated(Isolated),
    Unresolved(Unresolved),
}

pub(super) fn affine(cell: &Cell, query: [f64; 2]) -> Outcome {
    let solve = || -> Numeric<Outcome> {
        match cell.outcome {
            CellOutcome::Empty => return Ok(Outcome::Empty),
            CellOutcome::Hole => return Ok(Outcome::Hole),
            CellOutcome::Unresolved(reason) => return Err(reason),
            CellOutcome::Finite => (),
        }
        let certificate =
            match numeric::affine(cell.nodes.ok_or(Unresolved::InvalidPrecondition)?, query)? {
                AffineBranch::NonAffine => return Ok(Outcome::NonAffine),
                AffineBranch::Singular => return Ok(Outcome::Singular),
                AffineBranch::Root(point) => point,
            };
        if !cell.domain.contains_point(&certificate)? {
            return Ok(Outcome::Absent);
        }
        Ok(Outcome::Isolated(Isolated {
            index: cell.index,
            domain: cell.domain,
            parameters: certificate.enclosures()?,
            certificate,
        }))
    };
    solve().unwrap_or_else(Outcome::Unresolved)
}

#[cfg(all(test, cugeo_native_ortho, feature = "cuda"))]
mod local_ortho {
    //! Local orthorectification with explicit CPU or CUDA inverse selection.
    include!("../../experiments/native_ortho/driver.rs");
}

#[cfg(all(test, cugeo_native_ortho))]
mod local_host {
    include!("../../experiments/native_ortho/host_probe.rs");
}
