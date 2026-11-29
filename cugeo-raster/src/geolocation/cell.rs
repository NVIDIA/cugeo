// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host traversal of complete cells, with closed outward parameter bounds and
//! retained exact physical constraints. Outcomes describe geometry candidates,
//! never inverse completion, uniqueness, imagery validity or sampled pixels.

use super::numeric::{Enclosure, Numeric, PointCertificate, SourceAxis, Unresolved};
use super::{CoordinateType, CoordinateView, Coordinates, GeolocationGrid, RegistrationConvention};
use crate::{Error, Result};
use std::cmp::Ordering;

pub(super) mod bounds;
#[cfg(test)]
pub(super) mod cell_tests;

#[derive(Clone, Copy, Debug)]
pub(super) struct Domain {
    pub(super) axes: [SourceAxis; 2],
    /// None proves an empty rectangle. Err retains an unresolved clipping decision.
    pub(super) bounds: Numeric<Option<[Enclosure; 2]>>,
}

impl Domain {
    /// Tests an exact point against closed band and physical bounds.
    pub(super) fn contains_point(self, point: &impl PointCertificate) -> Numeric<bool> {
        let Some(bounds) = self.bounds? else {
            return Ok(false);
        };
        for (k, (bound, axis)) in bounds.into_iter().zip(self.axes).enumerate() {
            if point.compare_parameter(k, bound.lo)? == Ordering::Less
                || point.compare_parameter(k, bound.hi)? == Ordering::Greater
                || point.compare_source(k, axis, (0).into())? == Ordering::Less
                || point.compare_source(k, axis, (axis.extent).into())? == Ordering::Greater
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Tests binary64 parameters against both closed physical constraints.
    /// Outward bounds alone are insufficient at nonrepresentable preimages.
    #[cfg(test)]
    pub(super) fn contains(self, uv: [f64; 2]) -> Numeric<bool> {
        let Some(bounds) = self.bounds? else {
            return Ok(false);
        };
        for ((p, bound), axis) in uv.into_iter().zip(bounds).zip(self.axes) {
            if p < bound.lo || p > bound.hi {
                return Ok(false);
            }
            if axis.compare(p, 0.into())? == Ordering::Less
                || axis.compare(p, axis.extent.into())? == Ordering::Greater
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Empty,
    Hole,
    Finite,
    Unresolved(Unresolved),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Cell {
    /// Node column and row; corners are P00,P10,P01,P11 in X/Y order.
    pub(super) index: [usize; 2],
    pub(super) nodes: Option<[[f64; 2]; 4]>,
    pub(super) domain: Domain,
    pub(super) outcome: Outcome,
}

/// Borrows admitted views without expansion, allocation or host copies.
/// Every complete cell is returned once; proven empty cells need no node read.
pub(super) struct Cells<'a> {
    geometry: GeolocationGrid<'a>,
    next: usize,
    count: usize,
}

impl<'a> Cells<'a> {
    pub(super) fn new(geometry: GeolocationGrid<'a>) -> Result<Self> {
        let (Coordinates::Dense { x, y } | Coordinates::SeparableAxes { x, y }) =
            geometry.coordinates();
        if [x, y].iter().any(|v| !v.residency().is_host_accessible()) {
            return Err(Error::Unsupported(
                "missing capability: host geolocation traversal cannot access device coordinates"
                    .into(),
            ));
        }
        let [ny, nx] = geometry.node_shape();
        let count = (nx - 1).checked_mul(ny - 1).ok_or_else(address_error)?;
        Ok(Self {
            geometry,
            next: 0,
            count,
        })
    }

    fn cell(&self, index: [usize; 2]) -> Result<Cell> {
        let g = self.geometry;
        let registration = g.registration();
        let center = registration.convention() == RegistrationConvention::PixelCenter;
        let axes = std::array::from_fn(|k| SourceAxis {
            offset: registration.offsets()[k],
            step: registration.steps()[k],
            index: index[k] as u64,
            center,
            extent: g.source_shape()[1 - k] as u64,
        });
        let clipped = std::array::from_fn::<_, 2, _>(|k| {
            let lo = if center && index[k] == 0 { -0.5 } else { 0.0 };
            let hi = if index[k] == g.node_shape()[1 - k] - 2 {
                if center {
                    1.5
                } else {
                    2.0
                }
            } else {
                1.0
            };
            axes[k].clip(Enclosure::new(lo, hi)?)
        });
        let bounds = if clipped.iter().any(|b| matches!(b, Ok(None))) {
            Ok(None)
        } else {
            clipped[0].and_then(|u| clipped[1].map(|v| Some([u.unwrap(), v.unwrap()])))
        };
        let domain = Domain { axes, bounds };
        if matches!(bounds, Ok(None)) {
            return Ok(Cell {
                index,
                nodes: None,
                domain,
                outcome: Outcome::Empty,
            });
        }
        let [i, j] = index;
        let right = i.checked_add(1).ok_or_else(address_error)?;
        let bottom = j.checked_add(1).ok_or_else(address_error)?;
        let mut nodes = [[0.0; 2]; 4];
        for (node, [column, row]) in
            nodes
                .iter_mut()
                .zip([[i, j], [right, j], [i, bottom], [right, bottom]])
        {
            *node = match g.coordinates() {
                Coordinates::Dense { x, y } => [load(x, row, column)?, load(y, row, column)?],
                Coordinates::SeparableAxes { x, y } => [load(x, 0, column)?, load(y, 0, row)?],
            };
        }
        let outcome = if nodes.iter().any(|p| g.x_nodata() == Some(p[0])) {
            Outcome::Hole
        } else if nodes.iter().flatten().any(|v| !v.is_finite()) {
            Outcome::Unresolved(Unresolved::NonFinite)
        } else if let Err(reason) = bounds {
            Outcome::Unresolved(reason)
        } else {
            Outcome::Finite
        };
        Ok(Cell {
            index,
            nodes: Some(nodes),
            domain,
            outcome,
        })
    }
}

impl Iterator for Cells<'_> {
    type Item = Result<Cell>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next == self.count {
            return None;
        }
        let width = self.geometry.node_shape()[1] - 1;
        let index = [self.next % width, self.next / width];
        self.next += 1;
        Some(self.cell(index))
    }
}

fn address_error() -> Error {
    Error::Buffer("geolocation cell address exceeds admitted extent".into())
}

fn load(view: CoordinateView<'_>, row: usize, column: usize) -> Result<f64> {
    let [height, width] = view.shape();
    let [rs, cs] = view.strides_bytes();
    let offset = row
        .checked_mul(rs)
        .and_then(|r| column.checked_mul(cs).and_then(|c| r.checked_add(c)))
        .ok_or_else(address_error)?;
    if row >= height
        || column >= width
        || offset
            .checked_add(view.dtype().size())
            .filter(|end| *end <= view.extent_bytes())
            .is_none()
    {
        return Err(address_error());
    }
    // SAFETY: Cells::new checks both residencies before any load. Admission
    // proves alignment/span, and the borrowed view guarantees readable lifetime.
    Ok(unsafe {
        let p = view.as_ptr().add(offset);
        match view.dtype() {
            CoordinateType::F32 => f64::from(p.cast::<f32>().read()),
            CoordinateType::F64 => p.cast::<f64>().read(),
        }
    })
}
