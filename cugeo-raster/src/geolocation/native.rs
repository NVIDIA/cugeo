// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cell::Cells;
use super::inverse::{completion, search};
use super::GeolocationGrid;
use crate::warp::{
    AffinePlan, Interpolation, InvalidOutputPolicy, NodataPolicy, PixelStatus, WarpOptions,
};
use crate::{DataType, Error, Result};
use std::mem::size_of;

/// Synchronous host inverse in the borrowed lattice's literal CRS chart.
/// Construction checks residency without reading nodes. Each query traverses
/// every eligible cell unless ambiguity is proved, using admitted arithmetic
/// scratch and one workspace slot. Geometry stays borrowed and unchanged. CUDA views
/// return Unsupported; no CRS conversion or host fallback is performed.
pub struct InversePlan<'a> {
    geometry: GeolocationGrid<'a>,
    sampler: AffinePlan,
}

/// Reusable host storage for one inverse's certificate and completion state.
/// Allocations are independent of lattice and query counts and reused across
/// queries. The discriminant buffers and one completion slot are retained;
/// no candidate list is allocated. Smaller arithmetic values use fixed stack storage.
pub struct HostInverseWorkspace {
    completed: Vec<completion::Completion>,
    arithmetic: super::numeric::Scratch,
}

impl<'a> InversePlan<'a> {
    /// Binds nearest or bilinear sampling decisions to the source dimensions.
    /// One-pixel source axes use the shared sampler's nearest rule. No node
    /// admission, scan, copy, allocation or invertibility precondition occurs.
    pub fn new(geometry: GeolocationGrid<'a>, interpolation: Interpolation) -> Result<Self> {
        Cells::new(geometry)?;
        let [height, width] = geometry.source_shape();
        let sampler = AffinePlan::new(
            width,
            height,
            1,
            1,
            1,
            DataType::F32,
            [0., 1., 0., 0., 0., 1.],
            WarpOptions {
                interpolation,
                nodata_policy: NodataPolicy::AnyBand,
                invalid_output_policy: InvalidOutputPolicy::Fill,
                source_nodata: None,
                output_fill: 0.,
            },
        )?;
        Ok(Self { geometry, sampler })
    }

    /// Minimum requested workspace payload in bytes, including discriminant
    /// scratch and one completion slot. Excludes caller queries/outputs,
    /// borrowed geometry and smaller fixed-capacity arithmetic stack values.
    pub const fn workspace_bytes(&self) -> usize {
        size_of::<completion::Completion>() + super::numeric::Scratch::requested_bytes()
    }

    /// Allocates reusable arithmetic buffers and one completion slot within
    /// `budget_bytes`, checking actual retained vector capacities. Insufficient
    /// budget or allocation failure returns global ResourceLimit before queries
    /// or outputs are accessed. Numerical capacity/exhaustion uses pixel status 3.
    pub fn create_workspace(&self, budget_bytes: usize) -> Result<HostInverseWorkspace> {
        let resource =
            || Error::ResourceLimit("host inverse workspace allocation exceeds capacity".into());
        if budget_bytes < self.workspace_bytes() {
            return Err(resource());
        }
        let mut completed = Vec::new();
        completed.try_reserve_exact(1).map_err(|_| resource())?;
        let arithmetic = super::numeric::Scratch::try_new().map_err(|_| resource())?;
        if completed
            .capacity()
            .checked_mul(size_of::<completion::Completion>())
            .and_then(|n| n.checked_add(arithmetic.retained_bytes()?))
            .is_none_or(|n| n > budget_bytes)
        {
            return Err(resource());
        }
        Ok(HostInverseWorkspace {
            completed,
            arithmetic,
        })
    }

    /// Maps host X/Y queries into source pixel-corner coordinates synchronously.
    /// Output lengths must equal the query count; an empty batch is valid.
    /// Valid (0) requires a unique inverse and proved coverage/nearest/nonzero
    /// contributor decisions. Proved absence or half-open coverage failure is
    /// OutsideSource (1); ambiguity and numerical uncertainty are CoordinateFailure
    /// (3). Invalid coordinates are filled with NaN. Imagery is not accessed;
    /// its validity/nodata decisions remain the sampler's responsibility.
    /// Work is O(queries * complete cells), with no candidate cap or index.
    pub fn map_host(
        &self,
        queries: &[[f64; 2]],
        source_coordinates: &mut [[f64; 2]],
        statuses: &mut [PixelStatus],
        workspace: &mut HostInverseWorkspace,
    ) -> Result<()> {
        if queries.len() != source_coordinates.len() || queries.len() != statuses.len() {
            return Err(Error::Buffer("inverse query/output lengths differ".into()));
        }
        super::numeric::with_extended(|| {
            for ((&query, coordinate), status) in
                queries.iter().zip(source_coordinates).zip(statuses)
            {
                workspace.completed.clear();
                workspace.completed.push(completion::complete(
                    search::query(self.geometry, query, &mut workspace.arithmetic)?,
                    &self.sampler,
                ));
                (*coordinate, *status) = match &workspace.completed[0].state {
                    completion::State::Sample(axes) => {
                        (axes.map(|a| a.coordinate), PixelStatus::Valid)
                    }
                    completion::State::Absent | completion::State::Outside => {
                        ([f64::NAN; 2], PixelStatus::OutsideSource)
                    }
                    completion::State::Ambiguous | completion::State::Unresolved(_) => {
                        ([f64::NAN; 2], PixelStatus::CoordinateFailure)
                    }
                };
                workspace.completed[0].witness.take();
            }
            Ok(())
        })
    }
}
