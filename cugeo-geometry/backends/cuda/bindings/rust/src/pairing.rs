// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit ordered pair domains. Maps never infer geometry alignment.
use super::*;
/// Host maps are copied/consumed before the blocking call returns. `u64::MAX`
/// denotes a missing operand, producing NULL under every strict predicate.
#[derive(Clone, Copy, Debug)]
pub enum Pairing<'a> {
    Aligned,
    Indexed {
        points: &'a [u64],
        regions: &'a [u64],
    },
    BroadcastPoint,
    BroadcastRegion,
}
impl Pairing<'_> {
    /// Validate complete descriptor cardinality before any zero-domain shortcut.
    ///
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` for invalid cardinalities or indices and `CAPACITY`
    /// if the maps or pair count exceed the ABI extent.
    pub fn pair_count(self, points: u64, regions: u64) -> Result<u64> {
        let invalid = |s| Error::new(1, s);
        match self {
            Self::Aligned if points == regions => Ok(points),
            Self::Aligned => Err(invalid("aligned pairing requires equal row counts")),
            Self::BroadcastPoint if points == 1 => Ok(regions),
            Self::BroadcastRegion if regions == 1 => Ok(points),
            Self::BroadcastPoint | Self::BroadcastRegion => {
                Err(invalid("broadcast singleton must contain exactly one row"))
            }
            Self::Indexed {
                points: p,
                regions: r,
            } => {
                if p.len() != r.len() {
                    return Err(invalid("paired index map lengths differ"));
                }
                bytes(p)?;
                bytes(r)?;
                if p.iter().any(|&i| i != u64::MAX && i >= points)
                    || r.iter().any(|&i| i != u64::MAX && i >= regions)
                {
                    return Err(invalid("paired index outside its original input domain"));
                }
                u64::try_from(p.len()).map_err(|_| Error::new(2, "pair count exceeds ABI width"))
            }
        }
    }
}
impl Context {
    /// Evaluate precisely the supplied occurrence domain, preserving both map
    /// order and duplicates. Inputs and returned result retain their context.
    ///
    /// # Errors
    /// Returns the errors of [`Pairing::pair_count`], `WRONG_OWNER` for foreign
    /// contexts, or native evaluated CRS, capacity, allocation or device failures.
    pub fn evaluate_pairing(
        &self,
        points: &Geometry,
        regions: &Geometry,
        pairing: Pairing<'_>,
        operation: PointRegionOperation,
        order: OperandOrder,
    ) -> Result<DeviceResult> {
        self.same(&points.context)?;
        self.same(&regions.context)?;
        let count = pairing.pair_count(points.rows, regions.rows)?;
        let function = self.inner.client.api.pairing;
        let mut request = raw::PairingRequest {
            operation: operation as u32,
            operand_order: order as u32,
            pair_count: count,
            ..Default::default()
        };
        request.mode = match pairing {
            Pairing::Aligned => 1,
            Pairing::Indexed { points, regions } => {
                if !points.is_empty() {
                    request.point_indices = points.as_ptr();
                    request.region_indices = regions.as_ptr();
                }
                request.point_indices_bytes = bytes(points)?;
                request.region_indices_bytes = bytes(regions)?;
                2
            }
            Pairing::BroadcastPoint => 3,
            Pairing::BroadcastRegion => 4,
        };
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut diagnostic = raw::Diagnostic::default();
        let code = unsafe {
            function(
                self.inner.handle.as_ptr(),
                points.handle.as_ptr(),
                regions.handle.as_ptr(),
                &request,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        self.result(code, handle, stats, &diagnostic)
    }
}
