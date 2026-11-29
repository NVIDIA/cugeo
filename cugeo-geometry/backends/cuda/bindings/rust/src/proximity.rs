// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DWithin over an explicit occurrence domain. Descriptor validation is always
//! performed; strict NULL, negative radius, CRS and empty guards are evaluated
//! by the provider in that order for each declared occurrence.
use super::*;
use std::ops::Range;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarRadius {
    pub bits: u64,
    pub valid: bool,
}
impl ScalarRadius {
    pub const fn from_bits(bits: u64, valid: bool) -> Self {
        Self { bits, valid }
    }
    pub fn new(value: Option<f64>) -> Self {
        Self {
            bits: value.unwrap_or(0.).to_bits(),
            valid: value.is_some(),
        }
    }
}
/// Per-pair entries correspond to original declared occurrences, including
/// duplicates and missing-map entries. Submission copies these host slices.
#[derive(Clone, Copy, Debug)]
pub enum Radius<'a> {
    Scalar(ScalarRadius),
    PerPair {
        values: &'a [f64],
        validity: &'a [u8],
    },
}
impl Radius<'_> {
    fn descriptor(self, count: u64) -> Result<raw::RadiusDesc> {
        let mut d = raw::RadiusDesc::default();
        match self {
            Self::Scalar(s) => {
                d.mode = 1;
                d.count = 1;
                d.scalar_value = f64::from_bits(s.bits);
                d.scalar_validity = u32::from(s.valid);
            }
            Self::PerPair { values, validity } => {
                if u64::try_from(values.len()).ok() != Some(count)
                    || values.len() != validity.len()
                    || validity.iter().any(|v| *v > 1)
                {
                    return Err(Error::new(
                        1,
                        "radius lengths/validity differ from the declared pair domain",
                    ));
                }
                d.mode = 2;
                d.count = count;
                d.host_values_bytes = bytes(values)?;
                d.host_validity_bytes = bytes(validity)?;
                if count != 0 {
                    d.host_values = values.as_ptr();
                    d.host_validity = validity.as_ptr();
                }
            }
        }
        Ok(d)
    }
}
#[derive(Clone, Copy, Debug)]
pub enum LogicalPairing<'a> {
    Aligned,
    Indexed { left: &'a [u64], right: &'a [u64] },
    BroadcastLeft,
    BroadcastRight,
}
impl LogicalPairing<'_> {
    fn request(
        self,
        left: u64,
        right: u64,
        radius: Radius<'_>,
    ) -> Result<raw::DWithinPairsRequest> {
        let pairing = match self {
            Self::Aligned => Pairing::Aligned,
            Self::Indexed { left, right } => Pairing::Indexed {
                points: left,
                regions: right,
            },
            Self::BroadcastLeft => Pairing::BroadcastPoint,
            Self::BroadcastRight => Pairing::BroadcastRegion,
        };
        let count = pairing.pair_count(left, right)?;
        let mut d = raw::DWithinPairsRequest {
            pair_count: count,
            radius: radius.descriptor(count)?,
            ..Default::default()
        };
        d.mode = match self {
            Self::Aligned => 1,
            Self::BroadcastLeft => 3,
            Self::BroadcastRight => 4,
            Self::Indexed { left, right } => {
                d.left_indices_bytes = bytes(left)?;
                d.right_indices_bytes = bytes(right)?;
                if count != 0 {
                    d.left_indices = left.as_ptr();
                    d.right_indices = right.as_ptr();
                }
                2
            }
        };
        Ok(d)
    }
}
pub(super) struct ProximityApi {
    pub(super) pairs: raw::DWithinPairs,
    pub(super) pairs_submit: raw::DWithinPairsSubmit,
}
impl ProximityApi {
    pub(super) unsafe fn load(l: &Library) -> Result<Self> {
        unsafe {
            Ok(Self {
                pairs: *l
                    .get(b"cugeo_geometry_cuda_evaluate_dwithin_pairs\0")
                    .map_err(load_error)?,
                pairs_submit: *l
                    .get(b"cugeo_geometry_cuda_evaluate_dwithin_pairs_submit\0")
                    .map_err(load_error)?,
            })
        }
    }
}
impl Context {
    /// Logical left/right handles support Point/Point and Point/Region in either
    /// order. Radius payloads are never prevalidated as semantic errors.
    ///
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, map/radius descriptor errors,
    /// or native evaluated negative-radius, CRS, distance, capacity or device errors.
    pub fn dwithin_pairs(
        &self,
        left: &Geometry,
        right: &Geometry,
        pairing: LogicalPairing<'_>,
        radius: Radius<'_>,
    ) -> Result<DeviceResult> {
        self.same(&left.context)?;
        self.same(&right.context)?;
        let request = pairing.request(left.rows, right.rows, radius)?;
        let f = self.inner.client.api.proximity.pairs;
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut d = raw::Diagnostic::default();
        let code = unsafe {
            f(
                self.inner.handle.as_ptr(),
                left.handle.as_ptr(),
                right.handle.as_ptr(),
                &request,
                &mut handle,
                &mut stats,
                &mut d,
            )
        };
        self.result(code, handle, stats, &d)
    }
    /// Copies host maps/radii before return; the owned Job retains borrowed CUDA
    /// allocation guards until native drain/release, including on cancellation.
    ///
    /// # Errors
    /// Returns owner, map/radius descriptor or native submission errors; semantic
    /// and execution failures are reported by the returned job.
    pub fn dwithin_pairs_submit(
        &self,
        left: &Geometry,
        right: &Geometry,
        pairing: LogicalPairing<'_>,
        radius: Radius<'_>,
    ) -> Result<Job> {
        self.same(&left.context)?;
        self.same(&right.context)?;
        let request = pairing.request(left.rows, right.rows, radius)?;
        let f = self.inner.client.api.proximity.pairs_submit;
        let mut handle = std::ptr::null_mut();
        let mut d = raw::Diagnostic::default();
        checked(
            unsafe {
                f(
                    self.inner.handle.as_ptr(),
                    left.handle.as_ptr(),
                    right.handle.as_ptr(),
                    &request,
                    &mut handle,
                    &mut d,
                )
            },
            &d,
        )?;
        Job::new(handle, self)
    }
    fn dwithin_request(
        &self,
        points: &Geometry,
        index: &Index,
        order: OperandOrder,
        radius: ScalarRadius,
    ) -> Result<raw::PreparedRequest> {
        self.same(&points.context)?;
        self.same(&index.context)?;
        let info = &index.prepared_info;
        Ok(raw::PreparedRequest {
            operation: 6,
            operand_order: order as u32,
            consumer: 1,
            left_count: match order {
                OperandOrder::PointRegion => points.rows,
                OperandOrder::RegionPoint => info.rows,
            },
            expected_region_identity: info.region_identity,
            expected_key_version_hi: info.key_version_hi,
            expected_key_version_lo: info.key_version_lo,
            radius: Radius::Scalar(radius).descriptor(0)?,
            ..Default::default()
        })
    }
    /// Prepared Point/Region DWithin emits original SQL-left/right row IDs in
    /// bounded cursor batches with one scalar Float64 radius.
    ///
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, `BAD_DESCRIPTOR` for an invalid
    /// left range, or native preflight, radius, CRS, capacity or device failures.
    pub fn dwithin_pair_cursor(
        &self,
        points: &Geometry,
        index: &Index,
        order: OperandOrder,
        left: Range<u64>,
        radius: ScalarRadius,
    ) -> Result<(PairCursor, Stats)> {
        let mut request = self.dwithin_request(points, index, order, radius)?;
        let extent = request.left_count;
        if left.start > left.end || left.end > extent {
            return Err(Error::new(
                1,
                "selected SQL-left range exceeds its original domain",
            ));
        }
        request.consumer = 4;
        request.left_offset = left.start;
        request.left_count = left.end - left.start;
        self.create_pair_cursor_request(points, index, &request)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radius_domain_checks_preserve_payloads() {
        for bits in [
            0,
            1 << 63,
            0x7ff8000000000042,
            (-1f64).to_bits(),
            f64::INFINITY.to_bits(),
        ] {
            let d = Radius::Scalar(ScalarRadius::from_bits(bits, true))
                .descriptor(0)
                .unwrap();
            assert_eq!(d.scalar_value.to_bits(), bits);
        }
        assert!(LogicalPairing::BroadcastLeft
            .request(0, 0, Radius::Scalar(ScalarRadius::new(None)))
            .is_err());
        assert!(Radius::PerPair {
            values: &[-1.],
            validity: &[0]
        }
        .descriptor(0)
        .is_err());
        assert!(Radius::PerPair {
            values: &[-1.],
            validity: &[2]
        }
        .descriptor(1)
        .is_err());
        assert!(Radius::PerPair {
            values: &[-1.],
            validity: &[0]
        }
        .descriptor(1)
        .is_ok());
        let d = LogicalPairing::Indexed {
            left: &[1, u64::MAX, 1],
            right: &[0, 0, 0],
        }
        .request(
            2,
            1,
            Radius::PerPair {
                values: &[1., 2., 3.],
                validity: &[1, 0, 1],
            },
        )
        .unwrap();
        assert_eq!(d.radius.count, 3);
    }
}
