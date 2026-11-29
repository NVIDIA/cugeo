// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prepared Point-to-Region reductions over device-resident accumulator
//! payloads (`cugeo/geometry/cuda/cuda_interop/point_regions.h`,
//! `contracts/prepared-point-region-reduction.md`).
use super::*;
use std::ops::Range;
pub(super) struct ReductionApi {
    pub(super) submit: raw::ReducePointRegionsSubmit,
    pub(super) copy: raw::CopyPointRegionReductions,
}
impl ReductionApi {
    pub(super) unsafe fn load(library: &Library) -> Result<Self> {
        // SAFETY: caller of Client::load supplies trusted ABI-compatible code.
        unsafe {
            Ok(Self {
                submit: *library
                    .get(b"cugeo_geometry_cuda_reduce_prepared_point_regions_device_submit\0")
                    .map_err(load_error)?,
                copy: *library
                    .get(b"cugeo_geometry_cuda_result_copy_point_region_reductions_host\0")
                    .map_err(load_error)?,
            })
        }
    }
}
/// One reduction over a prepared Region index in Point-to-Region orientation.
///
/// `points` is the declared Point interval of the complete Point geometry; the
/// Region side is always the complete prepared domain. Only the topology
/// operations are accepted here; DWithin needs a radius this request does not
/// carry and returns status 5.
#[derive(Clone, Debug)]
pub struct PointRegionReduction<'a> {
    pub operation: PointRegionOperation,
    pub points: Range<u64>,
    /// At most [`raw::POINT_REGION_MAX_ACCUMULATORS`] states. Each descriptor
    /// is aligned with the complete Point geometry, even for a sliced
    /// interval. `COUNT_VALID` takes no value span; `SUM_VALID_I64` takes
    /// signed Int64 values. Validity is all-valid (null), one byte per row, or
    /// an Arrow LSB-first bitmap with a bit offset.
    pub accumulators: &'a [raw::CudaPointRegionAccumulatorDesc],
    /// An explicit, nondefault stream of this context's CUDA context (see
    /// [`Context::cuda_identity`]).
    pub producer_stream: raw::Handle,
}
/// Host copy of a reduction result: one row per physical prepared Region row,
/// including NULL, empty and unmatched rows. `values`, `valid_counts` and
/// `validity` are accumulator-major, `accumulator_count * region_rows.len()`
/// entries, in descriptor order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointRegionReductions {
    /// The prepared index's original source row of each Region row.
    pub region_rows: Vec<u64>,
    /// COUNT_VALID: the valid match count. SUM_VALID_I64: the sum of valid
    /// values, zero when invalid.
    pub values: Vec<i64>,
    pub valid_counts: Vec<u64>,
    /// COUNT_VALID: always true, including zero. SUM_VALID_I64: whether any
    /// valid value matched.
    pub validity: Vec<bool>,
}
impl Context {
    /// NULL/EMPTY Points and Regions never match; duplicate/NULL keys never merge
    /// Region rows. Submission copies descriptors and retains Point/index handles;
    /// its work follows prior writes on `request.producer_stream`. Read the result
    /// with [`DeviceResult::copy_point_region_reductions`]. Cancellation accepted
    /// before terminal completion yields `CANCELLED` (7), with no result.
    ///
    /// # Safety
    /// Accumulator spans must cover the complete Point geometry on this context's
    /// device and stay live and immutable until the job is terminal. Order writes
    /// on `request.producer_stream`, an explicit stream of this CUDA context,
    /// before the call; keep that stream live until terminal.
    ///
    /// # Errors
    /// Submission returns `BAD_DESCRIPTOR` (1) for a null producer stream,
    /// out-of-domain Point range or malformed accumulator metadata; `WRONG_OWNER`
    /// (9) for foreign Point/index contexts; `CAPACITY` (2) for extent overflow;
    /// `UNSUPPORTED` (5) for DWithin or unadmitted accumulator count. Other native
    /// submission/CUDA-identity failures propagate. [`Job::wait`] reports
    /// `STALE_RESOURCE` (6) for Point/Region identity or key-version mismatches,
    /// prepared semantic errors (including `CRS_MISMATCH` (12)), and `CAPACITY` (2)
    /// for conservative signed count/sum overflow declines.
    pub unsafe fn reduce_prepared_point_regions_submit(
        &self,
        points: &Geometry,
        index: &Index,
        request: &PointRegionReduction<'_>,
    ) -> Result<Job> {
        if request.operation == PointRegionOperation::DWithin {
            return Err(Error::new(
                5,
                "the binding's point-region reduction carries no DWithin radius",
            ));
        }
        if request.producer_stream.is_null() {
            return Err(Error::new(
                1,
                "reduction requires an explicit producer stream",
            ));
        }
        let spatial = self.prepared_request(
            points,
            index,
            &PreparedQuery {
                operation: request.operation,
                operand_order: OperandOrder::PointRegion,
                consumer: Consumer::CountRows,
                left: request.points.clone(),
            },
        )?;
        let identity = self.cuda_identity()?;
        let count = u64::try_from(request.accumulators.len())
            .map_err(|_| Error::new(1, "accumulator count exceeds ABI width"))?;
        let descriptor = raw::CudaPointRegionReductionDesc {
            spatial,
            expected_point_identity: points.identity,
            accumulators: request.accumulators.as_ptr(),
            accumulator_count: count,
            accumulators_bytes: bytes(request.accumulators)?,
            cuda_context: identity.context,
            producer_stream: request.producer_stream,
            device_ordinal: identity.device_ordinal,
            ..Default::default()
        };
        let api = &self.inner.client.api.reduction;
        let mut handle = std::ptr::null_mut();
        let mut diagnostic = raw::Diagnostic::default();
        // SAFETY: the descriptor borrows host slices only for this call;
        // device spans and the stream are the caller's obligation.
        checked(
            unsafe {
                (api.submit)(
                    self.inner.handle.as_ptr(),
                    points.handle.as_ptr(),
                    index.handle.as_ptr(),
                    &descriptor,
                    &mut handle,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        Job::new(handle, self)
    }
}
impl DeviceResult {
    /// The byte budget covers native staging and returned vectors.
    ///
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` for a wrong result kind or accumulator count,
    /// `CAPACITY` for extent, budget or allocation failure, `DEVICE_ERROR` for
    /// invalid validity bytes, or native export errors.
    pub fn copy_point_region_reductions(
        &self,
        accumulator_count: u64,
        max_export_bytes: u64,
    ) -> Result<PointRegionReductions> {
        let api = &self.context.inner.client.api.reduction;
        let states = usize::try_from(accumulator_count)
            .map_err(|_| Error::new(2, "host result extent overflow"))?;
        let per_region = states
            .checked_mul(8 + 8 + 1 + 1)
            .and_then(|b| b.checked_add(8))
            .ok_or_else(|| Error::new(2, "host export byte overflow"))?;
        let regions = self.extent(
            raw::RESULT_POINT_REGION_REDUCTIONS,
            per_region,
            max_export_bytes,
        )?;
        let cells = regions
            .checked_mul(states)
            .ok_or_else(|| Error::new(2, "host export byte overflow"))?;
        let mut region_rows = zeros::<u64>(regions)?;
        let mut values = zeros::<i64>(cells)?;
        let mut valid_counts = zeros::<u64>(cells)?;
        let mut validity = zeros::<u8>(cells)?;
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (api.copy)(
                    self.handle.as_ptr(),
                    region_rows.as_mut_ptr(),
                    values.as_mut_ptr(),
                    valid_counts.as_mut_ptr(),
                    validity.as_mut_ptr(),
                    accumulator_count,
                    regions as u64,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if validity.iter().any(|&v| v > 1) {
            return Err(Error::new(3, "invalid native reduction validity"));
        }
        Ok(PointRegionReductions {
            region_rows,
            values,
            valid_counts,
            validity: validity.into_iter().map(|v| v == 1).collect(),
        })
    }
}
