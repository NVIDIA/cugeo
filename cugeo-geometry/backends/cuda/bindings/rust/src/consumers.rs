// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded prepared consumers and immutable batches.
use super::*;
use std::ops::Range;
pub(super) struct ConsumerApi {
    pub(super) selection: raw::CopySelection,
    pub(super) pairs: raw::CopyPairs,
}
impl ConsumerApi {
    pub(super) unsafe fn load(library: &Library) -> Result<Self> {
        unsafe {
            Ok(Self {
                selection: *library
                    .get(b"cugeo_geometry_cuda_result_copy_selection_host\0")
                    .map_err(load_error)?,
                pairs: *library
                    .get(b"cugeo_geometry_cuda_result_copy_pairs_host\0")
                    .map_err(load_error)?,
            })
        }
    }
}
pub(super) struct CursorApi {
    pub(super) create: raw::CursorCreate,
    pub(super) next: raw::CursorNext,
    pub(super) cancel: raw::CursorCancel,
    pub(super) info: raw::CursorInfo,
    pub(super) release: raw::Release,
}
impl CursorApi {
    pub(super) unsafe fn load(library: &Library) -> Result<Self> {
        unsafe {
            Ok(Self {
                create: *library
                    .get(b"cugeo_geometry_cuda_pair_cursor_create\0")
                    .map_err(load_error)?,
                next: *library
                    .get(b"cugeo_geometry_cuda_pair_cursor_next\0")
                    .map_err(load_error)?,
                cancel: *library
                    .get(b"cugeo_geometry_cuda_pair_cursor_cancel\0")
                    .map_err(load_error)?,
                info: *library
                    .get(b"cugeo_geometry_cuda_pair_cursor_get_info\0")
                    .map_err(load_error)?,
                release: *library
                    .get(b"cugeo_geometry_cuda_pair_cursor_release\0")
                    .map_err(load_error)?,
            })
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Consumer {
    CountRows = 1,
    Exists = 2,
    NotExists = 3,
}
#[derive(Clone, Debug)]
pub struct PreparedQuery {
    pub operation: PointRegionOperation,
    pub operand_order: OperandOrder,
    pub consumer: Consumer,
    /// Original SQL-left row range, independent of point/region handle order.
    pub left: Range<u64>,
}
impl Context {
    pub(super) fn create_pair_cursor_request(
        &self,
        points: &Geometry,
        index: &Index,
        request: &raw::PreparedRequest,
    ) -> Result<(PairCursor, Stats)> {
        let api = &self.inner.client.api.cursor;
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (api.create)(
                    self.inner.handle.as_ptr(),
                    points.handle.as_ptr(),
                    index.handle.as_ptr(),
                    request,
                    &mut handle,
                    &mut stats,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )
        .map_err(|mut e| {
            e.stats = Some(Box::new(stats));
            e
        })?;
        Ok((
            PairCursor {
                handle: nonnull(handle)?,
                context: self.clone(),
            },
            stats,
        ))
    }
    pub(super) fn prepared_request(
        &self,
        points: &Geometry,
        index: &Index,
        query: &PreparedQuery,
    ) -> Result<raw::PreparedRequest> {
        self.same(&points.context)?;
        self.same(&index.context)?;
        let info = &index.prepared_info;
        let rows = match query.operand_order {
            OperandOrder::PointRegion => points.rows,
            OperandOrder::RegionPoint => info.rows,
        };
        if query.left.start > query.left.end || query.left.end > rows {
            return Err(Error::new(
                1,
                "selected SQL-left range exceeds its original domain",
            ));
        }
        Ok(raw::PreparedRequest {
            operation: query.operation as u32,
            operand_order: query.operand_order as u32,
            consumer: query.consumer as u32,
            left_offset: query.left.start,
            left_count: query.left.end - query.left.start,
            expected_region_identity: info.region_identity,
            expected_key_version_hi: info.key_version_hi,
            expected_key_version_lo: info.key_version_lo,
            ..Default::default()
        })
    }
    /// COUNT_ROWS groups by region keys. EXISTS selects unique SQL-left rows
    /// having a TRUE partner; NOT_EXISTS includes NULL/empty rows without one.
    /// NOT_EXISTS is not nullable Boolean negation or SQL NOT IN.
    ///
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, descriptor/range errors, or
    /// native stale-index, evaluated CRS, capacity, allocation or device errors.
    pub fn execute_prepared(
        &self,
        points: &Geometry,
        index: &Index,
        query: &PreparedQuery,
    ) -> Result<DeviceResult> {
        let request = self.prepared_request(points, index, query)?;
        let api = &self.inner.client.api.prepared;
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut diagnostic = raw::Diagnostic::default();
        let code = unsafe {
            (api.execute)(
                self.inner.handle.as_ptr(),
                points.handle.as_ptr(),
                index.handle.as_ptr(),
                &request,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        self.result(code, handle, stats, &diagnostic)
    }
    /// Submission copies the request and retains both borrowed-input owner
    /// guards. Job Drop drains native work before either allocation guard drops.
    ///
    /// # Errors
    /// Returns request validation or native submission errors; execution failures
    /// are reported by the returned job.
    pub fn execute_prepared_submit(
        &self,
        points: &Geometry,
        index: &Index,
        query: &PreparedQuery,
    ) -> Result<Job> {
        let request = self.prepared_request(points, index, query)?;
        let function = self.inner.client.api.prepared_submit;
        let mut handle = std::ptr::null_mut();
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                function(
                    self.inner.handle.as_ptr(),
                    points.handle.as_ptr(),
                    index.handle.as_ptr(),
                    &request,
                    &mut handle,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        Job::new(handle, self)
    }
    /// Preflight the complete selected domain, then emit matching original row
    /// IDs in bounded immutable batches. The complete bag is valid only at DONE.
    ///
    /// # Errors
    /// Returns request validation errors or native preflight, CRS, capacity,
    /// allocation or device failures before publishing a cursor.
    pub fn pair_cursor(
        &self,
        points: &Geometry,
        index: &Index,
        operation: PointRegionOperation,
        operand_order: OperandOrder,
        left: Range<u64>,
    ) -> Result<(PairCursor, Stats)> {
        let query = PreparedQuery {
            operation,
            operand_order,
            left,
            consumer: Consumer::CountRows,
        };
        let mut request = self.prepared_request(points, index, &query)?;
        request.consumer = 4;
        self.create_pair_cursor_request(points, index, &request)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CursorState {
    Active,
    Done,
    Cancelled,
    Failed,
}
impl TryFrom<u32> for CursorState {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self> {
        Ok(match value {
            0 => Self::Active,
            1 => Self::Done,
            2 => Self::Cancelled,
            3 => Self::Failed,
            _ => return Err(Error::new(3, "invalid native cursor state")),
        })
    }
}
/// A thread-local cursor retaining its context and library. Its batches own
/// their output and may outlive this cursor and inputs.
///
/// ```compile_fail
/// fn send<T:Send>(){}
/// send::<cugeo_geometry_cuda::PairCursor>();
/// ```
pub struct PairCursor {
    handle: NonNull<std::ffi::c_void>,
    context: Context,
}
impl PairCursor {
    fn api(&self) -> &CursorApi {
        &self.context.inner.client.api.cursor
    }
    /// # Errors
    /// Propagates native query errors; returns `DEVICE_ERROR` for an unknown cursor state.
    pub fn info(&self) -> Result<raw::PairCursorInfo> {
        let mut info = raw::PairCursorInfo::default();
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe { (self.api().info)(self.handle.as_ptr(), &mut info, &mut diagnostic) },
            &diagnostic,
        )?;
        CursorState::try_from(info.state)?;
        Ok(info)
    }
    /// # Errors
    /// Returns the errors of [`Self::info`].
    pub fn state(&self) -> Result<CursorState> {
        CursorState::try_from(self.info()?.state)
    }
    /// A capacity error before work leaves ACTIVE and
    /// retryable; a post-work failure is terminal. Consult info after any error.
    /// An empty ACTIVE batch is continuation, never EOF. DONE is authoritative.
    ///
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` for zero capacity, or native capacity, cancellation,
    /// execution or device failures.
    pub fn next(&mut self, capacity: u64) -> Result<DeviceResult> {
        if capacity == 0 {
            return Err(Error::new(1, "pair batch capacity must be positive"));
        }
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut diagnostic = raw::Diagnostic::default();
        let code = unsafe {
            (self.api().next)(
                self.handle.as_ptr(),
                capacity,
                &mut handle,
                &mut stats,
                &mut diagnostic,
            )
        };
        self.context.result(code, handle, stats, &diagnostic)
    }
    /// Nonblocking cancellation; already published batches stay valid but the
    /// complete bag is unavailable unless the cursor had already reached DONE.
    /// Info may remain at its committed ACTIVE snapshot until next observes the
    /// cancellation and returns Cancelled; do not spin waiting for state alone.
    ///
    /// # Errors
    /// Propagates the native cancellation status on failure.
    pub fn cancel(&self) -> Result<()> {
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe { (self.api().cancel)(self.handle.as_ptr(), &mut diagnostic) },
            &diagnostic,
        )
    }
}
impl Drop for PairCursor {
    fn drop(&mut self) {
        unsafe { (self.api().release)(self.handle.as_ptr()) };
    }
}
/// Original unsigned row IDs in operation operand order. Pair order is
/// unspecified; duplicate row occurrences are retained.
#[derive(Debug, PartialEq, Eq)]
pub struct PairRows {
    pub left: Vec<u64>,
    pub right: Vec<u64>,
}
impl DeviceResult {
    /// # Errors
    /// Returns result-kind, extent/budget/allocation or native export errors;
    /// returns `DEVICE_ERROR` if native IDs are not sorted and unique.
    pub fn copy_selection(&self, max_export_bytes: u64) -> Result<Vec<u64>> {
        let api = &self.context.inner.client.api.consumers;
        let length = self.extent(3, 8, max_export_bytes)?;
        let mut rows = zeros::<u64>(length)?;
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (api.selection)(
                    self.handle.as_ptr(),
                    rows.as_mut_ptr(),
                    length as u64,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        if rows.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Error::new(3, "native selection is not sorted and unique"));
        }
        Ok(rows)
    }
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` for another result kind, `CAPACITY` for extent,
    /// budget or allocation failure, or native export errors.
    pub fn copy_pairs(&self, max_export_bytes: u64) -> Result<PairRows> {
        let api = &self.context.inner.client.api.consumers;
        let length = self.extent(4, 16, max_export_bytes)?;
        let mut left = zeros::<u64>(length)?;
        let mut right = zeros::<u64>(length)?;
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                (api.pairs)(
                    self.handle.as_ptr(),
                    left.as_mut_ptr(),
                    right.as_mut_ptr(),
                    length as u64,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        Ok(PairRows { left, right })
    }
}
