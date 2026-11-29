// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Jobs and device interop. No CUDA toolkit is needed to compile this module.
use super::*;
use std::{any::Any, time::Duration};

pub(super) struct JobsApi {
    pairs: raw::PairsSubmit,
    release: raw::Release,
    query: raw::JobQuery,
    wait: raw::JobWait,
    cancel: raw::JobCancel,
    result: raw::JobResult,
    stats: raw::JobStats,
}
impl JobsApi {
    pub(super) unsafe fn load(lib: &Library) -> Result<Self> {
        // SAFETY: caller of Client::load supplies trusted ABI-compatible code.
        unsafe {
            Ok(Self {
                pairs: *lib
                    .get(b"cugeo_geometry_cuda_evaluate_pairs_submit\0")
                    .map_err(load_error)?,
                release: *lib
                    .get(b"cugeo_geometry_cuda_job_release\0")
                    .map_err(load_error)?,
                query: *lib
                    .get(b"cugeo_geometry_cuda_job_query\0")
                    .map_err(load_error)?,
                wait: *lib
                    .get(b"cugeo_geometry_cuda_job_wait\0")
                    .map_err(load_error)?,
                cancel: *lib
                    .get(b"cugeo_geometry_cuda_job_cancel\0")
                    .map_err(load_error)?,
                result: *lib
                    .get(b"cugeo_geometry_cuda_job_get_result\0")
                    .map_err(load_error)?,
                stats: *lib
                    .get(b"cugeo_geometry_cuda_job_get_stats\0")
                    .map_err(load_error)?,
            })
        }
    }
}
pub(super) struct CudaApi {
    identity: raw::CudaIdentity,
    result: raw::BorrowResult,
    release: raw::LeaseRelease,
}
impl CudaApi {
    pub(super) unsafe fn load(lib: &Library) -> Result<Self> {
        // SAFETY: caller of Client::load supplies trusted ABI-compatible code.
        unsafe {
            Ok(Self {
                identity: *lib
                    .get(b"cugeo_geometry_cuda_context_cuda_identity\0")
                    .map_err(load_error)?,
                result: *lib
                    .get(b"cugeo_geometry_cuda_result_borrow_device\0")
                    .map_err(load_error)?,
                release: *lib
                    .get(b"cugeo_geometry_cuda_device_lease_release\0")
                    .map_err(load_error)?,
            })
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PointRegionOperation {
    Intersects = 1,
    Contains = 2,
    Within = 3,
    Covers = 4,
    CoveredBy = 5,
    DWithin = 6,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum OperandOrder {
    PointRegion = 0,
    RegionPoint = 1,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}
impl TryFrom<u32> for JobState {
    type Error = Error;
    fn try_from(value: u32) -> Result<Self> {
        Ok(match value {
            0 => Self::Queued,
            1 => Self::Running,
            2 => Self::Succeeded,
            3 => Self::Failed,
            4 => Self::Cancelled,
            _ => return Err(Error::new(3, "invalid native job state")),
        })
    }
}
/// Borrowed CUDA identity. Do not destroy the SDK's context reference.
#[derive(Clone, Copy, Debug)]
pub struct CudaIdentity {
    pub context: raw::Handle,
    pub device_ordinal: i32,
}

/// Owns a native submission. Drop joins/drains outstanding work before releasing
/// its context. No Send/Sync: all Rust handles are thread-local.
///
/// ```compile_fail
/// fn send<T: Send>() {}
/// send::<cugeo_geometry_cuda::Job>();
/// ```
pub struct Job {
    handle: NonNull<std::ffi::c_void>,
    // Released after the native job, while the Rust context/library exist.
    context: Context,
}
impl Job {
    pub(super) fn new(handle: raw::Handle, context: &Context) -> Result<Self> {
        Ok(Self {
            handle: nonnull(handle)?,
            context: context.clone(),
        })
    }
    fn api(&self) -> &JobsApi {
        &self.context.inner.client.api.jobs
    }
    /// # Errors
    /// Propagates native query errors; rejects unknown states with `DEVICE_ERROR`
    /// and a changed provider with `WRONG_OWNER`.
    pub fn query(&self) -> Result<raw::JobInfo> {
        let mut info = raw::JobInfo::default();
        let mut diagnostic = raw::Diagnostic::default();
        // SAFETY: this object owns a live job and initialized output descriptors.
        checked(
            unsafe { (self.api().query)(self.handle.as_ptr(), &mut info, &mut diagnostic) },
            &diagnostic,
        )?;
        JobState::try_from(info.state)?;
        if info.provider != self.context.inner.client.api.build.provider {
            return Err(Error::new(9, "job provider changed"));
        }
        Ok(info)
    }
    /// # Errors
    /// Returns the errors of [`Self::query`].
    pub fn state(&self) -> Result<JobState> {
        JobState::try_from(self.query()?.state)
    }
    /// None waits indefinitely; zero polls. `Ok(false)` means `NOT_READY`.
    ///
    /// # Errors
    /// Returns `BAD_DESCRIPTOR` if the finite timeout exceeds the native range,
    /// or the native cancellation, execution or device error.
    pub fn wait(&self, timeout: Option<Duration>) -> Result<bool> {
        let millis = match timeout {
            None => u64::MAX,
            Some(value) => {
                let nanos = value.as_nanos();
                let rounded = nanos / 1_000_000 + u128::from(nanos % 1_000_000 != 0);
                let ms = u64::try_from(rounded)
                    .map_err(|_| Error::new(1, "job timeout exceeds ABI width"))?;
                if ms > i64::MAX as u64 / 1_000_000 {
                    return Err(Error::new(
                        1,
                        "finite timeout exceeds native duration range",
                    ));
                }
                ms
            }
        };
        let mut diagnostic = raw::Diagnostic::default();
        // SAFETY: live owned job; waiting does not expose borrowed host storage.
        let code = unsafe { (self.api().wait)(self.handle.as_ptr(), millis, &mut diagnostic) };
        if code == 11 {
            Ok(false)
        } else {
            checked(code, &diagnostic).map(|()| true)
        }
    }
    /// Terminal cancellation is a successful no-op. An accepted request prevents
    /// result publication and drains prior dispatches; it is not a CUDA deadline.
    ///
    /// # Errors
    /// Propagates native cancellation errors.
    pub fn cancel(&self) -> Result<()> {
        let mut d = raw::Diagnostic::default();
        checked(
            unsafe { (self.api().cancel)(self.handle.as_ptr(), &mut d) },
            &d,
        )
    }
    /// # Errors
    /// Propagates native statistics-query errors.
    pub fn stats(&self) -> Result<Stats> {
        let mut stats = Stats::default();
        let mut d = raw::Diagnostic::default();
        checked(
            unsafe { (self.api().stats)(self.handle.as_ptr(), &mut stats, &mut d) },
            &d,
        )?;
        Ok(stats)
    }
    /// Returns an independently owned result reference only after success.
    ///
    /// # Errors
    /// Returns native `NOT_READY`, cancellation or execution errors unless the job
    /// succeeded; also propagates statistics-query or invalid output-handle errors.
    pub fn result(&self) -> Result<DeviceResult> {
        let stats = self.stats()?;
        let mut handle = std::ptr::null_mut();
        let mut d = raw::Diagnostic::default();
        let code = unsafe { (self.api().result)(self.handle.as_ptr(), &mut handle, &mut d) };
        self.context.result(code, handle, stats, &d)
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: native final release joins/drains before the context is released.
        unsafe { (self.api().release)(self.handle.as_ptr()) }
    }
}
impl Context {
    /// # Errors
    /// Propagates native query errors; returns `DEVICE_ERROR` for a null CUDA
    /// context or negative device ordinal.
    pub fn cuda_identity(&self) -> Result<CudaIdentity> {
        let api = &self.inner.client.api.cuda;
        let mut context = std::ptr::null_mut();
        let mut device_ordinal = -1;
        let mut d = raw::Diagnostic::default();
        checked(
            unsafe {
                (api.identity)(
                    self.inner.handle.as_ptr(),
                    &mut context,
                    &mut device_ordinal,
                    &mut d,
                )
            },
            &d,
        )?;
        if context.is_null() || device_ordinal < 0 {
            return Err(Error::new(3, "invalid native CUDA identity"));
        }
        Ok(CudaIdentity {
            context,
            device_ordinal,
        })
    }
    /// Blocking import of native GeoArrow or `geoarrow.wkb` into owned storage.
    /// `kind` is [`raw::POINT`], [`raw::REGION`] or [`raw::ANY`]. No caller storage
    /// is retained and no release callback is invoked. MultiPoint/MultiLineString
    /// support measures, derivations, exact pair distances and nearest queries,
    /// but no index.
    ///
    /// # Safety
    /// `schema` and `array` must be well-formed Arrow C Data/Device records.
    /// All reachable host pointers must remain readable, and device buffers mapped
    /// and immutable, until return. `array.sync_event` is a live `CUevent*` recorded
    /// after all writes, or null only when those writes have completed on the device.
    /// The call waits on that event before reading buffers.
    ///
    /// # Errors
    /// Propagates native schema, descriptor, row, resource or device errors;
    /// rejects inconsistent returned geometry metadata.
    pub unsafe fn import_arrow_device(
        &self,
        schema: &raw::ArrowSchema,
        array: &raw::ArrowDeviceArray,
        kind: u32,
        identity: raw::GeometryIdentity,
    ) -> Result<(Geometry, Stats)> {
        let api = &self.inner.client.api;
        let (import, geometry_info) = (api.import_arrow, api.geometry_info);
        let descriptor = raw::CudaGeoarrowDesc {
            kind,
            schema,
            array,
            identity,
            ..Default::default()
        };
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut d = raw::Diagnostic::default();
        // SAFETY: the descriptor borrows `schema`/`array` for this blocking
        // call; the caller guarantees the records' contents.
        checked(
            unsafe {
                import(
                    self.inner.handle.as_ptr(),
                    &descriptor,
                    &mut handle,
                    &mut stats,
                    &mut d,
                )
            },
            &d,
        )
        .map_err(|mut e| {
            e.stats = Some(Box::new(stats));
            e
        })?;
        let mut geometry = Geometry {
            identity,
            handle: nonnull(handle)?,
            context: self.clone(),
            rows: 0,
            kind: 0,
        };
        let mut info = raw::GeometryInfo::default();
        // SAFETY: `geometry` owns the handle and retains this context.
        checked(
            unsafe {
                geometry_info(
                    self.inner.handle.as_ptr(),
                    geometry.handle.as_ptr(),
                    &mut info,
                    &mut d,
                )
            },
            &d,
        )?;
        if kind != raw::ANY && info.kind != kind {
            return Err(Error::new(
                3,
                "imported geometry kind differs from the request",
            ));
        }
        geometry.kind = info.kind;
        geometry.rows = info.rows;
        geometry.validate_info(&info)?;
        Ok((geometry, stats))
    }
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, target descriptor errors or
    /// native submission failures. Execution failures are reported by the job.
    pub fn intersects_pairs_submit(
        &self,
        points: &Geometry,
        regions: &Geometry,
        targets: &[u64],
    ) -> Result<Job> {
        self.same(&points.context)?;
        self.same(&regions.context)?;
        let request = self.pair_request(points, targets)?;
        let api = &self.inner.client.api.jobs;
        let mut handle = std::ptr::null_mut();
        let mut d = raw::Diagnostic::default();
        checked(
            unsafe {
                (api.pairs)(
                    self.inner.handle.as_ptr(),
                    points.handle.as_ptr(),
                    regions.handle.as_ptr(),
                    &request,
                    &mut handle,
                    &mut d,
                )
            },
            &d,
        )?;
        Job::new(handle, self)
    }
    fn pair_request(&self, points: &Geometry, targets: &[u64]) -> Result<raw::PairsRequest> {
        let count = u64::try_from(targets.len())
            .map_err(|_| Error::new(1, "target count exceeds ABI width"))?;
        bytes(targets)?;
        if count != points.rows {
            return Err(Error::new(1, "pair targets must match point rows"));
        }
        Ok(raw::PairsRequest {
            operation: 1,
            targets: targets.as_ptr(),
            target_count: count,
            ..Default::default()
        })
    }
    /// Evaluate a point/region operation with explicit SQL operand orientation.
    ///
    /// # Errors
    /// Returns `WRONG_OWNER` for foreign contexts, target descriptor errors, or
    /// native map, CRS, capacity, allocation and device failures.
    pub fn point_region(
        &self,
        points: &Geometry,
        regions: &Geometry,
        targets: &[u64],
        operation: PointRegionOperation,
        order: OperandOrder,
    ) -> Result<DeviceResult> {
        self.same(&points.context)?;
        self.same(&regions.context)?;
        let pair = self.pair_request(points, targets)?;
        let function = self.inner.client.api.point_region;
        let request = raw::PointRegionRequest {
            operation: operation as u32,
            operand_order: order as u32,
            targets: pair.targets,
            target_count: pair.target_count,
            ..Default::default()
        };
        let mut handle = std::ptr::null_mut();
        let mut stats = Stats::default();
        let mut d = raw::Diagnostic::default();
        let code = unsafe {
            function(
                self.inner.handle.as_ptr(),
                points.handle.as_ptr(),
                regions.handle.as_ptr(),
                &request,
                &mut handle,
                &mut stats,
                &mut d,
            )
        };
        self.result(code, handle, stats, &d)
    }
}

/// Retains the native result and consumer stream owner after the parent result,
/// context and client are dropped. Only [0,length) in view pointers is initialized.
/// Explicit release is blocking and retryable. If Drop cannot release successfully,
/// the lease/library/context/owner are deliberately leaked to preserve live reads.
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<cugeo_geometry_cuda::DeviceLease>();
/// ```
pub struct DeviceLease {
    handle: Option<NonNull<std::ffi::c_void>>,
    context: Option<Context>,
    owner: Option<Rc<dyn Any>>,
    view: raw::CudaResultView,
}
impl DeviceLease {
    /// # Errors
    /// Returns `STALE_RESOURCE` after successful lease release.
    pub fn view(&self) -> Result<&raw::CudaResultView> {
        if self.handle.is_none() {
            return Err(Error::new(6, "device lease was released"));
        }
        Ok(&self.view)
    }
    /// Enqueue all consumer reads before calling. On failure the view and guard
    /// remain live so release can be retried; success invalidates the view.
    ///
    /// # Errors
    /// Propagates native stream/release failures, leaving the lease live for retry.
    pub fn release(&mut self) -> Result<()> {
        let Some(handle) = self.handle else {
            return Ok(());
        };
        let context = self.context.as_ref().expect("live lease context");
        let api = &context.inner.client.api.cuda;
        let mut d = raw::Diagnostic::default();
        checked(unsafe { (api.release)(handle.as_ptr(), &mut d) }, &d)?;
        self.handle = None;
        self.owner = None;
        self.context = None;
        Ok(())
    }
}
impl Drop for DeviceLease {
    fn drop(&mut self) {
        if self.release().is_err() {
            // Native leaves the failed lease alive. Its code, stream and external
            // ownership must survive too; freeing them would violate CUDA safety.
            if let Some(context) = self.context.take() {
                std::mem::forget(context);
            }
            if let Some(owner) = self.owner.take() {
                std::mem::forget(owner);
            }
        }
    }
}
impl DeviceResult {
    /// Establish a read-only device view on an explicit consumer stream.
    ///
    /// # Safety
    /// `stream` must belong to this result's CUDA context, and `owner` must keep
    /// it alive until successful lease release. All reads must be enqueued before
    /// release and limited to [0,length); do not mutate the result or use its
    /// pointers after release. Rust cannot verify stream context or queued work.
    ///
    /// # Errors
    /// Propagates native result-kind, stream/context, allocation or device errors;
    /// returns `DEVICE_ERROR` for a null lease handle.
    pub unsafe fn borrow_device<T: Any>(
        &self,
        stream: raw::Handle,
        owner: Rc<T>,
    ) -> Result<DeviceLease> {
        let api = &self.context.inner.client.api.cuda;
        if stream.is_null() {
            return Err(Error::new(
                1,
                "device lease requires an explicit consumer stream",
            ));
        }
        let mut handle = std::ptr::null_mut();
        let mut view = raw::CudaResultView::default();
        let mut d = raw::Diagnostic::default();
        checked(
            unsafe { (api.result)(self.handle.as_ptr(), stream, &mut view, &mut handle, &mut d) },
            &d,
        )?;
        let lease = DeviceLease {
            handle: Some(nonnull(handle)?),
            context: Some(self.context.clone()),
            owner: Some(owner),
            view,
        };
        let identity = self.context.cuda_identity()?;
        if lease.view.cuda_context != identity.context
            || lease.view.device_ordinal != identity.device_ordinal
            || lease.view.length > lease.view.capacity
            || lease.view.provider != self.context.inner.client.api.build.provider
        {
            return Err(Error::new(
                3,
                "native CUDA view context/device/extent/provider mismatch",
            ));
        }
        Ok(lease)
    }
}

/// Typed unsigned row-ID view with the same consumer-stream ownership and
/// retryable blocking release as DeviceLease. No Boolean/count reinterpretation.
pub struct RowDeviceLease {
    lease: DeviceLease,
    view: raw::CudaRowResultView,
}
impl RowDeviceLease {
    /// # Errors
    /// Returns `STALE_RESOURCE` after successful lease release.
    pub fn view(&self) -> Result<&raw::CudaRowResultView> {
        self.lease.view()?;
        Ok(&self.view)
    }
    /// # Errors
    /// Propagates native stream/release failures, leaving the lease live for retry.
    pub fn release(&mut self) -> Result<()> {
        self.lease.release()
    }
}
impl DeviceResult {
    /// Establish readiness and retain a SELECTION or PAIRS result for a consumer.
    ///
    /// # Safety
    /// The explicit stream must belong to this result's CUDA context. `owner`
    /// must control its lifetime through successful lease release. Enqueue every
    /// immutable read before release, restrict reads to [0,length), and never use
    /// view addresses after release. Rust cannot prove stream ownership/context.
    ///
    /// # Errors
    /// Propagates native result-kind, stream/context, allocation or device errors;
    /// returns `DEVICE_ERROR` for a null lease handle.
    pub unsafe fn borrow_rows_device<T: Any>(
        &self,
        stream: raw::Handle,
        owner: Rc<T>,
    ) -> Result<RowDeviceLease> {
        let function = self.context.inner.client.api.row_borrow;
        if stream.is_null() {
            return Err(Error::new(
                1,
                "row lease requires an explicit consumer stream",
            ));
        }
        let mut handle = std::ptr::null_mut();
        let mut view = raw::CudaRowResultView::default();
        let mut diagnostic = raw::Diagnostic::default();
        checked(
            unsafe {
                function(
                    self.handle.as_ptr(),
                    stream,
                    &mut view,
                    &mut handle,
                    &mut diagnostic,
                )
            },
            &diagnostic,
        )?;
        // Reuse the original release owner so retry/failure leaks preserve exactly
        // the same context/library/stream guarantees. Its Boolean view is private
        // and never exposed through this typed row lease.
        let lease = RowDeviceLease {
            lease: DeviceLease {
                handle: Some(nonnull(handle)?),
                context: Some(self.context.clone()),
                owner: Some(owner),
                view: raw::CudaResultView::default(),
            },
            view,
        };
        let identity = self.context.cuda_identity()?;
        if lease.view.cuda_context != identity.context
            || lease.view.device_ordinal != identity.device_ordinal
            || lease.view.provider != self.context.inner.client.api.build.provider
            || lease.view.length > lease.view.capacity
            || !matches!(lease.view.kind, 3 | 4)
            || (lease.view.kind == 3 && !lease.view.right_rows.is_null())
            || (lease.view.length > 0
                && (lease.view.left_rows.is_null()
                    || (lease.view.kind == 4 && lease.view.right_rows.is_null())))
        {
            return Err(Error::new(
                3,
                "native unsigned row view context/device/extent/kind differs",
            ));
        }
        Ok(lease)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    struct ContextDouble {
        index_info: raw::IndexInfo,
        index_releases: Rc<Cell<u32>>,
    }
    struct IndexDouble {
        info: raw::IndexInfo,
        releases: Rc<Cell<u32>>,
    }
    thread_local! {
        static DRAINED: Cell<bool> = const { Cell::new(false) };
        static CONTEXT_RELEASED: Cell<bool> = const { Cell::new(false) };
        static DRAINED_BEFORE_CONTEXT_RELEASE: Cell<bool> = const { Cell::new(false) };
        static RELEASE_FAILS: Cell<bool> = const { Cell::new(false) };
        static CALLS: Cell<u32> = const { Cell::new(0) };
        static GEOMETRY_RELEASES: Cell<u32> = const { Cell::new(0) };
        static IMPORTED_KIND: Cell<u32> = const { Cell::new(0) };
    }
    unsafe extern "C" fn create(
        _: *const std::ffi::c_char,
        _: *const raw::ContextOptions,
        out: *mut raw::Handle,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        let context = Box::new(ContextDouble {
            index_info: raw::IndexInfo {
                provider: raw::PROVIDER_CUDA_CPP,
                rows: 1,
                key_version_hi: 1,
                key_version_lo: 1,
                ..Default::default()
            },
            index_releases: Rc::new(Cell::new(0)),
        });
        unsafe { *out = Box::into_raw(context).cast() };
        0
    }
    unsafe extern "C" fn release(_: raw::Handle) {}
    unsafe extern "C" fn geometry_release(_: raw::Handle) {
        GEOMETRY_RELEASES.with(|v| v.set(v.get() + 1));
    }
    unsafe extern "C" fn importarrow(
        _: raw::Handle,
        desc: *const raw::CudaGeoarrowDesc,
        out: *mut raw::Handle,
        _: *mut Stats,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        let desc = unsafe { &*desc };
        assert_eq!(
            desc.struct_size as usize,
            std::mem::size_of::<raw::CudaGeoarrowDesc>()
        );
        assert!(!desc.schema.is_null() && !desc.array.is_null() && desc.flags == 0);
        assert_eq!(unsafe { (*desc.array).device_type }, raw::ARROW_DEVICE_CUDA);
        IMPORTED_KIND.with(|v| v.set(desc.kind));
        unsafe { *out = 2usize as raw::Handle };
        0
    }
    unsafe extern "C" fn context_release(handle: raw::Handle) {
        unsafe { drop(Box::from_raw(handle.cast::<ContextDouble>())) };
        DRAINED_BEFORE_CONTEXT_RELEASE.with(|v| v.set(DRAINED.with(Cell::get)));
        CONTEXT_RELEASED.with(|v| v.set(true));
    }
    unsafe extern "C" fn upload(
        _: raw::Handle,
        _: *const raw::GeometryDesc,
        out: *mut raw::Handle,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe { *out = 2usize as raw::Handle };
        0
    }
    unsafe extern "C" fn geometry_info(
        _: raw::Handle,
        _: raw::Handle,
        _: *mut raw::GeometryInfo,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        3
    }
    unsafe extern "C" fn prepare(
        context: raw::Handle,
        _: raw::Handle,
        _: *const raw::GroupKeys,
        out: *mut raw::Handle,
        _: *mut Stats,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        let context = unsafe { &*context.cast::<ContextDouble>() };
        let index = Box::new(IndexDouble {
            info: context.index_info,
            releases: context.index_releases.clone(),
        });
        unsafe { *out = Box::into_raw(index).cast() };
        0
    }
    unsafe extern "C" fn index_release(handle: raw::Handle) {
        let index = unsafe { Box::from_raw(handle.cast::<IndexDouble>()) };
        index.releases.set(index.releases.get() + 1);
    }
    unsafe extern "C" fn index_info(
        handle: raw::Handle,
        out: *mut raw::IndexInfo,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        let index = unsafe { &*handle.cast::<IndexDouble>() };
        unsafe { *out = index.info };
        0
    }
    unsafe extern "C" fn counts(
        _: raw::Handle,
        _: raw::Handle,
        _: raw::Handle,
        out: *mut raw::Handle,
        _: *mut Stats,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe { *out = 4usize as raw::Handle };
        0
    }
    unsafe extern "C" fn pairs(
        a: raw::Handle,
        b: raw::Handle,
        c: raw::Handle,
        _: *const raw::PairsRequest,
        out: *mut raw::Handle,
        s: *mut Stats,
        d: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe { counts(a, b, c, out, s, d) }
    }
    unsafe extern "C" fn info(
        _: raw::Handle,
        out: *mut raw::ResultInfo,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe { (*out).provider = 1 };
        0
    }
    unsafe extern "C" fn bools(
        _: raw::Handle,
        _: *mut u8,
        _: *mut u8,
        _: u64,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn copycounts(
        _: raw::Handle,
        _: *mut i64,
        _: *mut u8,
        _: *mut i64,
        _: u64,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        0
    }
    unsafe extern "C" fn submit(
        _: raw::Handle,
        _: raw::Handle,
        _: raw::Handle,
        out: *mut raw::Handle,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        CALLS.with(|c| c.set(c.get() + 1));
        unsafe { *out = 5usize as raw::Handle };
        0
    }
    unsafe extern "C" fn pairsubmit(
        a: raw::Handle,
        b: raw::Handle,
        c: raw::Handle,
        _: *const raw::PairsRequest,
        out: *mut raw::Handle,
        d: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe { submit(a, b, c, out, d) }
    }
    unsafe extern "C" fn drain(_: raw::Handle) {
        DRAINED.with(|v| v.set(true));
    }
    unsafe extern "C" fn query(
        _: raw::Handle,
        out: *mut raw::JobInfo,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe {
            (*out).provider = 1;
            (*out).state = 2;
        };
        0
    }
    unsafe extern "C" fn wait(_: raw::Handle, _: u64, _: *mut raw::Diagnostic) -> i32 {
        CALLS.with(|c| c.set(c.get() + 1));
        0
    }
    unsafe extern "C" fn cancel(_: raw::Handle, _: *mut raw::Diagnostic) -> i32 {
        0
    }
    unsafe extern "C" fn jobresult(
        _: raw::Handle,
        out: *mut raw::Handle,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe { *out = 4usize as raw::Handle };
        0
    }
    unsafe extern "C" fn stats(_: raw::Handle, _: *mut Stats, _: *mut raw::Diagnostic) -> i32 {
        0
    }
    unsafe extern "C" fn identity(
        _: raw::Handle,
        out: *mut raw::Handle,
        ordinal: *mut i32,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe {
            *out = 1usize as raw::Handle;
            *ordinal = 0
        };
        0
    }
    unsafe extern "C" fn borrowresult(
        _: raw::Handle,
        _: raw::Handle,
        v: *mut raw::CudaResultView,
        out: *mut raw::Handle,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe {
            (*v).provider = 1;
            (*v).cuda_context = 1usize as raw::Handle;
            *out = 6usize as raw::Handle
        };
        0
    }
    unsafe extern "C" fn leaserelease(_: raw::Handle, _: *mut raw::Diagnostic) -> i32 {
        if RELEASE_FAILS.with(Cell::get) {
            3
        } else {
            0
        }
    }
    unsafe extern "C" fn borrowrows(
        _: raw::Handle,
        _: raw::Handle,
        v: *mut raw::CudaRowResultView,
        out: *mut raw::Handle,
        _: *mut raw::Diagnostic,
    ) -> i32 {
        unsafe {
            (*v).kind = 3;
            (*v).provider = 1;
            (*v).cuda_context = 1usize as raw::Handle;
            *out = 6usize as raw::Handle;
        }
        0
    }
    trait UnsupportedCallback {
        fn callback() -> Self;
    }
    macro_rules! unsupported_callback {
        ($($arg:ident),*) => {
            impl<$($arg),*> UnsupportedCallback for unsafe extern "C" fn($($arg),*) -> i32 {
                fn callback() -> Self {
                    unsafe extern "C" fn unsupported<$($arg),*>($(_: $arg),*) -> i32 { 5 }
                    unsupported::<$($arg),*>
                }
            }
        };
    }
    unsupported_callback!(A);
    unsupported_callback!(A, B);
    unsupported_callback!(A, B, C);
    unsupported_callback!(A, B, C, D);
    unsupported_callback!(A, B, C, D, E);
    unsupported_callback!(A, B, C, D, E, F);
    unsupported_callback!(A, B, C, D, E, F, G);
    unsupported_callback!(A, B, C, D, E, F, G, H);
    unsupported_callback!(A, B, C, D, E, F, G, H, I);
    unsupported_callback!(A, B, C, D, E, F, G, H, I, J);
    fn mock_client() -> Client {
        Client {
            api: Rc::new(Api {
                proximity: crate::proximity::ProximityApi {
                    pairs: UnsupportedCallback::callback(),
                    pairs_submit: UnsupportedCallback::callback(),
                },
                prepared: prepared::PreparedApi {
                    info: index_info,
                    execute: UnsupportedCallback::callback(),
                },
                reduction: reduction::ReductionApi {
                    submit: UnsupportedCallback::callback(),
                    copy: UnsupportedCallback::callback(),
                },
                context_create: create,
                context_release,
                upload,
                construct_device: UnsupportedCallback::callback(),
                gather_device: UnsupportedCallback::callback(),
                geometry_info,
                import_arrow: importarrow,
                decode_wkb_host: UnsupportedCallback::callback(),
                decode_filegdb_device: UnsupportedCallback::callback(),
                geometry_release,
                prepare,
                index_release,
                pairs,
                result_release: release,
                info,
                copy_booleans: bools,
                copy_counts: copycounts,
                jobs: JobsApi {
                    pairs: pairsubmit,
                    release: drain,
                    query,
                    wait,
                    cancel,
                    result: jobresult,
                    stats,
                },
                cuda: CudaApi {
                    identity,
                    result: borrowresult,
                    release: leaserelease,
                },
                point_region: UnsupportedCallback::callback(),
                memory_info: UnsupportedCallback::callback(),
                pairing: UnsupportedCallback::callback(),
                consumers: consumers::ConsumerApi {
                    selection: UnsupportedCallback::callback(),
                    pairs: UnsupportedCallback::callback(),
                },
                cursor: consumers::CursorApi {
                    create: UnsupportedCallback::callback(),
                    next: UnsupportedCallback::callback(),
                    cancel: UnsupportedCallback::callback(),
                    info: UnsupportedCallback::callback(),
                    release,
                },
                prepared_submit: UnsupportedCallback::callback(),
                row_borrow: borrowrows,
                build: BuildInfo {
                    provider: 1,
                    profile: 1,
                    qualification: 1,
                    implementation: "host lifetime double".into(),
                    contract_json: "{}".into(),
                },
                capabilities: vec![],
                // The double's function pointers are Rust functions; retain a harmless
                // system library solely to exercise Api's normal ownership structure.
                _library: unsafe { Library::new("libc.so.6") }.unwrap(),
            }),
        }
    }
    /// A consumer stream owner a lease retains: counts its drops.
    struct Guard {
        drops: Rc<Cell<u32>>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }
    fn guard() -> (Rc<Guard>, Rc<Cell<u32>>) {
        let drops = Rc::new(Cell::new(0));
        (
            Rc::new(Guard {
                drops: drops.clone(),
            }),
            drops,
        )
    }
    fn geometry(context: &Context, kind: u32) -> Geometry {
        Geometry {
            identity: Default::default(),
            handle: nonnull(2usize as raw::Handle).unwrap(),
            context: context.clone(),
            rows: 1,
            kind,
        }
    }
    fn prepared_metadata() -> raw::IndexInfo {
        raw::IndexInfo {
            provider: raw::PROVIDER_CUDA_CPP,
            rows: 2,
            groups: 2,
            empty_parts: 1,
            region_identity: GeometryIdentity {
                hi: 101,
                lo: 103,
                assurance_hi: 107,
                assurance_lo: 109,
                assurance: raw::ASSURANCE_VALID,
                srid: 4326,
                srid_mode: crate::raw::SRID_UNIFORM,
            },
            key_version_hi: 13,
            key_version_lo: 17,
            retained_device_bytes: 4096,
            preparation_count: 1,
            reuse_count: 3,
            point_region_path: raw::PointRegionPath {
                branch: raw::POINT_REGION_BRANCH_PREPARED_BVH_UNPRUNED,
                fallback_reason: raw::POINT_REGION_FALLBACK_EDGE_RANGES_UNAVAILABLE,
            },
            ..Default::default()
        }
    }
    fn prepared_context(info: raw::IndexInfo) -> (Context, Rc<Cell<u32>>) {
        let context = mock_client().context(ContextOptions::default()).unwrap();
        // The create/release callbacks own this context's double until its last handle drops.
        let state = unsafe { &mut *context.inner.handle.as_ptr().cast::<ContextDouble>() };
        state.index_info = info;
        let releases = state.index_releases.clone();
        (context, releases)
    }
    fn prepared_regions(context: &Context) -> Geometry {
        let expected = prepared_metadata();
        let mut regions = geometry(context, raw::REGION);
        regions.rows = expected.rows;
        regions.identity = expected.region_identity;
        regions
    }
    #[test]
    fn prepared_index_rejects_each_metadata_mismatch_and_releases_its_handle() {
        let expected = prepared_metadata();
        let mut mismatches = [expected; 4];
        mismatches[0].rows += 1;
        mismatches[1].region_identity.lo += 1;
        mismatches[2].key_version_hi += 1;
        mismatches[3].key_version_lo += 1;
        for (field, info) in [
            "rows",
            "region identity",
            "key version hi",
            "key version lo",
        ]
        .into_iter()
        .zip(mismatches)
        {
            let (context, releases) = prepared_context(info);
            let regions = prepared_regions(&context);
            let error = context
                .prepare(&regions, &[7, 11], &[1, 1], (13, 17))
                .err()
                .expect("mismatched prepared metadata must fail");
            assert_eq!(error.status, 6, "{field}");
            assert_eq!(
                releases.get(),
                1,
                "failed preparation must release its index: {field}"
            );
        }
    }
    #[test]
    fn prepared_index_rejects_the_wrong_provider_and_releases_its_handle() {
        let info = raw::IndexInfo {
            provider: raw::PROVIDER_CUDA_OXIDE,
            ..prepared_metadata()
        };
        let (context, releases) = prepared_context(info);
        let regions = prepared_regions(&context);
        let error = context
            .prepare(&regions, &[7, 11], &[1, 1], (13, 17))
            .err()
            .expect("a prepared index from another provider must fail");
        assert_eq!(error.status, 9);
        assert_eq!(
            releases.get(),
            1,
            "failed preparation must release its index"
        );
    }
    #[test]
    fn prepared_index_preserves_the_complete_native_metadata() {
        let expected = prepared_metadata();
        let (context, releases) = prepared_context(expected);
        let regions = prepared_regions(&context);
        let (index, _) = context
            .prepare(&regions, &[7, 11], &[1, 1], (13, 17))
            .unwrap();
        let actual = index.prepared_info();
        assert_eq!(
            (actual.struct_size, actual.provider, actual.reserved0),
            (expected.struct_size, expected.provider, expected.reserved0)
        );
        assert_eq!(
            (
                actual.rows,
                actual.groups,
                actual.empty_parts,
                actual.region_identity,
                actual.key_version_hi,
                actual.key_version_lo,
                actual.retained_device_bytes,
                actual.preparation_count,
                actual.reuse_count,
                actual.point_region_path
            ),
            (
                expected.rows,
                expected.groups,
                expected.empty_parts,
                expected.region_identity,
                expected.key_version_hi,
                expected.key_version_lo,
                expected.retained_device_bytes,
                expected.preparation_count,
                expected.reuse_count,
                expected.point_region_path
            )
        );
        assert_eq!(releases.get(), 0);
        drop(index);
        assert_eq!(
            releases.get(),
            1,
            "the owned prepared index must release exactly once"
        );
    }
    #[test]
    fn jobs_outlive_their_inputs_and_drain_before_the_context_is_released() {
        for prepared in [true, false] {
            DRAINED.with(|v| v.set(false));
            CONTEXT_RELEASED.with(|v| v.set(false));
            DRAINED_BEFORE_CONTEXT_RELEASE.with(|v| v.set(false));
            let client = mock_client();
            let context = client.context(ContextOptions::default()).unwrap();
            let points = geometry(&context, 1);
            let regions = geometry(&context, 2);
            let job = if prepared {
                // As execute_prepared_submit publishes it; the index is
                // released before the job.
                let (index, _) = context.prepare(&regions, &[7], &[1], (1, 1)).unwrap();
                drop(index);
                Job::new(5usize as raw::Handle, &context).unwrap()
            } else {
                context
                    .intersects_pairs_submit(&points, &regions, &[0])
                    .unwrap()
            };
            drop(points);
            drop(regions);
            drop(context);
            drop(client);
            assert!(!DRAINED.with(Cell::get) && !CONTEXT_RELEASED.with(Cell::get));
            assert_eq!(job.state().unwrap(), JobState::Succeeded);
            drop(job);
            assert!(CONTEXT_RELEASED.with(Cell::get));
            assert!(DRAINED_BEFORE_CONTEXT_RELEASE.with(Cell::get));
        }
    }
    #[test]
    fn failed_lease_release_retains_guard_and_can_retry_or_leak_safely() {
        RELEASE_FAILS.with(|v| v.set(true));
        let client = mock_client();
        let context = client.context(ContextOptions::default()).unwrap();
        let result = context
            .result(
                0,
                4usize as raw::Handle,
                Stats::default(),
                &raw::Diagnostic::default(),
            )
            .unwrap();
        let (owner, drops) = guard();
        let mut lease = unsafe { result.borrow_device(2usize as raw::Handle, owner) }.unwrap();
        drop(result);
        drop(context);
        drop(client);
        assert!(lease.release().is_err());
        assert!(lease.view().is_ok());
        assert_eq!(drops.get(), 0);
        RELEASE_FAILS.with(|v| v.set(false));
        lease.release().unwrap();
        assert_eq!(drops.get(), 1);
        assert!(lease.view().is_err());
        let client = mock_client();
        let context = client.context(ContextOptions::default()).unwrap();
        let result = context
            .result(
                0,
                4usize as raw::Handle,
                Stats::default(),
                &raw::Diagnostic::default(),
            )
            .unwrap();
        let (owner, drops) = guard();
        let lease = unsafe { result.borrow_device(2usize as raw::Handle, owner) }.unwrap();
        RELEASE_FAILS.with(|v| v.set(true));
        drop(lease);
        drop(result);
        drop(context);
        drop(client);
        assert_eq!(
            drops.get(),
            0,
            "failed Drop must retain stream guard with native lease"
        );
        RELEASE_FAILS.with(|v| v.set(false));
    }
    #[test]
    fn arrow_import_passes_records_and_releases_on_info_failure() {
        let client = mock_client();
        let context = client.context(ContextOptions::default()).unwrap();
        let schema = raw::ArrowSchema::default();
        let array = raw::ArrowDeviceArray {
            device_type: raw::ARROW_DEVICE_CUDA,
            ..Default::default()
        };
        GEOMETRY_RELEASES.with(|v| v.set(0));
        // The double's geometry_info fails: the imported handle must not leak.
        let result =
            unsafe { context.import_arrow_device(&schema, &array, raw::ANY, Default::default()) };
        assert!(result.is_err_and(|e| e.status == 3));
        assert_eq!(IMPORTED_KIND.with(Cell::get), raw::ANY);
        assert_eq!(GEOMETRY_RELEASES.with(Cell::get), 1);
    }
    #[test]
    fn wrong_owner_and_timeout_overflow_reject_before_native_submission() {
        CALLS.with(|v| v.set(0));
        let client = mock_client();
        let context = client.context(ContextOptions::default()).unwrap();
        let other = client.context(ContextOptions::default()).unwrap();
        let points = geometry(&context, 1);
        let regions = geometry(&other, 2);
        assert!(context
            .intersects_pairs_submit(&points, &regions, &[0])
            .is_err_and(|e| e.status == 9));
        assert_eq!(CALLS.with(Cell::get), 0);
        let job = Job::new(5usize as raw::Handle, &context).unwrap();
        assert!(job.wait(Some(Duration::MAX)).is_err_and(|e| e.status == 1));
        assert_eq!(CALLS.with(Cell::get), 0);
        assert!(context
            .point_region(
                &points,
                &points,
                &[0],
                PointRegionOperation::Covers,
                OperandOrder::PointRegion
            )
            .is_err_and(|e| e.status == 5));
    }
    #[test]
    fn typed_row_lease_failure_preserves_stream_guard_and_retry() {
        RELEASE_FAILS.with(|v| v.set(true));
        let client = mock_client();
        let context = client.context(ContextOptions::default()).unwrap();
        let result = context
            .result(
                0,
                4usize as raw::Handle,
                Stats::default(),
                &raw::Diagnostic::default(),
            )
            .unwrap();
        let (owner, drops) = guard();
        let mut lease = unsafe { result.borrow_rows_device(2usize as raw::Handle, owner) }.unwrap();
        drop(result);
        drop(context);
        drop(client);
        assert!(lease.release().is_err());
        assert_eq!(lease.view().unwrap().kind, 3);
        assert_eq!(drops.get(), 0);
        RELEASE_FAILS.with(|v| v.set(false));
        lease.release().unwrap();
        assert_eq!(drops.get(), 1);
        assert!(lease.view().is_err());
        let client = mock_client();
        let context = client.context(ContextOptions::default()).unwrap();
        let result = context
            .result(
                0,
                4usize as raw::Handle,
                Stats::default(),
                &raw::Diagnostic::default(),
            )
            .unwrap();
        let (owner, drops) = guard();
        let lease = unsafe { result.borrow_rows_device(2usize as raw::Handle, owner) }.unwrap();
        RELEASE_FAILS.with(|v| v.set(true));
        drop(lease);
        drop(result);
        drop(context);
        drop(client);
        assert_eq!(drops.get(), 0);
        RELEASE_FAILS.with(|v| v.set(false));
    }
    #[test]
    fn row_exports_preserve_unsigned_width_and_budget_both_pair_columns() {
        unsafe extern "C" fn selection_info(
            _: raw::Handle,
            out: *mut raw::ResultInfo,
            _: *mut raw::Diagnostic,
        ) -> i32 {
            unsafe {
                (*out).kind = 3;
                (*out).capacity = 2;
                (*out).length = 2;
            }
            0
        }
        unsafe extern "C" fn pair_info(
            _: raw::Handle,
            out: *mut raw::ResultInfo,
            _: *mut raw::Diagnostic,
        ) -> i32 {
            unsafe {
                (*out).kind = 4;
                (*out).capacity = 2;
                (*out).length = 2;
            }
            0
        }
        unsafe extern "C" fn selection(
            _: raw::Handle,
            out: *mut u64,
            _: u64,
            _: *mut raw::Diagnostic,
        ) -> i32 {
            unsafe {
                *out = 1u64 << 63;
                *out.add(1) = u64::MAX - 1;
            }
            0
        }
        unsafe extern "C" fn pairs(
            _: raw::Handle,
            l: *mut u64,
            r: *mut u64,
            _: u64,
            _: *mut raw::Diagnostic,
        ) -> i32 {
            unsafe {
                *l = 1u64 << 63;
                *l.add(1) = u64::MAX - 1;
                *r = u64::MAX - 2;
                *r.add(1) = (1u64 << 63) + 1;
            }
            0
        }
        for pair in [false, true] {
            let mut client = mock_client();
            let api = Rc::get_mut(&mut client.api).unwrap();
            api.info = if pair { pair_info } else { selection_info };
            api.consumers = crate::consumers::ConsumerApi { selection, pairs };
            let context = client.context(ContextOptions::default()).unwrap();
            let result = context
                .result(
                    0,
                    4usize as raw::Handle,
                    Stats::default(),
                    &raw::Diagnostic::default(),
                )
                .unwrap();
            if pair {
                assert!(result.copy_pairs(31).is_err_and(|e| e.status == 2));
                let rows = result.copy_pairs(32).unwrap();
                assert_eq!(rows.left, vec![1u64 << 63, u64::MAX - 1]);
                assert_eq!(rows.right, vec![u64::MAX - 2, (1u64 << 63) + 1]);
            } else {
                assert!(result.copy_selection(15).is_err_and(|e| e.status == 2));
                assert_eq!(
                    result.copy_selection(16).unwrap(),
                    vec![1u64 << 63, u64::MAX - 1]
                );
            }
        }
    }
}
