// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit asynchronous CUDA raster layout copying and conversion.
//!
//! This module changes physical sample placement only. It preserves native
//! U8/U16/F32 sample bits. Ordered selection can upload one retained channel
//! map. Pixel data stays in device storage.

use crate::band_selection::BandSelection;
use crate::cuda::{
    activate_context, check as cuda_check, require_context, with_context, CudaEvent, OneInFlight,
};
use crate::diagnostics::align_up;
use crate::memory::{Layout, LayoutClass, RasterView, RasterViewMut, Residency};
use crate::{DataType, Error, Result};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[repr(C)]
struct NativeParams {
    source: *const c_void,
    destination: *mut c_void,
    width: usize,
    height: usize,
    source_bands: usize,
    output_bands: usize,
    band_map: *const u32,
    source_row_stride: usize,
    source_pixel_stride: usize,
    source_band_stride: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    destination_band_stride: usize,
    dtype: u32,
    direction: u32,
    specialization: u32,
    reserved: u32,
}

const _: [(); 120] = [(); std::mem::size_of::<NativeParams>()];

extern "C" {
    fn cuCtxGetDevice(device: *mut c_int) -> c_int;
    fn cugeo_raster_layout_cuda_enqueue_impl(
        params: *const NativeParams,
        stream: usize,
        execution: *mut *mut c_void,
    ) -> c_int;
    fn cugeo_raster_layout_cuda_execution_query_impl(
        execution: *mut c_void,
        complete: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_layout_cuda_execution_wait_impl(execution: *mut c_void) -> c_int;
    #[cfg(feature = "nvjpeg2k")]
    fn cugeo_raster_layout_cuda_execution_order_on_impl(
        execution: *mut c_void,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_layout_cuda_execution_time_ns_impl(
        execution: *mut c_void,
        time_ns: *mut u64,
    ) -> c_int;
    fn cugeo_raster_layout_cuda_execution_release_impl(execution: *mut c_void) -> c_int;
    fn cugeo_raster_layout_cuda_malloc_impl(bytes: usize, pointer: *mut *mut c_void) -> c_int;
    fn cugeo_raster_layout_cuda_free_impl(pointer: *mut c_void) -> c_int;
}

/// Enqueues a live layout/gather execution's exact completion generation before
/// subsequent work on `stream`. Both handles must belong to the current context;
/// the execution must retain its recorded completion event throughout this call.
#[cfg(feature = "nvjpeg2k")]
pub(crate) unsafe fn order_execution_on(execution: *mut c_void, stream: usize) -> Result<()> {
    cuda_check(
        unsafe { cugeo_raster_layout_cuda_execution_order_on_impl(execution, stream) },
        "order CUDA layout consumer completion",
    )
}

/// CUDA implementation selected after validating both authoritative layouts.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaLayoutCopyPath {
    DirectBip = 101,
    DirectBsq = 102,
    DirectSingleBand = 103,
    BipToBsq3 = 105,
    BipToBsq4 = 106,
    BipToBsq8 = 107,
    BipToBsqGeneric = 108,
    BsqToBip3 = 110,
    BsqToBip4 = 111,
    BsqToBip8 = 112,
    BsqToBipGeneric = 113,
    GenericStrided = 114,
}

impl CudaLayoutCopyPath {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DirectBip => "cuda-direct-bip",
            Self::DirectBsq => "cuda-direct-bsq",
            Self::DirectSingleBand => "cuda-direct-single-band",
            Self::BipToBsq3 => "cuda-bip-to-bsq-c3",
            Self::BipToBsq4 => "cuda-bip-to-bsq-c4",
            Self::BipToBsq8 => "cuda-bip-to-bsq-c8",
            Self::BipToBsqGeneric => "cuda-bip-to-bsq-generic",
            Self::BsqToBip3 => "cuda-bsq-to-bip-c3",
            Self::BsqToBip4 => "cuda-bsq-to-bip-c4",
            Self::BsqToBip8 => "cuda-bsq-to-bip-c8",
            Self::BsqToBipGeneric => "cuda-bsq-to-bip-generic",
            Self::GenericStrided => "cuda-generic-strided",
        }
    }

    const fn is_conversion(self) -> bool {
        !matches!(
            self,
            Self::DirectBip | Self::DirectBsq | Self::DirectSingleBand
        )
    }
}

/// Allocator/resource identity reported by the CUDA layout milestone.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaLayoutMemoryResource {
    None = 0,
    CudaRuntime = 1,
}

impl CudaLayoutMemoryResource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CudaRuntime => "cuda-runtime",
        }
    }
}

/// Immutable preparation for one shape/dtype and explicit CUDA context.
#[derive(Clone)]
pub struct CudaLayoutCopyPrepared {
    inner: Arc<PreparedInner>,
}

/// Enqueue one host-to-device band map and capture its readiness.
///
/// # Safety
/// The source and destination storage must cover `bytes` and remain live
/// through readiness. The caller has activated `context`.
pub(crate) unsafe fn upload_band_map(
    context: usize,
    destination: *mut c_void,
    source: *const c_void,
    bytes: usize,
    stream: usize,
) -> Result<CudaEvent> {
    let mut ready = CudaEvent::create(context, "create CUDA band map event")?;
    let result = crate::cuda::cuda_copy_async(
        destination,
        source,
        bytes,
        1,
        stream,
        "upload CUDA band map",
    )
    .and_then(|()| ready.record(stream, "record CUDA band map"));
    if result.is_err() && unsafe { crate::cuda::synchronize(stream as *mut c_void) } != 0 {
        std::process::abort();
    }
    result?;
    Ok(ready)
}

struct LayoutMap {
    ready: CudaEvent,
    allocation: LayoutMapAllocation,
    #[cfg(feature = "nvjpeg2k")]
    _stream: Option<crate::cuda::StreamBinding>,
    // The completion event is dropped before the host upload storage.
    _host: Vec<u32>,
}

enum LayoutMapAllocation {
    Runtime(CudaBipAllocation),
    #[cfg(feature = "nvjpeg2k")]
    Pool(crate::jpeg2000_batch::DeviceAllocation),
}

impl LayoutMapAllocation {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Runtime(allocation) => allocation.as_ptr(),
            #[cfg(feature = "nvjpeg2k")]
            Self::Pool(allocation) => allocation.as_ptr(),
        }
    }
}

#[derive(Default)]
pub(crate) struct LayoutMapCache {
    cached: Mutex<Option<LayoutMap>>,
    upload_pending: AtomicBool,
    #[cfg(feature = "nvjpeg2k")]
    resource: Option<crate::memory_resource::MemoryResource>,
}

#[cfg(feature = "nvjpeg2k")]
impl LayoutMapCache {
    pub(crate) fn pooled(resource: crate::memory_resource::MemoryResource) -> Self {
        Self {
            resource: Some(resource),
            ..Self::default()
        }
    }
}

// The mutex serializes host access, and all CUDA operations activate the
// preparation's context before reading or retiring the map.
unsafe impl Send for LayoutMap {}

impl LayoutMap {
    fn upload(context: usize, map: &[u32], stream: usize, _cache: &LayoutMapCache) -> Result<Self> {
        let bytes = std::mem::size_of_val(map);
        #[cfg(feature = "nvjpeg2k")]
        let owned_stream = _cache
            .resource
            .as_ref()
            .map(|_| crate::cuda::StreamBinding::new(context, 0))
            .transpose()?;
        #[cfg(feature = "nvjpeg2k")]
        let stream = owned_stream
            .as_ref()
            .map_or(stream, crate::cuda::StreamBinding::raw);
        #[cfg(feature = "nvjpeg2k")]
        let allocation = if let Some(resource) = &_cache.resource {
            LayoutMapAllocation::Pool(crate::jpeg2000_batch::DeviceAllocation::resource(
                bytes, context, stream, resource,
            )?)
        } else {
            Self::runtime_allocation(context, bytes)?
        };
        #[cfg(not(feature = "nvjpeg2k"))]
        let allocation = Self::runtime_allocation(context, bytes)?;
        let mut host = Vec::new();
        host.try_reserve_exact(map.len())
            .map_err(|_| Error::ResourceLimit("CUDA band map host allocation failed".into()))?;
        host.extend_from_slice(map);
        let ready = unsafe {
            upload_band_map(
                context,
                allocation.as_ptr() as *mut c_void,
                host.as_ptr().cast(),
                bytes,
                stream,
            )?
        };
        Ok(Self {
            ready,
            allocation,
            #[cfg(feature = "nvjpeg2k")]
            _stream: owned_stream,
            _host: host,
        })
    }

    fn runtime_allocation(context: usize, bytes: usize) -> Result<LayoutMapAllocation> {
        CudaBipAllocationPlan::new(context, bytes, 1, 1, DataType::U8, 1, bytes)?
            .allocate()
            .map(LayoutMapAllocation::Runtime)
    }
}

struct PreparedInner {
    device_map: Option<Arc<LayoutMapCache>>,
    context: usize,
    width: usize,
    height: usize,
    selection: BandSelection,
    dtype: DataType,
    logical_bytes: usize,
    in_flight: OneInFlight,
}

/// Receipt for an enqueued CUDA layout operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaLayoutCopyReceipt {
    source_layout: Layout,
    destination_layout: Layout,
    path: CudaLayoutCopyPath,
    logical_bytes: usize,
    uploaded_map_bytes: usize,
    enqueue_time_ns: u64,
    device_execution_time_ns: Option<u64>,
}

impl CudaLayoutCopyReceipt {
    pub const fn source_layout(self) -> Layout {
        self.source_layout
    }
    pub const fn destination_layout(self) -> Layout {
        self.destination_layout
    }
    pub const fn source_residency(self) -> Residency {
        Residency::CudaDevice
    }
    pub const fn destination_residency(self) -> Residency {
        Residency::CudaDevice
    }
    pub const fn path(self) -> CudaLayoutCopyPath {
        self.path
    }
    pub const fn logical_bytes(self) -> usize {
        self.logical_bytes
    }
    pub const fn output_bytes(self) -> usize {
        self.logical_bytes
    }
    pub const fn copy_bytes(self) -> usize {
        self.logical_bytes
    }
    pub const fn conversion_bytes(self) -> usize {
        if self.path.is_conversion() {
            self.logical_bytes
        } else {
            0
        }
    }
    pub const fn device_to_device_copy_bytes(self) -> usize {
        self.logical_bytes
    }
    pub const fn allocation_count(self) -> usize {
        if self.uploaded_map_bytes == 0 {
            0
        } else {
            1
        }
    }
    pub const fn allocated_bytes(self) -> usize {
        self.uploaded_map_bytes
    }
    pub const fn host_to_device_transfer_bytes(self) -> usize {
        self.uploaded_map_bytes
    }
    pub const fn memory_resource(self) -> CudaLayoutMemoryResource {
        if self.uploaded_map_bytes == 0 {
            CudaLayoutMemoryResource::None
        } else {
            CudaLayoutMemoryResource::CudaRuntime
        }
    }
    pub const fn enqueue_time_ns(self) -> u64 {
        self.enqueue_time_ns
    }
    /// CUDA-event elapsed time from the first operation event through the
    /// completion event. `None` means completion has not yet been observed.
    pub const fn device_execution_time_ns(self) -> Option<u64> {
        self.device_execution_time_ns
    }
    pub const fn device_complete(self) -> bool {
        self.device_execution_time_ns.is_some()
    }

    pub fn explain_json(self) -> String {
        let device_time = self
            .device_execution_time_ns
            .map_or_else(|| "null".into(), |value| value.to_string());
        format!(
            concat!(
                "{{\"schema_version\":1,\"source_layout\":\"{}\",",
                "\"destination_layout\":\"{}\",\"source_residency\":\"cuda-device\",",
                "\"destination_residency\":\"cuda-device\",\"backend\":\"cuda\",",
                "\"path\":\"{}\",\"logical_bytes\":{},\"output_bytes\":{},",
                "\"copy_bytes\":{},\"conversion_bytes\":{},\"allocation_count\":{},",
                "\"allocated_bytes\":{},\"memory_resource\":\"{}\",",
                "\"host_to_device_transfer_bytes\":{},\"device_to_host_transfer_bytes\":0,",
                "\"device_to_device_copy_bytes\":{},\"enqueue_time_ns\":{},",
                "\"device_execution_time_ns\":{},\"device_complete\":{}}}"
            ),
            self.source_layout,
            self.destination_layout,
            self.path.as_str(),
            self.logical_bytes,
            self.logical_bytes,
            self.logical_bytes,
            self.conversion_bytes(),
            self.allocation_count(),
            self.allocated_bytes(),
            self.memory_resource().as_str(),
            self.host_to_device_transfer_bytes(),
            self.logical_bytes,
            self.enqueue_time_ns,
            device_time,
            self.device_complete(),
        )
    }
}

/// Event-scoped completion that keeps both Rust raster borrows alive.
pub struct CudaLayoutCopyExecution<'a> {
    handle: *mut c_void,
    prepared: CudaLayoutCopyPrepared,
    source: Option<RasterView<'a>>,
    destination: Option<RasterViewMut<'a>>,
    receipt: CudaLayoutCopyReceipt,
    released: bool,
    owns_prepared_slot: bool,
}

impl CudaLayoutCopyPrepared {
    pub(crate) fn requested_storage_bytes(mapped_bands: usize) -> Result<usize> {
        extern "C" {
            fn cugeo_raster_layout_cuda_record_bytes_impl() -> usize;
        }
        mapped_bands
            .checked_mul(3 * std::mem::size_of::<u32>())
            .and_then(|bytes| {
                bytes.checked_add(
                    std::mem::size_of::<PreparedInner>()
                        + std::mem::size_of::<Self>()
                        + std::mem::size_of::<CudaLayoutCopyExecution<'static>>()
                        + std::mem::size_of::<LayoutMapCache>()
                        + std::mem::size_of::<LayoutMap>()
                        + unsafe { cugeo_raster_layout_cuda_record_bytes_impl() },
                )
            })
            .ok_or_else(|| Error::ResourceLimit("CUDA layout record extent overflows".into()))
    }

    pub(crate) const fn control_bytes() -> usize {
        std::mem::size_of::<PreparedInner>()
    }

    /// Prepare a reusable input shape and dtype with optional one-based indexes.
    /// The first mapped enqueue uploads the owned map once. The caller's current
    /// CUDA context is restored before return.
    pub fn new(
        context: usize,
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
        indexes: Option<&[u32]>,
    ) -> Result<Self> {
        Self::with_cached_map(context, width, height, bands, dtype, indexes, None)
    }

    pub(crate) fn with_cached_map(
        context: usize,
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
        indexes: Option<&[u32]>,
        device_map: Option<Arc<LayoutMapCache>>,
    ) -> Result<Self> {
        if context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        if width == 0 || height == 0 || bands == 0 {
            return Err(Error::InvalidArgument(
                "CUDA layout-copy dimensions and bands must be nonzero".into(),
            ));
        }
        let selection = BandSelection::new(bands, indexes, width, height, dtype, usize::MAX)?;
        Self::from_selection(context, width, height, dtype, selection, device_map)
    }

    pub(crate) fn with_selection(
        context: usize,
        width: usize,
        height: usize,
        dtype: DataType,
        selection: BandSelection,
    ) -> Result<Self> {
        Self::from_selection(context, width, height, dtype, selection, None)
    }

    fn from_selection(
        context: usize,
        width: usize,
        height: usize,
        dtype: DataType,
        selection: BandSelection,
        device_map: Option<Arc<LayoutMapCache>>,
    ) -> Result<Self> {
        let logical_bytes = selection.output_payload_bytes();
        with_context(context, || Ok(()))?;
        Ok(Self {
            inner: Arc::new(PreparedInner {
                device_map: selection.map().map(|_| device_map.unwrap_or_default()),
                context,
                width,
                height,
                selection,
                dtype,
                logical_bytes,
                in_flight: OneInFlight::new(),
            }),
        })
    }

    fn band_map(&self, stream: usize) -> Result<*const u32> {
        let Some(map) = self.inner.selection.map() else {
            return Ok(ptr::null());
        };
        let cache = self
            .inner
            .device_map
            .as_ref()
            .expect("selected layout has a map cache");
        let mut retained = cache
            .cached
            .lock()
            .map_err(|_| Error::Internal("CUDA layout band map mutex poisoned".into()))?;
        if retained.is_none() {
            *retained = Some(LayoutMap::upload(self.inner.context, map, stream, cache)?);
            cache.upload_pending.store(true, Ordering::Relaxed);
        }
        let binding = retained.as_ref().unwrap();
        binding
            .ready
            .order_on(stream, "order CUDA layout band map")?;
        Ok(binding.allocation.as_ptr().cast())
    }

    pub fn context(&self) -> usize {
        self.inner.context
    }
    pub fn width(&self) -> usize {
        self.inner.width
    }
    pub fn height(&self) -> usize {
        self.inner.height
    }
    pub fn bands(&self) -> usize {
        self.inner.selection.output_bands()
    }
    pub fn dtype(&self) -> DataType {
        self.inner.dtype
    }

    /// Enqueues one copy on the selected CUDA stream, including defaults. The
    /// execution exclusively retains the destination borrow and retains the
    /// source borrow until `wait`/`release` and drop.
    pub fn enqueue<'a>(
        &self,
        source: RasterView<'a>,
        destination: RasterViewMut<'a>,
        stream: usize,
    ) -> Result<CudaLayoutCopyExecution<'a>> {
        validate_contract(&self.inner, &source, &destination)?;
        let path = choose_path(&source, &destination, &self.inner.selection)?;
        let direction = native_direction(path);

        self.inner
            .in_flight
            .try_acquire("CUDA layout-copy preparation already has an in-flight execution")?;
        let guard = match activate_context(self.inner.context) {
            Ok(guard) => guard,
            Err(error) => {
                self.inner.in_flight.release();
                return Err(error);
            }
        };
        let result = self.enqueue_current(source, destination, stream, path, direction);
        match (result, guard.restore()) {
            (Ok(execution), Ok(())) => Ok(execution),
            (Ok(mut execution), Err(error)) => {
                // A failed restoration normally leaves the owning context
                // current. Drain and release before ending either borrow.
                if execution.release_current().is_err() {
                    std::process::abort();
                }
                Err(error)
            }
            (Err(error), Ok(())) => {
                self.inner.in_flight.release();
                Err(error)
            }
            (Err(_), Err(error)) => {
                self.inner.in_flight.release();
                Err(error)
            }
        }
    }

    pub(crate) fn enqueue_current<'a>(
        &self,
        source: RasterView<'a>,
        mut destination: RasterViewMut<'a>,
        stream: usize,
        path: CudaLayoutCopyPath,
        direction: u32,
    ) -> Result<CudaLayoutCopyExecution<'a>> {
        crate::cuda::require_stream(self.inner.context, stream)?;
        validate_device_span(
            source.as_ptr(),
            source.extent_bytes(),
            self.inner.context,
            "CUDA layout-copy source",
        )?;
        validate_device_span(
            destination.as_ptr(),
            destination.extent_bytes(),
            self.inner.context,
            "CUDA layout-copy destination",
        )?;
        let started = Instant::now();
        let band_map = self.band_map(stream)?;
        let params = NativeParams {
            source: source.as_ptr().cast(),
            destination: destination.as_mut_ptr().cast(),
            width: self.inner.width,
            height: self.inner.height,
            source_bands: self.inner.selection.source_bands(),
            output_bands: self.inner.selection.output_bands(),
            band_map,
            source_row_stride: source.row_stride_bytes(),
            source_pixel_stride: source.pixel_stride_bytes(),
            source_band_stride: source.band_stride_bytes(),
            destination_row_stride: destination.row_stride_bytes(),
            destination_pixel_stride: destination.pixel_stride_bytes(),
            destination_band_stride: destination.band_stride_bytes(),
            dtype: self.inner.dtype as u32,
            direction,
            specialization: specialization(self.inner.selection.output_bands()),
            reserved: 0,
        };
        let mut handle = ptr::null_mut();
        cuda_check(
            unsafe { cugeo_raster_layout_cuda_enqueue_impl(&params, stream, &mut handle) },
            "enqueue CUDA layout copy",
        )?;
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        let uploaded_map_bytes = if self
            .inner
            .device_map
            .as_ref()
            .is_some_and(|cache| cache.upload_pending.swap(false, Ordering::Relaxed))
        {
            self.inner.selection.map_span_bytes()
        } else {
            0
        };
        let enqueue_time_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let source_layout = source.layout();
        let destination_layout = destination.layout();
        Ok(CudaLayoutCopyExecution {
            handle,
            prepared: self.clone(),
            source: Some(source),
            destination: Some(destination),
            receipt: CudaLayoutCopyReceipt {
                source_layout,
                destination_layout,
                path,
                logical_bytes: self.inner.logical_bytes,
                uploaded_map_bytes,
                enqueue_time_ns,
                device_execution_time_ns: None,
            },
            released: false,
            owns_prepared_slot: true,
        })
    }

    pub(crate) fn begin_enqueue_current<'a>(
        &self,
        source: RasterView<'a>,
        destination: RasterViewMut<'a>,
        stream: usize,
    ) -> Result<CudaLayoutCopyExecution<'a>> {
        validate_contract(&self.inner, &source, &destination)?;
        let path = choose_path(&source, &destination, &self.inner.selection)?;
        self.inner
            .in_flight
            .try_acquire("CUDA layout-copy preparation already has an in-flight execution")?;
        match self.enqueue_current(source, destination, stream, path, native_direction(path)) {
            Ok(execution) => Ok(execution),
            Err(error) => {
                self.inner.in_flight.release();
                Err(error)
            }
        }
    }
}

impl CudaLayoutCopyExecution<'_> {
    pub fn query(&mut self) -> Result<bool> {
        if self.released {
            return Ok(true);
        }
        with_context(self.prepared.inner.context, || self.query_current())
    }

    pub fn wait(&mut self) -> Result<()> {
        if self.released || self.receipt.device_complete() {
            return Ok(());
        }
        with_context(self.prepared.inner.context, || self.wait_current())
    }

    /// Waits for this operation only, destroys its events, and releases the
    /// retained buffer borrows. Repeated calls are successful no-ops.
    pub fn release(&mut self) -> Result<()> {
        if self.released {
            return Ok(());
        }
        let guard = activate_context(self.prepared.inner.context)?;
        let result = self.release_current();
        let restored = guard.restore();
        match (result, restored) {
            (_, Err(error)) => Err(error),
            (result, Ok(())) => result,
        }
    }

    pub const fn receipt(&self) -> CudaLayoutCopyReceipt {
        self.receipt
    }

    fn record_device_time(&mut self) -> Result<()> {
        if self.receipt.device_execution_time_ns.is_none() {
            let mut time_ns = 0;
            cuda_check(
                unsafe {
                    cugeo_raster_layout_cuda_execution_time_ns_impl(self.handle, &mut time_ns)
                },
                "read CUDA layout-copy completion time",
            )?;
            self.receipt.device_execution_time_ns = Some(time_ns);
        }
        Ok(())
    }

    pub(crate) fn context(&self) -> usize {
        self.prepared.inner.context
    }

    pub(crate) fn query_current(&mut self) -> Result<bool> {
        require_context(self.context())?;
        let mut complete = 0;
        cuda_check(
            unsafe { cugeo_raster_layout_cuda_execution_query_impl(self.handle, &mut complete) },
            "query CUDA layout copy",
        )?;
        if complete != 0 {
            self.record_device_time()?;
        }
        Ok(complete != 0)
    }

    pub(crate) fn wait_current(&mut self) -> Result<()> {
        require_context(self.context())?;
        if self.released || self.receipt.device_complete() {
            return Ok(());
        }
        cuda_check(
            unsafe { cugeo_raster_layout_cuda_execution_wait_impl(self.handle) },
            "wait for CUDA layout copy",
        )?;
        self.record_device_time()
    }

    pub(crate) fn release_current(&mut self) -> Result<()> {
        require_context(self.context())?;
        if self.released {
            return Ok(());
        }
        self.wait_current()?;
        cuda_check(
            unsafe { cugeo_raster_layout_cuda_execution_release_impl(self.handle) },
            "release CUDA layout copy",
        )?;
        self.handle = ptr::null_mut();
        self.source.take();
        self.destination.take();
        self.released = true;
        if self.owns_prepared_slot {
            self.prepared.inner.in_flight.release();
            self.owns_prepared_slot = false;
        }
        Ok(())
    }
}

impl Drop for CudaLayoutCopyExecution<'_> {
    fn drop(&mut self) {
        if self.released || self.handle.is_null() {
            return;
        }
        let Ok(guard) = activate_context(self.prepared.inner.context) else {
            // A safe Rust execution cannot end its buffer borrows while
            // completion is unproven.
            std::process::abort();
        };
        if self.release_current().is_err() {
            // A safe Rust execution cannot end its exclusive buffer borrow
            // while CUDA might still access the allocation. Abort rather than
            // permit a use-after-free after an unprovable completion failure.
            std::process::abort();
        }
        if guard.restore().is_err() {
            std::process::abort();
        }
    }
}

/// Exact planning record for a runtime-allocated pitched BIP owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaBipAllocationPlan {
    context: usize,
    device_ordinal: c_int,
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
    row_pitch_bytes: usize,
    row_pitch_alignment_bytes: usize,
    minimum_extent_bytes: usize,
    requested_bytes: usize,
    capacity_bytes: usize,
}

/// Owned runtime allocation created from a preflighted BIP allocation plan.
pub struct CudaBipAllocation {
    pointer: *mut u8,
    plan: CudaBipAllocationPlan,
    admission: Option<crate::MemoryAdmissionLease>,
    pub(crate) capacity_includes_control: bool,
}

// SAFETY: the allocation is an opaque CUDA device address. Moving the owner
// between host threads does not dereference it, and destruction activates its
// recorded CUDA context before freeing it. Mutable safe access still requires
// `&mut CudaBipAllocation`.
unsafe impl Send for CudaBipAllocation {}
// SAFETY: shared methods expose only metadata, a raw address, or an immutable
// raster view. They do not mutate host state or issue device work.
unsafe impl Sync for CudaBipAllocation {}

impl CudaBipAllocationPlan {
    pub fn new(
        context: usize,
        width: usize,
        height: usize,
        bands: usize,
        dtype: DataType,
        row_pitch_alignment_bytes: usize,
        capacity_bytes: usize,
    ) -> Result<Self> {
        if context == 0 {
            return Err(Error::InvalidArgument("CUDA context is null".into()));
        }
        if width == 0 || height == 0 || bands == 0 {
            return Err(Error::InvalidArgument(
                "CUDA BIP allocation dimensions and bands must be nonzero".into(),
            ));
        }
        if !row_pitch_alignment_bytes.is_power_of_two()
            || row_pitch_alignment_bytes % dtype.size() != 0
        {
            return Err(Error::InvalidArgument(
                "CUDA BIP row-pitch alignment must be a power of two and sample aligned".into(),
            ));
        }
        let logical_row = width
            .checked_mul(bands)
            .and_then(|value| value.checked_mul(dtype.size()))
            .ok_or_else(|| Error::ResourceLimit("CUDA BIP logical row overflows size_t".into()))?;
        let row_pitch_bytes = align_up(
            logical_row,
            row_pitch_alignment_bytes,
            "CUDA BIP aligned row pitch overflows size_t",
        )?;
        let requested_bytes = row_pitch_bytes.checked_mul(height).ok_or_else(|| {
            Error::ResourceLimit("CUDA BIP allocation size overflows size_t".into())
        })?;
        let minimum_extent_bytes = (height - 1)
            .checked_mul(row_pitch_bytes)
            .and_then(|value| value.checked_add(logical_row))
            .ok_or_else(|| {
                Error::ResourceLimit("CUDA BIP minimum extent overflows size_t".into())
            })?;
        if capacity_bytes < requested_bytes {
            return Err(Error::ResourceLimit(format!(
                "CUDA BIP allocation needs {requested_bytes} bytes but capacity is {capacity_bytes}"
            )));
        }
        let device_ordinal = with_context(context, || {
            let mut device_ordinal = -1;
            let result = unsafe { cuCtxGetDevice(&mut device_ordinal) };
            if result != 0 {
                return Err(Error::CudaUnavailable(format!(
                    "cuCtxGetDevice failed with driver code {result}"
                )));
            }
            Ok(device_ordinal)
        })?;
        Ok(Self {
            context,
            device_ordinal,
            width,
            height,
            bands,
            dtype,
            row_pitch_bytes,
            row_pitch_alignment_bytes,
            minimum_extent_bytes,
            requested_bytes,
            capacity_bytes,
        })
    }

    pub fn allocate(self) -> Result<CudaBipAllocation> {
        let guard = activate_context(self.context)?;
        let mut pointer = ptr::null_mut();
        let allocated = crate::cuda::check_raw(
            unsafe { cugeo_raster_layout_cuda_malloc_impl(self.requested_bytes, &mut pointer) },
            "allocate pitched CUDA BIP raster",
        );
        if let Err(error) = allocated {
            return match guard.restore() {
                Ok(()) => Err(error),
                Err(restore) => Err(restore),
            };
        }
        match guard.restore() {
            Ok(()) => Ok(CudaBipAllocation {
                pointer: pointer.cast(),
                plan: self,
                admission: None,
                capacity_includes_control: false,
            }),
            Err(error) => {
                if unsafe { cugeo_raster_layout_cuda_free_impl(pointer) } != 0 {
                    std::process::abort();
                }
                Err(error)
            }
        }
    }

    pub(crate) fn allocate_admitted(
        self,
        admission: &crate::MemoryAdmission,
    ) -> Result<CudaBipAllocation> {
        let lease = match admission.try_admit(self.requested_bytes, 8)? {
            crate::MemoryAdmissionResult::Acquired(lease) => lease,
            crate::MemoryAdmissionResult::WouldBlock => {
                return Err(Error::ResourceLimit(
                    "CUDA payload exceeds admission capacity".into(),
                ));
            }
        };
        let mut allocation = self.allocate()?;
        allocation.admission = Some(lease);
        Ok(allocation)
    }

    pub const fn context(self) -> usize {
        self.context
    }
    pub const fn width(self) -> usize {
        self.width
    }
    pub const fn device_ordinal(self) -> c_int {
        self.device_ordinal
    }
    pub const fn height(self) -> usize {
        self.height
    }
    pub const fn bands(self) -> usize {
        self.bands
    }
    pub const fn dtype(self) -> DataType {
        self.dtype
    }
    pub const fn row_pitch_bytes(self) -> usize {
        self.row_pitch_bytes
    }
    pub const fn row_pitch_alignment_bytes(self) -> usize {
        self.row_pitch_alignment_bytes
    }
    pub const fn minimum_extent_bytes(self) -> usize {
        self.minimum_extent_bytes
    }
    pub const fn requested_bytes(self) -> usize {
        self.requested_bytes
    }
    pub const fn capacity_bytes(self) -> usize {
        self.capacity_bytes
    }
    pub const fn allocation_count(self) -> usize {
        1
    }
    pub const fn allocation_high_water_bytes(self) -> usize {
        self.requested_bytes
    }
    pub const fn memory_resource(self) -> CudaLayoutMemoryResource {
        CudaLayoutMemoryResource::CudaRuntime
    }
}

impl CudaBipAllocation {
    pub const fn plan(&self) -> CudaBipAllocationPlan {
        self.plan
    }
    pub const fn as_ptr(&self) -> *const u8 {
        self.pointer
    }
    /// Explicitly frees the allocation. A CUDA free failure leaves the owner
    /// and device pointer intact so the caller can retry. Repeated successful
    /// closes are no-ops.
    pub fn close(&mut self) -> Result<()> {
        if self.pointer.is_null() {
            return Ok(());
        }
        let guard = activate_context(self.plan.context)?;
        let result = cuda_check(
            unsafe { cugeo_raster_layout_cuda_free_impl(self.pointer.cast()) },
            "free pitched CUDA BIP raster",
        );
        if result.is_ok() {
            self.pointer = ptr::null_mut();
            self.admission.take();
        }
        let restored = guard.restore();
        match (result, restored) {
            (_, Err(error)) => Err(error),
            (result, Ok(())) => result,
        }
    }
    pub fn as_view(&self) -> RasterView<'_> {
        unsafe {
            RasterView::from_raw(
                self.pointer,
                self.plan.requested_bytes,
                self.plan.width,
                self.plan.height,
                self.plan.bands,
                self.plan.row_pitch_bytes,
                self.plan.bands * self.plan.dtype.size(),
                self.plan.dtype.size(),
                self.plan.dtype,
                Residency::CudaDevice,
            )
        }
        .expect("a validated allocation plan always forms a BIP view")
    }
    pub fn as_view_mut(&mut self) -> RasterViewMut<'_> {
        unsafe {
            RasterViewMut::from_raw(
                self.pointer,
                self.plan.requested_bytes,
                self.plan.width,
                self.plan.height,
                self.plan.bands,
                self.plan.row_pitch_bytes,
                self.plan.bands * self.plan.dtype.size(),
                self.plan.dtype.size(),
                self.plan.dtype,
                Residency::CudaDevice,
            )
        }
        .expect("a validated allocation plan always forms a mutable BIP view")
    }
}

impl Drop for CudaBipAllocation {
    fn drop(&mut self) {
        if self.pointer.is_null() {
            return;
        }
        if self.close().is_err() {
            // Drop cannot report a retryable free or context-restoration
            // error. Aborting prevents silent pointer loss and reuse.
            std::process::abort();
        }
    }
}

fn validate_contract(
    prepared: &PreparedInner,
    source: &RasterView<'_>,
    destination: &RasterViewMut<'_>,
) -> Result<()> {
    if source.residency() != Residency::CudaDevice
        || destination.residency() != Residency::CudaDevice
    {
        return Err(Error::Unsupported(
            "CUDA layout copy requires cuda-device source and destination residency".into(),
        ));
    }
    let source_expected = [
        prepared.height,
        prepared.width,
        prepared.selection.source_bands(),
    ];
    let destination_expected = [
        prepared.height,
        prepared.width,
        prepared.selection.output_bands(),
    ];
    if source.shape() != source_expected || destination.shape() != destination_expected {
        return Err(Error::InvalidArgument(format!(
            "CUDA layout-copy shape mismatch: expected source {source_expected:?} and destination {destination_expected:?}, source {:?}, destination {:?}",
            source.shape(),
            destination.shape()
        )));
    }
    if source.dtype() != prepared.dtype || destination.dtype() != prepared.dtype {
        return Err(Error::InvalidArgument(
            "CUDA layout-copy dtype does not match the prepared dtype".into(),
        ));
    }
    prepared.selection.validate_output(
        destination.as_ptr() as usize,
        destination.extent_bytes(),
        prepared.width,
        prepared.height,
        prepared.dtype,
        destination.row_stride_bytes(),
        destination.pixel_stride_bytes(),
        destination.band_stride_bytes(),
        1,
        0,
    )?;
    Ok(())
}

fn choose_path(
    source: &RasterView<'_>,
    destination: &RasterViewMut<'_>,
    selection: &BandSelection,
) -> Result<CudaLayoutCopyPath> {
    if !selection.is_identity() {
        return Ok(CudaLayoutCopyPath::GenericStrided);
    }
    if source.bands() == 1 {
        return if source.layout() == Layout::SingleBandPacked
            && destination.layout() == Layout::SingleBandPacked
        {
            Ok(CudaLayoutCopyPath::DirectSingleBand)
        } else {
            Ok(CudaLayoutCopyPath::GenericStrided)
        };
    }
    match (source.layout_class(), destination.layout_class()) {
        (Some(LayoutClass::Bip), Some(LayoutClass::Bip)) => Ok(CudaLayoutCopyPath::DirectBip),
        (Some(LayoutClass::Bsq), Some(LayoutClass::Bsq)) => Ok(CudaLayoutCopyPath::DirectBsq),
        (Some(LayoutClass::Bip), Some(LayoutClass::Bsq)) => Ok(match source.bands() {
            3 => CudaLayoutCopyPath::BipToBsq3,
            4 => CudaLayoutCopyPath::BipToBsq4,
            8 => CudaLayoutCopyPath::BipToBsq8,
            _ => CudaLayoutCopyPath::BipToBsqGeneric,
        }),
        (Some(LayoutClass::Bsq), Some(LayoutClass::Bip)) => Ok(match source.bands() {
            3 => CudaLayoutCopyPath::BsqToBip3,
            4 => CudaLayoutCopyPath::BsqToBip4,
            8 => CudaLayoutCopyPath::BsqToBip8,
            _ => CudaLayoutCopyPath::BsqToBipGeneric,
        }),
        _ => Ok(CudaLayoutCopyPath::GenericStrided),
    }
}

fn native_direction(path: CudaLayoutCopyPath) -> u32 {
    match path {
        CudaLayoutCopyPath::DirectBip | CudaLayoutCopyPath::DirectSingleBand => 1,
        CudaLayoutCopyPath::DirectBsq => 2,
        CudaLayoutCopyPath::BipToBsq3
        | CudaLayoutCopyPath::BipToBsq4
        | CudaLayoutCopyPath::BipToBsq8
        | CudaLayoutCopyPath::BipToBsqGeneric => 3,
        CudaLayoutCopyPath::BsqToBip3
        | CudaLayoutCopyPath::BsqToBip4
        | CudaLayoutCopyPath::BsqToBip8
        | CudaLayoutCopyPath::BsqToBipGeneric
        | CudaLayoutCopyPath::GenericStrided => 4,
    }
}

const fn specialization(bands: usize) -> u32 {
    match bands {
        1 | 3 | 4 | 8 => bands as u32,
        _ => 0,
    }
}

pub(crate) fn validate_device_span(
    pointer: *const u8,
    extent: usize,
    expected_context: usize,
    name: &str,
) -> Result<()> {
    crate::cuda::require_device_span(expected_context, pointer as usize, extent).map_err(|error| {
        match error {
            Error::Buffer(detail) => Error::Buffer(format!("{name}: {detail}")),
            other => other,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_plan_is_exact_and_rejects_one_byte_below_before_allocation() {
        // An invalid context is not reached when the capacity preflight fails.
        let error = CudaBipAllocationPlan::new(1, 7, 3, 3, DataType::U16, 128, 383).unwrap_err();
        assert!(error.to_string().contains("needs 384 bytes"));
    }

    #[test]
    fn alignment_preflight_rejects_non_power_of_two_and_sample_misalignment() {
        assert!(CudaBipAllocationPlan::new(1, 1, 1, 1, DataType::U16, 3, 64).is_err());
        assert!(CudaBipAllocationPlan::new(1, 1, 1, 1, DataType::U16, 1, 64).is_err());
    }
}
