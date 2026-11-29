// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned direct nvJPEG2000 prepared and execution lifecycles.

use crate::band_selection::BandSelection;
use crate::jpeg2000::{Jpeg2000ContainerKind, Jpeg2000MetadataAuthority, Jpeg2000Source};
use crate::jpeg2000_batch::{BatchAvailability, DeviceAllocation};
use crate::jpeg2000_pool::Pool;
#[cfg(test)]
use crate::jpeg2000_prepared::Jpeg2000ReferenceGrid;
use crate::jpeg2000_prepared::{
    Jpeg2000BackendPolicy, Jpeg2000DestinationSpec, Jpeg2000ImageSpec, Jpeg2000PrepareOptions,
    Jpeg2000PreparedReadSpec, Jpeg2000ScratchLimit, Jpeg2000Selection,
};
use crate::layout_cuda::{CudaLayoutCopyExecution, CudaLayoutCopyPrepared, LayoutMapCache};
use crate::memory::{Layout, RasterView, RasterViewMut, Residency};
use crate::memory_resource::MemoryResource;
use crate::nvjpeg2k_error::{
    batch_native_error, batch_prepare_native_error, execution_native_error, native_error,
    prepare_native_error,
};
use crate::{DataType, Error, Result};
use std::ffi::{c_char, c_int, c_void};
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Instant;

/// Borrowed descriptor: the native binding retains the Arc before return and
/// releases it after its parsed codestream closes.
#[repr(C)]
struct SourceBytes {
    data: *const u8,
    size: usize,
    owner: *const c_void,
    retain: unsafe extern "C" fn(*const c_void),
    release: unsafe extern "C" fn(*const c_void),
}

unsafe extern "C" fn retain_arc<T>(owner: *const c_void) {
    unsafe { Arc::increment_strong_count(owner.cast::<T>()) };
}
unsafe extern "C" fn release_arc<T>(owner: *const c_void) {
    unsafe { Arc::decrement_strong_count(owner.cast::<T>()) };
}

impl SourceBytes {
    fn new(snapshot: &Arc<Vec<u8>>) -> Self {
        Self {
            data: snapshot.as_ptr(),
            size: snapshot.len(),
            owner: Arc::as_ptr(snapshot).cast(),
            retain: retain_arc::<Vec<u8>>,
            release: release_arc::<Vec<u8>>,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeInfo {
    width: u32,
    height: u32,
    tile_width: u32,
    tile_height: u32,
    tiles_x: u32,
    tiles_y: u32,
    components: u32,
    precision: u32,
    pixel_type: u32,
    resolution_levels: u32,
    compressed_host_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeMemory {
    device_capacity_bytes: u64,
    device_current_bytes: u64,
    device_peak_bytes: u64,
    device_allocation_calls: u64,
    pinned_capacity_bytes: u64,
    pinned_current_bytes: u64,
    pinned_peak_bytes: u64,
    pinned_allocation_calls: u64,
}

#[repr(C)]
#[derive(Default)]
struct NativePreparedRecords {
    source_identity: usize,
    prepared_bytes: usize,
    binding_bytes: usize,
    component_capacity: usize,
    component_bytes: usize,
    lease_bytes: usize,
    execution_bytes: usize,
}

extern "C" {
    fn cugeo_raster_nvjpeg2k_prepared_process_impl(handle: *const c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_prepared_records_impl(
        handle: *const c_void,
        records: *mut NativePreparedRecords,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_execution_process_impl(handle: *const c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_prepare_impl(
        source: SourceBytes,
        stream: usize,
        owner: *mut c_void,
        output: *mut *mut c_void,
        info: *mut NativeInfo,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_acquire_impl(prepared: *mut c_void, output: *mut *mut c_void)
        -> c_int;
    fn cugeo_raster_nvjpeg2k_enqueue_impl(
        claim: *mut c_void,
        stream: usize,
        discard_levels: u32,
        source_x: usize,
        source_y: usize,
        source_width: usize,
        source_height: usize,
        destination: *mut c_void,
        destination_extent: usize,
        width: usize,
        height: usize,
        components: usize,
        row_stride: usize,
        pixel_type: u32,
        output: *mut *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_execution_memory_impl(
        execution: *const c_void,
        memory: *mut NativeMemory,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_execution_query_impl(
        execution: *mut c_void,
        complete: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_execution_wait_impl(execution: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_execution_close_impl(execution: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_prepared_close_impl(prepared: *mut c_void) -> c_int;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Jpeg2000DeviceCompletion {
    Pending = 0,
    Complete = 1,
    Failed = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000PrepareReceipt {
    pub image: Jpeg2000ImageSpec,
    pub backend: Jpeg2000BackendPolicy,
    pub context: usize,
    pub stream: usize,
    pub container: Jpeg2000ContainerKind,
    pub metadata_authority: Jpeg2000MetadataAuthority,
    pub source_file_bytes: usize,
    pub storage_read_bytes: usize,
    pub retained_compressed_bytes: usize,
    pub compressed_host_allocation_calls: u64,
    pub preparation_duration_ns: u64,
    pub device_scratch: Jpeg2000ScratchLimit,
    pub pinned_scratch: Jpeg2000ScratchLimit,
    pub fallback: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Jpeg2000ExecutionReceipt {
    pub backend: Jpeg2000BackendPolicy,
    pub selection: Jpeg2000Selection,
    pub logical_output_bytes: usize,
    pub addressed_output_bytes: usize,
    pub caller_output_capacity_bytes: usize,
    pub device_scratch_capacity_bytes: Option<u64>,
    pub device_scratch_high_water_bytes: u64,
    pub device_scratch_allocation_calls: u64,
    pub pinned_scratch_capacity_bytes: Option<u64>,
    pub pinned_scratch_high_water_bytes: u64,
    pub pinned_scratch_allocation_calls: u64,
    pub host_submission_ns: u64,
    pub completion: Jpeg2000DeviceCompletion,
    pub fallback: bool,
    pub conversion_bytes: u64,
    pub intermediate_bytes: usize,
    pub band_map_upload_bytes: usize,
}

pub struct Jpeg2000Prepared {
    handle: *mut c_void,
    context: usize,
    stream: usize,
    image: Jpeg2000ImageSpec,
    native_grid_only: bool,
    tile_width: usize,
    tile_height: usize,
    tiles_x: usize,
    tiles_y: usize,
    receipt: Jpeg2000PrepareReceipt,
    pool: Option<Pool>,
    options: Jpeg2000PrepareOptions,
    map_cache: Option<Arc<LayoutMapCache>>,
}

pub struct Jpeg2000Execution<'a> {
    handle: *mut c_void,
    context: usize,
    receipt: Jpeg2000ExecutionReceipt,
    _pool: Option<Pool>,
    selected: Option<(CudaLayoutCopyExecution<'a>, DeviceAllocation)>,
    _destination: PhantomData<&'a mut [u8]>,
}

pub enum Jpeg2000Submission<'a> {
    Submitted(Jpeg2000Execution<'a>),
    Busy(BatchAvailability),
}

struct DecoderClaim {
    pointer: *mut c_void,
    started: Instant,
}

impl DecoderClaim {
    fn into_raw(mut self) -> *mut c_void {
        std::mem::replace(&mut self.pointer, std::ptr::null_mut())
    }
}

impl Drop for DecoderClaim {
    fn drop(&mut self) {
        if !self.pointer.is_null()
            && unsafe { cugeo_raster_nvjpeg2k_execution_close_impl(self.pointer) } != 0
        {
            std::process::abort();
        }
    }
}

unsafe impl Send for Jpeg2000Prepared {}
unsafe impl Send for Jpeg2000Execution<'_> {}

fn reduced_tile_offsets(
    pixels: usize,
    tile_pixels: usize,
    tile_count: usize,
    discard_levels: u32,
) -> Result<Vec<usize>> {
    let scale = 1usize.checked_shl(discard_levels).ok_or_else(|| {
        Error::Unsupported("JPEG2000 discard level exceeds size_t geometry".into())
    })?;
    if tile_pixels == 0 || tile_count == 0 {
        return Err(Error::Unsupported(
            "direct nvJPEG2000 reduced windows require native tile geometry".into(),
        ));
    }
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(tile_count + 1)
        .map_err(|_| Error::Io("allocate JPEG2000 reduced tile offsets".into()))?;
    offsets.push(0usize);
    for tile in 0..tile_count {
        let start = tile
            .checked_mul(tile_pixels)
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 tile offset overflow".into()))?
            .min(pixels);
        let end = start.saturating_add(tile_pixels).min(pixels);
        let reduced = end.div_ceil(scale) - start.div_ceil(scale);
        let next = offsets[tile].checked_add(reduced).ok_or_else(|| {
            Error::InvalidArgument("JPEG2000 reduced tile offset overflow".into())
        })?;
        offsets.push(next);
    }
    Ok(offsets)
}

pub(crate) fn validate_direct_selection(
    selection: Jpeg2000Selection,
    image_width: usize,
    image_height: usize,
    tile_width: usize,
    tile_height: usize,
    tiles_x: usize,
    tiles_y: usize,
) -> Result<()> {
    if selection.discard_levels() == 0 {
        return Ok(());
    }
    let columns =
        reduced_tile_offsets(image_width, tile_width, tiles_x, selection.discard_levels())?;
    let rows = reduced_tile_offsets(
        image_height,
        tile_height,
        tiles_y,
        selection.discard_levels(),
    )?;
    if columns.last().copied() != Some(selection.resolution_width())
        || rows.last().copied() != Some(selection.resolution_height())
    {
        return Err(Error::Unsupported(
            "direct nvJPEG2000 reduced tile geometry does not form the selected grid".into(),
        ));
    }
    let window = selection.window();
    let x_limit = window
        .x()
        .checked_add(window.width())
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 window limit overflow".into()))?;
    let y_limit = window
        .y()
        .checked_add(window.height())
        .ok_or_else(|| Error::InvalidArgument("JPEG2000 window limit overflow".into()))?;
    if !columns.contains(&window.x())
        || !columns.contains(&x_limit)
        || !rows.contains(&window.y())
        || !rows.contains(&y_limit)
    {
        return Err(Error::Unsupported(
            "direct nvJPEG2000 reduced-resolution windows must follow tile boundaries".into(),
        ));
    }
    Ok(())
}

impl Jpeg2000Source {
    /// Prepares direct nvJPEG2000 from one retained source snapshot. A supplied
    /// device/pinned pair owns all codec scratch through execution and teardown.
    /// Explicit scratch limits must equal the corresponding resource hard cap;
    /// Unknown supplies no additional limit. Provider failures never fall back.
    /// The context and operation stream must remain live through successful close.
    pub fn prepare_device(
        &self,
        options: Jpeg2000PrepareOptions,
        resources: Option<(MemoryResource, MemoryResource)>,
    ) -> Result<Jpeg2000Prepared> {
        self.prepare_device_with_snapshot_error(options, resources, std::convert::identity)
    }

    pub(crate) fn prepare_device_with_snapshot_error(
        &self,
        options: Jpeg2000PrepareOptions,
        resources: Option<(MemoryResource, MemoryResource)>,
        snapshot_error: impl FnOnce(Error) -> Error,
    ) -> Result<Jpeg2000Prepared> {
        if options.backend() != Jpeg2000BackendPolicy::DirectNvJpeg2000 {
            return Err(Error::Unsupported(
                "this product path implements only explicit direct nvJPEG2000; no fallback is attempted"
                    .into(),
            ));
        }
        self.require_process()?;
        let info = self.info();
        let bands = BandSelection::new(
            info.components,
            options.band_indexes(),
            1,
            1,
            info.dtype,
            usize::MAX,
        )?;
        let pool = Pool::resolve(options.pool(), options.context())?;
        pool.require_resources(resources.as_ref())?;
        let map_cache = if bands.map().is_some() {
            Some(Arc::new(LayoutMapCache::pooled(
                pool.config()?.resources().0.clone(),
            )))
        } else {
            None
        };
        let requested_device_scratch = options.device_scratch();
        let requested_pinned_scratch = options.pinned_scratch();
        let options = pool.inherit_scalar(&options)?;
        let started = Instant::now();
        let (snapshot, snapshot_allocated) = self
            .shared_retained_snapshot(options.max_compressed_bytes())
            .map_err(snapshot_error)?;
        if self.info().x_origin != 0 || self.info().y_origin != 0 {
            return Err(Error::Unsupported(
                "direct nvJPEG2000 currently requires a zero-origin reference grid".into(),
            ));
        }
        let mut handle = std::ptr::null_mut();
        let mut info = NativeInfo::default();
        let mut error = [0 as c_char; 512];
        let shared = pool.shared()?;
        let mut owner = shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
        owner.ensure_decoder(self, options.max_compressed_bytes())?;
        let status = unsafe {
            cugeo_raster_nvjpeg2k_prepare_impl(
                SourceBytes::new(&snapshot),
                options.stream(),
                owner.scalar_decoder().handle as *mut c_void,
                &mut handle,
                &mut info,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        drop(owner);
        if status != 0 {
            return Err(prepare_native_error(status, &error));
        }
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        if info.width as usize != self.info().width
            || info.height as usize != self.info().height
            || info.components as usize != self.info().components
            || info.precision as u8 != self.info().precision
            || info.resolution_levels != self.info().resolution_levels
            || info.tile_width as usize != self.info().tile_width
            || info.tile_height as usize != self.info().tile_height
            || info.tiles_x as usize != self.info().tiles_x
            || info.tiles_y as usize != self.info().tiles_y
            || info.compressed_host_bytes as usize != snapshot.len()
        {
            let guard = crate::cuda::activate_context(options.context())?;
            let cleanup = unsafe { cugeo_raster_nvjpeg2k_prepared_close_impl(handle) };
            if cleanup != 0 {
                std::process::abort();
            }
            guard.restore()?;
            return Err(Error::Io(
                "native parser and direct nvJPEG2000 metadata disagree".into(),
            ));
        }
        let image = self.info().image_spec()?;
        let receipt = Jpeg2000PrepareReceipt {
            image,
            backend: options.backend(),
            context: options.context(),
            stream: options.stream(),
            container: self.info().container,
            metadata_authority: self.metadata_authority(),
            source_file_bytes: snapshot.len(),
            storage_read_bytes: if snapshot_allocated {
                snapshot.len()
            } else {
                0
            },
            retained_compressed_bytes: snapshot.len(),
            compressed_host_allocation_calls: u64::from(snapshot_allocated),
            preparation_duration_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            device_scratch: requested_device_scratch,
            pinned_scratch: requested_pinned_scratch,
            fallback: false,
        };
        Ok(Jpeg2000Prepared {
            handle,
            context: options.context(),
            stream: options.stream(),
            image,
            native_grid_only: self.native_grid_only,
            tile_width: self.info().tile_width,
            tile_height: self.info().tile_height,
            tiles_x: self.info().tiles_x,
            tiles_y: self.info().tiles_y,
            receipt,
            pool: Some(pool),
            options,
            map_cache,
        })
    }
}

impl Jpeg2000Prepared {
    pub(crate) fn require_source(&self, source: &Jpeg2000Source) -> Result<()> {
        source.require_process()?;
        let records = self.native_records()?;
        if !source.owns_snapshot(records.source_identity as *const c_void)? {
            return Err(Error::InvalidArgument(
                "JPEG2000 preparation belongs to another source snapshot".into(),
            ));
        }
        Ok(())
    }

    fn native_records(&self) -> Result<NativePreparedRecords> {
        self.pool()?;
        let mut records = NativePreparedRecords::default();
        if unsafe { cugeo_raster_nvjpeg2k_prepared_records_impl(self.handle, &mut records) } != 0 {
            return Err(Error::InvalidArgument(
                "JPEG2000 prepared owner is unavailable".into(),
            ));
        }
        Ok(records)
    }

    pub(crate) fn record_cost(
        &self,
        source: &Jpeg2000Source,
    ) -> Result<crate::jpeg2000::mask_lanes::RecordCost> {
        self.require_source(source)?;
        let native = self.native_records()?;
        let prepared = native
            .component_capacity
            .checked_mul(native.component_bytes)
            .and_then(|bytes| bytes.checked_add(native.prepared_bytes))
            .and_then(|bytes| bytes.checked_add(native.binding_bytes))
            .and_then(|bytes| bytes.checked_add(native.lease_bytes))
            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<Self>()))
            .ok_or_else(|| {
                Error::ResourceLimit("JPEG2000 prepared record bytes overflow size_t".into())
            })?;
        let execution = native
            .execution_bytes
            .checked_add(std::mem::size_of::<Jpeg2000Execution<'static>>())
            .ok_or_else(|| {
                Error::ResourceLimit("JPEG2000 execution record bytes overflow size_t".into())
            })?;
        let (source_identity, source_bytes) = source.snapshot_record_cost()?;
        Ok(crate::jpeg2000::mask_lanes::RecordCost {
            source_identity,
            source_bytes,
            prepared_bytes: prepared,
            execution_bytes: execution,
            plan_identity: 0,
            plan_bytes: 0,
            sampling_plan_identity: 0,
            sampling_plan_bytes: 0,
        })
    }

    pub(crate) fn pool(&self) -> Result<&Pool> {
        self.pool
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("JPEG2000 prepared owner is closed".into()))
    }
    pub(crate) fn require_acquisitions(&self) -> Result<()> {
        let pool = self.pool()?;
        pool.require_current()?;
        let shared = pool.shared()?;
        let owner = shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
        owner.capture_availability(&shared)?;
        Ok(())
    }

    pub const fn image(&self) -> Jpeg2000ImageSpec {
        self.image
    }

    pub(crate) fn band_indexes(&self) -> Option<&[u32]> {
        self.options.band_indexes()
    }

    pub const fn context(&self) -> usize {
        self.context
    }

    pub const fn stream(&self) -> usize {
        self.stream
    }

    pub const fn receipt(&self) -> Jpeg2000PrepareReceipt {
        self.receipt
    }

    pub(crate) fn validate_selection(&self, selection: Jpeg2000Selection) -> Result<()> {
        if self.native_grid_only && selection.discard_levels() != 0 {
            return Err(Error::Unsupported(
                "SAFE auxiliary images require full-resolution decoding".into(),
            ));
        }
        validate_direct_selection(
            selection,
            self.image.width(),
            self.image.height(),
            self.tile_width,
            self.tile_height,
            self.tiles_x,
            self.tiles_y,
        )
    }

    /// Enqueue one validated selection into caller-owned CUDA memory.
    ///
    /// # Safety
    /// The destination and stream must belong to the captured CUDA context and
    /// remain valid until execution close succeeds.
    pub unsafe fn enqueue<'a>(
        &mut self,
        selection: Jpeg2000Selection,
        destination: &'a mut RasterViewMut<'a>,
        stream: usize,
    ) -> Result<Jpeg2000Submission<'a>> {
        if self.handle.is_null() {
            return Err(Error::InvalidArgument(
                "direct nvJPEG2000 prepared owner is closed".into(),
            ));
        }
        self.validate_selection(selection)?;
        require_process(self.handle, cugeo_raster_nvjpeg2k_prepared_process_impl)?;
        if destination.residency() != Residency::CudaDevice {
            return Err(Error::InvalidArgument(
                "JPEG2000 destination must reside in CUDA device memory".into(),
            ));
        }
        let destination_spec = Jpeg2000DestinationSpec::new(
            destination.width(),
            destination.height(),
            destination.bands(),
            destination.dtype(),
            destination.row_stride_bytes(),
            destination.pixel_stride_bytes(),
            destination.band_stride_bytes(),
            destination.extent_bytes(),
        )?;
        self.enqueue_raw(
            selection,
            destination_spec,
            destination.as_mut_ptr(),
            stream,
        )
    }

    /// Enqueue into a validated raw device view without borrowing its owner.
    ///
    /// This is the crate-private composition seam used when a downstream CUDA
    /// stage consumes the decode destination on the same stream. The outer
    /// execution owner must retain the destination allocation until this
    /// execution has been closed successfully.
    pub(crate) unsafe fn enqueue_raw<'a>(
        &mut self,
        selection: Jpeg2000Selection,
        destination_spec: Jpeg2000DestinationSpec,
        destination: *mut u8,
        stream: usize,
    ) -> Result<Jpeg2000Submission<'a>> {
        if self.handle.is_null() {
            return Err(Error::InvalidArgument(
                "direct nvJPEG2000 prepared owner is closed".into(),
            ));
        }
        self.validate_selection(selection)?;
        require_process(self.handle, cugeo_raster_nvjpeg2k_prepared_process_impl)?;
        let pool = self.pool()?.clone();
        pool.require_current()?;
        let options = self.options.clone();
        let spec = Jpeg2000PreparedReadSpec::new(
            self.image,
            options,
            self.receipt.retained_compressed_bytes,
            selection,
            destination_spec,
        )?;
        let window = spec.selection().window();
        let indexes = self.band_indexes();
        let bands = BandSelection::new(
            self.image.components(),
            indexes,
            window.width(),
            window.height(),
            self.image.dtype(),
            usize::MAX,
        )?;
        let direct = bands.map().is_none()
            && matches!(
                destination_spec.layout(),
                Layout::TightlyPackedBip | Layout::PitchedBip | Layout::SingleBandPacked
            );
        if !direct {
            crate::cuda::require_stream(self.context, stream)?;
            crate::layout_cuda::validate_device_span(
                destination,
                destination_spec.declared_extent_bytes(),
                self.context,
                "JPEG2000 selected destination",
            )?;
        }
        let started = Instant::now();
        let shared = pool.shared()?;
        let owner = shared
            .lock()
            .map_err(|_| Error::Internal("JPEG2000 pool mutex poisoned".into()))?;
        let available = owner.capture_availability(&shared)?;
        let mut claim = std::ptr::null_mut();
        let status = cugeo_raster_nvjpeg2k_acquire_impl(self.handle, &mut claim);
        drop(owner);
        if status != 0 {
            return Err(execution_native_error(status, &[]));
        }
        if claim.is_null() {
            return Ok(Jpeg2000Submission::Busy(available));
        }
        let claim = DecoderClaim {
            pointer: claim,
            started,
        };
        if direct {
            return self
                .enqueue_direct(
                    selection,
                    destination_spec,
                    destination,
                    stream,
                    pool,
                    claim,
                )
                .map(Jpeg2000Submission::Submitted);
        }
        let plan = CudaLayoutCopyPrepared::with_cached_map(
            self.context,
            window.width(),
            window.height(),
            self.image.components(),
            self.image.dtype(),
            indexes,
            self.map_cache.clone(),
        )?;
        let scratch = DeviceAllocation::resource(
            bands.source_payload_bytes(),
            self.context,
            stream,
            &pool.config()?.resources().0,
        )?;
        let size = self.image.dtype().size();
        let pixel = self.image.components() * size;
        let row = window.width() * pixel;
        let scratch_spec = Jpeg2000DestinationSpec::new(
            window.width(),
            window.height(),
            self.image.components(),
            self.image.dtype(),
            row,
            pixel,
            size,
            bands.source_payload_bytes(),
        )?;
        let input = RasterView::from_raw(
            scratch.as_ptr(),
            scratch_spec.declared_extent_bytes(),
            window.width(),
            window.height(),
            scratch_spec.components(),
            row,
            pixel,
            size,
            scratch_spec.dtype(),
            Residency::CudaDevice,
        )?;
        let output = RasterViewMut::from_raw(
            destination,
            destination_spec.declared_extent_bytes(),
            window.width(),
            window.height(),
            destination_spec.components(),
            destination_spec.row_stride_bytes(),
            destination_spec.pixel_stride_bytes(),
            destination_spec.component_stride_bytes(),
            destination_spec.dtype(),
            Residency::CudaDevice,
        )?;
        let mut execution = self.enqueue_direct(
            selection,
            scratch_spec,
            scratch.as_ptr(),
            stream,
            pool,
            claim,
        )?;
        let gather = plan.enqueue(input, output, stream)?;
        execution.receipt.logical_output_bytes = bands.output_payload_bytes();
        execution.receipt.addressed_output_bytes = destination_spec.minimum_extent_bytes();
        execution.receipt.caller_output_capacity_bytes = destination_spec.declared_extent_bytes();
        execution.receipt.conversion_bytes = gather.receipt().conversion_bytes() as u64;
        execution.receipt.intermediate_bytes = bands.source_payload_bytes();
        execution.receipt.band_map_upload_bytes = gather.receipt().host_to_device_transfer_bytes();
        execution.selected = Some((gather, scratch));
        Ok(Jpeg2000Submission::Submitted(execution))
    }

    unsafe fn enqueue_direct<'a>(
        &self,
        selection: Jpeg2000Selection,
        destination_spec: Jpeg2000DestinationSpec,
        destination: *mut u8,
        stream: usize,
        pool: Pool,
        claim: DecoderClaim,
    ) -> Result<Jpeg2000Execution<'a>> {
        let window = selection.window();
        let sample_bytes = destination_spec.dtype().size();
        let logical_output_bytes = destination_spec
            .width()
            .checked_mul(destination_spec.height())
            .and_then(|value| value.checked_mul(destination_spec.components()))
            .and_then(|value| value.checked_mul(sample_bytes))
            .ok_or_else(|| Error::ResourceLimit("JPEG2000 logical output bytes overflow".into()))?;
        let started = claim.started;
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 512];
        let pixel_type = match destination_spec.dtype() {
            DataType::U8 => 0,
            DataType::U16 => 1,
            DataType::F32 => unreachable!("destination spec rejected Float32"),
        };
        let status = cugeo_raster_nvjpeg2k_enqueue_impl(
            claim.into_raw(),
            stream,
            selection.discard_levels(),
            window.x(),
            window.y(),
            window.width(),
            window.height(),
            destination.cast(),
            destination_spec.declared_extent_bytes(),
            destination_spec.width(),
            destination_spec.height(),
            destination_spec.components(),
            destination_spec.row_stride_bytes(),
            pixel_type,
            &mut handle,
            error.as_mut_ptr(),
            error.len(),
        );
        if status != 0 {
            return Err(execution_native_error(status, &error));
        }
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        let memory = match execution_memory(handle, self.context) {
            Ok(memory) => memory,
            Err(error) => {
                if cugeo_raster_nvjpeg2k_execution_close_impl(handle) != 0 {
                    std::process::abort();
                }
                return Err(error);
            }
        };
        Ok(Jpeg2000Execution {
            handle,
            context: self.context,
            receipt: Jpeg2000ExecutionReceipt {
                backend: Jpeg2000BackendPolicy::DirectNvJpeg2000,
                selection,
                logical_output_bytes,
                addressed_output_bytes: destination_spec.minimum_extent_bytes(),
                caller_output_capacity_bytes: destination_spec.declared_extent_bytes(),
                device_scratch_capacity_bytes: (memory.device_capacity_bytes != 0)
                    .then_some(memory.device_capacity_bytes),
                device_scratch_high_water_bytes: memory.device_peak_bytes,
                device_scratch_allocation_calls: memory.device_allocation_calls,
                pinned_scratch_capacity_bytes: (memory.pinned_capacity_bytes != 0)
                    .then_some(memory.pinned_capacity_bytes),
                pinned_scratch_high_water_bytes: memory.pinned_peak_bytes,
                pinned_scratch_allocation_calls: memory.pinned_allocation_calls,
                host_submission_ns: started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
                completion: Jpeg2000DeviceCompletion::Pending,
                fallback: false,
                conversion_bytes: 0,
                intermediate_bytes: 0,
                band_map_upload_bytes: 0,
            },
            _pool: Some(pool),
            selected: None,
            _destination: PhantomData,
        })
    }

    pub fn close(&mut self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
        require_process(self.handle, cugeo_raster_nvjpeg2k_prepared_process_impl)?;
        let guard = crate::cuda::activate_context(self.context)?;
        let status = unsafe { cugeo_raster_nvjpeg2k_prepared_close_impl(self.handle) };
        if status == 0 {
            self.handle = std::ptr::null_mut();
            self.map_cache.take();
            self.pool.take();
        }
        guard.restore()?;
        if status == 0 {
            Ok(())
        } else {
            Err(native_error(
                status,
                "close direct nvJPEG2000 prepared owner",
                &[],
            ))
        }
    }
}

fn require_process(
    handle: *mut c_void,
    check: unsafe extern "C" fn(*const c_void) -> c_int,
) -> Result<()> {
    if unsafe { check(handle) } != 0 {
        return Err(Error::InvalidArgument(
            "JPEG2000 native owner belongs to another process or is closed".into(),
        ));
    }
    Ok(())
}

fn execution_memory(handle: *mut c_void, context: usize) -> Result<NativeMemory> {
    require_process(handle, cugeo_raster_nvjpeg2k_execution_process_impl)?;
    crate::cuda::require_context(context)?;
    let mut memory = NativeMemory::default();
    let status = unsafe { cugeo_raster_nvjpeg2k_execution_memory_impl(handle, &mut memory) };
    if status == 0 {
        Ok(memory)
    } else {
        Err(native_error(
            status,
            "inspect direct nvJPEG2000 memory",
            &[],
        ))
    }
}

fn apply_memory(receipt: &mut Jpeg2000ExecutionReceipt, memory: NativeMemory) {
    receipt.device_scratch_high_water_bytes = memory.device_peak_bytes;
    receipt.device_scratch_allocation_calls = memory.device_allocation_calls;
    receipt.pinned_scratch_high_water_bytes = memory.pinned_peak_bytes;
    receipt.pinned_scratch_allocation_calls = memory.pinned_allocation_calls;
}

fn apply_execution_cleanup_status(
    receipt: &mut Jpeg2000ExecutionReceipt,
    status: c_int,
) -> Result<()> {
    if status == 0 {
        if receipt.completion == Jpeg2000DeviceCompletion::Pending {
            receipt.completion = Jpeg2000DeviceCompletion::Complete;
        }
        Ok(())
    } else {
        // Native-owner cleanup is distinct from device work completion. In
        // particular, a failed destroy must not rewrite an observed Complete
        // event into a false Failed device result; the live handle is retained
        // so close can be retried.
        Err(native_error(
            status,
            "close direct nvJPEG2000 execution",
            &[],
        ))
    }
}

impl Jpeg2000Execution<'_> {
    pub const fn context(&self) -> usize {
        self.context
    }

    pub const fn receipt(&self) -> Jpeg2000ExecutionReceipt {
        self.receipt
    }

    fn refresh_memory(&mut self) -> Result<()> {
        let memory = execution_memory(self.handle, self.context)?;
        apply_memory(&mut self.receipt, memory);
        Ok(())
    }

    pub fn query(&mut self) -> Result<bool> {
        require_process(self.handle, cugeo_raster_nvjpeg2k_execution_process_impl)?;
        crate::cuda::require_context(self.context)?;
        let mut complete = 0;
        let status =
            unsafe { cugeo_raster_nvjpeg2k_execution_query_impl(self.handle, &mut complete) };
        if status != 0 {
            self.receipt.completion = Jpeg2000DeviceCompletion::Failed;
            // Completion failure has precedence, but retain any allocator facts
            // still readable from the live backend owner.
            let _ = self.refresh_memory();
            return Err(native_error(
                status,
                "query direct nvJPEG2000 execution",
                &[],
            ));
        }
        if complete != 0 {
            if let Some((gather, _)) = self.selected.as_mut() {
                if !gather.query().inspect_err(|_| {
                    self.receipt.completion = Jpeg2000DeviceCompletion::Failed;
                })? {
                    return Ok(false);
                }
            }
            self.receipt.completion = Jpeg2000DeviceCompletion::Complete;
        }
        self.refresh_memory()?;
        Ok(complete != 0)
    }

    pub fn wait(&mut self) -> Result<()> {
        require_process(self.handle, cugeo_raster_nvjpeg2k_execution_process_impl)?;
        crate::cuda::require_context(self.context)?;
        let status = unsafe { cugeo_raster_nvjpeg2k_execution_wait_impl(self.handle) };
        if status != 0 {
            self.receipt.completion = Jpeg2000DeviceCompletion::Failed;
            // Completion failure has precedence over a secondary receipt refresh
            // failure; the handle remains live and retryable.
            let _ = self.refresh_memory();
            return Err(native_error(
                status,
                "wait for direct nvJPEG2000 execution",
                &[],
            ));
        }
        if let Some((gather, _)) = self.selected.as_mut() {
            gather.wait().inspect_err(|_| {
                self.receipt.completion = Jpeg2000DeviceCompletion::Failed;
            })?;
        }
        self.receipt.completion = Jpeg2000DeviceCompletion::Complete;
        self.refresh_memory()?;
        Ok(())
    }

    pub fn close(&mut self) -> Result<()> {
        if self.handle.is_null() {
            return Ok(());
        }
        require_process(self.handle, cugeo_raster_nvjpeg2k_execution_process_impl)?;
        let guard = crate::cuda::activate_context(self.context)?;
        if let Some((gather, _)) = self.selected.as_mut() {
            gather.release()?;
        }
        if self.receipt.completion == Jpeg2000DeviceCompletion::Pending {
            let completion = unsafe { cugeo_raster_nvjpeg2k_execution_wait_impl(self.handle) };
            if completion != 0 {
                self.receipt.completion = Jpeg2000DeviceCompletion::Failed;
                let _ = self.refresh_memory();
                guard.restore()?;
                return Err(native_error(
                    completion,
                    "close direct nvJPEG2000 execution",
                    &[],
                ));
            }
            self.receipt.completion = Jpeg2000DeviceCompletion::Complete;
        }
        // Snapshot after completion and before native destruction. If this
        // secondary diagnostic read fails, retain the live handle for retry.
        self.refresh_memory()?;
        let status = unsafe { cugeo_raster_nvjpeg2k_execution_close_impl(self.handle) };
        if status == 0 {
            self.handle = std::ptr::null_mut();
            self.selected.take();
            self._pool.take();
        }
        guard.restore()?;
        apply_execution_cleanup_status(&mut self.receipt, status)
    }
}

impl Drop for Jpeg2000Prepared {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if require_process(self.handle, cugeo_raster_nvjpeg2k_prepared_process_impl).is_err() {
                std::process::abort();
            }
            let Ok(guard) = crate::cuda::activate_context(self.context) else {
                std::process::abort();
            };
            if unsafe { cugeo_raster_nvjpeg2k_prepared_close_impl(self.handle) } != 0 {
                std::process::abort();
            }
            self.handle = std::ptr::null_mut();
            if guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}

impl Drop for Jpeg2000Execution<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if require_process(self.handle, cugeo_raster_nvjpeg2k_execution_process_impl).is_err() {
                std::process::abort();
            }
            let Ok(guard) = crate::cuda::activate_context(self.context) else {
                std::process::abort();
            };
            if unsafe { cugeo_raster_nvjpeg2k_execution_close_impl(self.handle) } != 0 {
                std::process::abort();
            }
            self.handle = std::ptr::null_mut();
            if guard.restore().is_err() {
                std::process::abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // On demand via tools/test-jpeg2000-direct.sh; real SDK execution and GDAL bytes.
    #[test]
    #[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
    fn execution_scratch_caps_are_resources_and_retry_without_a_busy_claim() {
        extern "C" {
            fn cudaSetDevice(device: c_int) -> c_int;
            fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> c_int;
            fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
            fn cudaMalloc(pointer: *mut *mut c_void, bytes: usize) -> c_int;
            fn cudaFree(pointer: *mut c_void) -> c_int;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int)
                -> c_int;
            fn cuCtxGetCurrent(context: *mut *mut c_void) -> c_int;
        }
        unsafe {
            assert_eq!(cudaSetDevice(0), 0);
            let mut context = std::ptr::null_mut();
            let mut stream = std::ptr::null_mut();
            assert_eq!(cuCtxGetCurrent(&mut context), 0);
            assert_eq!(cudaStreamCreateWithFlags(&mut stream, 1), 0);
            let expected = std::fs::read("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip").unwrap();
            let mut output = std::ptr::null_mut();
            assert_eq!(cudaMalloc(&mut output, expected.len()), 0);
            let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
            let short = Jpeg2000PrepareOptions::new(
                context as usize,
                stream as usize,
                Jpeg2000BackendPolicy::DirectNvJpeg2000,
                1,
                Jpeg2000ScratchLimit::Unknown,
                Jpeg2000ScratchLimit::Unknown,
            )
            .unwrap();
            assert!(
                matches!(source.prepare_device(short, None), Err(Error::Buffer(_))),
                "resource-less Rust snapshot exhaustion remains Buffer"
            );
            let explicit = Jpeg2000ScratchLimit::explicit(1).unwrap();
            for (device, pinned, selected) in [
                (explicit, Jpeg2000ScratchLimit::Unknown, false),
                (explicit, Jpeg2000ScratchLimit::Unknown, true),
                (Jpeg2000ScratchLimit::Unknown, explicit, false),
                (
                    Jpeg2000ScratchLimit::Unknown,
                    Jpeg2000ScratchLimit::Unknown,
                    false,
                ),
            ] {
                let resource = |residency, bytes| {
                    MemoryResource::cuda_async_pool(
                        crate::MemoryResourceOptions::new(
                            crate::MemoryResourceKind::CudaAsyncPool,
                            residency,
                            context as usize,
                            0,
                            256,
                            bytes,
                            128,
                        )
                        .unwrap(),
                    )
                    .unwrap()
                };
                let config = crate::jpeg2000_pool::PoolConfig::new(
                    context as usize,
                    &(
                        resource(
                            Residency::CudaDevice,
                            device.capacity_bytes().unwrap_or(64 << 20),
                        ),
                        resource(
                            Residency::PinnedHost,
                            pinned.capacity_bytes().unwrap_or(8 << 20),
                        ),
                    ),
                    2,
                    0,
                    None,
                )
                .unwrap();
                let crate::jpeg2000_pool::PoolAcquisition::Acquired(pool) =
                    Pool::create(&config).unwrap()
                else {
                    panic!()
                };
                let options = Jpeg2000PrepareOptions::new(
                    context as usize,
                    stream as usize,
                    Jpeg2000BackendPolicy::DirectNvJpeg2000,
                    1 << 20,
                    device,
                    pinned,
                )
                .unwrap()
                .with_pool(pool);
                let options = if selected {
                    options.with_band_indexes(&[4, 1, 4, 2]).unwrap()
                } else {
                    options
                };
                let mut prepared = source
                    .prepare_device(options, None)
                    .expect("cap admits preparation");
                let selection = Jpeg2000Selection::new(prepared.image(), 0, None).unwrap();
                for _ in 0..2 {
                    let mut destination = RasterViewMut::from_raw(
                        output.cast(),
                        expected.len(),
                        130,
                        98,
                        4,
                        520,
                        4,
                        1,
                        DataType::U8,
                        Residency::CudaDevice,
                    )
                    .unwrap();
                    let result = prepared.enqueue(selection, &mut destination, stream as usize);
                    if device != Jpeg2000ScratchLimit::Unknown
                        || pinned != Jpeg2000ScratchLimit::Unknown
                    {
                        match result {
                            Err(Error::ResourceLimit(_)) => {}
                            Err(error) => {
                                panic!("execution capacity must remain a resource: {error:?}")
                            }
                            Ok(_) => panic!("execution exceeded explicit scratch cap"),
                        }
                    } else {
                        let Jpeg2000Submission::Submitted(mut execution) = result.unwrap() else {
                            panic!("idle pool is busy")
                        };
                        execution.wait().unwrap();
                        let mut actual = vec![0; expected.len()];
                        assert_eq!(
                            cudaMemcpy(actual.as_mut_ptr().cast(), output, actual.len(), 2),
                            0
                        );
                        assert_eq!(actual, expected);
                        execution.close().unwrap();
                    }
                }
                prepared.close().unwrap();
            }
            assert_eq!(cudaFree(output), 0);
            assert_eq!(cudaStreamDestroy(stream), 0);
        }
    }

    #[test]
    #[ignore = "requires CUDA/nvJPEG2000; tools/test-jpeg2000-direct.sh"]
    fn selected_completion_observes_gather_before_close() {
        extern "C" {
            fn cudaSetDevice(device: c_int) -> c_int;
        }
        assert_eq!(unsafe { cudaSetDevice(0) }, 0);
        let context = crate::cuda::current_context().unwrap();
        let stream = crate::cuda::StreamBinding::new(context, 0).unwrap();
        let options = Jpeg2000PrepareOptions::new(
            context,
            stream.raw(),
            Jpeg2000BackendPolicy::DirectNvJpeg2000,
            1 << 20,
            Jpeg2000ScratchLimit::Unknown,
            Jpeg2000ScratchLimit::Unknown,
        )
        .unwrap()
        .with_band_indexes(&[4, 1, 4, 2])
        .unwrap();
        let source = Jpeg2000Source::open("tests/data/jpeg2000/raw_u8_c4_tiled.j2k").unwrap();
        let mut prepared = source.prepare_device(options, None).unwrap();
        let selection = Jpeg2000Selection::new(prepared.image(), 0, None).unwrap();
        let extent = 130 * 98 * 4;
        let mut output = crate::layout_cuda::CudaBipAllocationPlan::new(
            context,
            130,
            98,
            4,
            DataType::U8,
            1,
            extent,
        )
        .unwrap()
        .allocate()
        .unwrap();
        for query in [true, false] {
            let mut destination = output.as_view_mut();
            let submitted = unsafe { prepared.enqueue(selection, &mut destination, stream.raw()) };
            let Jpeg2000Submission::Submitted(mut execution) = submitted.unwrap() else {
                panic!("idle pool is busy");
            };
            if query {
                while !execution.query().unwrap() {
                    std::thread::yield_now();
                }
            } else {
                execution.wait().unwrap();
            }
            assert!(execution
                .selected
                .as_ref()
                .unwrap()
                .0
                .receipt()
                .device_complete());
            execution.close().unwrap();
        }
        prepared.close().unwrap();
    }

    #[test]
    fn direct_receipts_are_explicit_and_never_fallback() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 32, 24).unwrap(), 1, 8, 5)
                .unwrap();
        let receipt = Jpeg2000PrepareReceipt {
            image,
            backend: Jpeg2000BackendPolicy::DirectNvJpeg2000,
            context: 3,
            stream: 4,
            container: Jpeg2000ContainerKind::Jp2,
            metadata_authority: Jpeg2000MetadataAuthority::None,
            source_file_bytes: 100,
            storage_read_bytes: 100,
            retained_compressed_bytes: 100,
            compressed_host_allocation_calls: 1,
            preparation_duration_ns: 1,
            device_scratch: Jpeg2000ScratchLimit::Unknown,
            pinned_scratch: Jpeg2000ScratchLimit::Unknown,
            fallback: false,
        };
        assert!(!receipt.fallback);
        assert_eq!(receipt.backend, Jpeg2000BackendPolicy::DirectNvJpeg2000);
        assert_eq!(
            receipt.retained_compressed_bytes,
            receipt.storage_read_bytes
        );
    }

    #[test]
    fn direct_selection_accepts_only_tile_aligned_reduced_resolution_windows() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 130, 98).unwrap(), 1, 8, 5)
                .unwrap();
        let partial =
            Jpeg2000Selection::new(image, 1, Some(crate::Window::new(1, 2, 13, 11).unwrap()))
                .unwrap();
        assert!(validate_direct_selection(partial, 130, 98, 32, 32, 5, 4)
            .unwrap_err()
            .to_string()
            .contains("tile boundaries"));

        let aligned =
            Jpeg2000Selection::new(image, 1, Some(crate::Window::new(16, 15, 15, 14).unwrap()))
                .unwrap();
        validate_direct_selection(aligned, 130, 98, 31, 29, 5, 4).unwrap();

        let full_reduced = Jpeg2000Selection::new(image, 1, None).unwrap();
        validate_direct_selection(full_reduced, 130, 98, 31, 29, 5, 4).unwrap();
        let native_roi =
            Jpeg2000Selection::new(image, 0, Some(crate::Window::new(1, 2, 13, 11).unwrap()))
                .unwrap();
        validate_direct_selection(native_roi, 130, 98, 32, 32, 5, 4).unwrap();
    }

    #[test]
    fn completion_refreshes_allocator_high_water_and_call_counts() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 32, 24).unwrap(), 1, 8, 5)
                .unwrap();
        let selection = Jpeg2000Selection::new(image, 0, None).unwrap();
        let mut receipt = Jpeg2000ExecutionReceipt {
            backend: Jpeg2000BackendPolicy::DirectNvJpeg2000,
            selection,
            logical_output_bytes: 768,
            addressed_output_bytes: 768,
            caller_output_capacity_bytes: 768,
            device_scratch_capacity_bytes: None,
            device_scratch_high_water_bytes: 1,
            device_scratch_allocation_calls: 1,
            pinned_scratch_capacity_bytes: None,
            pinned_scratch_high_water_bytes: 2,
            pinned_scratch_allocation_calls: 1,
            host_submission_ns: 1,
            completion: Jpeg2000DeviceCompletion::Pending,
            fallback: false,
            conversion_bytes: 0,
            intermediate_bytes: 0,
            band_map_upload_bytes: 0,
        };
        apply_memory(
            &mut receipt,
            NativeMemory {
                device_peak_bytes: 4096,
                device_allocation_calls: 3,
                pinned_peak_bytes: 2048,
                pinned_allocation_calls: 2,
                ..NativeMemory::default()
            },
        );
        assert_eq!(receipt.device_scratch_high_water_bytes, 4096);
        assert_eq!(receipt.device_scratch_allocation_calls, 3);
        assert_eq!(receipt.pinned_scratch_high_water_bytes, 2048);
        assert_eq!(receipt.pinned_scratch_allocation_calls, 2);
    }

    #[test]
    fn failed_completion_keeps_refreshed_allocator_facts() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 32, 24).unwrap(), 1, 8, 5)
                .unwrap();
        let selection = Jpeg2000Selection::new(image, 0, None).unwrap();
        let mut receipt = Jpeg2000ExecutionReceipt {
            backend: Jpeg2000BackendPolicy::DirectNvJpeg2000,
            selection,
            logical_output_bytes: 768,
            addressed_output_bytes: 768,
            caller_output_capacity_bytes: 768,
            device_scratch_capacity_bytes: None,
            device_scratch_high_water_bytes: 0,
            device_scratch_allocation_calls: 0,
            pinned_scratch_capacity_bytes: None,
            pinned_scratch_high_water_bytes: 0,
            pinned_scratch_allocation_calls: 0,
            host_submission_ns: 1,
            completion: Jpeg2000DeviceCompletion::Failed,
            fallback: false,
            conversion_bytes: 0,
            intermediate_bytes: 0,
            band_map_upload_bytes: 0,
        };
        apply_memory(
            &mut receipt,
            NativeMemory {
                device_peak_bytes: 8192,
                device_allocation_calls: 7,
                pinned_peak_bytes: 4096,
                pinned_allocation_calls: 5,
                ..NativeMemory::default()
            },
        );
        assert_eq!(receipt.completion, Jpeg2000DeviceCompletion::Failed);
        assert_eq!(receipt.device_scratch_high_water_bytes, 8192);
        assert_eq!(receipt.device_scratch_allocation_calls, 7);
        assert_eq!(receipt.pinned_scratch_high_water_bytes, 4096);
        assert_eq!(receipt.pinned_scratch_allocation_calls, 5);
    }

    #[test]
    fn cleanup_failure_preserves_observed_device_completion() {
        let image =
            Jpeg2000ImageSpec::new(Jpeg2000ReferenceGrid::new(0, 0, 32, 24).unwrap(), 1, 8, 5)
                .unwrap();
        let selection = Jpeg2000Selection::new(image, 0, None).unwrap();
        let mut receipt = Jpeg2000ExecutionReceipt {
            backend: Jpeg2000BackendPolicy::DirectNvJpeg2000,
            selection,
            logical_output_bytes: 768,
            addressed_output_bytes: 768,
            caller_output_capacity_bytes: 768,
            device_scratch_capacity_bytes: None,
            device_scratch_high_water_bytes: 0,
            device_scratch_allocation_calls: 0,
            pinned_scratch_capacity_bytes: None,
            pinned_scratch_high_water_bytes: 0,
            pinned_scratch_allocation_calls: 0,
            host_submission_ns: 1,
            completion: Jpeg2000DeviceCompletion::Complete,
            fallback: false,
            conversion_bytes: 0,
            intermediate_bytes: 0,
            band_map_upload_bytes: 0,
        };
        let error = apply_execution_cleanup_status(&mut receipt, 17).unwrap_err();
        assert!(error.to_string().contains("status 17"));
        assert_eq!(receipt.completion, Jpeg2000DeviceCompletion::Complete);
    }
}

extern "C" {
    fn cugeo_raster_nvjpeg2k_decoder_open_impl(
        source: SourceBytes,
        device: u64,
        pinned: u64,
        slot_capacity: usize,
        available: NativeAvailability,
        budget: NativeDeviceBudget,
        device_resource: *mut c_void,
        pinned_resource: *mut c_void,
        out: *mut *mut c_void,
        info: *mut NativeInfo,
        error: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_decoder_bind_impl(
        decoder: *mut c_void,
        source: SourceBytes,
        info: *mut NativeInfo,
        error: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_bind_impl(lane: *mut c_void, decoder: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_decoder_set_padding_impl(
        decoder: *mut c_void,
        device: u64,
        pinned: u64,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_decoder_memory_impl(
        decoder: *mut c_void,
        memory: *mut NativeMemory,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_decoder_close_impl(decoder: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_decoder_retire_impl(decoder: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_decoder_facts_impl(
        decoder: *mut c_void,
        generation: *mut u64,
        warmed: *mut usize,
        leased: *mut usize,
        available: *mut usize,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_open_impl(
        decoder: *mut c_void,
        out: *mut *mut c_void,
        error: *mut c_char,
        cap: usize,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_decode_impl(
        lane: *mut c_void,
        tile: u32,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        destination: *mut c_void,
        extent: usize,
        row_stride: usize,
        error: *mut c_char,
        cap: usize,
        invoked: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(
        lanes: *const *mut c_void,
        count: usize,
        acquired: *mut c_int,
    ) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_follow_impl(lane: *mut c_void, before: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_join_stream_impl(lane: *mut c_void, stream: usize) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_wait_impl(lane: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_release_impl(lane: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_retire_impl(lane: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_close_impl(lane: *mut c_void) -> c_int;
    fn cugeo_raster_nvjpeg2k_lane_stream_impl(lane: *mut c_void, stream: *mut usize) -> c_int;
}

pub(crate) struct BatchDecoder {
    binding_owner: usize,
    binding_generation: u64,
    creator_pid: u32,
    handle: usize,
    context: usize,
}

#[repr(C)]
struct NativeDeviceBudget {
    context: *mut c_void,
    reserve: Option<unsafe extern "C" fn(*mut c_void, usize) -> c_int>,
    release: Option<unsafe extern "C" fn(*mut c_void, usize)>,
    retain_owner: Option<unsafe extern "C" fn(*const c_void)>,
    release_owner: Option<unsafe extern "C" fn(*const c_void)>,
}

type AvailabilityGeneration = (std::sync::Mutex<u64>, std::sync::Condvar);

#[repr(C)]
struct NativeAvailability {
    owner: *const c_void,
    retain: unsafe extern "C" fn(*const c_void),
    release: unsafe extern "C" fn(*const c_void),
    notify: unsafe extern "C" fn(*const c_void),
}

unsafe extern "C" fn notify_available(owner: *const c_void) {
    let available = unsafe { &*owner.cast::<AvailabilityGeneration>() };
    let mut generation = available.0.lock().unwrap_or_else(|_| std::process::abort());
    *generation = generation.wrapping_add(1);
    available.1.notify_all();
}

pub(crate) struct BatchLane {
    creator_pid: u32,
    handle: usize,
    context: usize,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct BatchMemory {
    pub device_peak: u64,
    pub pinned_peak: u64,
    pub pinned_current: u64,
    pub device_allocations: u64,
    pub pinned_allocations: u64,
}

impl BatchDecoder {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        source: &crate::Jpeg2000Info,
        context: usize,
        snapshot: Arc<Vec<u8>>,
        device: u64,
        pinned: u64,
        slot_capacity: usize,
        available: &Arc<AvailabilityGeneration>,
        padding: usize,
        account: Option<Arc<crate::jpeg2000_batch_accounting::Account>>,
        resources: Option<&(MemoryResource, MemoryResource)>,
    ) -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        let mut info = NativeInfo::default();
        let mut error = [0; 512];
        let status = unsafe {
            cugeo_raster_nvjpeg2k_decoder_open_impl(
                SourceBytes::new(&snapshot),
                device,
                pinned,
                slot_capacity,
                NativeAvailability {
                    owner: Arc::as_ptr(available).cast(),
                    retain: retain_arc::<AvailabilityGeneration>,
                    release: release_arc::<AvailabilityGeneration>,
                    notify: notify_available,
                },
                NativeDeviceBudget {
                    context: account
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |a| Arc::as_ptr(a) as *mut c_void),
                    reserve: account
                        .as_ref()
                        .map(|_| crate::jpeg2000_batch_accounting::reserve as _),
                    release: account
                        .as_ref()
                        .map(|_| crate::jpeg2000_batch_accounting::release as _),
                    retain_owner: account
                        .as_ref()
                        .map(|_| retain_arc::<crate::jpeg2000_batch_accounting::Account> as _),
                    release_owner: account
                        .as_ref()
                        .map(|_| release_arc::<crate::jpeg2000_batch_accounting::Account> as _),
                },
                resources.map_or(std::ptr::null_mut(), |r| r.0.native_handle()),
                resources.map_or(std::ptr::null_mut(), |r| r.1.native_handle()),
                &mut handle,
                &mut info,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(batch_prepare_native_error(status, &error));
        }
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        let mut owner = Self {
            binding_owner: Arc::as_ptr(&snapshot) as usize,
            binding_generation: 0,
            creator_pid: std::process::id(),
            handle: handle as usize,
            context,
        };
        Self::validate_info(source, &info)?;
        owner.binding_generation = owner.facts()?.0;
        let status = unsafe {
            cugeo_raster_nvjpeg2k_decoder_set_padding_impl(handle, padding as u64, 128 * 1024)
        };
        if status != 0 {
            return Err(batch_prepare_native_error(status, &[]));
        }
        Ok(owner)
    }

    fn validate_info(native: &crate::Jpeg2000Info, info: &NativeInfo) -> Result<()> {
        if info.width as usize != native.width
            || info.height as usize != native.height
            || info.components as usize != native.components
            || info.precision as u8 != native.precision
            || info.resolution_levels != native.resolution_levels
            || info.tile_width as usize != native.tile_width
            || info.tile_height as usize != native.tile_height
            || info.tiles_x as usize != native.tiles_x
            || info.tiles_y as usize != native.tiles_y
        {
            return Err(Error::Io(
                "native parser and batch nvJPEG2000 metadata disagree".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn bind(
        &mut self,
        source: &crate::Jpeg2000Info,
        snapshot: &Arc<Vec<u8>>,
    ) -> Result<()> {
        if self.creator_pid != std::process::id() {
            return Err(Error::InvalidArgument(
                "JPEG2000 decoder belongs to another process".into(),
            ));
        }
        crate::cuda::require_context(self.context)?;
        if self.binding_owner == Arc::as_ptr(snapshot) as usize
            && self.binding_generation == self.facts()?.0
        {
            return Ok(());
        }
        self.binding_owner = 0;
        let mut info = NativeInfo::default();
        let mut error = [0; 512];
        let status = unsafe {
            cugeo_raster_nvjpeg2k_decoder_bind_impl(
                self.handle as *mut c_void,
                SourceBytes::new(snapshot),
                &mut info,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(batch_prepare_native_error(status, &error));
        }
        Self::validate_info(source, &info)?;
        self.binding_owner = Arc::as_ptr(snapshot) as usize;
        self.binding_generation = self.facts()?.0;
        Ok(())
    }

    pub(crate) fn facts(&self) -> Result<(u64, usize, usize, usize)> {
        let (mut generation, mut warmed, mut leased, mut available) = (0, 0, 0, 0);
        let status = unsafe {
            cugeo_raster_nvjpeg2k_decoder_facts_impl(
                self.handle as *mut c_void,
                &mut generation,
                &mut warmed,
                &mut leased,
                &mut available,
            )
        };
        if status != 0 {
            return Err(batch_native_error(status, &[]));
        }
        Ok((generation, warmed, leased, available))
    }

    pub(crate) fn retire(&self) -> Result<()> {
        let status =
            unsafe { cugeo_raster_nvjpeg2k_decoder_retire_impl(self.handle as *mut c_void) };
        if status != 0 {
            return Err(batch_native_error(status, &[]));
        }
        Ok(())
    }

    pub(crate) fn lane(&mut self) -> Result<BatchLane> {
        let mut handle = std::ptr::null_mut();
        let mut error = [0; 512];
        let status = unsafe {
            cugeo_raster_nvjpeg2k_lane_open_impl(
                self.handle as *mut c_void,
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(batch_prepare_native_error(status, &error));
        }
        crate::cuda::require_submission_postcondition_or_abort(!handle.is_null());
        Ok(BatchLane {
            creator_pid: std::process::id(),
            handle: handle as usize,
            context: self.context,
        })
    }

    pub(crate) fn memory(&self) -> Result<BatchMemory> {
        let mut memory = NativeMemory::default();
        let status = unsafe {
            cugeo_raster_nvjpeg2k_decoder_memory_impl(self.handle as *mut c_void, &mut memory)
        };
        if status != 0 {
            return Err(native_error(status, "snapshot batch scratch", &[]));
        }
        Ok(BatchMemory {
            device_peak: memory.device_peak_bytes,
            pinned_peak: memory.pinned_peak_bytes,
            pinned_current: memory.pinned_current_bytes,
            device_allocations: memory.device_allocation_calls,
            pinned_allocations: memory.pinned_allocation_calls,
        })
    }
}

impl BatchLane {
    pub(crate) fn bind(&self, decoder: &BatchDecoder) -> Result<()> {
        if self.creator_pid != std::process::id() || decoder.creator_pid != std::process::id() {
            return Err(Error::InvalidArgument(
                "JPEG2000 binding belongs to another process".into(),
            ));
        }
        crate::cuda::require_context(self.context)?;
        let status = unsafe {
            cugeo_raster_nvjpeg2k_lane_bind_impl(
                self.handle as *mut c_void,
                decoder.handle as *mut c_void,
            )
        };
        if status != 0 {
            return Err(batch_prepare_native_error(status, &[]));
        }
        Ok(())
    }

    pub(crate) fn stream(&self) -> Result<usize> {
        let mut stream = 0;
        let status = unsafe {
            cugeo_raster_nvjpeg2k_lane_stream_impl(self.handle as *mut c_void, &mut stream)
        };
        if status != 0 {
            return Err(batch_native_error(status, &[]));
        }
        Ok(stream)
    }
    pub(crate) fn try_acquire(lanes: &[Arc<Self>]) -> Result<bool> {
        let handles: Vec<_> = lanes
            .iter()
            .map(|lane| lane.handle as *mut c_void)
            .collect();
        let mut acquired = 0;
        let status = unsafe {
            cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(
                handles.as_ptr(),
                handles.len(),
                &mut acquired,
            )
        };
        if status != 0 {
            return Err(batch_native_error(status, &[]));
        }
        Ok(acquired != 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn decode(
        &self,
        tile: Option<u32>,
        window: crate::Window,
        destination: usize,
        extent: usize,
        row_stride: usize,
        invoked: &mut c_int,
    ) -> Result<()> {
        let mut error = [0; 512];
        let status = unsafe {
            cugeo_raster_nvjpeg2k_lane_decode_impl(
                self.handle as *mut c_void,
                tile.unwrap_or(u32::MAX),
                window.x(),
                window.y(),
                window.width(),
                window.height(),
                destination as *mut c_void,
                extent,
                row_stride,
                error.as_mut_ptr(),
                error.len(),
                invoked,
            )
        };
        if status != 0 {
            return Err(batch_native_error(status, &error));
        }
        Ok(())
    }
    pub(crate) fn follow(&self, before: &Self) -> Result<()> {
        crate::cuda::check(
            unsafe {
                cugeo_raster_nvjpeg2k_lane_follow_impl(
                    self.handle as *mut c_void,
                    before.handle as *mut c_void,
                )
            },
            "order batch decoder banks",
        )
    }
    pub(crate) fn join(&self, stream: usize) -> Result<()> {
        crate::cuda::check(
            unsafe {
                cugeo_raster_nvjpeg2k_lane_join_stream_impl(self.handle as *mut c_void, stream)
            },
            "join batch decoder lane",
        )
    }
    pub(crate) fn retire(&self) -> Result<()> {
        let status = unsafe { cugeo_raster_nvjpeg2k_lane_retire_impl(self.handle as *mut c_void) };
        if status != 0 {
            return Err(batch_native_error(status, &[]));
        }
        Ok(())
    }
    pub(crate) fn release(&self) -> Result<()> {
        let status = unsafe { cugeo_raster_nvjpeg2k_lane_release_impl(self.handle as *mut c_void) };
        if status != 0 {
            return Err(native_error(status, "release batch decoder slot", &[]));
        }
        Ok(())
    }
    pub(crate) fn wait(&self) -> Result<()> {
        let status = unsafe { cugeo_raster_nvjpeg2k_lane_wait_impl(self.handle as *mut c_void) };
        if status != 0 {
            return Err(native_error(status, "drain batch decoder lane", &[]));
        }
        Ok(())
    }
}

impl Drop for BatchLane {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        if crate::cuda::with_context(self.context, || {
            let status =
                unsafe { cugeo_raster_nvjpeg2k_lane_close_impl(self.handle as *mut c_void) };
            if status != 0 {
                return Err(native_error(status, "close batch decoder lane", &[]));
            }
            Ok(())
        })
        .is_err()
        {
            std::process::abort();
        }
    }
}
impl Drop for BatchDecoder {
    fn drop(&mut self) {
        crate::process_affinity::abort_if_inherited(self.creator_pid);
        if crate::cuda::with_context(self.context, || {
            let status =
                unsafe { cugeo_raster_nvjpeg2k_decoder_close_impl(self.handle as *mut c_void) };
            if status != 0 {
                return Err(native_error(status, "close batch decoder", &[]));
            }
            Ok(())
        })
        .is_err()
        {
            std::process::abort();
        }
    }
}
