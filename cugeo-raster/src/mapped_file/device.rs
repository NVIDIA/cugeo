// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::queue;
use super::{
    Arc, DeviceGeometry, DeviceMap, Error, FileController, FileWarp, FileWarpError,
    FileWarpReceipt, FileWarpWave, NativeWindow, PreparedGeometry, RasterExtent, Result,
    WorkingMemory,
};
use crate::cuda::{self, CudaEvent, StreamBinding};
use crate::decode_sampling::{
    DecodeSamplingExecution, DecodeSamplingIo, DecodeSamplingPrepared, DecodeSamplingScratch,
    DecodeStage,
};
use crate::memory::{RasterViewMut, Residency};
use crate::memory_resource::GrowingPool;
use crate::MemoryResource;
use std::ffi::{c_int, c_void};
use std::ptr;

extern "C" {
    fn cudaMemsetAsync(
        destination: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn cugeo_raster_cuda_scatter_status_impl(
        tile: *const u8,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        output_width: usize,
        status: *mut u8,
        stream: usize,
    ) -> c_int;
    fn cugeo_raster_cuda_pack_status_impl(
        status: *const u8,
        bits: *mut u8,
        x: usize,
        y: usize,
        width: usize,
        height: usize,
        output_width: usize,
        stream: usize,
    ) -> c_int;
}

struct Allocation {
    resource: Option<MemoryResource>,
    pointer: *mut c_void,
    bytes: usize,
    stream: usize,
}

impl Allocation {
    unsafe fn new(resource: &MemoryResource, bytes: usize, stream: usize) -> Result<Self> {
        Ok(Self {
            resource: Some(resource.clone()),
            pointer: resource.allocate(bytes, 256, stream)?,
            bytes,
            stream,
        })
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(resource) = &self.resource {
            if unsafe { resource.free(self.pointer, self.bytes, 256, self.stream) }.is_err() {
                std::process::abort();
            }
        }
    }
}

enum Storage {
    Pool(GrowingPool),
    Borrowed {
        arena: super::DeviceArena,
        context: usize,
        active: [usize; 4],
    },
}
impl Storage {
    fn resource(&self) -> Result<Option<&MemoryResource>> {
        match self {
            Self::Pool(pool) => Ok(Some(pool.resource()?)),
            _ => Ok(None),
        }
    }
    fn control_bytes(&self) -> Result<usize> {
        match self {
            Self::Pool(pool) => pool.control_bytes(),
            _ => Ok(0),
        }
    }
    fn set_budget(&mut self, budget: usize) -> Result<bool> {
        match self {
            Self::Pool(pool) => pool.set_budget(budget),
            _ => Ok(false),
        }
    }
    fn grow_tracking(&mut self) -> Result<bool> {
        match self {
            Self::Pool(pool) => pool.grow_tracking(),
            _ => Ok(false),
        }
    }
    fn current_bytes(&self) -> Result<usize> {
        match self {
            Self::Pool(pool) => Ok(pool.info()?.current_bytes as usize),
            Self::Borrowed { active, .. } => Ok(active.iter().sum()),
        }
    }
    fn peak_bytes(&self) -> Result<usize> {
        match self {
            Self::Pool(pool) => Ok(pool.info()?.peak_bytes as usize),
            _ => self.current_bytes(),
        }
    }
    fn allocation_totals(&self) -> Result<(usize, usize)> {
        match self {
            Self::Pool(pool) => pool.allocation_totals(),
            _ => Ok((0, 0)),
        }
    }
    fn reset(&mut self) {
        if let Self::Borrowed { active, .. } = self {
            *active = [0; 4];
        }
    }
    fn admit_borrowed(&self, geometry: usize, status: usize, validity: usize) -> Result<()> {
        if let Self::Borrowed { arena, .. } = self {
            for (buffer, bytes, name) in [
                (arena.geometry, geometry, "file geometry scratch"),
                (arena.status, status, "file tile status"),
                (arena.validity, validity, "file tile validity"),
            ] {
                if bytes != 0 {
                    cuda::validate_required_buffer(
                        buffer.pointer.cast::<u8>(),
                        buffer.bytes,
                        bytes,
                        1,
                        name,
                    )?;
                }
            }
        }
        Ok(())
    }
    unsafe fn allocate(&mut self, role: usize, bytes: usize, stream: usize) -> Result<Allocation> {
        match self {
            Self::Pool(pool) => Allocation::new(pool.resource()?, bytes, stream),
            Self::Borrowed {
                arena,
                context,
                active,
            } => {
                let buffer = match role {
                    0 => arena.geometry,
                    1 => super::DeviceBuffer {
                        pointer: ptr::null_mut(),
                        bytes: 0,
                    },
                    2 => arena.status,
                    3 => arena.image,
                    _ => {
                        return Err(Error::Unsupported(
                            "missing capability: codec scratch in borrowed file arena".into(),
                        ))
                    }
                };
                if bytes > buffer.bytes {
                    return Err(Error::Buffer(
                        "minimum file wave exceeds caller device arena".into(),
                    ));
                }
                if bytes != 0 {
                    cuda::require_device_span(*context, buffer.pointer as usize, bytes)?;
                }
                active[role] = bytes;
                Ok(Allocation {
                    resource: None,
                    pointer: if bytes == 0 {
                        ptr::null_mut()
                    } else {
                        buffer.pointer
                    },
                    bytes,
                    stream,
                })
            }
        }
    }
    fn image_scratch(
        &self,
        window: Option<crate::window::PixelWindow>,
        plan: &crate::AffinePlan,
        native: bool,
    ) -> Result<DecodeSamplingScratch> {
        let Some(window) = window else {
            return Ok(DecodeSamplingScratch {
                width: 0,
                height: 0,
                bands: plan.bands,
                dtype: plan.dtype,
                row_stride_bytes: 0,
                pixel_stride_bytes: 0,
                band_stride_bytes: 0,
                required_bytes: 0,
            });
        };
        let element = plan.dtype.size();
        let pixel = plan.bands.checked_mul(element).ok_or_else(|| {
            Error::ResourceLimit("file image pixel stride overflows size_t".into())
        })?;
        let row = window
            .width
            .checked_mul(pixel)
            .ok_or_else(|| Error::ResourceLimit("file image row stride overflows size_t".into()))?;
        let [row_stride, pixel_stride, band_stride] = match self {
            Self::Borrowed { arena, .. } => arena.image_strides.unwrap_or([row, pixel, element]),
            Self::Pool(_) => [row, pixel, element],
        };
        let layout = crate::memory::Layout::classify(
            window.width,
            window.height,
            plan.bands,
            row_stride,
            pixel_stride,
            band_stride,
            plan.dtype,
        )?;
        if !matches!(
            layout,
            crate::memory::Layout::TightlyPackedBip
                | crate::memory::Layout::PitchedBip
                | crate::memory::Layout::SingleBandPacked
        ) {
            return Err(Error::Unsupported(format!(
                "prepared CUDA image ROI requires BIP or packed single-band destination strides; classified {layout} and no layout conversion or fallback was attempted"
            )));
        }
        if native
            && (row_stride != row
                || pixel_stride != pixel
                || (plan.bands > 1 && band_stride != element))
        {
            return Err(Error::Unsupported(
                "native staged CUDA image decode requires tightly packed single-band arena rows"
                    .into(),
            ));
        }
        let required_bytes = crate::memory::required_extent_bytes(
            window.width,
            window.height,
            plan.bands,
            row_stride,
            pixel_stride,
            band_stride,
            plan.dtype,
        )?;
        if let Self::Borrowed { arena, .. } = self {
            cuda::validate_required_buffer(
                arena.image.pointer.cast::<u8>(),
                arena.image.bytes,
                required_bytes,
                1,
                "file image ROI",
            )?;
        }
        Ok(DecodeSamplingScratch {
            width: window.width,
            height: window.height,
            bands: plan.bands,
            dtype: plan.dtype,
            row_stride_bytes: row_stride,
            pixel_stride_bytes: pixel_stride,
            band_stride_bytes: band_stride,
            required_bytes,
        })
    }
}

pub(crate) enum StatusOutput<'a> {
    Device {
        status: *mut u8,
        status_bytes: usize,
        validity: *mut u8,
        validity_bytes: usize,
    },
    Host {
        status: &'a mut [crate::PixelStatus],
        validity: Option<&'a mut [u8]>,
    },
}

struct NativeStage {
    native: Option<NativeWindow>,
    foreign: Option<Box<dyn super::ImageDecode>>,
    bytes: usize,
}
impl DecodeStage for NativeStage {
    type Receipt = usize;
    fn receipt(&self) -> usize {
        self.bytes
    }
    fn query(&mut self) -> Result<bool> {
        match &mut self.foreign {
            Some(decode) => decode.query(),
            None => Ok(true),
        }
    }
    fn close(&mut self) -> Result<()> {
        if let Some(decode) = &mut self.foreign {
            decode.close()?;
        }
        Ok(())
    }
}

// Inline mapped execution avoids another per-wave owner allocation.
#[allow(clippy::large_enum_variant)]
enum Sampling {
    Mapped(DecodeSamplingExecution<'static, NativeStage>),
    Adapted(Box<dyn super::FileSample>),
}
impl Sampling {
    fn query(&mut self) -> Result<bool> {
        match self {
            Self::Mapped(sample) => sample.query(),
            Self::Adapted(sample) => sample.query(),
        }
    }
    fn close(&mut self) -> Result<()> {
        match self {
            Self::Mapped(sample) => sample.close(),
            Self::Adapted(sample) => sample.close(),
        }
    }
    fn compute(&self) -> crate::ComputeReceipt {
        match self {
            Self::Mapped(sample) => sample.compute.clone(),
            Self::Adapted(sample) => sample.compute(),
        }
    }
}

struct Wave {
    event: CudaEvent,
    sample: Option<Sampling>,
    decode: Option<NativeStage>,
    geometry: Option<Box<dyn DeviceMap>>,
    prepared: Option<Box<dyn PreparedGeometry>>,
    decoded: Option<NativeWindow>,
    allocations: [Option<Allocation>; Wave::ALLOCATION_ROLES],
    binding: Arc<StreamBinding>,
    _resource: Option<MemoryResource>,
    recycled: super::host_storage::AlignedBytes,
    recycle_native: bool,
    host_status: Box<[u8]>,
    host_validity: Box<[u8]>,
    closed: bool,
}

impl Wave {
    const ALLOCATION_ROLES: usize = 5;

    fn close(&mut self) -> Result<usize> {
        if self.closed {
            return Ok(0);
        }
        let context = cuda::activate_context(self.binding.context)?;
        cuda::check(
            unsafe { cuda::synchronize(self.binding.raw() as *mut c_void) },
            "drain file wave",
        )?;
        self.event
            .close_current("wait file wave", "close file wave event")?;
        let mut waits = 3;
        if let Some(sample) = &mut self.sample {
            sample.close()?;
            waits += 2;
        }
        if let Some(decode) = &mut self.decode {
            decode.close()?;
        }
        if let Some(geometry) = &mut self.geometry {
            waits += geometry.close()?;
        }
        self.sample.take();
        if let Some(decode) = self.decode.take() {
            if let Some(native) = decode.native {
                if self.recycle_native {
                    self.recycled = native.into_storage();
                }
            }
        }
        self.geometry.take();
        self.prepared.take();
        self.decoded.take();
        for allocation in &mut self.allocations {
            allocation.take();
        }
        cuda::check(
            unsafe { cuda::synchronize(self.binding.raw() as *mut c_void) },
            "retire file wave allocations",
        )?;
        waits += 1;
        self.closed = true;
        context.restore()?;
        Ok(waits)
    }
}
impl Drop for Wave {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

/// Native file completion retaining the final geometry, native decode staging,
/// sampler, private resource and stream bridge. Query/wait require its context;
/// close/drop activate and restore it. Caller device views outlive close.
pub struct FileWarpCudaExecution<'a> {
    tail: Option<Wave>,
    context: usize,
    receipt: FileWarpReceipt,
    started: std::time::Instant,
    _source: super::FileSource,
    _views: std::marker::PhantomData<&'a mut [u8]>,
}

impl FileWarpCudaExecution<'_> {
    pub(crate) fn set_grid_creation(&mut self, info: Option<crate::io::HostMemoryInfo>) {
        self.receipt.grid_creation = info;
    }

    pub fn receipt(&self) -> &FileWarpReceipt {
        &self.receipt
    }
    pub fn query(&mut self) -> Result<bool> {
        cuda::require_context(self.context)?;
        let Some(tail) = &mut self.tail else {
            return Ok(true);
        };
        if tail.closed {
            self.receipt.complete = true;
            self.receipt.completed_pixels = self.receipt.submitted_pixels;
            return Ok(true);
        }
        if !tail.event.query("query file warp")? {
            return Ok(false);
        }
        if let Some(sample) = &mut tail.sample {
            if !sample.query()? {
                return Ok(false);
            }
        }
        if let Some(decode) = &mut tail.decode {
            if !decode.query()? {
                return Ok(false);
            }
        }
        self.receipt.complete = true;
        self.receipt.completed_pixels = self.receipt.submitted_pixels;
        Ok(true)
    }
    pub fn wait(&mut self) -> Result<()> {
        cuda::require_context(self.context)?;
        self.close()
    }
    pub fn close(&mut self) -> Result<()> {
        if let Some(tail) = &mut self.tail {
            self.receipt.host_wait_count += tail.close()?;
        }
        self.receipt.complete = true;
        self.receipt.completed_pixels = self.receipt.submitted_pixels;
        if let Some(compute) = &mut self.receipt.compute {
            compute.total_time_ns = crate::diagnostics::elapsed_ns(self.started);
        }
        Ok(())
    }
}

impl FileWarp {
    /// Map, read and sample complete bounded waves on the caller stream.
    /// Native TIFF host decode and H2D staging are explicit receipt categories.
    /// Source pixels and terrain need only the status-qualified windows.
    ///
    /// # Safety
    /// Device output, status and optional LSB validity storage are disjoint,
    /// ready on stream and retained in the current context through close.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_cuda<'a>(
        &self,
        destination: RasterViewMut<'a>,
        status: *mut u8,
        status_bytes: usize,
        validity: *mut u8,
        validity_bytes: usize,
        retained_output_bytes: Option<usize>,
        stream: usize,
    ) -> std::result::Result<FileWarpCudaExecution<'a>, FileWarpError> {
        self.controller.enqueue_cuda(
            self.geometry.as_ref(),
            destination,
            status,
            status_bytes,
            validity,
            validity_bytes,
            retained_output_bytes,
            stream,
        )
    }
}

impl FileController {
    fn control_payload_bytes(&self) -> Result<usize> {
        crate::io::host_memory::add(
            self.retained_host_bytes()?,
            std::mem::size_of::<FileWarpCudaExecution<'static>>()
                + std::mem::size_of::<Wave>()
                + std::mem::size_of::<DecodeSamplingPrepared>()
                + std::mem::size_of::<crate::AffinePlan>()
                + std::mem::size_of::<crate::cuda::OneInFlight>()
                + std::mem::size_of::<StreamBinding>(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn enqueue_cuda<'a, G: DeviceGeometry>(
        &self,
        geometry: &G,
        output: RasterViewMut<'a>,
        status: *mut u8,
        status_bytes: usize,
        validity: *mut u8,
        validity_bytes: usize,
        retained_output_bytes: Option<usize>,
        stream: usize,
    ) -> std::result::Result<FileWarpCudaExecution<'a>, FileWarpError> {
        self.enqueue_cuda_with_status(
            geometry,
            output,
            StatusOutput::Device {
                status,
                status_bytes,
                validity,
                validity_bytes,
            },
            retained_output_bytes,
            stream,
        )
    }

    pub(crate) unsafe fn enqueue_cuda_with_status<'a, G: DeviceGeometry>(
        &self,
        geometry: &G,
        mut output: RasterViewMut<'a>,
        mut sink: StatusOutput<'a>,
        retained_output_bytes: Option<usize>,
        stream: usize,
    ) -> std::result::Result<FileWarpCudaExecution<'a>, FileWarpError> {
        let mut receipt =
            FileWarpReceipt::new(self.options.trace, retained_output_bytes, &self.source);
        receipt.retained_auxiliary_bytes = self.options.retained_auxiliary_bytes;
        let started = std::time::Instant::now();
        receipt.foreign_host_bytes = None;
        receipt.foreign_device_bytes = None;
        receipt.foreign_pinned_bytes = None;
        (
            receipt.retained_coordinate_bytes,
            receipt.external_coordinate_span_bytes,
        ) = geometry.coordinate_storage();
        let result = (|| {
            let creation = self.creation_memory()?;
            receipt.known_peak_bytes = receipt.known_peak_bytes.max(creation.known_peak_bytes);
            receipt.controller_creation = Some(creation);
            receipt.geometry_creation = geometry.creation_memory()?;
            if let Some(facts) = receipt.geometry_creation {
                receipt.known_peak_bytes = receipt.known_peak_bytes.max(facts.known_peak_bytes);
            }
            receipt.source_metadata = self.source.memory()?;
            if let Some(info) = receipt.source_metadata {
                receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
            }
            let context = cuda::current_context()?;
            let tail = self.drive_cuda(geometry, &mut output, &mut sink, stream, &mut receipt)?;
            Ok((context, tail))
        })();
        match result {
            Ok((context, tail)) => Ok(FileWarpCudaExecution {
                tail,
                context,
                receipt,
                started,
                _source: self.source.clone(),
                _views: std::marker::PhantomData,
            }),
            Err(error) => Err(FileWarpError {
                error,
                receipt: Box::new(receipt),
            }),
        }
    }

    unsafe fn drive_cuda<G: DeviceGeometry>(
        &self,
        geometry: &G,
        output: &mut RasterViewMut<'_>,
        sink: &mut StatusOutput<'_>,
        stream: usize,
        receipt: &mut FileWarpReceipt,
    ) -> Result<Option<Wave>> {
        let context = cuda::current_context()?;
        let started = std::time::Instant::now();
        cuda::require_stream(context, stream)?;
        let plan = geometry.sampler();
        let native_image =
            !matches!(self.source, super::FileSource::Jpeg2000(_)) && geometry.native_image();
        if output.residency() != Residency::CudaDevice
            || output.shape() != [plan.destination_height, plan.destination_width, plan.bands]
            || output.dtype() != plan.dtype
        {
            return Err(Error::InvalidArgument(
                "file device output differs from geometry/schema".into(),
            ));
        }
        let pixels = output.width() * output.height();
        receipt.requested_pixels = pixels;
        let (status, status_bytes, validity, validity_bytes) = match sink {
            StatusOutput::Device {
                status,
                status_bytes,
                validity,
                validity_bytes,
            } => (*status, *status_bytes, *validity, *validity_bytes),
            StatusOutput::Host { status, validity } => {
                if status.len() < pixels
                    || validity
                        .as_ref()
                        .is_some_and(|v| v.len() < pixels.div_ceil(8))
                {
                    return Err(Error::Buffer(
                        "file host ancillary buffers are too small".into(),
                    ));
                }
                (ptr::null_mut(), 0, ptr::null_mut(), 0)
            }
        };
        if matches!(sink, StatusOutput::Device { .. }) {
            cuda::validate_required_buffer(status, status_bytes, pixels, 1, "file status")?;
            cuda::validate_optional_buffer(
                validity,
                validity_bytes,
                pixels.div_ceil(8),
                "file validity",
            )?;
        }
        for (pointer, bytes) in [
            (output.as_mut_ptr(), output.extent_bytes()),
            (status, status_bytes),
            (validity, validity_bytes),
        ] {
            if !pointer.is_null() {
                cuda::require_device_span(context, pointer as usize, bytes)?;
            }
        }
        let addressed = output
            .extent_bytes()
            .checked_add(status_bytes)
            .and_then(|n| n.checked_add(validity_bytes))
            .ok_or_else(|| Error::ResourceLimit("file external output bytes overflow".into()))?;
        if receipt.retained_output_bytes.is_some_and(|n| n < addressed) {
            return Err(Error::Buffer(
                "file retained output is below declared spans".into(),
            ));
        }
        let output_bytes = receipt
            .retained_output_bytes
            .unwrap_or(addressed)
            .checked_add(receipt.retained_auxiliary_bytes)
            .and_then(|n| {
                n.checked_add(
                    receipt
                        .source_metadata
                        .map_or(0, |info| info.retained_bytes),
                )
            })
            .ok_or_else(|| Error::ResourceLimit("file retained control bytes overflow".into()))?;
        let controller_bytes = self.control_payload_bytes()?;
        let fixed = if geometry.active_output_budget() {
            controller_bytes
                .checked_add(self.retained_source_bytes()?)
                .and_then(|n| n.checked_add(geometry.preparation_device_bytes()))
        } else {
            output_bytes
                .checked_add(geometry.preparation_device_bytes())
                .and_then(|n| n.checked_add(controller_bytes))
        }
        .ok_or_else(|| Error::ResourceLimit("file CUDA fixed bytes overflow".into()))?;
        let diagnostic = geometry.diagnostic_memory()?;
        if let Some(info) = diagnostic {
            receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
        }
        let initial =
            crate::io::host_memory::add(fixed, diagnostic.map_or(0, |m| m.retained_bytes))?;
        let mut waves = queue::Waves::new(
            RasterExtent::new(output.width(), output.height())?,
            self.options,
            crate::io::host_memory::add(initial, geometry.retained_host_bytes())?,
        )?;
        let fixed = crate::io::host_memory::add(fixed, waves.bytes())?;
        receipt.known_peak_bytes = receipt.known_peak_bytes.max(crate::io::host_memory::add(
            crate::io::host_memory::add(fixed, diagnostic.map_or(0, |m| m.retained_bytes))?,
            geometry.retained_host_bytes(),
        )?);
        let capacity = self
            .options
            .memory_budget_bytes
            .checked_sub(fixed)
            .filter(|n| *n != 0)
            .ok_or_else(|| Error::ResourceLimit("file output/controller exceed capacity".into()))?;
        let device = cuda::device_allocation_facts(context, output.as_mut_ptr() as usize)?.device;
        let binding = Arc::new(StreamBinding::new(context, stream)?);
        let submission = binding.submission()?;
        let stream = binding.raw();
        let mut pool = if let Some(arena) = geometry.device_arena() {
            Storage::Borrowed {
                arena,
                context,
                active: [0; 4],
            }
        } else {
            let initial_capacity = capacity
                .checked_sub(diagnostic.map_or(0, |m| m.retained_bytes))
                .and_then(|n| n.checked_sub(geometry.retained_host_bytes()))
                .ok_or_else(|| {
                    Error::ResourceLimit("retained geometry exceeds file capacity".into())
                })?;
            Storage::Pool(GrowingPool::new(
                context,
                device,
                stream,
                initial_capacity,
                Wave::ALLOCATION_ROLES,
            )?)
        };
        let initial_peak = crate::io::host_memory::add(
            crate::io::host_memory::add(fixed, diagnostic.map_or(0, |m| m.retained_bytes))?,
            geometry.retained_host_bytes(),
        )?
        .checked_add(pool.control_bytes()?)
        .filter(|n| *n <= self.options.memory_budget_bytes)
        .ok_or_else(|| Error::ResourceLimit("file resource controls exceed capacity".into()))?;
        receipt.known_peak_bytes = receipt.known_peak_bytes.max(initial_peak);
        let mut last: Option<Wave> = None;
        #[cfg(feature = "nvjpeg2k")]
        let mut jpeg_decoder: Option<Arc<super::jpeg2000_file::Decoder>> = None;
        let mut memory = WorkingMemory::default();
        while let Some(tile) = waves.next() {
            if let Some(mut previous) = last.take() {
                receipt.host_wait_count += previous.close()?;
                receipt.completed_pixels = receipt.submitted_pixels;
            }
            if geometry.cancelled() {
                receipt.cancelled = true;
                break;
            }
            pool.reset();
            let diagnostic_before = geometry
                .diagnostic_memory()?
                .map_or(0, |m| m.retained_bytes);
            let tile_output_bytes = if geometry.active_output_budget() {
                crate::memory::required_extent_bytes(
                    tile.width,
                    tile.height,
                    output.bands(),
                    output.row_stride_bytes(),
                    output.pixel_stride_bytes(),
                    output.band_stride_bytes(),
                    output.dtype(),
                )?
            } else {
                0
            };
            let preparation_host = geometry.preparation_host_bytes(tile);
            #[cfg(feature = "nvjpeg2k")]
            let codec_retained = jpeg_decoder
                .as_ref()
                .map_or(Ok(0), |decoder| decoder.retained_bytes())?;
            #[cfg(not(feature = "nvjpeg2k"))]
            let codec_retained = 0;
            let fixed = fixed
                .checked_add(diagnostic_before)
                .and_then(|n| n.checked_add(codec_retained))
                .and_then(|n| n.checked_add(tile_output_bytes))
                .ok_or_else(|| {
                    Error::ResourceLimit("active device file output overflows".into())
                })?;
            let (allocations, bytes) = receipt.reserve_trace(
                self.options.memory_budget_bytes,
                crate::io::host_memory::add(
                    crate::io::host_memory::add(fixed, pool.control_bytes()?)?,
                    geometry.retained_host_bytes(),
                )?,
            )?;
            memory.record(0, allocations, bytes)?;
            let mut sampling_started = false;
            let mut mapped_window = None;
            let mut before_image = 0;
            let mut required = 0;
            let mut wave = Wave {
                event: CudaEvent::create(context, "create file wave event")?,
                sample: None,
                decode: None,
                geometry: None,
                prepared: None,
                decoded: None,
                allocations: std::array::from_fn(|_| None),
                binding: binding.clone(),
                _resource: None,
                recycled: super::host_storage::AlignedBytes::default(),
                recycle_native: geometry.packed_native(),
                host_status: Box::default(),
                host_validity: Box::default(),
                closed: false,
            };
            let attempt = (|| {
                let preparation_host = preparation_host?;
                let fixed = fixed.checked_add(preparation_host).ok_or_else(|| {
                    Error::ResourceLimit("file preparation host storage overflows".into())
                })?;
                let count = tile.width * tile.height;
                let host_validity = if matches!(
                    sink,
                    StatusOutput::Host {
                        validity: Some(_),
                        ..
                    }
                ) {
                    count.div_ceil(8)
                } else {
                    0
                };
                let mut retained = crate::io::host_memory::add(
                    crate::io::host_memory::add(fixed, receipt.trace_bytes())?,
                    pool.control_bytes()?,
                )?;
                // Tile breakdowns already contain the active output and coordinate workspace.
                let mut wave_controls = retained
                    .checked_sub(tile_output_bytes)
                    .and_then(|n| n.checked_sub(geometry.preparation_device_bytes()))
                    .ok_or_else(|| Error::Internal("file wave controls underflow".into()))?;
                let mut available = self
                    .options
                    .memory_budget_bytes
                    .checked_sub(retained)
                    .ok_or_else(|| {
                        Error::ResourceLimit("file coordinate preparation exceeds cap".into())
                    })?;
                let reduction_bytes = geometry.device_reduction_bytes(tile)?;
                let scratch_budget = available
                    .checked_sub(count)
                    .and_then(|n| n.checked_sub(host_validity))
                    .and_then(|n| n.checked_sub(reduction_bytes))
                    .ok_or_else(|| Error::ResourceLimit("file summaries exceed capacity".into()))?;
                let geometry_bytes = geometry.device_scratch_bytes(tile, scratch_budget)?;
                let retained_host = if geometry.active_output_budget() {
                    0
                } else {
                    geometry.retained_host_bytes()
                };
                if pool.set_budget(
                    capacity
                        .checked_sub(diagnostic_before)
                        .and_then(|n| n.checked_sub(receipt.trace_bytes()))
                        .and_then(|n| n.checked_sub(preparation_host))
                        .and_then(|n| n.checked_sub(retained_host))
                        .and_then(|n| n.checked_sub(codec_retained))
                        .ok_or_else(|| {
                            Error::ResourceLimit(
                                "retained geometry host storage exceeds capacity".into(),
                            )
                        })?,
                )? {
                    receipt.host_wait_count += 1;
                }
                wave._resource = pool.resource()?.cloned();
                pool.admit_borrowed(geometry_bytes, count, host_validity)?;
                wave.prepared = Some(geometry.prepare_device(
                    context,
                    count,
                    pool.resource()?,
                    stream,
                    available.checked_sub(retained_host).ok_or_else(|| {
                        Error::ResourceLimit(
                            "file retained geometry exceeds preparation capacity".into(),
                        )
                    })?,
                )?);
                let (preparation_h2d, preparation_waits) =
                    wave.prepared.as_ref().unwrap().preparation_counters()?;
                receipt.host_to_device_bytes += preparation_h2d;
                receipt.host_wait_count += preparation_waits;
                geometry_bytes
                    .checked_add(reduction_bytes)
                    .and_then(|n| n.checked_add(count))
                    .filter(|n| *n <= available)
                    .ok_or_else(|| {
                        Error::ResourceLimit("file map/summaries exceed capacity".into())
                    })?;
                wave.allocations[0] = Some(pool.allocate(0, geometry_bytes, stream)?);
                let map_scratch = wave.allocations[0].as_ref().unwrap().pointer;
                wave.allocations[2] = Some(pool.allocate(2, count, stream)?);
                let mut geometry_work = super::GeometryWork::default();
                let geometry_result = wave.prepared.as_ref().unwrap().enqueue(
                    super::DeviceGeometryIo {
                        tile,
                        scratch: map_scratch,
                        scratch_bytes: geometry_bytes,
                        status: wave.allocations[2].as_ref().unwrap().pointer.cast(),
                        status_bytes: count,
                        stream,
                        budget: available,
                    },
                    &mut geometry_work,
                );
                let geometry_result = match geometry_result {
                    Ok(mut map) => {
                        let result = map.geometry_result(&mut geometry_work);
                        wave.geometry = Some(map);
                        result
                    }
                    Err(error) => Err(error),
                };
                memory.record(
                    0,
                    geometry_work.host_memory.allocations,
                    geometry_work.host_memory.allocated_bytes,
                )?;
                memory.record(
                    0,
                    geometry_work.device_memory.allocations,
                    geometry_work.device_memory.allocated_bytes,
                )?;
                receipt.host_to_device_bytes += geometry_work.host_to_device_bytes;
                receipt.device_to_host_bytes += geometry_work.device_to_host_bytes;
                receipt.host_wait_count += geometry_work.waits;
                if geometry.active_output_budget() {
                    let phase_peak = crate::io::host_memory::add(
                        retained,
                        crate::io::host_memory::add(
                            pool.current_bytes()?,
                            geometry_work.host_memory.peak,
                        )?,
                    )?;
                    receipt.known_peak_bytes = receipt.known_peak_bytes.max(phase_peak);
                }
                let diagnostic_after = geometry.diagnostic_memory()?;
                if let Some(info) = diagnostic_after {
                    receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
                }
                geometry_result?;
                let diagnostic_after = diagnostic_after.map_or(0, |m| m.retained_bytes);
                retained = retained
                    .checked_sub(diagnostic_before)
                    .and_then(|n| n.checked_add(diagnostic_after))
                    .ok_or_else(|| {
                        Error::ResourceLimit("file CUDA diagnostic extent overflows".into())
                    })?;
                wave_controls = wave_controls
                    .checked_sub(diagnostic_before)
                    .and_then(|n| n.checked_add(diagnostic_after))
                    .ok_or_else(|| {
                        Error::ResourceLimit("file CUDA diagnostic controls overflow".into())
                    })?;
                available = self
                    .options
                    .memory_budget_bytes
                    .checked_sub(retained)
                    .ok_or_else(|| {
                        Error::ResourceLimit("file CUDA diagnostic storage exceeds capacity".into())
                    })?;
                if geometry_work.device_memory.peak > geometry.preparation_device_bytes() {
                    return Err(Error::Internal(
                        "owned geometry device storage exceeds its reservation".into(),
                    ));
                }
                if reduction_bytes != 0 {
                    wave.allocations[1] = Some(pool.allocate(1, reduction_bytes, stream)?);
                }
                let map = wave.geometry.as_ref().unwrap().source_pixel_map()?;
                let window =
                    if let Some(window) = wave.geometry.as_ref().unwrap().source_window()? {
                        window
                    } else {
                        cuda::source_window::reduce(
                            &map,
                            count,
                            RasterExtent::new(plan.source_width, plan.source_height)?,
                            plan.sampling(),
                            wave.allocations[1].as_ref().unwrap().pointer,
                            reduction_bytes,
                            stream,
                        )?
                    };
                receipt.device_to_host_bytes += if reduction_bytes == 0 { 0 } else { 32 };
                receipt.host_wait_count += 1;
                mapped_window = window;
                let device_bytes = pool.current_bytes()?;
                let geometry_retained = geometry
                    .retained_host_bytes()
                    .checked_add(wave.geometry.as_ref().unwrap().retained_host_bytes()?)
                    .ok_or_else(|| {
                        Error::ResourceLimit("file retained geometry storage overflows".into())
                    })?;
                let mut wave_memory =
                    wave.geometry
                        .as_ref()
                        .unwrap()
                        .storage()
                        .map(|geometry_storage| super::DeviceWaveMemory {
                            diagnostics_before: diagnostic_before,
                            geometry: geometry_storage,
                            image_host: 0,
                            image_staging: 0,
                            image_device: 0,
                            scratch: geometry_bytes,
                            status: count,
                            validity: host_validity,
                            output: tile_output_bytes,
                            coordinate: geometry.preparation_device_bytes(),
                        });
                let scratch = pool.image_scratch(window, plan, native_image)?;
                let image_required = scratch.required_bytes;
                let stage_available = if let Some(memory) = &mut wave_memory {
                    before_image =
                        crate::io::host_memory::add(wave_controls, memory.peak_bytes()?)?;
                    memory.image_device = image_required;
                    if native_image {
                        let payload = window
                            .map_or(0, |w| w.width * w.height * plan.bands * plan.dtype.size());
                        memory.image_host =
                            super::host_storage::AlignedBytes::allocation_bytes_for(payload)?;
                        memory.image_staging = window
                            .map(|window| {
                                self.source
                                    .tiff()?
                                    .native_window_temporary_bytes(self.image_index, window)
                            })
                            .transpose()?
                            .unwrap_or(0);
                    }
                    required = crate::io::host_memory::add(wave_controls, memory.peak_bytes()?)?;
                    receipt.known_peak_bytes = receipt.known_peak_bytes.max(before_image);
                    if required > self.options.memory_budget_bytes {
                        return Err(Error::ResourceLimit(
                            "mapped file wave storage exceeds capacity".into(),
                        ));
                    }
                    crate::io::host_memory::add(
                        crate::io::host_memory::add(
                            memory.geometry.host_pixels.max(memory.image_host),
                            memory.geometry.terrain_staging.max(memory.image_staging),
                        )?,
                        self.options.memory_budget_bytes - required,
                    )?
                } else {
                    available
                        .checked_sub(
                            device_bytes
                                + geometry_retained
                                + if matches!(sink, StatusOutput::Host { .. }) {
                                    count + host_validity
                                } else {
                                    0
                                },
                        )
                        .ok_or_else(|| {
                            Error::ResourceLimit("file geometry owner exceeds capacity".into())
                        })?
                };
                wave.decoded = window
                    .filter(|_| native_image)
                    .map(|window| {
                        NativeWindow::read(
                            self.source.tiff()?,
                            self.image_index,
                            window,
                            &self.indexes,
                            stage_available,
                            geometry.packed_native(),
                            geometry.take_native_staging(),
                        )
                    })
                    .transpose()?;
                let bytes =
                    window.map_or(0, |w| w.width * w.height * plan.bands * plan.dtype.size());
                let native_peak = wave.decoded.as_ref().map_or(0, |n| {
                    n.allocation_bytes()
                        + n.working_bytes
                            .max(if wave_memory.is_none() { bytes } else { 0 })
                });
                if native_peak > stage_available {
                    return Err(Error::ResourceLimit(
                        "file decoded/staging peak exceeds capacity".into(),
                    ));
                }
                if let Some(decoded) = &wave.decoded {
                    memory.record(0, decoded.allocation_count, decoded.allocated_bytes)?;
                }
                let native_retained = wave
                    .decoded
                    .as_ref()
                    .map_or(0, NativeWindow::allocation_bytes);
                let host_results = if matches!(sink, StatusOutput::Host { .. }) {
                    count + host_validity
                } else {
                    0
                };
                let device_capacity = capacity
                    .checked_sub(diagnostic_after)
                    .and_then(|n| n.checked_sub(receipt.trace_bytes()))
                    .and_then(|n| n.checked_sub(preparation_host))
                    .and_then(|n| n.checked_sub(geometry_retained))
                    .and_then(|n| n.checked_sub(native_retained))
                    .and_then(|n| n.checked_sub(host_results))
                    .and_then(|n| n.checked_sub(codec_retained))
                    .ok_or_else(|| {
                        Error::ResourceLimit("file retained host storage exceeds capacity".into())
                    })?;
                if matches!(pool, Storage::Pool(_)) {
                    // Maps retain the pool; its remaining request is the image ROI.
                    pool.current_bytes()?
                        .checked_add(pool.control_bytes()?)
                        .and_then(|n| n.checked_add(image_required))
                        .filter(|n| *n <= device_capacity)
                        .ok_or_else(|| {
                            Error::ResourceLimit(
                                "file image allocation exceeds remaining capacity".into(),
                            )
                        })?;
                }
                if bytes != 0 {
                    wave.allocations[3] = Some(pool.allocate(3, image_required, stream)?);
                }
                let pointer = wave.allocations[3]
                    .as_ref()
                    .map_or(ptr::null_mut(), |a| a.pointer);
                let region = cuda::SourceRegion {
                    window: window.map(|w| crate::SourceWindow {
                        x: w.x,
                        y: w.y,
                        width: w.width,
                        height: w.height,
                    }),
                    bounds: [0., 0., plan.source_width as f64, plan.source_height as f64],
                };
                if let Some(memory) = &mut wave_memory {
                    memory.image_host = native_retained;
                }
                let live = if let Some(memory) = &wave_memory {
                    // Row staging is released before retaining the tile record.
                    let mut live_memory = super::DeviceWaveMemory {
                        image_staging: 0,
                        ..*memory
                    };
                    live_memory.geometry.terrain_staging = 0;
                    crate::io::host_memory::add(
                        wave_controls.checked_sub(diagnostic_after).ok_or_else(|| {
                            Error::Internal("diagnostic controls underflow".into())
                        })?,
                        live_memory.peak_bytes()?,
                    )?
                } else {
                    let current = pool.current_bytes()?;
                    retained
                        .checked_sub(diagnostic_after)
                        .and_then(|n| n.checked_add(current))
                        .and_then(|n| n.checked_add(geometry_retained))
                        .and_then(|n| n.checked_add(native_retained))
                        .and_then(|n| n.checked_add(host_results))
                        .ok_or_else(|| {
                            Error::ResourceLimit("file record live storage overflows".into())
                        })?
                };
                let details = FileWarpWave {
                    destination: tile,
                    source: window,
                    decoded_bytes: bytes,
                    decode_working_bytes: native_peak.saturating_sub(bytes),
                    known_peak_bytes: required,
                };
                let prepared = geometry.device_before_sample(&details, wave_memory.as_ref(), live);
                if let Some(info) = geometry.diagnostic_memory()? {
                    receipt.known_peak_bytes = receipt.known_peak_bytes.max(info.known_peak_bytes);
                }
                prepared?;
                let sampling = DecodeSamplingPrepared::new(
                    Arc::new(plan.clone()),
                    scratch,
                    Some(region),
                    context,
                    Some(tile),
                )?;
                let lease = sampling.acquire()?;
                let offset =
                    tile.y * output.row_stride_bytes() + tile.x * output.pixel_stride_bytes();
                let io = DecodeSamplingIo {
                    sampled_scratch: ptr::null_mut(),
                    sampled_scratch_extent: 0,
                    decode_scratch: pointer,
                    decode_scratch_extent: scratch.required_bytes,
                    decode_scratch_row_stride: scratch.row_stride_bytes,
                    decode_scratch_pixel_stride: scratch.pixel_stride_bytes,
                    decode_scratch_band_stride: scratch.band_stride_bytes,
                    destination: output.as_mut_ptr().add(offset).cast(),
                    destination_extent: output.extent_bytes() - offset,
                    destination_row_stride: output.row_stride_bytes(),
                    destination_pixel_stride: output.pixel_stride_bytes(),
                    destination_band_stride: output.band_stride_bytes(),
                    status: wave.allocations[2].as_ref().unwrap().pointer.cast(),
                    status_extent: count,
                    destination_validity: if matches!(
                        sink,
                        StatusOutput::Host {
                            validity: Some(_),
                            ..
                        }
                    ) {
                        geometry
                            .device_arena()
                            .map_or(ptr::null_mut(), |a| a.validity.pointer.cast())
                    } else {
                        ptr::null_mut()
                    },
                    destination_validity_extent: if matches!(
                        sink,
                        StatusOutput::Host {
                            validity: Some(_),
                            ..
                        }
                    ) {
                        geometry.device_arena().map_or(0, |a| a.validity.bytes)
                    } else {
                        0
                    },
                };
                sampling.preflight(io, stream)?;
                if !io.destination_validity.is_null() && count % 8 != 0 {
                    // Tile scratch has no caller-visible high bits to preserve.
                    cuda::check(
                        cudaMemsetAsync(
                            io.destination_validity.add(count / 8).cast(),
                            0,
                            1,
                            stream as *mut c_void,
                        ),
                        "initialize file tile validity tail",
                    )?;
                }
                if let Some(decoded) = &wave.decoded {
                    cuda::cuda_copy_async(
                        pointer,
                        decoded.pointer().cast(),
                        bytes,
                        1,
                        stream,
                        "stage native file ROI",
                    )?;
                    receipt.host_to_device_bytes += bytes;
                }
                let foreign: Option<Box<dyn super::ImageDecode>> = if native_image {
                    None
                } else if let (super::FileSource::Jpeg2000(source), Some(window)) =
                    (&self.source, window)
                {
                    #[cfg(not(feature = "nvjpeg2k"))]
                    {
                        let _ = (source, window);
                        return Err(Error::Unsupported(
                            "missing capability: JPEG2000 file warp requires nvjpeg2k".into(),
                        ));
                    }
                    #[cfg(feature = "nvjpeg2k")]
                    {
                        let identity = self.indexes.len() == source.info.components
                            && self
                                .indexes
                                .iter()
                                .enumerate()
                                .all(|(i, &band)| band as usize == i + 1);
                        let raw_bytes = window
                            .width
                            .checked_mul(window.height)
                            .and_then(|n| n.checked_mul(source.info.components))
                            .and_then(|n| n.checked_mul(plan.dtype.size()))
                            .ok_or_else(|| {
                                Error::ResourceLimit("JPEG2000 file ROI overflows".into())
                            })?;
                        let extra = if identity { 0 } else { raw_bytes };
                        pool.current_bytes()?
                            .checked_add(pool.control_bytes()?)
                            .and_then(|n| n.checked_add(extra))
                            .filter(|n| *n < device_capacity)
                            .ok_or_else(|| {
                                Error::ResourceLimit("JPEG2000 file ROI exceeds capacity".into())
                            })?;
                        if extra != 0 {
                            wave.allocations[4] = Some(pool.allocate(4, extra, stream)?);
                        }
                        if let Some(memory) = &mut wave_memory {
                            memory.image_device =
                                memory.image_device.checked_add(extra).ok_or_else(|| {
                                    Error::ResourceLimit("JPEG2000 image storage overflows".into())
                                })?;
                        }
                        let live = if let Some(memory) = &wave_memory {
                            crate::io::host_memory::add(wave_controls, memory.peak_bytes()?)?
                        } else {
                            crate::io::host_memory::add(
                                retained,
                                crate::io::host_memory::add(
                                    pool.current_bytes()?,
                                    geometry_retained + host_results,
                                )?,
                            )?
                        };
                        let outside = live.checked_sub(codec_retained).ok_or_else(|| {
                            Error::Internal("JPEG2000 retained codec storage underflows".into())
                        })?;
                        if jpeg_decoder.is_none() {
                            jpeg_decoder = Some(super::jpeg2000_file::Decoder::new(
                                source,
                                context,
                                device,
                                self.options.memory_budget_bytes,
                                outside,
                            )?);
                        }
                        let raw = wave.allocations[4].as_ref().map_or(pointer, |a| a.pointer);
                        Some(Box::new(super::jpeg2000_file::Decode::enqueue(
                            jpeg_decoder.as_ref().unwrap().clone(),
                            source,
                            &self.indexes,
                            window,
                            raw,
                            raw_bytes,
                            pointer,
                            image_required,
                            pool.resource()?.ok_or_else(|| {
                                Error::Unsupported(
                                    "missing capability: JPEG2000 borrowed file arena".into(),
                                )
                            })?,
                            context,
                            stream,
                            outside,
                        )?))
                    }
                } else {
                    window
                        .map(|window| {
                            geometry.decode_image(
                                window,
                                scratch,
                                pointer,
                                scratch.required_bytes,
                                stream,
                            )
                        })
                        .transpose()?
                };
                let decoder_peak = foreign.as_ref().map_or(0, |d| d.known_peak_bytes());
                let decoder_copies = foreign.as_ref().map_or(0, |d| d.copied_bytes());
                receipt.host_to_device_bytes += foreign.as_ref().map_or(0, |d| d.uploaded_bytes());
                sampling_started = true;
                wave.decode = Some(NativeStage {
                    native: wave.decoded.take(),
                    foreign,
                    bytes,
                });
                wave.sample = Some(
                    if let Some(sample) = wave.geometry.as_ref().unwrap().sample(
                        io,
                        window.map(|w| (w.x, w.y)),
                        stream,
                    )? {
                        Sampling::Adapted(sample)
                    } else {
                        Sampling::Mapped(sampling.enqueue_map(
                            None::<NativeStage>,
                            io,
                            stream,
                            lease,
                            Some(map),
                        )?)
                    },
                );
                if matches!(sink, StatusOutput::Device { .. }) {
                    cuda::check(
                        cugeo_raster_cuda_scatter_status_impl(
                            io.status,
                            tile.x,
                            tile.y,
                            tile.width,
                            tile.height,
                            output.width(),
                            status,
                            stream,
                        ),
                        "scatter file contribution status",
                    )?;
                    if !validity.is_null() {
                        cuda::check(
                            cugeo_raster_cuda_pack_status_impl(
                                status,
                                validity,
                                tile.x,
                                tile.y,
                                tile.width,
                                tile.height,
                                output.width(),
                                stream,
                            ),
                            "pack file wave validity",
                        )?;
                    }
                } else {
                    let mut host = Vec::new();
                    host.try_reserve_exact(count)
                        .map_err(|_| Error::ResourceLimit("file host status allocation".into()))?;
                    host.resize(count, 0u8);
                    wave.host_status = host.into_boxed_slice();
                    cuda::cuda_copy_async(
                        wave.host_status.as_mut_ptr().cast(),
                        io.status.cast(),
                        count,
                        2,
                        stream,
                        "copy file tile status",
                    )?;
                    receipt.device_to_host_bytes += count;
                    if !io.destination_validity.is_null() {
                        wave.host_validity = vec![0u8; count.div_ceil(8)].into_boxed_slice();
                        cuda::cuda_copy_async(
                            wave.host_validity.as_mut_ptr().cast(),
                            io.destination_validity.cast(),
                            wave.host_validity.len(),
                            2,
                            stream,
                            "copy file tile validity",
                        )?;
                        receipt.device_to_host_bytes += wave.host_validity.len();
                    }
                }
                wave.event.record(stream, "record file wave completion")?;
                let peak = if let Some(memory) = &mut wave_memory {
                    memory.image_host = wave
                        .decode
                        .as_ref()
                        .and_then(|d| d.native.as_ref())
                        .map_or(0, |n| n.allocation_bytes());
                    crate::io::host_memory::add(wave_controls, memory.peak_bytes()?)?
                } else {
                    retained
                        + pool
                            .peak_bytes()?
                            .max(wave.geometry.as_ref().unwrap().composed_peak_bytes())
                            .max(
                                device_bytes
                                    + native_peak
                                    + geometry_retained
                                    + wave.host_status.len()
                                    + wave.host_validity.len(),
                            )
                };
                let peak =
                    crate::io::host_memory::add(peak, decoder_peak.saturating_sub(codec_retained))?;
                if peak > self.options.memory_budget_bytes {
                    return Err(Error::ResourceLimit(
                        "retained file wave storage exceeds capacity".into(),
                    ));
                }
                receipt.known_peak_bytes = receipt.known_peak_bytes.max(peak);
                receipt.working_peak_bytes = receipt.working_peak_bytes.max(peak.saturating_sub(
                    if geometry.active_output_budget() {
                        tile_output_bytes
                    } else {
                        output_bytes
                    },
                ));
                receipt.submitted_pixels += count;
                receipt.wave_count += 1;
                receipt.decoded_bytes += bytes;
                receipt.codec_known_peak_bytes = receipt.codec_known_peak_bytes.max(decoder_peak);
                receipt.codec_device_copy_bytes += decoder_copies;
                let sampler_compute = wave.sample.as_ref().unwrap().compute();
                let mut compute = sampler_compute.clone();
                compute.device_to_device_transfer_bytes += decoder_copies;
                let (allocations, allocated_bytes) = pool.allocation_totals()?;
                compute.allocation_count = memory.allocations + allocations;
                compute.allocated_bytes = memory.allocated_bytes + allocated_bytes;
                compute.host_to_device_transfer_bytes = receipt.host_to_device_bytes;
                compute.device_to_host_transfer_bytes = receipt.device_to_host_bytes;
                compute.logical_bytes =
                    plan.source_width * plan.source_height * plan.bands * plan.dtype.size();
                compute.output_bytes = pixels * plan.bands * plan.dtype.size();
                compute.destination_layout = output.layout();
                compute.submission_time_ns = Some(crate::diagnostics::elapsed_ns(started));
                compute.total_time_ns = crate::diagnostics::elapsed_ns(started);
                compute.execution_time_ns = None;
                receipt.compute = Some(compute);
                let details = FileWarpWave {
                    destination: tile,
                    source: window,
                    decoded_bytes: bytes,
                    decode_working_bytes: native_peak.saturating_sub(bytes),
                    known_peak_bytes: peak,
                };
                if let StatusOutput::Host { status, validity } = sink {
                    receipt.host_wait_count += wave.close()?;
                    receipt.completed_pixels = receipt.submitted_pixels;
                    geometry.restore_native_staging(std::mem::take(&mut wave.recycled));
                    for row in 0..tile.height {
                        for column in 0..tile.width {
                            let local = row * tile.width + column;
                            let global = (tile.y + row) * output.width() + tile.x + column;
                            status[global] =
                                crate::warp::pixel_status_from_u8(wave.host_status[local])?;
                            if let Some(bits) = validity.as_deref_mut() {
                                crate::warp::set_bit(
                                    bits,
                                    global,
                                    wave.host_validity[local / 8] & (1 << (local % 8)) != 0,
                                );
                            }
                        }
                    }
                    geometry.device_completed(
                        &details,
                        &wave.host_status,
                        &sampler_compute,
                        wave_memory.as_ref(),
                    )?;
                }
                receipt.append(details)?;
                Ok(())
            })();
            match attempt {
                Ok(()) => last = Some(wave),
                Err(error) => {
                    receipt.host_wait_count += wave.close()?;
                    receipt.completed_pixels = receipt.submitted_pixels;
                    drop(wave);
                    if !sampling_started
                        && !geometry.diagnostic_refused()
                        && (matches!(error, Error::ResourceLimit(_))
                            || matches!(error, Error::Buffer(_))
                                && matches!(pool, Storage::Borrowed { .. }))
                    {
                        receipt.resource_retry_count += 1;
                        receipt.last_rejected_destination = Some(tile);
                        receipt.last_rejected_source = mapped_window;
                        let control = pool.control_bytes()?;
                        let live = fixed
                            .checked_sub(diagnostic_before)
                            .and_then(|n| n.checked_add(receipt.trace_bytes()))
                            .and_then(|n| n.checked_add(control))
                            .ok_or_else(|| {
                                Error::ResourceLimit("file CUDA probe extent overflows".into())
                            })?;
                        let rejected =
                            geometry.rejected(tile, mapped_window, before_image, required, live);
                        if let Some(info) = geometry.diagnostic_memory()? {
                            receipt.known_peak_bytes =
                                receipt.known_peak_bytes.max(info.known_peak_bytes);
                        }
                        rejected?;
                        #[cfg(feature = "nvjpeg2k")]
                        drop(jpeg_decoder.take());
                        if pool.grow_tracking()? {
                            receipt.host_wait_count += 1;
                            waves.retry(tile)?;
                        } else if geometry.retry_device_storage() {
                            waves.retry(tile)?;
                        } else {
                            if let Err(capacity) = waves.split(tile) {
                                return Err(if matches!(error, Error::Buffer(_)) {
                                    error
                                } else {
                                    capacity
                                });
                            }
                            receipt.split_count += 1;
                        }
                    } else {
                        return Err(error);
                    }
                }
            }
        }
        if !geometry.active_output_budget() {
            receipt.working_peak_bytes = receipt.known_peak_bytes.saturating_sub(output_bytes);
        }
        if receipt.cancelled {
            if let Some(tail) = &mut last {
                receipt.host_wait_count += tail.close()?;
            }
            receipt.completed_pixels = receipt.submitted_pixels;
            receipt.complete = true;
        } else if last.is_none() {
            return Err(Error::Internal("file warp completed no waves".into()));
        }
        submission.finish()?;
        Ok(last)
    }
}
