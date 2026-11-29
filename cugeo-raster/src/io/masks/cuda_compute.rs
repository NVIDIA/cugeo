// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Source-domain mask computation over already decoded CUDA storage. Native
//! source owners resolve precedence, geometry and codec admission before this
//! boundary. No pixel decode, device-buffer allocation, host transfer or dataset discovery
//! occurs here; dataset OR consumes sampled masks, never source samples.

use super::{BandMaskInfo, MaskGrid, MaskReadPlan, MaskSourceKind};
use crate::cuda::{activate_context, check, require_context, CudaEvent};
use crate::io::ReadSampling;
use crate::tiff::{NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType};
use crate::{Error, Interpolation, Result};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr;

pub(crate) fn addressed_bytes<const N: usize>(
    views: [Option<&NativeDeviceRaster<'_>>; N],
) -> Result<usize> {
    span_union_bytes(
        views.map(|view| view.map_or((0, 0), |v| (v.as_ptr() as usize, v.extent_bytes()))),
    )
}

fn span_union_bytes<const N: usize>(spans: [(usize, usize); N]) -> Result<usize> {
    let mut intervals = [(0, 0); N];
    for ((start, bytes), interval) in spans.into_iter().zip(&mut intervals) {
        *interval = (
            start,
            start
                .checked_add(bytes)
                .ok_or_else(|| Error::Buffer("mask backing address overflows".into()))?,
        );
    }
    intervals.sort_unstable();
    let mut end = 0;
    let mut bytes = 0usize;
    for (start, next_end) in intervals {
        if next_end > end {
            bytes = bytes
                .checked_add(next_end - start.max(end))
                .ok_or_else(|| Error::ResourceLimit("mask backing union overflows".into()))?;
            end = next_end;
        }
    }
    Ok(bytes)
}

#[repr(C)]
struct SampleParams {
    source: *const c_void,
    destination: *mut u8,
    source_width: usize,
    source_height: usize,
    source_row_stride: usize,
    source_pixel_stride: usize,
    destination_width: usize,
    destination_height: usize,
    destination_x: usize,
    destination_y: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    image_width: usize,
    image_height: usize,
    storage_width: usize,
    storage_height: usize,
    source_x: usize,
    source_y: usize,
    destination_to_source: [f64; 6],
    physical_bounds: [f64; 4],
    storage_scale: [f64; 2],
    nodata: f64,
    has_source: u32,
    kind: u32,
    dtype: u32,
}

#[repr(C)]
struct CombineParams {
    source: *const u8,
    destination: *mut u8,
    width: usize,
    height: usize,
    bands: usize,
    source_row_stride: usize,
    source_pixel_stride: usize,
    source_band_stride: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
}

#[repr(C)]
struct UnpackParams {
    source: *const u8,
    destination: *mut u8,
    width: usize,
    height: usize,
    source_row_stride: usize,
    source_bit_offset: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    fill_order: u32,
}

extern "C" {
    fn cugeo_raster_masks_cuda_sample(
        p: *const SampleParams,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
    fn cugeo_raster_masks_cuda_combine(
        p: *const CombineParams,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
    fn cugeo_raster_masks_cuda_unpack(
        p: *const UnpackParams,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
    fn cugeo_raster_masks_cuda_unpack_uploaded(
        p: *const UnpackParams,
        host: *const u8,
        device: *mut u8,
        bytes: usize,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
}

/// Native output-to-selected-grid map and half-open physical coverage. Frame
/// coordinates may have fractional origin phase; decoded ROI/storage mapping
/// stays in `MaskGrid`. This record transports native planner facts only.
#[derive(Clone, Copy, Debug)]
pub struct CudaMaskSampling {
    /// Selected frame extent for nearest sample addresses.
    pub image: crate::RasterExtent,
    /// Output height and width.
    pub output_shape: [usize; 2],
    /// Global destination [column, row] index of this local output.
    pub destination_origin: [usize; 2],
    pub destination_to_source: [f64; 6],
    /// Selected pixel-corner bounds: left, top, right, bottom.
    pub physical_bounds: [f64; 4],
    /// Native coverage presence; matches the storage ROI's presence.
    pub has_source: bool,
}

impl CudaMaskSampling {
    pub fn from_read_sampling(sampling: ReadSampling) -> Result<Self> {
        if sampling.interpolation != Interpolation::Nearest {
            return Err(Error::Unsupported(
                "missing capability: non-nearest CUDA masks".into(),
            ));
        }
        let geometry = sampling.geometry;
        if geometry.fill_value.is_some() {
            return Err(Error::InvalidArgument(
                "mask geometry has pixel fill".into(),
            ));
        }
        Ok(Self {
            image: geometry.image,
            output_shape: geometry.output_shape,
            destination_origin: [0; 2],
            destination_to_source: geometry.destination_to_source.unwrap_or([0.0; 6]),
            physical_bounds: [
                0.0,
                0.0,
                geometry.image.width as f64,
                geometry.image.height as f64,
            ],
            has_source: sampling.source.is_some(),
        })
    }

    pub(super) fn validate(&self, output: &NativeDeviceRaster<'_>) -> Result<()> {
        crate::RasterExtent::new(self.image.width, self.image.height)?;
        for (origin, length) in self
            .destination_origin
            .into_iter()
            .zip([self.output_shape[1], self.output_shape[0]])
        {
            if length == 0
                || origin
                    .checked_add(length)
                    .is_none_or(|end| end > crate::cuda::MAXIMUM_EXACT_HALF_INTEGER)
            {
                return Err(Error::InvalidArgument(
                    "CUDA mask destination origin/extent exceeds exact pixel-center range".into(),
                ));
            }
        }
        let map = self.destination_to_source;
        let [left, top, right, bottom] = self.physical_bounds;
        if self.output_shape != [output.height(), output.width()]
            || self.image.width == 0
            || self.image.height == 0
            || map.iter().any(|v| !v.is_finite())
            || map[2] != 0.0
            || map[4] != 0.0
            || map[1] <= 0.0
            || map[5] <= 0.0
            || self.physical_bounds.iter().any(|v| !v.is_finite())
            || left >= right
            || top >= bottom
        {
            return Err(Error::InvalidArgument(
                "invalid native CUDA mask sampling grid".into(),
            ));
        }
        Ok(())
    }
}

/// One resolved source and its decoded ROI. `decoded` is absent for all-valid
/// or uncovered reads. Internal sources require byte storage from GPU unpack.
/// Storage samples retain native dtype and band order; no fill is applied.
#[derive(Debug)]
pub struct CudaMaskInput<'a> {
    source: BandMaskInfo,
    grid: MaskGrid,
    decoded: Option<NativeDeviceRaster<'a>>,
}

impl<'a> CudaMaskInput<'a> {
    pub fn new(
        source: BandMaskInfo,
        grid: MaskGrid,
        decoded: Option<NativeDeviceRaster<'a>>,
    ) -> Result<Self> {
        crate::RasterExtent::new(grid.width, grid.height)?;
        if grid.width == 0
            || grid.height == 0
            || grid.scale.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(Error::InvalidArgument("invalid mask storage grid".into()));
        }
        if source.kind == MaskSourceKind::Nodata && source.nodata.is_none() {
            return Err(Error::InvalidArgument(
                "nodata mask requires effective source nodata".into(),
            ));
        }
        if let Some(roi) = grid.source {
            if roi
                .x()
                .checked_add(roi.width())
                .is_none_or(|v| v > grid.width)
                || roi
                    .y()
                    .checked_add(roi.height())
                    .is_none_or(|v| v > grid.height)
            {
                return Err(Error::InvalidArgument(
                    "mask ROI exceeds storage grid".into(),
                ));
            }
        }
        if source.kind != MaskSourceKind::AllValid && grid.source.is_some() {
            let view = decoded
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument("mask source requires decoded ROI".into()))?;
            let roi = grid.source.unwrap();
            if (view.width(), view.height()) != (roi.width(), roi.height())
                || source.storage_band >= view.bands()
            {
                return Err(Error::InvalidArgument(
                    "decoded mask ROI or band disagrees with plan".into(),
                ));
            }
            match source.kind {
                MaskSourceKind::Alpha
                    if !matches!(
                        view.sample_type(),
                        NativeSampleType::U8 | NativeSampleType::U16
                    ) =>
                {
                    return Err(Error::Unsupported(
                        "missing capability: CUDA mask alpha dtype".into(),
                    ))
                }
                MaskSourceKind::Internal | MaskSourceKind::External
                    if view.sample_type() != NativeSampleType::U8 =>
                {
                    return Err(Error::InvalidArgument(
                        "explicit mask storage must be uint8".into(),
                    ))
                }
                _ => {}
            }
        } else if decoded.is_some() {
            return Err(Error::InvalidArgument(
                "all-valid or uncovered mask needs no decoded storage".into(),
            ));
        }
        Ok(Self {
            source,
            grid,
            decoded,
        })
    }

    /// Sample one band on the native selected-image map, preserving partial
    /// alpha and writing zero outside coverage. Supports positive byte strides.
    ///
    /// # Safety
    /// All allocations and foreign decode owners remain live in `context`
    /// through successful close of the returned execution. Producers precede
    /// this work on `stream`. Output samples are disjoint from input samples
    /// and other writes. Aliasing is a caller obligation without runtime checks.
    pub unsafe fn enqueue(
        self,
        sampling: CudaMaskSampling,
        destination: NativeDeviceRasterMut<'a>,
        context: usize,
        stream: usize,
    ) -> Result<CudaMaskExecution<'a>> {
        let output = destination.as_view();
        self.validate_execution(&sampling, output, context)?;
        let mut params = SampleParams {
            source: ptr::null(),
            destination: output.as_ptr().cast_mut(),
            source_width: 0,
            source_height: 0,
            source_row_stride: 0,
            source_pixel_stride: 0,
            destination_width: output.width(),
            destination_height: output.height(),
            destination_x: sampling.destination_origin[0],
            destination_y: sampling.destination_origin[1],
            destination_row_stride: output.row_stride(),
            destination_pixel_stride: output.pixel_stride(),
            image_width: sampling.image.width,
            image_height: sampling.image.height,
            storage_width: self.grid.width,
            storage_height: self.grid.height,
            source_x: 0,
            source_y: 0,
            destination_to_source: sampling.destination_to_source,
            physical_bounds: sampling.physical_bounds,
            storage_scale: self.grid.scale,
            nodata: self.source.nodata.unwrap_or(0.0),
            has_source: sampling.has_source.into(),
            kind: self.source.kind as u32,
            dtype: 1,
        };
        if let Some(view) = self.decoded.as_ref() {
            let roi = self.grid.source.unwrap();
            params.source = view
                .as_ptr()
                .add(self.source.storage_band * view.band_stride())
                .cast();
            params.source_width = view.width();
            params.source_height = view.height();
            params.source_row_stride = view.row_stride();
            params.source_pixel_stride = view.pixel_stride();
            params.source_x = roi.x();
            params.source_y = roi.y();
            params.dtype = dtype_id(view.sample_type());
        }
        let mut event = ptr::null_mut();
        check(
            cugeo_raster_masks_cuda_sample(&params, stream, &mut event),
            "enqueue CUDA mask sampling",
        )?;
        Ok(CudaMaskExecution {
            event: CudaEvent::new(event, context),
            _input: Some(self),
            _source: None,
            _destination: destination,
            _packed: PhantomData,
            _finish: None,
            _download: None,
            _download_waits: 0,
        })
    }

    pub(super) fn validate_execution(
        &self,
        sampling: &CudaMaskSampling,
        output: &NativeDeviceRaster<'_>,
        context: usize,
    ) -> Result<()> {
        validate_output(output)?;
        sampling.validate(output)?;
        if self.grid.source.is_some() != sampling.has_source {
            return Err(Error::InvalidArgument(
                "mask storage coverage disagrees with native sampling".into(),
            ));
        }
        require_context(context)?;
        validate_span(output, context)?;
        if let Some(view) = self.decoded.as_ref() {
            validate_span(view, context)?;
        }
        Ok(())
    }
}

/// Completion owner for mask compute. Borrowed arrays, packed bytes, source
/// snapshots and codec resources must outlive successful close. Drop drains in
/// the captured context; failed explicit close retains this owner for retry.
pub struct CudaMaskExecution<'a> {
    pub(super) event: CudaEvent,
    pub(super) _input: Option<CudaMaskInput<'a>>,
    pub(super) _source: Option<NativeDeviceRaster<'a>>,
    pub(super) _destination: NativeDeviceRasterMut<'a>,
    pub(super) _packed: PhantomData<&'a [u8]>,
    pub(super) _finish: Option<super::cuda_finish::FinishOwners<'a>>,
    pub(super) _download: Option<super::cuda_pack::PackedDownload>,
    pub(super) _download_waits: usize,
}

impl CudaMaskExecution<'_> {
    pub(crate) fn dynamic_host_bytes(&self) -> usize {
        self._finish.as_ref().map_or(0, |v| v.dynamic_bytes)
    }

    pub(crate) fn host_waits(&self) -> usize {
        self.event.host_waits() + self._download_waits
    }

    pub fn is_closed(&self) -> bool {
        self.event.is_closed()
    }

    pub fn query(&mut self) -> Result<bool> {
        if self.event.is_closed() {
            return Ok(true);
        }
        self.event.query("query CUDA mask completion")
    }
    pub fn wait(&mut self) -> Result<()> {
        self.event.wait("wait for CUDA mask completion")
    }
    pub fn close(&mut self) -> Result<()> {
        if self.is_closed() {
            return Ok(());
        }
        let guard = activate_context(self.event.context())?;
        let result = self.event.close_current(
            "wait for CUDA mask completion",
            "destroy CUDA mask completion",
        );
        if result.is_ok() {
            self._download = None;
        }
        result.and(guard.restore())
    }

    fn close_completed(&mut self) -> Result<()> {
        if self.event.try_close_completed_current(
            "query CUDA mask completion",
            "destroy CUDA mask completion",
        )? {
            self._download = None;
            Ok(())
        } else {
            self.close()
        }
    }
}

/// Logical OR after sampling every resolved per-band mask. Always normalizes
/// to 0/255, even with one input band. Shared/alpha and RGBA-selected dataset
/// masks instead use the native plan's single-band sample unchanged.
///
/// # Safety
/// Input and output device memory and producer/codec owners remain live in
/// `context` through completion. Source is ready on `stream`. Writable samples
/// are disjoint from each other and input; no runtime alias check is performed.
pub unsafe fn enqueue_any_valid<'a>(
    source: NativeDeviceRaster<'a>,
    destination: NativeDeviceRasterMut<'a>,
    context: usize,
    stream: usize,
) -> Result<CudaMaskExecution<'a>> {
    let out = destination.as_view();
    validate_output(out)?;
    if source.sample_type() != NativeSampleType::U8
        || (source.width(), source.height()) != (out.width(), out.height())
    {
        return Err(Error::InvalidArgument(
            "dataset OR requires sampled uint8 masks on the output grid".into(),
        ));
    }
    require_context(context)?;
    validate_span(&source, context)?;
    validate_span(out, context)?;
    let params = CombineParams {
        source: source.as_ptr(),
        destination: out.as_ptr().cast_mut(),
        width: out.width(),
        height: out.height(),
        bands: source.bands(),
        source_row_stride: source.row_stride(),
        source_pixel_stride: source.pixel_stride(),
        source_band_stride: source.band_stride(),
        destination_row_stride: out.row_stride(),
        destination_pixel_stride: out.pixel_stride(),
    };
    let mut event = ptr::null_mut();
    check(
        cugeo_raster_masks_cuda_combine(&params, stream, &mut event),
        "enqueue dataset mask OR",
    )?;
    Ok(CudaMaskExecution {
        event: CudaEvent::new(event, context),
        _input: None,
        _source: Some(source),
        _destination: destination,
        _packed: PhantomData,
        _finish: None,
        _download: None,
        _download_waits: 0,
    })
}

/// Expand a packed TIFF block/ROI into native byte validity on the caller stream.
/// `source_bit_offset` is 0..7 and fill order is TIFF 1 (MSB first) or 2 (LSB first).
/// Row stride includes physical block padding; padding bits are never sampled.
///
/// # Safety
/// Packed source, byte destination and their owners remain live in `context`
/// through successful execution close. Producers precede this work on `stream`.
/// Output samples are disjoint and overlap no packed input or concurrent output.
#[allow(clippy::too_many_arguments)]
pub unsafe fn enqueue_unpack(
    source: *const u8,
    source_extent: usize,
    source_row_stride: usize,
    source_bit_offset: usize,
    fill_order: u32,
    destination: NativeDeviceRasterMut<'_>,
    context: usize,
    stream: usize,
) -> Result<CudaMaskExecution<'_>> {
    enqueue_unpack_uploaded(
        source,
        source_extent,
        source_row_stride,
        source_bit_offset,
        fill_order,
        destination,
        context,
        stream,
        ptr::null(),
        ptr::null_mut(),
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn enqueue_unpack_uploaded(
    source: *const u8,
    source_extent: usize,
    source_row_stride: usize,
    source_bit_offset: usize,
    fill_order: u32,
    destination: NativeDeviceRasterMut<'_>,
    context: usize,
    stream: usize,
    host: *const u8,
    device: *mut u8,
    bytes: usize,
) -> Result<CudaMaskExecution<'_>> {
    let out = destination.as_view();
    validate_output(out)?;
    if source_bit_offset > 7
        || !matches!(fill_order, 1 | 2)
        || source.is_null()
        || source_row_stride == 0
    {
        return Err(Error::InvalidArgument(
            "invalid packed TIFF mask descriptor".into(),
        ));
    }
    let row_bytes = out
        .width()
        .checked_add(source_bit_offset)
        .and_then(|v| v.checked_add(7))
        .map(|v| v / 8)
        .ok_or_else(|| Error::ResourceLimit("packed mask row overflow".into()))?;
    let required = (out.height() - 1)
        .checked_mul(source_row_stride)
        .and_then(|v| v.checked_add(row_bytes))
        .ok_or_else(|| Error::ResourceLimit("packed mask extent overflow".into()))?;
    if source_row_stride < row_bytes || source_extent < required {
        return Err(Error::Buffer("packed mask source is too short".into()));
    }
    require_context(context)?;
    crate::cuda::require_device_buffer(context, source as usize, source_extent)?;
    validate_span(out, context)?;
    let params = UnpackParams {
        source,
        destination: out.as_ptr().cast_mut(),
        width: out.width(),
        height: out.height(),
        source_row_stride,
        source_bit_offset,
        destination_row_stride: out.row_stride(),
        destination_pixel_stride: out.pixel_stride(),
        fill_order,
    };
    let mut event = ptr::null_mut();
    let status = if host.is_null() {
        cugeo_raster_masks_cuda_unpack(&params, stream, &mut event)
    } else {
        cugeo_raster_masks_cuda_unpack_uploaded(&params, host, device, bytes, stream, &mut event)
    };
    check(status, "enqueue TIFF mask unpack")?;
    Ok(CudaMaskExecution {
        event: CudaEvent::new(event, context),
        _input: None,
        _source: None,
        _destination: destination,
        _packed: PhantomData,
        _finish: None,
        _download: None,
        _download_waits: 0,
    })
}

pub(super) fn validate_output(view: &NativeDeviceRaster<'_>) -> Result<()> {
    if view.sample_type() != NativeSampleType::U8 || view.bands() != 1 {
        return Err(Error::InvalidArgument(
            "mask compute output must be one uint8 band".into(),
        ));
    }
    view.width()
        .checked_mul(view.height())
        .filter(|v| *v <= isize::MAX as usize)
        .ok_or_else(|| Error::ResourceLimit("mask pixel count overflow".into()))?;
    Ok(())
}

pub(crate) fn validate_span(view: &NativeDeviceRaster<'_>, context: usize) -> Result<()> {
    crate::cuda::require_device_buffer(context, view.as_ptr() as usize, view.extent_bytes())
}

pub(super) fn dtype_id(dtype: NativeSampleType) -> u32 {
    match dtype {
        NativeSampleType::U8 => 1,
        NativeSampleType::U16 => 2,
        NativeSampleType::I16 => 3,
        NativeSampleType::I32 => 4,
        NativeSampleType::F32 => 5,
        NativeSampleType::F64 => 6,
    }
}

#[cfg(test)]
pub(crate) mod mask_cuda_tests;

/// Native mask completion retaining output borrows and any source staging.
/// All-valid reads copy their source facts; storage reads also retain
/// the original file descriptor, encoded bytes and allocation owners.
/// Components are submitted on one stream before return. Waiting covers the
/// batch's final event; completed component events close without host waits.
pub struct CudaMaskReadExecution<'a> {
    pub(super) executions: Vec<CudaMaskExecution<'a>>,
    pub(super) resources: Option<super::cuda_internal::MaskStorageResources<'a>>,
    pub(super) receipt: CudaMaskReadReceipt,
}

/// Requested-byte facts for native mask execution. Foreign resource/event/
/// driver allocation costs are unexposed. Caller capacity charges complete backing
/// allocations, independently of the addressed output extent.
#[derive(Clone, Copy, Debug)]
pub struct CudaMaskReadReceipt {
    pub output_bytes: usize,
    pub output_extent_bytes: usize,
    pub retained_device_bytes: usize,
    pub retained_host_bytes: usize,
    pub kernel_launches: usize,
    pub host_waits: usize,
    pub device_complete: bool,
    pub context: usize,
    pub stream: usize,
    pub storage_read_bytes: usize,
    pub storage_read_calls: u64,
    pub decoded_bytes: usize,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub device_to_device_bytes: usize,
    pub device_scratch_bytes: usize,
    pub pinned_host_bytes: usize,
    pub retained_pinned_host_bytes: usize,
    pub allocation_count: usize,
    pub storage_image: Option<usize>,
}

impl CudaMaskReadExecution<'_> {
    pub fn receipt(&self) -> CudaMaskReadReceipt {
        self.receipt
    }
    pub fn query(&mut self) -> Result<bool> {
        let mut complete = true;
        for execution in &mut self.executions {
            complete &= execution.query()?;
        }
        self.receipt.device_complete = complete;
        Ok(complete)
    }
    pub fn wait(&mut self) -> Result<()> {
        require_context(self.receipt.context)?;
        if let Some(last) = self.executions.iter_mut().rfind(|e| !e.is_closed()) {
            let before = last.host_waits();
            let result = last.wait();
            self.receipt.host_waits += last.host_waits() - before;
            result?;
        }
        for execution in &mut self.executions {
            if !execution.is_closed() {
                let before = execution.host_waits();
                let result = execution.close_completed();
                self.receipt.host_waits += execution.host_waits() - before;
                result?;
            }
        }
        self.receipt.device_complete = true;
        Ok(())
    }
    pub fn close(&mut self) -> Result<()> {
        if self.executions.iter().all(CudaMaskExecution::is_closed) && self.resources.is_none() {
            return Ok(());
        }
        let guard = activate_context(self.receipt.context)?;
        let result = (|| {
            self.wait()?;
            if let Some(resources) = self.resources.as_mut() {
                resources.close()?;
            }
            self.receipt.device_complete = true;
            Ok(())
        })();
        let restored = guard.restore();
        result.and(restored)
    }
}

impl Drop for CudaMaskReadExecution<'_> {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}

pub(super) unsafe fn enqueue_all_valid<'a>(
    plan: &MaskReadPlan<'_>,
    destination: NativeDeviceRasterMut<'a>,
    context: usize,
    stream: usize,
    retained_device_bytes: usize,
    budget: usize,
) -> Result<CudaMaskReadExecution<'a>> {
    let sampling = plan.sampling();
    let geometry = sampling.geometry;
    plan.admit_cuda_all_valid()?;
    let out = destination.as_view();
    let expected_bands = if plan.is_dataset_mask() {
        1
    } else {
        plan.selection().len()
    };
    if out.sample_type() != NativeSampleType::U8
        || out.bands() != expected_bands
        || [out.height(), out.width()] != geometry.output_shape
    {
        return Err(Error::InvalidArgument(
            "mask output dtype, shape or bands disagree with native plan".into(),
        ));
    }
    if retained_device_bytes < out.extent_bytes() {
        return Err(Error::Buffer(
            "mask retained device capacity is below output extent".into(),
        ));
    }
    let mut executions = Vec::new();
    let minimum_host = expected_bands
        .checked_mul(std::mem::size_of::<CudaMaskExecution>())
        .and_then(|v| v.checked_add(std::mem::size_of::<CudaMaskReadExecution>()))
        .ok_or_else(|| Error::ResourceLimit("mask execution metadata overflows".into()))?;
    if retained_device_bytes
        .checked_add(plan.retained_host_bytes())
        .and_then(|v| v.checked_add(minimum_host))
        .is_none_or(|v| v > budget)
    {
        return Err(Error::ResourceLimit(
            "mask execution exceeds resource budget".into(),
        ));
    }
    executions
        .try_reserve_exact(expected_bands)
        .map_err(|_| Error::ResourceLimit("reserve mask executions".into()))?;
    let retained_host_bytes = executions
        .capacity()
        .checked_mul(std::mem::size_of::<CudaMaskExecution>())
        .and_then(|v| v.checked_add(std::mem::size_of::<CudaMaskReadExecution>()))
        .ok_or_else(|| Error::ResourceLimit("mask execution metadata overflows".into()))?;
    if retained_device_bytes
        .checked_add(plan.retained_host_bytes())
        .and_then(|v| v.checked_add(retained_host_bytes))
        .is_none_or(|v| v > budget)
    {
        return Err(Error::ResourceLimit(
            "mask execution exceeds resource budget".into(),
        ));
    }
    require_context(context)?;
    validate_span(out, context)?;
    let receipt = CudaMaskReadReceipt {
        output_bytes: out
            .width()
            .checked_mul(out.height())
            .and_then(|v| v.checked_mul(out.bands()))
            .ok_or_else(|| Error::ResourceLimit("mask output area overflows".into()))?,
        output_extent_bytes: out.extent_bytes(),
        retained_device_bytes,
        retained_host_bytes,
        kernel_launches: expected_bands,
        host_waits: 0,
        device_complete: false,
        context,
        stream,
        storage_read_bytes: 0,
        storage_read_calls: 0,
        decoded_bytes: 0,
        host_to_device_bytes: 0,
        device_to_host_bytes: 0,
        device_to_device_bytes: 0,
        device_scratch_bytes: 0,
        pinned_host_bytes: 0,
        retained_pinned_host_bytes: 0,
        allocation_count: 0,
        storage_image: None,
    };
    for output_band in 0..expected_bands {
        let band = plan.selection()[if plan.is_dataset_mask() {
            0
        } else {
            output_band
        }];
        let offset = output_band * out.band_stride();
        let view = NativeDeviceRasterMut::from_raw(
            out.as_ptr().add(offset).cast_mut(),
            out.extent_bytes() - offset,
            out.width(),
            out.height(),
            1,
            out.row_stride(),
            out.pixel_stride(),
            1,
            NativeSampleType::U8,
        )?;
        let input = CudaMaskInput::new(plan.sources()[band], plan.grids()[band], None)?;
        executions.push(input.enqueue(
            CudaMaskSampling::from_read_sampling(sampling)?,
            view,
            context,
            stream,
        )?);
    }
    Ok(CudaMaskReadExecution {
        executions,
        resources: None,
        receipt,
    })
}
