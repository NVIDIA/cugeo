// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Same-stream codec decode followed by owned sampling. Codec owners acquire
//! their decoder before submission; this owner drains partially submitted work
//! and retains the shared sampler lease through successful execution close.

use crate::cuda::{self, Execution, OneInFlight, Prepared, SourcePixelMap, SourceRegion};
use crate::raster::{validate_layout, validate_mut_layout};
use crate::{AffinePlan, ComputeReceipt, DataType, Error, Result};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DecodeSamplingCompletion {
    Pending = 0,
    Complete = 1,
    Failed = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeSamplingScratch {
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub dtype: DataType,
    pub row_stride_bytes: usize,
    pub pixel_stride_bytes: usize,
    pub band_stride_bytes: usize,
    pub required_bytes: usize,
}

/// Device allocations in the prepared context, retained through successful
/// execution close. Writable views are disjoint and overlap no source views.
#[derive(Clone, Copy, Debug)]
pub struct DecodeSamplingIo {
    pub sampled_scratch: *mut c_void,
    pub sampled_scratch_extent: usize,
    pub decode_scratch: *mut c_void,
    pub decode_scratch_extent: usize,
    pub decode_scratch_row_stride: usize,
    pub decode_scratch_pixel_stride: usize,
    pub decode_scratch_band_stride: usize,
    pub destination: *mut c_void,
    pub destination_extent: usize,
    pub destination_row_stride: usize,
    pub destination_pixel_stride: usize,
    pub destination_band_stride: usize,
    pub status: *mut u8,
    pub status_extent: usize,
    pub destination_validity: *mut u8,
    pub destination_validity_extent: usize,
}

pub(crate) trait DecodeStage {
    type Receipt: Clone;
    fn receipt(&self) -> Self::Receipt;
    fn query(&mut self) -> Result<bool>;
    fn close(&mut self) -> Result<()>;
}

pub(crate) struct DecodeSamplingPrepared {
    sampler: Prepared,
    scratch: DecodeSamplingScratch,
    context: usize,
    destination_window: Option<crate::PixelWindow>,
    flight: Arc<OneInFlight>,
    source_origin: Option<(usize, usize)>,
}

pub(crate) struct SamplingLease(Arc<OneInFlight>);

impl Drop for SamplingLease {
    fn drop(&mut self) {
        self.0.release();
    }
}

pub(crate) struct DecodeSamplingExecution<'a, D: DecodeStage> {
    decoder: Option<D>,
    decoder_receipt: Option<D::Receipt>,
    sampler: Option<Execution>,
    pub(crate) compute: ComputeReceipt,
    pub(crate) completion: DecodeSamplingCompletion,
    pub(crate) public_wait_count: u64,
    context: usize,
    lease: Option<SamplingLease>,
    _buffers: PhantomData<&'a mut [u8]>,
}

struct SubmissionGuard<D: DecodeStage> {
    decoder: Option<D>,
    context: usize,
    stream: usize,
    armed: bool,
}

impl<D: DecodeStage> Drop for SubmissionGuard<D> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if cuda::require_context(self.context).is_err()
            || cuda::check(
                unsafe { cuda::synchronize(self.stream as *mut c_void) },
                "drain partially submitted decode/sampling",
            )
            .is_err()
        {
            std::process::abort();
        }
        if let Some(decoder) = self.decoder.as_mut() {
            if decoder.close().is_err() {
                std::process::abort();
            }
        }
    }
}

impl DecodeSamplingPrepared {
    pub(crate) fn sampling_plan(&self) -> &Arc<AffinePlan> {
        &self.sampler.plan
    }

    pub(crate) fn new(
        plan: Arc<AffinePlan>,
        scratch: DecodeSamplingScratch,
        region: Option<SourceRegion>,
        context: usize,
        destination_window: Option<crate::PixelWindow>,
    ) -> Result<Self> {
        if let Some(window) = destination_window {
            let (height, width, _) = plan.destination_shape();
            let window = crate::PixelWindow::new(window.x, window.y, window.width, window.height)?;
            if !window.is_within(crate::RasterExtent::new(width, height)?)
                || window
                    .checked_end_x()
                    .is_none_or(|end| end > cuda::MAXIMUM_EXACT_HALF_INTEGER)
                || window
                    .checked_end_y()
                    .is_none_or(|end| end > cuda::MAXIMUM_EXACT_HALF_INTEGER)
            {
                return Err(Error::InvalidArgument(
                    "sampling destination window is outside the planned output".into(),
                ));
            }
        }
        let sampler = match region {
            Some(region) => Prepared::with_source_region(plan, context, region)?,
            None => Prepared::new(plan, context)?,
        };
        Ok(Self {
            sampler,
            scratch,
            context,
            destination_window,
            flight: Arc::new(OneInFlight::new()),
            source_origin: region.and_then(|r| r.window.map(|w| (w.x, w.y))),
        })
    }

    fn destination_window(&self) -> crate::PixelWindow {
        self.destination_window.unwrap_or_else(|| {
            let (height, width, _) = self.sampler.plan.destination_shape();
            crate::PixelWindow {
                x: 0,
                y: 0,
                width,
                height,
            }
        })
    }

    pub(crate) fn acquire(&self) -> Result<SamplingLease> {
        self.flight
            .try_acquire("decode/sampling prepared owner is busy")?;
        Ok(SamplingLease(Arc::clone(&self.flight)))
    }

    pub(crate) fn preflight(&self, io: DecodeSamplingIo, stream: usize) -> Result<()> {
        cuda::require_stream(self.context, stream)?;
        let window = self.destination_window();
        let (height, width) = (window.height, window.width);
        let (_, _, bands) = self.sampler.plan.destination_shape();
        validate_mut_layout(
            io.destination as usize,
            io.destination_extent,
            width,
            height,
            bands,
            io.destination_row_stride,
            io.destination_pixel_stride,
            io.destination_band_stride,
            self.sampler.plan.dtype,
        )?;
        let pixels = width.checked_mul(height).ok_or_else(|| {
            Error::ResourceLimit("destination pixel count overflows size_t".into())
        })?;
        cuda::validate_required_buffer(
            io.status.cast_const(),
            io.status_extent,
            pixels,
            1,
            "decode/sampling status",
        )?;
        cuda::validate_optional_buffer(
            io.destination_validity.cast_const(),
            io.destination_validity_extent,
            pixels.div_ceil(8),
            "decode/sampling validity",
        )?;
        for (pointer, extent, name) in [
            (
                io.destination.cast_const().cast::<u8>(),
                io.destination_extent,
                "sampling destination",
            ),
            (io.status.cast_const(), io.status_extent, "sampling status"),
            (
                io.destination_validity.cast_const(),
                io.destination_validity_extent,
                "sampling validity",
            ),
        ] {
            if !pointer.is_null() {
                crate::layout_cuda::validate_device_span(pointer, extent, self.context, name)?;
            }
        }
        if self.scratch.required_bytes != 0 {
            validate_layout(
                io.decode_scratch as usize,
                io.decode_scratch_extent,
                self.scratch.width,
                self.scratch.height,
                self.scratch.bands,
                io.decode_scratch_row_stride,
                io.decode_scratch_pixel_stride,
                io.decode_scratch_band_stride,
                self.scratch.dtype,
            )?;
            crate::layout_cuda::validate_device_span(
                io.decode_scratch.cast_const().cast::<u8>(),
                io.decode_scratch_extent,
                self.context,
                "decode scratch",
            )?;
        } else if !io.decode_scratch.is_null()
            || io.decode_scratch_extent != 0
            || io.decode_scratch_row_stride != 0
            || io.decode_scratch_pixel_stride != 0
            || io.decode_scratch_band_stride != 0
        {
            return Err(Error::InvalidArgument(
                "all-outside sampling requires empty decode scratch".into(),
            ));
        }
        Ok(())
    }

    /// `decoder` has been enqueued on `stream` and owns its completion/cleanup.
    /// All views passed preflight before that enqueue and remain retained until
    /// successful close of the returned execution.
    pub(crate) unsafe fn enqueue<'a, D: DecodeStage>(
        &self,
        decoder: Option<D>,
        io: DecodeSamplingIo,
        stream: usize,
        lease: SamplingLease,
    ) -> Result<DecodeSamplingExecution<'a, D>> {
        self.enqueue_map(decoder, io, stream, lease, None)
    }

    pub(crate) unsafe fn enqueue_map<'a, D: DecodeStage>(
        &self,
        decoder: Option<D>,
        io: DecodeSamplingIo,
        stream: usize,
        lease: SamplingLease,
        map: Option<SourcePixelMap>,
    ) -> Result<DecodeSamplingExecution<'a, D>> {
        let mut guard = SubmissionGuard {
            decoder,
            context: self.context,
            stream,
            armed: true,
        };
        let window = self.destination_window();
        let (height, width) = (window.height, window.width);
        let sampler = if let Some(map) = map {
            self.sampler.enqueue_coordinate_map_roi(
                io.decode_scratch.cast_const(),
                io.decode_scratch_extent,
                self.scratch.width,
                self.scratch.height,
                io.decode_scratch_row_stride,
                io.decode_scratch_pixel_stride,
                io.decode_scratch_band_stride,
                io.destination,
                io.destination_extent,
                width,
                height,
                io.destination_row_stride,
                io.destination_pixel_stride,
                io.destination_band_stride,
                ptr::null(),
                0,
                io.destination_validity,
                io.destination_validity_extent,
                io.status,
                io.status_extent,
                (window.x, window.y),
                self.source_origin,
                stream,
                map,
            )?
        } else if guard.decoder.is_some() {
            self.sampler.enqueue(
                io.decode_scratch.cast_const(),
                io.decode_scratch_extent,
                io.decode_scratch_row_stride,
                io.decode_scratch_pixel_stride,
                io.decode_scratch_band_stride,
                io.destination,
                io.destination_extent,
                width,
                height,
                io.destination_row_stride,
                io.destination_pixel_stride,
                io.destination_band_stride,
                ptr::null(),
                io.destination_validity,
                io.status,
                (window.x, window.y),
                stream,
                None,
            )?
        } else {
            self.sampler.enqueue_all_outside(
                io.destination,
                io.destination_extent,
                width,
                height,
                io.destination_row_stride,
                io.destination_pixel_stride,
                io.destination_band_stride,
                io.destination_validity,
                io.destination_validity_extent,
                io.status,
                io.status_extent,
                stream,
            )?
        };
        let decoder_receipt = guard.decoder.as_ref().map(D::receipt);
        let decoder = guard.decoder.take();
        guard.armed = false;
        let compute = sampler.receipt().clone();
        Ok(DecodeSamplingExecution {
            decoder,
            decoder_receipt,
            sampler: Some(sampler),
            compute,
            completion: DecodeSamplingCompletion::Pending,
            public_wait_count: 0,
            context: self.context,
            lease: Some(lease),
            _buffers: PhantomData,
        })
    }
}

impl<D: DecodeStage> DecodeSamplingExecution<'_, D> {
    #[cfg(feature = "nvjpeg2k")]
    pub(crate) fn decoder_receipt(&self) -> Option<D::Receipt> {
        self.decoder
            .as_ref()
            .map(D::receipt)
            .or_else(|| self.decoder_receipt.clone())
    }

    fn child_result<T>(completion: &mut DecodeSamplingCompletion, result: Result<T>) -> Result<T> {
        if result.is_err() {
            *completion = DecodeSamplingCompletion::Failed;
        }
        result
    }

    fn observe_decoder(&mut self) -> Result<()> {
        if let Some(decoder) = self.decoder.as_mut() {
            if !Self::child_result(&mut self.completion, decoder.query())? {
                self.completion = DecodeSamplingCompletion::Failed;
                return Err(Error::Internal(
                    "sampling completed before same-stream decode".into(),
                ));
            }
            self.decoder_receipt = Some(decoder.receipt());
        }
        if self.completion == DecodeSamplingCompletion::Pending {
            self.completion = DecodeSamplingCompletion::Complete;
        }
        Ok(())
    }

    pub(crate) fn query(&mut self) -> Result<bool> {
        let sampler = self
            .sampler
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("decode/sampling execution is closed".into()))?;
        if !Self::child_result(&mut self.completion, sampler.query())? {
            return Ok(false);
        }
        self.observe_decoder()?;
        Ok(true)
    }

    pub(crate) fn wait(&mut self) -> Result<()> {
        let sampler = self
            .sampler
            .as_mut()
            .ok_or_else(|| Error::InvalidArgument("decode/sampling execution is closed".into()))?;
        self.public_wait_count = self.public_wait_count.saturating_add(1);
        Self::child_result(&mut self.completion, sampler.wait())?;
        self.observe_decoder()
    }

    pub(crate) fn close(&mut self) -> Result<()> {
        if self.sampler.is_none() && self.decoder.is_none() {
            return Ok(());
        }
        let context = cuda::activate_context(self.context)?;
        if let Some(sampler) = self.sampler.as_mut() {
            Self::child_result(&mut self.completion, sampler.close_current())?;
            self.compute = sampler.receipt().clone();
        }
        // Decoder close proves quiescence independently of cached observation errors.
        let _ = self.observe_decoder();
        self.sampler.take();
        if let Some(decoder) = self.decoder.as_mut() {
            Self::child_result(&mut self.completion, decoder.close())?;
            self.decoder_receipt = Some(decoder.receipt());
            self.decoder.take();
        }
        context.restore()?;
        self.lease.take();
        Ok(())
    }
}

impl<D: DecodeStage> Drop for DecodeSamplingExecution<'_, D> {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::process::abort();
        }
    }
}
