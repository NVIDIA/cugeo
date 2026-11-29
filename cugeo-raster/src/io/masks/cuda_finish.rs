// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::cuda_compute::CudaMaskExecution;
use crate::band_selection::BandSelection;
use crate::cuda::{check, require_context, CudaEvent};
use crate::tiff::{NativeDeviceRaster, NativeDeviceRasterMut, NativeSampleType};
use crate::{Error, Result};
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr;

/// Fill targets for already sampled ordinary pixels. Source validity and
/// physical coverage are separate uint8 planes resolved by native owners.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaPixelFillMode {
    Preserve = 0,
    InvalidBand = 1,
    Padding = 2,
}

#[repr(C)]
struct FinishParams {
    source: *const u8,
    mask: *const u8,
    coverage: *const u8,
    destination: *mut u8,
    width: usize,
    height: usize,
    source_row_stride: usize,
    source_pixel_stride: usize,
    mask_row_stride: usize,
    mask_pixel_stride: usize,
    coverage_row_stride: usize,
    coverage_pixel_stride: usize,
    destination_row_stride: usize,
    destination_pixel_stride: usize,
    fill: f64,
    mode: u32,
    source_dtype: u32,
    destination_dtype: u32,
}

extern "C" {
    fn cugeo_raster_masks_cuda_finish_pixels(
        params: *const FinishParams,
        bands: usize,
        stream: usize,
        event: *mut *mut c_void,
    ) -> c_int;
}

/// Already sampled native pixels and independently sampled validity. Indexes
/// are one-based, ordered and repeated. Masks have one shared band or one band
/// per selected output, coverage one band; all match the sampled source HW.
/// Fill values are binary64 scalars, one or one per original source band,
/// converted directly to destination type. No parsing, sampling or allocation occurs.
pub struct CudaPixelFinishInput<'a> {
    source: NativeDeviceRaster<'a>,
    masks: Option<NativeDeviceRaster<'a>>,
    coverage: Option<NativeDeviceRaster<'a>>,
    selection: BandSelection,
    fills: Vec<f64>,
    mode: CudaPixelFillMode,
}

pub(super) struct FinishOwners<'a> {
    pub(super) dynamic_bytes: usize,
    _input: CudaPixelFinishInput<'a>,
    _parameters: Vec<FinishParams>,
}

impl<'a> CudaPixelFinishInput<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        source: NativeDeviceRaster<'a>,
        masks: Option<NativeDeviceRaster<'a>>,
        coverage: Option<NativeDeviceRaster<'a>>,
        indexes: Option<&[u32]>,
        fills: &[f64],
        mode: CudaPixelFillMode,
        budget: usize,
    ) -> Result<Self> {
        if (mode == CudaPixelFillMode::Preserve && !fills.is_empty())
            || (mode != CudaPixelFillMode::Preserve
                && fills.len() != 1
                && fills.len() != source.bands())
            || (mode == CudaPixelFillMode::InvalidBand && masks.is_none())
            || (mode == CudaPixelFillMode::Padding && coverage.is_none())
        {
            return Err(Error::InvalidArgument(
                "pixel finishing inputs disagree with fill mode".into(),
            ));
        }
        let fill_bytes = fills
            .len()
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|v| v.checked_add(std::mem::size_of::<Self>()))
            .ok_or_else(|| Error::ResourceLimit("pixel finishing fill records overflow".into()))?;
        let selection = BandSelection::new(
            source.bands(),
            indexes,
            source.width(),
            source.height(),
            source.sample_type(),
            budget.checked_sub(fill_bytes).ok_or_else(|| {
                Error::ResourceLimit("pixel finishing input exceeds budget".into())
            })?,
        )?;
        for (view, shared_only) in [(masks.as_ref(), false), (coverage.as_ref(), true)] {
            if let Some(view) = view {
                if view.sample_type() != NativeSampleType::U8
                    || view.width() != source.width()
                    || view.height() != source.height()
                    || (view.bands() != 1
                        && (shared_only || view.bands() != selection.output_bands()))
                {
                    return Err(Error::InvalidArgument(
                        "pixel finishing validity shape or dtype mismatch".into(),
                    ));
                }
            }
        }
        let mut normalized = Vec::new();
        normalized
            .try_reserve_exact(fills.len())
            .map_err(|_| Error::ResourceLimit("reserve pixel finishing fills".into()))?;
        normalized.extend_from_slice(fills);
        let input = Self {
            source,
            masks,
            coverage,
            selection,
            fills: normalized,
            mode,
        };
        if input.retained_host_bytes()? > budget {
            return Err(Error::ResourceLimit(
                "pixel finishing input exceeds budget".into(),
            ));
        }
        Ok(input)
    }

    pub(crate) fn retained_host_bytes(&self) -> Result<usize> {
        self.fills
            .capacity()
            .checked_mul(std::mem::size_of::<f64>())
            .and_then(|v| {
                v.checked_add(if self.selection.is_identity() {
                    0
                } else {
                    self.selection.map_span_bytes()
                })
            })
            .and_then(|v| v.checked_add(std::mem::size_of::<Self>()))
            .ok_or_else(|| Error::ResourceLimit("pixel finishing input records overflow".into()))
    }

    pub(crate) fn output_bands(&self) -> usize {
        self.selection.output_bands()
    }

    /// Validate the actual destination and reserve the same host parameters as
    /// enqueue. Returns the completion body plus separately retained selection,
    /// fill and parameter payload bytes. Existing input object bodies are
    /// embedded in that completion and counted once. Device pointers are opaque;
    /// this query initializes no CUDA context and submits or allocates no GPU
    /// work. The budget includes complete caller-declared retained backings.
    /// Allocator, Arc and foreign CUDA/codec controls are excluded, not zero.
    pub fn preflight(
        &self,
        destination: &NativeDeviceRaster<'_>,
        retained_device_bytes: usize,
        budget: usize,
    ) -> Result<usize> {
        self.prepare_parameters(destination, retained_device_bytes, budget)
            .map(|(_, bytes)| bytes)
    }

    fn prepare_parameters(
        &self,
        out: &NativeDeviceRaster<'_>,
        retained_device_bytes: usize,
        budget: usize,
    ) -> Result<(Vec<FinishParams>, usize)> {
        if out.width() != self.source.width()
            || out.height() != self.source.height()
            || out.bands() != self.selection.output_bands()
        {
            return Err(Error::InvalidArgument(
                "pixel finishing output shape disagrees with selection".into(),
            ));
        }
        let minimum_device = super::cuda_compute::addressed_bytes([
            Some(out),
            Some(&self.source),
            self.masks.as_ref(),
            self.coverage.as_ref(),
        ])?;
        let mut parameters = Vec::new();
        let count = self.selection.output_bands();
        let dynamic_input = self.retained_host_bytes()? - std::mem::size_of::<Self>();
        let minimum_host = count
            .checked_mul(std::mem::size_of::<FinishParams>())
            .and_then(|v| v.checked_add(std::mem::size_of::<CudaMaskExecution>()))
            .and_then(|v| v.checked_add(dynamic_input))
            .ok_or_else(|| Error::ResourceLimit("pixel finishing records overflow".into()))?;
        if retained_device_bytes < minimum_device {
            return Err(Error::Buffer(
                "pixel finishing retained capacity is below addressed spans".into(),
            ));
        }
        if retained_device_bytes
            .checked_add(minimum_host)
            .is_none_or(|v| v > budget)
        {
            return Err(Error::ResourceLimit(
                "pixel finishing backing/records exceed resource budget".into(),
            ));
        }
        parameters
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit("reserve pixel finishing parameters".into()))?;
        let host_bytes = parameters
            .capacity()
            .checked_mul(std::mem::size_of::<FinishParams>())
            .and_then(|v| v.checked_add(std::mem::size_of::<CudaMaskExecution>()))
            .and_then(|v| v.checked_add(dynamic_input))
            .ok_or_else(|| Error::ResourceLimit("pixel finishing records overflow".into()))?;
        if retained_device_bytes
            .checked_add(host_bytes)
            .is_none_or(|v| v > budget)
        {
            return Err(Error::ResourceLimit(
                "pixel finishing backing/records exceed resource budget".into(),
            ));
        }
        for band in 0..count {
            let source_band = self
                .selection
                .source_index(band)
                .expect("checked finishing selection") as usize;
            let mask = self.masks.as_ref();
            let coverage = self.coverage.as_ref();
            parameters.push(FinishParams {
                source: self
                    .source
                    .as_ptr()
                    .wrapping_add(source_band * self.source.band_stride()),
                mask: mask.map_or(ptr::null(), |v| {
                    v.as_ptr().wrapping_add(if v.bands() == 1 {
                        0
                    } else {
                        band * v.band_stride()
                    })
                }),
                coverage: coverage.map_or(ptr::null(), NativeDeviceRaster::as_ptr),
                destination: out
                    .as_ptr()
                    .cast_mut()
                    .wrapping_add(band * out.band_stride()),
                width: out.width(),
                height: out.height(),
                source_row_stride: self.source.row_stride(),
                source_pixel_stride: self.source.pixel_stride(),
                mask_row_stride: mask.map_or(0, NativeDeviceRaster::row_stride),
                mask_pixel_stride: mask.map_or(0, NativeDeviceRaster::pixel_stride),
                coverage_row_stride: coverage.map_or(0, NativeDeviceRaster::row_stride),
                coverage_pixel_stride: coverage.map_or(0, NativeDeviceRaster::pixel_stride),
                destination_row_stride: out.row_stride(),
                destination_pixel_stride: out.pixel_stride(),
                fill: if self.fills.is_empty() {
                    0.0
                } else {
                    self.fills[if self.fills.len() == 1 {
                        0
                    } else {
                        source_band
                    }]
                },
                mode: self.mode as u32,
                source_dtype: super::cuda_compute::dtype_id(self.source.sample_type()),
                destination_dtype: super::cuda_compute::dtype_id(out.sample_type()),
            });
        }
        Ok((parameters, host_bytes))
    }

    /// Copy selected samples independently, applying only the chosen fill
    /// target and the six-type native read conversion rules.
    /// Native format owners supply raw sampled pixels, masks, coverage and
    /// normalized omitted padding fills. No validity derives from value equality.
    ///
    /// # Safety
    /// All arrays/backings, source/prepared/pool leases, context and stream
    /// remain live through successful close. Producers precede this stream;
    /// output samples are disjoint from inputs and each other. No alias check
    /// or migration occurs. `retained_device_bytes` charges complete backings.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(
        self,
        destination: NativeDeviceRasterMut<'a>,
        context: usize,
        stream: usize,
        retained_device_bytes: usize,
        budget: usize,
    ) -> Result<CudaMaskExecution<'a>> {
        let out = destination.as_view();
        let (parameters, host_bytes) =
            self.prepare_parameters(out, retained_device_bytes, budget)?;
        require_context(context)?;
        for view in [
            Some(&self.source),
            self.masks.as_ref(),
            self.coverage.as_ref(),
            Some(out),
        ]
        .into_iter()
        .flatten()
        {
            crate::cuda::require_device_buffer(
                context,
                view.as_ptr() as usize,
                view.extent_bytes(),
            )?;
        }
        let mut event = ptr::null_mut();
        check(
            cugeo_raster_masks_cuda_finish_pixels(
                parameters.as_ptr(),
                parameters.len(),
                stream,
                &mut event,
            ),
            "enqueue ordinary pixel finishing",
        )?;
        Ok(CudaMaskExecution {
            event: CudaEvent::new(event, context),
            _input: None,
            _source: None,
            _destination: destination,
            _packed: PhantomData,
            _finish: Some(FinishOwners {
                dynamic_bytes: host_bytes - std::mem::size_of::<CudaMaskExecution>(),
                _input: self,
                _parameters: parameters,
            }),
            _download: None,
            _download_waits: 0,
        })
    }
}
