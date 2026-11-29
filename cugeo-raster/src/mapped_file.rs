// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::window::PixelWindow;
use crate::window::RasterExtent;
use crate::{AffinePlan, ComputeReceipt, PixelStatus, Raster, RasterMut, ReprojectPlan};
use crate::{Error, NativeRasterMut, NativeSampleType, RasterSource, Result};
use std::sync::Arc;

include!("mapped_file/model.rs");
mod file_input;
pub use file_input::FileWarpSource;
use file_input::Jpeg2000FileSource;
#[cfg(feature = "cuda")]
pub(crate) mod device;
pub(crate) mod host;
pub(crate) mod host_storage;
#[cfg(feature = "nvjpeg2k")]
mod jpeg2000_file;
mod queue;
#[cfg(feature = "cuda")]
pub use device::FileWarpCudaExecution;

pub(crate) fn read_native_packed(
    source: &RasterSource,
    image_index: usize,
    window: PixelWindow,
    sample_type: NativeSampleType,
    bands: usize,
    bytes: &mut [u8],
) -> Result<()> {
    let pixel_stride = bands.checked_mul(sample_type.size()).ok_or_else(|| {
        Error::ResourceLimit("packed file-read pixel stride overflows size_t".into())
    })?;
    let row_stride = window.width.checked_mul(pixel_stride).ok_or_else(|| {
        Error::ResourceLimit("packed file-read row stride overflows size_t".into())
    })?;
    let mut raster = unsafe {
        NativeRasterMut::from_raw(
            bytes.as_mut_ptr(),
            bytes.len(),
            window.width,
            window.height,
            bands,
            row_stride,
            pixel_stride,
            sample_type.size(),
            sample_type,
        )?
    };
    source.read_native_host(
        image_index,
        [window.x, window.y, window.width, window.height],
        &mut raster,
    )
}

pub(crate) struct NativeWindow {
    storage: host_storage::AlignedBytes,
    pub(crate) window: PixelWindow,
    pub(crate) sample_type: NativeSampleType,
    pub(crate) bands: usize,
    pub(crate) bytes: usize,
    pub(crate) working_bytes: usize,
    pub(crate) allocation_count: usize,
    pub(crate) allocated_bytes: usize,
}

impl NativeWindow {
    #[cfg(feature = "cuda")]
    pub(crate) fn read(
        source: &RasterSource,
        image_index: usize,
        window: PixelWindow,
        indexes: &[u32],
        budget: usize,
        packed: bool,
        mut storage: host_storage::AlignedBytes,
    ) -> Result<Self> {
        if !packed {
            return Self::read_selected(source, image_index, window, indexes, budget);
        }
        let image = &source.info().images[image_index];
        let sample_type = image
            .sample_type
            .ok_or_else(|| Error::Unsupported("missing capability: native sample type".into()))?;
        let bytes = window
            .width
            .checked_mul(window.height)
            .and_then(|n| n.checked_mul(image.bands))
            .and_then(|n| n.checked_mul(sample_type.size()))
            .ok_or_else(|| Error::ResourceLimit("packed source window extent overflows".into()))?;
        let allocation = bytes
            .checked_add(7)
            .map(|n| n & !7)
            .ok_or_else(|| Error::ResourceLimit("packed source alignment overflows".into()))?;
        let working_bytes = source.native_window_temporary_bytes(image_index, window)?;
        if allocation
            .checked_add(working_bytes)
            .is_none_or(|n| n > budget)
        {
            return Err(Error::ResourceLimit(
                "packed native file window exceeds capacity".into(),
            ));
        }
        if storage.capacity_bytes() + working_bytes > budget {
            storage.release();
        }
        let growth = storage.ensure(bytes)?;
        let mut result = Self {
            storage,
            window,
            sample_type,
            bands: image.bands,
            bytes,
            working_bytes,
            allocation_count: usize::from(growth) + usize::from(working_bytes != 0),
            allocated_bytes: if growth {
                allocation + working_bytes
            } else {
                working_bytes
            },
        };
        read_native_packed(
            source,
            image_index,
            window,
            sample_type,
            image.bands,
            result.storage.as_mut_bytes(),
        )?;
        Ok(result)
    }

    pub(crate) fn read_selected(
        source: &RasterSource,
        image_index: usize,
        window: PixelWindow,
        indexes: &[u32],
        budget: usize,
    ) -> Result<Self> {
        let image = &source.info().images[image_index];
        let sample_type = image
            .sample_type
            .ok_or_else(|| Error::Unsupported("missing capability: native sample type".into()))?;
        let bytes = window
            .width
            .checked_mul(window.height)
            .and_then(|n| n.checked_mul(indexes.len()))
            .and_then(|n| n.checked_mul(sample_type.size()))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| Error::ResourceLimit("selected file window overflows".into()))?;
        let allocation = bytes
            .checked_add(7)
            .map(|n| n & !7)
            .ok_or_else(|| Error::ResourceLimit("selected file alignment overflows".into()))?;
        let remaining = budget
            .checked_sub(allocation)
            .ok_or_else(|| Error::ResourceLimit("selected file window exceeds capacity".into()))?;
        if remaining == 0 {
            return Err(Error::ResourceLimit(
                "file decode has no working capacity".into(),
            ));
        }
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(allocation / 8)
            .map_err(|_| Error::ResourceLimit("selected decode allocation".into()))?;
        storage.resize(allocation / 8, 0u64);
        let mut result = Self {
            storage: host_storage::AlignedBytes::from_words(storage.into_boxed_slice(), bytes),
            window,
            sample_type,
            bands: indexes.len(),
            bytes,
            working_bytes: 0,
            allocation_count: 1,
            allocated_bytes: allocation,
        };
        let mut output = unsafe {
            NativeRasterMut::from_raw(
                result.storage.as_mut_bytes().as_mut_ptr(),
                bytes,
                window.width,
                window.height,
                indexes.len(),
                window.width * indexes.len() * sample_type.size(),
                indexes.len() * sample_type.size(),
                sample_type.size(),
                sample_type,
            )?
        };
        let receipt = source.read_window_into(
            image_index,
            crate::ReadGeometryRequest {
                window: [
                    window.x as f64,
                    window.y as f64,
                    window.width as f64,
                    window.height as f64,
                ],
                image: RasterExtent::new(image.width, image.height)?,
                output_shape: Some([window.height, window.width]),
                boundless: false,
                fill_value: None,
            },
            crate::Interpolation::Nearest,
            Some(indexes),
            &mut output,
            crate::io::ReadPolicy::with_max_workers(
                crate::io::BackendPolicy::NativeTiff,
                remaining,
                true,
                1,
            )?,
            None,
        )?;
        if receipt.completion != crate::io::ReadBatchCompletion::Complete {
            return Err(Error::Io(
                receipt
                    .decode
                    .as_ref()
                    .and_then(|decode| decode.failure_message())
                    .unwrap_or("native file read did not complete")
                    .into(),
            ));
        }
        result.working_bytes = receipt.staging_bytes
            + receipt.selection_bytes
            + receipt
                .decode
                .as_ref()
                .map_or(0, |r| r.retained_plan_requested_bytes());
        result.allocation_count += receipt
            .decode
            .as_ref()
            .map_or(0, |r| r.retained_allocation_count())
            + usize::from(receipt.staging_bytes != 0)
            + usize::from(receipt.selection_bytes != 0);
        result.allocated_bytes = result
            .allocated_bytes
            .checked_add(result.working_bytes)
            .ok_or_else(|| {
                Error::ResourceLimit("file decode allocation counter overflows".into())
            })?;
        Ok(result)
    }

    fn raster(&self, dtype: crate::DataType) -> Result<Raster<'_>> {
        unsafe {
            Raster::from_raw(
                self.pointer(),
                self.bytes,
                self.window.width,
                self.window.height,
                self.bands,
                self.window.width * self.bands * dtype.size(),
                self.bands * dtype.size(),
                dtype.size(),
                dtype,
            )
        }
    }
    pub(crate) fn pointer(&self) -> *const u8 {
        self.storage.as_bytes().as_ptr()
    }

    pub(crate) fn allocation_bytes(&self) -> usize {
        self.storage.capacity_bytes()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn into_storage(self) -> host_storage::AlignedBytes {
        self.storage
    }

    pub(crate) fn first_band(&self) -> Result<Vec<f64>> {
        let count = self.window.width * self.window.height;
        let mut nodes = Vec::new();
        nodes
            .try_reserve_exact(count)
            .map_err(|_| Error::ResourceLimit("DEM window node allocation".into()))?;
        let stride = self.sample_type.size() * self.bands;
        for index in 0..count {
            nodes.push(unsafe { self.sample_type.load(self.pointer().add(index * stride)) });
        }
        Ok(nodes)
    }
}
