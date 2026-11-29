// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Safe dataset inspection and native TIFF read planning.
//!
//! [`Dataset`] is the ordinary Rust owner. [`RasterSource`] remains available
//! as the compatibility name used by the original API. Metadata returned by
//! this module owns every variable-length value, so it never borrows parser
//! scratch or exposes container-owned pointers.

use crate::memory::RasterViewMut;
use crate::{Error, RasterMut, Result};
use std::path::Path;

pub use crate::read_batch::{
    BackendPolicy, ReadBatchCompletion, ReadBatchMemoryInfo, ReadBatchMemoryResource,
    ReadBatchPlan, ReadBatchReceipt, ReadCancellation, ReadDestinationSpec, ReadPolicy,
    ReadRequest, ReadRequestSpec, ReadResult, ReadStatus, ReadWorkerSelection,
};
pub use crate::tiff::{NativeRasterMut, NativeSampleType, RasterSource, SourceInfo};

pub(crate) mod catalog;
mod dataset_info;
pub(crate) mod gdal_metadata;
mod georef;
pub(crate) mod host_memory;
mod image;
pub(crate) mod masks;
mod read_plan;
mod sampling;
mod values;
pub use host_memory::HostMemoryInfo;

pub use catalog::{
    BandText, MetadataAvailability, MetadataCatalog, MetadataDomain, MetadataDomainKind,
    MetadataItem, MetadataOrigin,
};
pub use dataset_info::DatasetInfo;
pub(crate) use dataset_info::ParsedDatasetInfo;
pub(crate) use georef::GuardedGeoreference;
pub use georef::{Crs, CrsKind, Georeference};
pub use image::{ImageInfo, SupportStatus};
#[cfg(feature = "cuda")]
pub use masks::cuda_compute::{
    enqueue_any_valid, enqueue_unpack, CudaMaskExecution, CudaMaskInput, CudaMaskReadExecution,
    CudaMaskReadReceipt, CudaMaskSampling,
};
#[cfg(feature = "cuda")]
pub use masks::cuda_finish::{CudaPixelFillMode, CudaPixelFinishInput};
#[cfg(feature = "cuda")]
pub use masks::cuda_pack::enqueue_pack;
pub use masks::{BandMaskInfo, MaskGrid, MaskReadPlan, MaskSourceKind};
pub use read_plan::{Backend, Conversion, IoStrategy, PlanStatus, ReadPlan};
#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
pub(crate) use sampling::normalize_sampling;
pub use sampling::{ReadSampling, ScalarReadReceipt};
pub use values::{
    BandInfo, BlockLayout, ByteOrder, ColorInterpretation, Compression, ContainerFormat, ImageRole,
    MetadataValue, PhotometricInterpretation, PixelInterpretation, PlanarConfiguration,
    SampleFormat, SampleType, Window,
};

/// Safe RAII owner for one native raster dataset.
pub struct Dataset {
    source: RasterSource,
}

impl Dataset {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache_capacity(path, 0)
    }

    pub fn open_with_cache_capacity(
        path: impl AsRef<Path>,
        cache_capacity_bytes: usize,
    ) -> Result<Self> {
        let source = RasterSource::open_with_cache_capacity(path, cache_capacity_bytes)?;
        Ok(Self { source })
    }

    /// Opens uncached TIFF metadata under the native allocation admission.
    /// Retained input is charged while opening and querying metadata. It is
    /// separate from this source's retained bytes in [`HostMemoryInfo`].
    pub fn open_with_memory_budget(
        path: impl AsRef<Path>,
        budget_bytes: usize,
        retained_input_bytes: usize,
    ) -> Result<Self> {
        Ok(Self {
            source: RasterSource::open_with_memory_budget(
                path,
                budget_bytes,
                retained_input_bytes,
            )?,
        })
    }

    pub fn source_memory_info(&self) -> Result<Option<HostMemoryInfo>> {
        self.source.source_memory_info()
    }

    pub fn path(&self) -> &Path {
        self.source.dataset_info().path()
    }

    pub fn info(&self) -> &DatasetInfo {
        self.source.dataset_info()
    }

    pub fn image_info(&self, index: usize) -> Result<&ImageInfo> {
        self.info().image(index).ok_or_else(|| {
            Error::InvalidArgument(format!("TIFF image index {index} is unavailable"))
        })
    }

    pub fn georeference(&self) -> &Georeference {
        self.info().georeference()
    }

    pub fn plan_read(
        &self,
        image_index: usize,
        window: Window,
        destination: &RasterViewMut<'_>,
    ) -> Result<ReadPlan> {
        self.source.plan_read_into(image_index, window, destination)
    }

    /// Plans a convenience allocation using tightly packed BIP host storage.
    /// Caller-provided outputs must instead use [`Self::plan_read`].
    pub fn plan_read_default(&self, image_index: usize, window: Window) -> Result<ReadPlan> {
        self.source.plan_read_default(image_index, window)
    }

    pub fn plan_read_native_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &NativeRasterMut<'_>,
    ) -> Result<ReadPlan> {
        self.source
            .plan_read_native_into(image_index, window, destination)
    }

    /// Builds an immutable same-dataset native TIFF batch plan. Destination
    /// addresses are supplied only at execution, so a plan can be reused with
    /// identically shaped and strided caller-owned buffers.
    pub fn plan_reads(
        &self,
        requests: &[ReadRequestSpec],
        policy: ReadPolicy,
    ) -> Result<ReadBatchPlan> {
        self.source.plan_reads(requests, policy)
    }

    /// Executes one native submission into caller-owned outputs. Cancellation
    /// is observed only between the plan's atomic sub-batches.
    pub fn read_many_into(
        &self,
        plan: &ReadBatchPlan,
        requests: &mut [ReadRequest<'_>],
        results: &mut [ReadResult],
        cancellation: Option<&ReadCancellation>,
    ) -> Result<ReadBatchReceipt> {
        self.source
            .read_many_into(plan, requests, results, cancellation)
    }

    /// Reads into the canonical validated typed memory view.
    pub fn read_into(
        &self,
        image_index: usize,
        window: Window,
        destination: &mut RasterViewMut<'_>,
    ) -> Result<()> {
        self.source.read_into(image_index, window, destination)
    }

    pub fn read_host(
        &self,
        image_index: usize,
        window: Window,
        destination: &mut RasterMut<'_>,
    ) -> Result<()> {
        self.source
            .read_host(image_index, window.as_array(), destination)
    }

    pub fn read_native_host(
        &self,
        image_index: usize,
        window: Window,
        destination: &mut NativeRasterMut<'_>,
    ) -> Result<()> {
        self.source
            .read_native_host(image_index, window.as_array(), destination)
    }

    /// Synchronous selected-image scalar sampling at source dtype. Band indexes
    /// are one-based; destination strides and lifetime remain caller-owned.
    #[allow(clippy::too_many_arguments)]
    pub fn read_window_into(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        destination: &mut NativeRasterMut<'_>,
        policy: ReadPolicy,
        cancellation: Option<&ReadCancellation>,
    ) -> Result<ScalarReadReceipt> {
        self.source.read_window_into(
            image_index,
            geometry,
            interpolation,
            indexes,
            destination,
            policy,
            cancellation,
        )
    }

    /// Opens a validated replacement snapshot; existing source owners remain live.
    pub fn reopen(&self) -> Result<Self> {
        Ok(Self {
            source: self.source.reopen()?,
        })
    }

    pub fn plan_masks(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        memory_budget_bytes: usize,
    ) -> Result<MaskReadPlan<'_>> {
        self.source.plan_masks(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            memory_budget_bytes,
        )
    }

    pub fn mask_sources(&self, image_index: usize) -> Result<Vec<BandMaskInfo>> {
        self.source.mask_sources(image_index)
    }

    /// Synchronous nearest masks. Selection is one-based; dataset combination
    /// uses all bands and requires a one-band uint8 destination and no indexes.
    #[allow(clippy::too_many_arguments)]
    pub fn read_masks_into(
        &self,
        image_index: usize,
        geometry: crate::ReadGeometryRequest,
        interpolation: crate::Interpolation,
        indexes: Option<&[u32]>,
        dataset_mask: bool,
        destination: &mut NativeRasterMut<'_>,
        memory_budget_bytes: usize,
    ) -> Result<()> {
        self.source.read_masks_into(
            image_index,
            geometry,
            interpolation,
            indexes,
            dataset_mask,
            destination,
            memory_budget_bytes,
        )
    }

    pub fn explain_json(&self) -> String {
        self.source.explain_json()
    }

    pub fn plan_read_json(
        &self,
        image_index: usize,
        window: Window,
        destination: &RasterViewMut<'_>,
    ) -> Result<String> {
        self.source
            .plan_read_json_into(image_index, window, destination)
    }

    pub fn plan_read_json_default(&self, image_index: usize, window: Window) -> Result<String> {
        self.source.plan_read_json(image_index, window.as_array())
    }

    pub fn as_raster_source(&self) -> &RasterSource {
        &self.source
    }

    pub fn into_raster_source(self) -> RasterSource {
        self.source
    }
}

impl AsRef<RasterSource> for Dataset {
    fn as_ref(&self) -> &RasterSource {
        self.as_raster_source()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_rejects_empty_and_overflowing_extents() {
        assert!(Window::new(0, 0, 0, 1).is_err());
        assert!(Window::new(0, 0, 1, 0).is_err());
        assert!(Window::new(usize::MAX, 0, 1, 1).is_err());
        assert!(Window::new(0, usize::MAX, 1, 1).is_err());
        assert_eq!(Window::new(2, 3, 4, 5).unwrap().as_array(), [2, 3, 4, 5]);
    }
}
