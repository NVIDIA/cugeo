// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(feature = "cuda")]
pub mod cuda_compute;
#[cfg(feature = "cuda")]
pub mod cuda_finish;
#[cfg(feature = "cuda")]
mod cuda_internal;
#[cfg(feature = "cuda")]
pub mod cuda_pack;
#[cfg(feature = "cuda")]
mod cuda_storage;
pub(crate) mod discovery;

/// Resolved validity source, independent of executor availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum MaskSourceKind {
    AllValid = 0,
    Nodata = 1,
    Alpha = 2,
    Internal = 3,
    External = 4,
}

/// One band's resolved mask. Band indexes are zero-based. Storage image and
/// band identify this dataset for internal/nodata/alpha sources, and its owned
/// sidecar for external sources. Flags use GDAL's 1/2/4/8 mask bits. Nodata is
/// normalized in the source sample domain; raw declarations remain metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandMaskInfo {
    pub kind: MaskSourceKind,
    pub flags: u32,
    pub storage_image: usize,
    pub storage_band: usize,
    pub nodata: Option<f64>,
}

/// One resolved mask's storage grid. Scale maps selected-image pixel corners
/// into storage-image corners; source is its checked decode ROI, including base
/// fallback when an associated mask overview is absent.
#[derive(Clone, Copy, Debug)]
pub struct MaskGrid {
    pub width: usize,
    pub height: usize,
    pub scale: [f64; 2],
    pub source: Option<super::Window>,
}

/// Immutable nearest mask plan borrowing the source snapshot and its retained
/// sidecars. Keep the plan/source alive through execution and failure draining.
/// Selection is zero-based, ordered and repeated; dataset combination follows
/// sampling. Grids and source records share the selected image's band order.
pub struct MaskReadPlan<'source> {
    pub(crate) source: &'source super::RasterSource,
    pub(crate) image_index: usize,
    pub(crate) sampling: super::ReadSampling,
    pub(crate) sources: Vec<BandMaskInfo>,
    pub(crate) grids: Vec<MaskGrid>,
    pub(crate) selection: Vec<usize>,
    pub(crate) dataset_mask: bool,
    pub(crate) retained_host_bytes: usize,
}

impl MaskReadPlan<'_> {
    /// Read and sample one resolved external UInt8 UNCOMPRESSED mask band.
    /// `band` is a zero-based source-image band; presentation uses this plan's
    /// ordered/repeated selection. This stage adds no ordinary reader admission.
    /// Native block/ROI facts govern encoded reads and device row assembly;
    /// nearest sampling uses this plan's selected-image geometry. Intermediate
    /// byte validity is preserved. Dataset combination follows sampling.
    /// Compressed or unqualified storage refuses before I/O/submission.
    /// Caller-owned preallocated device and host-ready pinned resources are
    /// retained through completion. Budgets charge output backing, full
    /// registered resource extents and native plan/execution records; caller
    /// resource controls and opaque driver/provider costs are separate.
    ///
    /// # Safety
    /// Output is disjoint writable CUDA memory in the current context; its
    /// producer precedes `stream`. Context, stream and backing owners outlive
    /// execution close. No alias check, migration or host decode occurs.
    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_external_cuda<'a>(
        &self,
        band: usize,
        destination: crate::tiff::NativeDeviceRasterMut<'a>,
        context: usize,
        stream: usize,
        retained_device_bytes: usize,
        device_resource: crate::memory_resource::MemoryResource,
        pinned_resource: crate::memory_resource::MemoryResource,
        budget: usize,
    ) -> crate::Result<cuda_compute::CudaMaskReadExecution<'a>> {
        cuda_storage::enqueue(
            self,
            band,
            destination,
            context,
            stream,
            retained_device_bytes,
            device_resource,
            pinned_resource,
            budget,
        )
    }

    pub fn sampling(&self) -> super::ReadSampling {
        self.sampling
    }
    pub fn sources(&self) -> &[BandMaskInfo] {
        &self.sources
    }
    pub fn grids(&self) -> &[MaskGrid] {
        &self.grids
    }
    pub fn selection(&self) -> &[usize] {
        &self.selection
    }
    pub fn is_dataset_mask(&self) -> bool {
        self.dataset_mask
    }
    /// Whether the resolved dataset presentation combines sampled masks with
    /// any-valid OR. Direct dataset masks preserve intermediate byte values.
    pub fn combines_dataset_masks(&self) -> bool {
        self.dataset_mask && self.selection.len() > 1
    }
    pub fn image_index(&self) -> usize {
        self.image_index
    }

    /// Allocated source/grid/selection record storage, excluding the source
    /// snapshot and caller outputs. Execution adds decoded and mask workspace.
    pub fn retained_host_bytes(&self) -> usize {
        self.retained_host_bytes
    }

    pub(crate) fn known_host_bytes(&self) -> crate::Result<usize> {
        [
            (self.sources.capacity(), std::mem::size_of::<BandMaskInfo>()),
            (self.grids.capacity(), std::mem::size_of::<MaskGrid>()),
            (self.selection.capacity(), std::mem::size_of::<usize>()),
        ]
        .into_iter()
        .try_fold(std::mem::size_of::<Self>(), |total, (count, size)| {
            count
                .checked_mul(size)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| {
                    crate::Error::ResourceLimit("mask plan record bytes overflow".into())
                })
        })
    }

    /// Borrows the resolved storage owner for one source-image band. External
    /// sources borrow this plan's retained sidecar rather than rediscovering it.
    pub fn storage(&self, band: usize) -> crate::Result<&super::RasterSource> {
        let source = self
            .sources
            .get(band)
            .ok_or_else(|| crate::Error::InvalidArgument("mask plan band out of range".into()))?;
        self.source.mask_storage(source)
    }
}

impl MaskReadPlan<'_> {
    pub(crate) fn admit_cuda_all_valid(&self) -> crate::Result<()> {
        let geometry = self.sampling.geometry;
        if self.image_index != 0
            || self.sampling.interpolation != crate::Interpolation::Nearest
            || geometry.boundless
            || geometry.requested != geometry.effective
            || geometry.requested.iter().any(|v| v.fract() != 0.0)
            || self
                .sources
                .iter()
                .any(|v| v.kind != MaskSourceKind::AllValid)
        {
            return Err(crate::Error::Unsupported(
                "missing capability: CUDA mask source or composed pixel/mask grid".into(),
            ));
        }
        if geometry.output_shape.contains(&0) {
            return Ok(());
        }
        #[cfg(all(feature = "cuda", feature = "nvtiff"))]
        crate::nvtiff::validate_qualified_nvtiff_dataset(self.source.dataset_info())?;
        let roi = self.sampling.source.ok_or_else(|| {
            crate::Error::Unsupported("missing capability: empty mask storage footprint".into())
        })?;
        if [roi.height(), roi.width()] != geometry.output_shape {
            return Err(crate::Error::Unsupported(
                "missing capability: composed ordinary pixel/mask sampling".into(),
            ));
        }
        #[cfg(all(feature = "cuda", not(feature = "nvtiff")))]
        {
            Err(crate::Error::Unsupported(
                "missing capability: ordinary TIFF mask/pixel pair requires nvTIFF".into(),
            ))
        }
        #[cfg(not(all(feature = "cuda", not(feature = "nvtiff"))))]
        {
            Ok(())
        }
    }
}

#[cfg(feature = "cuda")]
impl MaskReadPlan<'_> {
    pub(crate) fn admit_internal_cuda(&self, band: usize) -> crate::Result<()> {
        cuda_internal::admit(self, band).map(|_| ())
    }
    pub(crate) unsafe fn cuda_storage_requirements(
        &self,
        band: usize,
        output: &crate::tiff::NativeDeviceRaster<'_>,
        retained_device_bytes: usize,
        budget: usize,
    ) -> crate::Result<[usize; 3]> {
        let source = self
            .sources
            .get(band)
            .ok_or_else(|| crate::Error::InvalidArgument("mask plan band out of range".into()))?;
        match source.kind {
            MaskSourceKind::Internal => {
                Ok(
                    cuda_internal::prepare(self, band, output, retained_device_bytes, budget)?
                        .requirements(),
                )
            }
            MaskSourceKind::External => {
                Ok(
                    cuda_storage::prepare(self, band, output, retained_device_bytes, budget)?
                        .requirements(),
                )
            }
            _ => Err(crate::Error::InvalidArgument(
                "mask has no storage stage".into(),
            )),
        }
    }

    /// Enqueue proven all-valid masks for a bounded in-bounds integer window
    /// without resizing, paired with a qualified native image profile.
    /// Other source/geometry rows return Unsupported before submission. Dataset output is one band; band output preserves selection.
    /// `retained_device_bytes` charges the complete caller backing allocation.
    ///
    /// # Safety
    /// Output and its entire backing owner remain live in `context` through
    /// successful execution close. Prior writes precede this work on `stream`.
    /// Writable samples are disjoint; no alias checking or migration occurs.
    pub unsafe fn enqueue_all_valid_cuda<'a>(
        &self,
        destination: crate::tiff::NativeDeviceRasterMut<'a>,
        context: usize,
        stream: usize,
        retained_device_bytes: usize,
        budget: usize,
    ) -> crate::Result<cuda_compute::CudaMaskReadExecution<'a>> {
        cuda_compute::enqueue_all_valid(
            self,
            destination,
            context,
            stream,
            retained_device_bytes,
            budget,
        )
    }
    /// Read one resolved UNCOMPRESSED internal mask into its native storage ROI
    /// as uint8 0/255. This storage stage does not admit ordinary pixel/mask
    /// composition. Source association and block/crop geometry come from the
    /// native plan. Compressed bit storage returns Unsupported before I/O.
    /// Device and pinned resources must be preallocated with host-ready backing;
    /// allocation performs no host readiness wait. The execution retains both.
    /// Packed I/O finishes before output submission. Budgets charge output
    /// backing, originally registered resource allocation extents and requested
    /// Rust records. Caller-created resource controls and opaque allocator/event/
    /// driver costs are separate; retention outside registered regions is unmeasured.
    ///
    /// # Safety
    /// The current context and stream remain live through successful close.
    /// Output backing is disjoint and writable through completion; producers
    /// precede this stream. No alias checking or device migration occurs.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_internal_storage_cuda<'a>(
        &self,
        band: usize,
        destination: crate::tiff::NativeDeviceRasterMut<'a>,
        context: usize,
        stream: usize,
        retained_device_bytes: usize,
        device_resource: crate::memory_resource::MemoryResource,
        pinned_resource: crate::memory_resource::MemoryResource,
        budget: usize,
    ) -> crate::Result<cuda_compute::CudaMaskReadExecution<'a>> {
        cuda_internal::enqueue(
            self,
            band,
            destination,
            context,
            stream,
            retained_device_bytes,
            device_resource,
            pinned_resource,
            budget,
        )
    }
}
