// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Metadata/parser work performed once while opening an immutable file plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileOpenReceipt {
    pub path: Arc<PathBuf>,
    pub parser: &'static str,
    pub elapsed_ns: u64,
}

/// Exact storage and decode details for one file window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileWindowReceipt {
    pub path: PathBuf,
    pub parser: &'static str,
    pub storage: &'static str,
    pub image_index: usize,
    pub ifd_offset: u64,
    pub ifd_role: &'static str,
    pub window: PixelWindow,
    pub selected_blocks: usize,
    pub selected_bytes: u64,
    /// Scalar representation retained by the native decoder.
    pub sample_type: NativeSampleType,
    pub decoded_bytes: usize,
    /// Caller-visible transient codec storage charged to the byte budget.
    pub temporary_bytes: usize,
    /// Codec-internal transient storage when the adapter exposes it. `None`
    /// means the backend currently cannot report that allocation.
    pub decoder_internal_bytes: Option<usize>,
    pub decoder: &'static str,
    pub decoded_residency: &'static str,
    /// Byte order declared by the source container.
    pub source_byte_order: &'static str,
    /// Byte order of the retained native scalar buffer.
    pub decoded_byte_order: &'static str,
    /// Positive-stride layout given to the next reusable primitive.
    pub decoded_layout: &'static str,
    /// Lossless byte-order work and any later semantic numeric conversion.
    pub conversion: String,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub exact_window_is_full_image: bool,
    pub elapsed_ns: u64,
}

/// Allocation activity attributable to one completed tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileAllocationReceipt {
    pub source: &'static str,
    pub growths: u64,
    pub capacity_releases: u64,
    pub retained_bytes_after_tile: usize,
}

/// Per-stage host timing boundaries for one tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OrthorectifyTileTimings {
    pub terrain_window_ns: u64,
    pub geometry_ns: u64,
    pub sampling_ns: u64,
}

/// Full diagnostic receipt for one completed output tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyFileTileReceipt {
    /// Diagnostic requests retained before this wave, excluding wave storage.
    pub diagnostic_retained_bytes: usize,
    pub tile: OrthorectifyTile,
    pub dem_read: Option<FileWindowReceipt>,
    pub image_read: Option<FileWindowReceipt>,
    pub geometry: &'static str,
    pub sampler: &'static str,
    pub bytes: ByteBreakdown,
    pub allocation: TileAllocationReceipt,
    pub synchronization: &'static str,
    pub fallback: Option<String>,
    pub result: OrthorectifyReceipt,
    pub timings: OrthorectifyTileTimings,
}

/// A geometry probe that discovered an image ROI too large for the requested
/// budget. Its DEM I/O remains observable even though the tile was split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyPlanningProbeReceipt {
    pub tile: OrthorectifyTile,
    pub dem_read: FileWindowReceipt,
    pub image_window: Option<PixelWindow>,
    pub admitted_bytes_before_image: ByteBreakdown,
    pub required_bytes: ByteBreakdown,
    pub timings: OrthorectifyTileTimings,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrthorectifyFileCompletion {
    Complete,
    Cancelled,
    Failed,
}

/// User-visible receipt for a bounded execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyFileReceipt {
    /// Attempted DEM read not attached to a completed tile or planning probe.
    pub incomplete_dem_read: Option<FileWindowReceipt>,
    pub completion: OrthorectifyFileCompletion,
    pub budget_bytes: usize,
    pub preferred_tile: TileShape,
    pub minimum_tile: TileShape,
    pub backends: OrthorectifyBackendPolicy,
    pub allocator: OrthorectifyAllocatorPolicy,
    pub buffers: OrthorectifyBufferPolicy,
    pub image_open: FileOpenReceipt,
    pub dem_open: FileOpenReceipt,
    pub tiles: Vec<OrthorectifyFileTileReceipt>,
    pub planning_probes: Vec<OrthorectifyPlanningProbeReceipt>,
    pub completed_pixels: u64,
    /// Shared controller facts, present after successful execution preflight.
    pub controller_creation: Option<crate::io::HostMemoryInfo>,
    /// Bounded native source facts, ordered image then DEM.
    pub source_creation: Option<[crate::io::HostMemoryInfo; 2]>,
    /// Retained record requests and their peak with overlapping execution.
    pub diagnostics: Option<crate::io::HostMemoryInfo>,
    /// Maximum of the shared owner's phase peaks and completed tile bounds.
    pub peak_live_bytes: usize,
    pub allocation_growths: u64,
    pub capacity_releases: u64,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub fallback: Option<String>,
}

/// One synchronous prepared-device tile receipt. The decoder-internal byte
/// count remains visible as unknown until nvTIFF exposes its workspace size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyDeviceFileTileReceipt {
    pub diagnostic_retained_bytes: usize,
    pub tile: OrthorectifyTile,
    pub dem_read: Option<FileWindowReceipt>,
    pub image_read: Option<FileWindowReceipt>,
    pub geometry: &'static str,
    pub sampler: &'static str,
    pub bytes: ByteBreakdown,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub synchronization: &'static str,
    pub fallback: Option<String>,
    pub result: OrthorectifyReceipt,
    pub timings: OrthorectifyTileTimings,
}

/// Versioned prepared-device tile receipt with exact decoded-layout and
/// sampler-composition accounting.
///
/// Use `OrthorectifyPreparedFileExecutor::execute_detailed` for decoded strides
/// and the sampler [`ComputeReceipt`]. Basic execution retains only the fields
/// in [`OrthorectifyDeviceFileTileReceipt`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyDeviceFileTileReceiptV2 {
    pub diagnostic_retained_bytes: usize,
    pub tile: OrthorectifyTile,
    pub dem_read: Option<FileWindowReceipt>,
    pub image_read: Option<FileWindowReceipt>,
    /// Authoritative nvTIFF destination strides as
    /// `[row_bytes, pixel_bytes, band_bytes]`, or `None` for an empty ROI.
    pub decoded_image_strides: Option<[usize; 3]>,
    pub geometry: &'static str,
    pub sampler: &'static str,
    pub bytes: ByteBreakdown,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    pub synchronization: &'static str,
    pub fallback: Option<String>,
    /// Exact stride-derived CUDA sampler route and byte accounting after
    /// completion. Decode remains a separate stage in `image_read`.
    pub sampler_compute: ComputeReceipt,
    pub result: OrthorectifyReceipt,
    pub timings: OrthorectifyTileTimings,
}

impl From<OrthorectifyDeviceFileTileReceiptV2> for OrthorectifyDeviceFileTileReceipt {
    fn from(receipt: OrthorectifyDeviceFileTileReceiptV2) -> Self {
        Self {
            diagnostic_retained_bytes: receipt.diagnostic_retained_bytes,
            tile: receipt.tile,
            dem_read: receipt.dem_read,
            image_read: receipt.image_read,
            geometry: receipt.geometry,
            sampler: receipt.sampler,
            bytes: receipt.bytes,
            host_to_device_bytes: receipt.host_to_device_bytes,
            device_to_host_bytes: receipt.device_to_host_bytes,
            synchronization: receipt.synchronization,
            fallback: receipt.fallback,
            result: receipt.result,
            timings: receipt.timings,
        }
    }
}

/// Preparation diagnostics for the reusable CUDA geometry and image decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyDevicePrepareReceipt {
    pub context: usize,
    pub stream: usize,
    pub maximum_pixels: usize,
    pub coordinate_workspace_bytes_upper_bound: usize,
    pub image_decoder: &'static str,
    pub decoder_internal_bytes: Option<usize>,
    pub allocator: OrthorectifyAllocatorPolicy,
    pub elapsed_ns: u64,
}

/// Receipt for one bounded synchronous prepared-device execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyDeviceFileReceipt {
    pub incomplete_dem_read: Option<FileWindowReceipt>,
    pub completion: OrthorectifyFileCompletion,
    /// Peak-live bound for retained host buffers and active device byte ranges.
    /// Unused capacity in caller-provided device allocations and nvTIFF's
    /// unreported internal prepared workspace are explicitly excluded.
    pub budget_bytes: usize,
    pub preferred_tile: TileShape,
    pub minimum_tile: TileShape,
    pub prepare: OrthorectifyDevicePrepareReceipt,
    pub tiles: Vec<OrthorectifyDeviceFileTileReceipt>,
    pub planning_probes: Vec<OrthorectifyPlanningProbeReceipt>,
    pub completed_pixels: u64,
    pub controller_creation: Option<crate::io::HostMemoryInfo>,
    pub source_creation: Option<[crate::io::HostMemoryInfo; 2]>,
    pub diagnostics: Option<crate::io::HostMemoryInfo>,
    pub peak_live_bytes: usize,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    /// Always `None`; a different backend is never selected at runtime.
    pub fallback: Option<String>,
}

/// Versioned prepared-device execution receipt with detailed tile layout and
/// sampler-composition accounting.
///
/// Returned by `OrthorectifyPreparedFileExecutor::execute_detailed`;
/// conversion to [`OrthorectifyDeviceFileReceipt`] preserves construction facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthorectifyDeviceFileReceiptV2 {
    pub incomplete_dem_read: Option<FileWindowReceipt>,
    pub completion: OrthorectifyFileCompletion,
    /// Peak-live bound for retained host buffers and active device byte ranges.
    /// Unused capacity in caller-provided device allocations and nvTIFF's
    /// unreported internal prepared workspace are explicitly excluded.
    pub budget_bytes: usize,
    pub preferred_tile: TileShape,
    pub minimum_tile: TileShape,
    pub prepare: OrthorectifyDevicePrepareReceipt,
    pub tiles: Vec<OrthorectifyDeviceFileTileReceiptV2>,
    pub planning_probes: Vec<OrthorectifyPlanningProbeReceipt>,
    pub completed_pixels: u64,
    pub controller_creation: Option<crate::io::HostMemoryInfo>,
    pub source_creation: Option<[crate::io::HostMemoryInfo; 2]>,
    pub diagnostics: Option<crate::io::HostMemoryInfo>,
    pub peak_live_bytes: usize,
    pub host_to_device_bytes: usize,
    pub device_to_host_bytes: usize,
    /// Sum of the completed per-tile sampler receipts. These counters exclude
    /// decode and geometry because those stages are reported separately.
    pub sampler_layout_conversion_bytes: usize,
    pub sampler_copy_bytes: usize,
    pub sampler_device_to_device_transfer_bytes: usize,
    /// Always `None`; a different backend is never selected at runtime.
    pub fallback: Option<String>,
}

impl From<OrthorectifyDeviceFileReceiptV2> for OrthorectifyDeviceFileReceipt {
    fn from(receipt: OrthorectifyDeviceFileReceiptV2) -> Self {
        let mut receipt = receipt;
        let tiles = std::mem::take(&mut receipt.tiles)
            .into_iter()
            .map(Into::into)
            .collect();
        Self::with_tiles(receipt, tiles)
    }
}

impl OrthorectifyDeviceFileReceipt {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fn with_tiles(
        receipt: OrthorectifyDeviceFileReceiptV2,
        tiles: Vec<OrthorectifyDeviceFileTileReceipt>,
    ) -> Self {
        Self {
            incomplete_dem_read: receipt.incomplete_dem_read,
            completion: receipt.completion,
            budget_bytes: receipt.budget_bytes,
            preferred_tile: receipt.preferred_tile,
            minimum_tile: receipt.minimum_tile,
            prepare: receipt.prepare,
            tiles,
            planning_probes: receipt.planning_probes,
            completed_pixels: receipt.completed_pixels,
            controller_creation: receipt.controller_creation,
            source_creation: receipt.source_creation,
            diagnostics: receipt.diagnostics,
            peak_live_bytes: receipt.peak_live_bytes,
            host_to_device_bytes: receipt.host_to_device_bytes,
            device_to_host_bytes: receipt.device_to_host_bytes,
            fallback: receipt.fallback,
        }
    }
}

#[derive(Debug)]
pub struct OrthorectifyDeviceFileError {
    pub error: Error,
    pub receipt: Box<OrthorectifyDeviceFileReceipt>,
}

impl fmt::Display for OrthorectifyDeviceFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.error)
    }
}

impl std::error::Error for OrthorectifyDeviceFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

pub type OrthorectifyDeviceFileResult<T> = std::result::Result<T, OrthorectifyDeviceFileError>;

/// Error and partial detailed receipt returned by
/// `OrthorectifyPreparedFileExecutor::execute_detailed`.
#[derive(Debug)]
pub struct OrthorectifyDeviceFileErrorV2 {
    pub error: Error,
    pub receipt: Box<OrthorectifyDeviceFileReceiptV2>,
}

impl fmt::Display for OrthorectifyDeviceFileErrorV2 {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.error)
    }
}

impl std::error::Error for OrthorectifyDeviceFileErrorV2 {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

impl From<OrthorectifyDeviceFileErrorV2> for OrthorectifyDeviceFileError {
    fn from(error: OrthorectifyDeviceFileErrorV2) -> Self {
        Self {
            error: error.error,
            receipt: Box::new((*error.receipt).into()),
        }
    }
}

pub type OrthorectifyDeviceFileResultV2<T> = std::result::Result<T, OrthorectifyDeviceFileErrorV2>;

/// Caller-owned device storage reused across the prepared file schedule.
/// No allocation callback is retained and no allocator is invoked implicitly.
#[cfg(feature = "cuda")]
pub struct OrthorectifyCudaFileArena<'a> {
    terrain: *mut std::ffi::c_void,
    terrain_extent_bytes: usize,
    scratch: *mut std::ffi::c_void,
    scratch_extent_bytes: usize,
    image: *mut std::ffi::c_void,
    image_extent_bytes: usize,
    image_strides: Option<[usize; 3]>,
    status: *mut u8,
    status_extent_bytes: usize,
    validity: *mut u8,
    validity_extent_bytes: usize,
    _owner: std::marker::PhantomData<&'a mut [u8]>,
    _not_send_or_sync: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(feature = "cuda")]
impl OrthorectifyCudaFileArena<'_> {
    /// Describe disjoint caller-owned device allocations.
    ///
    /// # Safety
    /// Every non-null pointer must name writable memory in the current CUDA
    /// context for the returned lifetime. The arena must be used exclusively
    /// and released only after the synchronous executor call returns. Its
    /// allocations must be mutually disjoint and overlap no executor output
    /// or in-flight operation. Aliasing is not checked.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw<'a>(
        terrain: *mut std::ffi::c_void,
        terrain_extent_bytes: usize,
        scratch: *mut std::ffi::c_void,
        scratch_extent_bytes: usize,
        image: *mut std::ffi::c_void,
        image_extent_bytes: usize,
        status: *mut u8,
        status_extent_bytes: usize,
        validity: *mut u8,
        validity_extent_bytes: usize,
    ) -> Result<OrthorectifyCudaFileArena<'a>> {
        for (name, pointer, extent) in [
            ("terrain", terrain, terrain_extent_bytes),
            ("scratch", scratch, scratch_extent_bytes),
            ("image", image, image_extent_bytes),
            ("status", status.cast(), status_extent_bytes),
        ] {
            if pointer.is_null() || extent == 0 {
                return Err(Error::Buffer(format!(
                    "CUDA file arena {name} allocation is null or empty"
                )));
            }
        }
        if validity.is_null() != (validity_extent_bytes == 0) {
            return Err(Error::Buffer(
                "CUDA file arena validity pointer and extent disagree".into(),
            ));
        }
        let allocations = [
            ("terrain", terrain, terrain_extent_bytes),
            ("scratch", scratch, scratch_extent_bytes),
            ("image", image, image_extent_bytes),
            ("status", status.cast(), status_extent_bytes),
            ("validity", validity.cast(), validity_extent_bytes),
        ];
        for (name, pointer, extent) in allocations {
            (pointer as usize).checked_add(extent).ok_or_else(|| {
                Error::Buffer(format!(
                    "CUDA file arena {name} address range overflows usize"
                ))
            })?;
        }
        Ok(OrthorectifyCudaFileArena {
            terrain,
            terrain_extent_bytes,
            scratch,
            scratch_extent_bytes,
            image,
            image_extent_bytes,
            image_strides: None,
            status,
            status_extent_bytes,
            validity,
            validity_extent_bytes,
            _owner: std::marker::PhantomData,
            _not_send_or_sync: std::marker::PhantomData,
        })
    }

    /// Use these authoritative byte strides for every image ROI decoded into
    /// the reusable image allocation. Strides, not a caller label, determine
    /// the exact [`Layout`]. The prepared nvTIFF lane accepts only BIP; the
    /// executor validates that restriction and the full addressed extent once
    /// the geometry phase discovers each exact ROI. The native staged decoder
    /// requires tightly packed C1 rows; its unused band stride stays positive
    /// and sample aligned.
    ///
    /// Without explicit strides, each ROI uses tightly packed BIP storage.
    pub fn with_image_strides(
        mut self,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
    ) -> Result<Self> {
        if row_stride_bytes == 0 || pixel_stride_bytes == 0 || band_stride_bytes == 0 {
            return Err(Error::Buffer(
                "CUDA image ROI strides must be positive".into(),
            ));
        }
        self.image_strides = Some([row_stride_bytes, pixel_stride_bytes, band_stride_bytes]);
        Ok(self)
    }

    pub const fn image_strides(&self) -> Option<[usize; 3]> {
        self.image_strides
    }
}

/// Full destination device raster written tile-by-tile by the prepared file
/// executor. Status and optional validity are copied to caller-owned host
/// buffers at each tile boundary.
#[cfg(feature = "cuda")]
pub struct OrthorectifyCudaFileOutput<'a> {
    data: *mut std::ffi::c_void,
    extent_bytes: usize,
    width: usize,
    height: usize,
    bands: usize,
    row_stride: usize,
    pixel_stride: usize,
    band_stride: usize,
    dtype: DataType,
    _owner: std::marker::PhantomData<&'a mut [u8]>,
    _not_send_or_sync: std::marker::PhantomData<std::rc::Rc<()>>,
}

#[cfg(feature = "cuda")]
impl OrthorectifyCudaFileOutput<'_> {
    /// # Safety
    /// The pointer and extent must describe exclusively writable device memory
    /// in the prepared CUDA context for the returned lifetime.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn from_raw<'a>(
        data: *mut std::ffi::c_void,
        extent_bytes: usize,
        width: usize,
        height: usize,
        bands: usize,
        row_stride: usize,
        pixel_stride: usize,
        band_stride: usize,
        dtype: DataType,
    ) -> Result<OrthorectifyCudaFileOutput<'a>> {
        crate::raster::validate_layout(
            data as usize,
            extent_bytes,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
        )?;
        Ok(OrthorectifyCudaFileOutput {
            data,
            extent_bytes,
            width,
            height,
            bands,
            row_stride,
            pixel_stride,
            band_stride,
            dtype,
            _owner: std::marker::PhantomData,
            _not_send_or_sync: std::marker::PhantomData,
        })
    }
}

/// An execution error paired with all receipts completed before the failure.
#[derive(Debug)]
pub struct OrthorectifyFileError {
    pub error: Error,
    pub receipt: Box<OrthorectifyFileReceipt>,
}

impl fmt::Display for OrthorectifyFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.error)
    }
}

impl std::error::Error for OrthorectifyFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

pub type OrthorectifyFileResult<T> = std::result::Result<T, OrthorectifyFileError>;
