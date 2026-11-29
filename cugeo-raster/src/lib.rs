// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! cugeo-raster's Rust-owned raster planning, portable execution, and C ABI core.
//!
//! Start with [`io`] for datasets and batch reads, [`memory`] for raster views
//! and layout copies, and [`warp`] for affine or CRS sampling. Advanced
//! temporal composition, file workflows, and typed observations are indexed
//! by [`composite`], [`pipeline`], and [`diagnostics`]. CUDA and
//! orthorectification namespaces appear only when their owning features are
//! enabled.

#[cfg(test)]
mod test_alloc;

mod band_selection;
#[cfg(all(test, feature = "cuda", feature = "nvtiff", feature = "nvimagecodec"))]
mod codec_compute_qualification;
#[cfg(any(feature = "nvtiff", feature = "nvimagecodec"))]
mod codec_error;
#[cfg(all(test, feature = "cuda"))]
mod codec_test_support;
pub mod composite;
#[cfg(feature = "cuda")]
mod composite_cuda;
mod composite_cuda_ffi;
pub mod composite_pipeline;
#[cfg(feature = "cuda")]
pub mod cuda;

mod cugeo_proj;
#[cfg(all(test, feature = "cuda", feature = "nvtiff", feature = "nvimagecodec"))]
mod decode_affine_benchmark;
#[cfg(feature = "cuda")]
mod device_read;
pub mod diagnostics;
mod error;
mod ffi;
pub mod geolocation;
mod hgt;
mod immutable;
pub use immutable::FileIdentity;
pub mod io;
mod jpeg2000;
#[cfg(feature = "nvjpeg2k")]
mod jpeg2000_affine;
#[cfg(feature = "nvjpeg2k")]
mod jpeg2000_batch;
#[cfg(any(test, feature = "nvjpeg2k"))]
mod jpeg2000_batch_accounting;
#[cfg(feature = "nvjpeg2k")]
mod jpeg2000_pool;
mod jpeg2000_prepared;
mod layout_copy;
#[cfg(feature = "cuda")]
mod layout_cuda;
mod mapped_file;
#[cfg(feature = "cuda")]
pub use mapped_file::FileWarpCudaExecution;
pub use mapped_file::{
    FileWarp, FileWarpError, FileWarpOptions, FileWarpReceipt, FileWarpSource, FileWarpWave,
};
pub mod memory;
pub mod memory_resource;
#[cfg(feature = "nvcomp")]
mod nvcomp_deflate;
#[cfg(feature = "nvimagecodec")]
mod nvimagecodec;
#[cfg(feature = "nvjpeg2k")]
mod nvjpeg2k;
#[cfg(any(test, feature = "nvjpeg2k"))]
mod nvjpeg2k_error;
#[cfg(feature = "nvtiff")]
mod nvtiff;
#[cfg(feature = "orthorect")]
pub mod ortho;
#[cfg(all(feature = "cuda", feature = "orthorect"))]
mod ortho_cuda;
#[cfg(feature = "orthorect")]
pub mod ortho_pipeline;
mod ortho_vertical;
pub mod pipeline;
pub mod point_sampling;
mod process_affinity;
pub mod raster_grid;

mod crs;
#[path = "../extensions/mod.rs"]
pub mod extensions;
mod proj_abi;
mod raster;
mod read_batch;
pub mod reducer;
mod rpc;
mod rpc_correction;
mod rpc_metadata;
mod rpc_transform;
mod rpc_uncertainty;
#[cfg(feature = "cuda")]
mod rpc_uncertainty_cuda;
mod rpc_unicode;
mod runtime_facts;
#[cfg(feature = "cuda")]
mod sample_minimum_cuda;
mod scene;
pub mod scheduler;
mod sensor;
mod sentinel2;
pub use sentinel2::{
    Sentinel2AssetDescriptor, Sentinel2AssetKind, Sentinel2AssetView, Sentinel2BandDescriptor,
    Sentinel2BandMetadata, Sentinel2BandView, Sentinel2Conversion, Sentinel2Grid, Sentinel2Level,
    Sentinel2Product, Sentinel2Reader, Sentinel2SourceOffset, Sentinel2Subdataset,
    Sentinel2SubdatasetId, Sentinel2SubdatasetSelector,
};
mod terrain;
pub use hgt::{HgtIndex, HgtTile};
mod tiff;
pub mod warp;
pub mod window;

pub use composite::{
    CandidateStatus, CompositeCandidate, CompositeCandidateValues, CompositeDispatchReceipt,
    CompositeDispatchRoute, CompositeHostSession, CompositeOutputMut, CompositePixelStatus,
    CompositePlan, CompositePolicy, CompositeRasterLayoutReceipt, CompositeRasterOutputMut,
    CompositeReceipt, CompositeStateLayout, CompositeStatusOutputMut, CompositeTile,
    DuplicateScenePolicy, GridSchema, HostSessionState, OutputProducts, RasterSchema,
    RejectionCounts, SceneOrderPolicy, UpstreamFailurePolicy,
};
#[cfg(feature = "cuda")]
pub use composite_cuda::{
    CompositeCudaSession, CompositeExecution, CompositePrepared,
    CudaCandidate as CompositeCudaCandidate, CudaOutput as CompositeCudaOutput, CudaScratchLayout,
    CudaSessionState as CompositeCudaSessionState,
};

pub use cugeo_proj::{ReprojectHostCoordinates, ReprojectHostScratchLayout, ReprojectPlan};
pub use error::{Error, Result};
pub use io::{ColorInterpretation, Crs, CrsKind, Dataset, PixelInterpretation, Window};
pub use jpeg2000::{
    Jpeg2000BandMetadata, Jpeg2000ContainerKind, Jpeg2000Info, Jpeg2000MetadataAuthority,
    Jpeg2000Source, Jpeg2000WriteMetadata,
};
#[cfg(feature = "nvjpeg2k")]
pub use jpeg2000_affine::{
    Jpeg2000AffineExecution, Jpeg2000AffineExecutionReceipt, Jpeg2000AffinePlan,
    Jpeg2000AffinePrepareReceipt, Jpeg2000AffinePrepared, Jpeg2000AffineSubmission,
};
pub use jpeg2000_prepared::{
    Jpeg2000BackendPolicy, Jpeg2000DestinationSpec, Jpeg2000ImageSpec, Jpeg2000PrepareOptions,
    Jpeg2000PreparedReadSpec, Jpeg2000ReferenceGrid, Jpeg2000RejectionReason,
    Jpeg2000ResolutionBounds, Jpeg2000ScratchLimit, Jpeg2000Selection,
    JPEG2000_PREPARED_CONTRACT_VERSION,
};
pub use layout_copy::{
    copy_layout_host, LayoutCopyBackend, LayoutCopyPath, LayoutCopyReceipt, PreparedLayoutCopyHost,
    PreparedLayoutCopyMemoryInfo, PreparedLayoutCopyOptions, PreparedLayoutCopyPolicy,
    PreparedLayoutCopyReceipt, PreparedLayoutCopyRoute,
};
#[cfg(feature = "cuda")]
pub use layout_cuda::{
    CudaBipAllocation, CudaBipAllocationPlan, CudaLayoutCopyExecution, CudaLayoutCopyPath,
    CudaLayoutCopyPrepared, CudaLayoutCopyReceipt, CudaLayoutMemoryResource,
};
pub use memory::{RasterView, RasterViewMut};
pub use memory_resource::{
    MemoryAdmission, MemoryAdmissionInfo, MemoryAdmissionLease, MemoryAdmissionResult,
    MemoryCallbacks, MemoryResource, MemoryResourceInfo, MemoryResourceKind, MemoryResourceOptions,
    PreallocatedMemory,
};
#[cfg(feature = "rmm")]
pub use memory_resource::{RmmResourceInfo, RmmResourceOptions};
#[cfg(feature = "nvcomp")]
pub use nvcomp_deflate::{
    DeflateTiffPending, DeflateTiffReader, DeflateTiffReaderOptions, DeflateTiffReceipt,
    DeflateTiffRequest, DeflateTiffRequestResult, DeflateTiffStatus,
};
#[cfg(feature = "nvimagecodec")]
pub use nvimagecodec::{NvImageCodecDecode, NvImageCodecInfo};
#[cfg(feature = "nvjpeg2k")]
pub use nvjpeg2k::{
    Jpeg2000DeviceCompletion, Jpeg2000Execution, Jpeg2000ExecutionReceipt, Jpeg2000PrepareReceipt,
    Jpeg2000Prepared, Jpeg2000Submission,
};
#[cfg(feature = "nvtiff")]
pub use nvtiff::{
    NvTiffDecode, NvTiffPool, NvTiffPrepared, NvTiffRecordCost, NvTiffWindowExecution,
    NvTiffWindowPrepared, NvTiffWindowReceipt,
};
#[cfg(feature = "orthorect")]
pub use ortho::{
    OrthorectifyDetailedStatus, OrthorectifyFailureCounts, OrthorectifyGeometry,
    OrthorectifyGeometryReceipt, OrthorectifyGeometryView, OrthorectifyGrid,
    OrthorectifyHostScratchLayout, OrthorectifyOptions, OrthorectifyPixelStatus, OrthorectifyPlan,
    OrthorectifyReceipt, OrthorectifyTile, TerrainVerticalDatum, RPC_GROUND_CRS,
};
#[cfg(all(feature = "cuda", feature = "orthorect"))]
pub use ortho_cuda::{
    OrthorectifyCudaExecution, OrthorectifyCudaGeometry, OrthorectifyCudaGeometryResult,
    OrthorectifyCudaSampleIo, OrthorectifyCudaScratchLayout, OrthorectifyCudaTerrain,
    OrthorectifyPrepared,
};
#[cfg(all(feature = "cuda", feature = "orthorect"))]
pub use ortho_pipeline::OrthorectifyPreparedFileExecutor;
#[cfg(feature = "orthorect")]
pub use ortho_pipeline::{
    FileDecoderBackend, FileOpenReceipt, FileWindowReceipt, OrthorectifyAllocatorPolicy,
    OrthorectifyBackendPolicy, OrthorectifyBufferPolicy, OrthorectifyCancellation,
    OrthorectifyComputeBackend, OrthorectifyDeviceFileError, OrthorectifyDeviceFileErrorV2,
    OrthorectifyDeviceFileReceipt, OrthorectifyDeviceFileReceiptV2, OrthorectifyDeviceFileResult,
    OrthorectifyDeviceFileResultV2, OrthorectifyDeviceFileTileReceipt,
    OrthorectifyDeviceFileTileReceiptV2, OrthorectifyDevicePrepareReceipt,
    OrthorectifyFileCompletion, OrthorectifyFileError, OrthorectifyFileOptions,
    OrthorectifyFilePlan, OrthorectifyFileReceipt, OrthorectifyFileResult,
    OrthorectifyFileTileReceipt, OrthorectifyHostBuffers, OrthorectifyPlanningProbeReceipt,
    OrthorectifyTileTimings, TileAllocationReceipt,
};
#[cfg(all(feature = "cuda", feature = "orthorect"))]
pub use ortho_pipeline::{OrthorectifyCudaFileArena, OrthorectifyCudaFileOutput};
pub use raster::{DataType, Raster, RasterMut};
pub use raster_grid::GeoGrid;
pub use reducer::{
    AccumulationPrecision, BestPixelSpec, GapFillSpec, KeyDirection, OrdinalPreference,
    OutputPrecision, Provenance, QuantileSpec, Reducer, ReducerCandidate, ReducerCandidateValues,
    ReducerHostSession, ReducerKind, ReducerOutput, ReducerOutputMut, ReducerRasterOutputMut,
    ReducerSpec, ReducerStateLayout, ReducerStatus, ReducerStatusOutputMut, StateRegion,
    StateRegionKind, TiePolicy, TimePreference, VarianceMode,
};
pub use rpc::{RpcFootprint, RpcModel, GEOTIFF_RPC_VALUE_COUNT};
pub use rpc_correction::RpcImageCorrection;
pub use rpc_metadata::RpcMetadata;
#[cfg(feature = "cuda")]
pub use rpc_transform::rpc_transform_cuda::RpcCudaExecution;
pub use rpc_transform::{
    RpcInversePolicy, RpcPointResult, RpcPointStatus, RpcPreparation, RpcTransformer,
};
pub use rpc_uncertainty::{
    RpcUncertaintyCause, RpcUncertaintyOptions, RpcUncertaintyRow, RpcUncertaintyStatus,
};
#[cfg(feature = "cuda")]
pub use rpc_uncertainty_cuda::RpcUncertaintyExecution;
#[cfg(feature = "cuda")]
pub use sample_minimum_cuda::{
    SampleMinimumBackend, SampleMinimumExecution, SampleMinimumPrepared, SampleMinimumReceipt,
    SampleMinimumSpec, SAMPLE_MINIMUM_SCENE_COUNT,
};
pub use scene::{
    CandidateRasterSchema, FootprintPrecision, GeometryKind, PixelBounds, RegisteredScene,
    SceneCandidateSources, SceneFootprint, SceneGeometry, SceneId, SceneImagerySource,
    SceneOrdinal, SceneRasterFieldSource, SceneRegistration, SceneRegistry, SceneRegistryBuilder,
    SceneSource, SceneTimestamp, SceneValidityRule, SceneValiditySource, SourceKind,
};
pub use scheduler::{
    AllocationBreakdown, ByteBoundedSchedule, ByteBoundedScheduler, ByteBreakdown, LiveAllocation,
    ScheduleError, ScheduleResult, ScheduledTile, TileRegion, TileShape,
};
pub use sensor::{SensorKind, SensorModel, SensorModelHandle, SensorReceipt, SensorResult};
pub use terrain::{
    TerrainCoordinateResult, TerrainDataType, TerrainFailure, TerrainGrid, TerrainOptions,
    TerrainPlan, TerrainSampleResult, TerrainScratchLayout, TerrainUnit, TerrainUnits,
    TerrainVerticalReference, TerrainView,
};
pub use tiff::{
    ImageInfo, NativeDeviceRaster, NativeDeviceRasterMut, NativeRaster, NativeRasterMut,
    NativeSampleType, OverviewResampling, RasterSource, RasterWriteBackend, RasterWriteBudget,
    RasterWriteCompression, RasterWriteDriver, RasterWriteOption, RasterWritePlan,
    RasterWriteProfile, RasterWriteReceipt, RasterWriteSession, RasterWriteTimings,
    RasterWriteValue, SourceInfo, TiffWriteBlockLayout, TiffWriteVariant, WriteBandMetadata,
};
pub use warp::{
    AffinePlan, ComputeBackend, ComputeReceipt, ComputeRoute, Interpolation, PixelStatus,
    SourceWindow, Tile, TileSchedule, WarpOptions,
};
pub use window::{
    conservative_coordinate_window, exact_coordinate_window, normalize_read_geometry,
    CoordinateBounds, CoordinateWindowAccumulator, CoordinateWindowReduction, PixelWindow,
    RasterExtent, ReadGeometry, ReadGeometryRequest, SamplingFootprint,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const ABI_VERSION: u32 = 8;

#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
pub use decode_sampling::{DecodeSamplingCompletion, DecodeSamplingIo, DecodeSamplingScratch};

#[cfg(feature = "cuda")]
mod decode_sampling;
