// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::composite::{
    layout_receipt_from_validated_strides, CompositeRasterLayoutReceipt, CompositeRasterOutputMut,
};
#[cfg(feature = "cuda")]
use crate::cuda::{activate_context, Execution, Prepared};
#[cfg(feature = "cuda")]
use crate::cugeo_proj::{ReprojectExecution, ReprojectPrepared};
use crate::io::{
    Backend as IoBackend, BackendPolicy as IoBackendPolicy, BlockLayout, ByteOrder,
    ColorInterpretation, Compression as IoCompression, ContainerFormat, Conversion, Crs, CrsKind,
    Georeference, ImageInfo as TypedImageInfo, ImageRole, IoStrategy, MetadataValue,
    PhotometricInterpretation, PixelInterpretation, PlanarConfiguration, ReadBatchCompletion,
    ReadBatchMemoryResource, ReadBatchPlan, ReadCancellation, ReadDestinationSpec, ReadPlan,
    ReadPolicy, ReadRequest, ReadRequestSpec, ReadResult, ReadStatus, SampleType, SupportStatus,
    Window as DatasetWindow,
};
use crate::jpeg2000::Jpeg2000Source;
#[cfg(feature = "nvjpeg2k")]
use crate::jpeg2000_affine::{Jpeg2000AffineExecution, Jpeg2000AffinePrepared};
use crate::memory::{Layout, LayoutClass, RasterView, RasterViewMut, Residency};
use crate::memory_resource::{MemoryAdmission, MemoryAdmissionLease, MemoryResource};
#[cfg(feature = "nvimagecodec")]
use crate::nvimagecodec::NvImageCodecDecode;
#[cfg(feature = "nvjpeg2k")]
use crate::nvjpeg2k::{
    Jpeg2000Execution, Jpeg2000ExecutionReceipt, Jpeg2000PrepareReceipt, Jpeg2000Prepared,
};
type NativeRasterSource = std::sync::Arc<crate::io::Dataset>;

use crate::raster::validate_layout;
#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
use crate::DecodeSamplingIo;
use crate::{
    AccumulationPrecision, AffinePlan, BestPixelSpec, CandidateStatus, CompositeCandidate,
    CompositeDispatchRoute, CompositeHostSession as NativeCompositeHostSession, CompositeOutputMut,
    CompositePlan, CompositePolicy, CompositeReceipt, CompositeTile, ComputeBackend,
    ComputeReceipt, DataType, DuplicateScenePolicy, Error, GapFillSpec, GridSchema, Interpolation,
    KeyDirection, LayoutCopyReceipt, NativeDeviceRaster, NativeRaster, NativeRasterMut,
    NativeSampleType, OrdinalPreference, OutputPrecision, OutputProducts, OverviewResampling,
    PixelStatus, PreparedLayoutCopyHost, PreparedLayoutCopyMemoryInfo, PreparedLayoutCopyOptions,
    PreparedLayoutCopyPolicy, PreparedLayoutCopyReceipt, Provenance, QuantileSpec, Raster,
    RasterMut, RasterSchema as CompositeRasterSchema, RasterWriteBackend, RasterWriteCompression,
    RasterWriteDriver, RasterWritePlan, RasterWriteProfile, RasterWriteReceipt, Reducer,
    ReducerSpec, Result, RpcModel, SceneOrderPolicy, SensorModelHandle, SensorResult,
    TerrainDataType, TerrainGrid, TerrainOptions, TerrainPlan, TerrainUnit,
    TerrainVerticalReference, TerrainView, TiePolicy, TiffWriteBlockLayout, TiffWriteVariant,
    TimePreference, UpstreamFailurePolicy, VarianceMode, WarpOptions, WriteBandMetadata,
};
#[cfg(feature = "cuda")]
use crate::{
    CudaBipAllocation, CudaBipAllocationPlan, CudaLayoutCopyExecution, CudaLayoutCopyPrepared,
};
#[cfg(feature = "orthorect")]
use crate::{
    FileDecoderBackend, OrthorectifyAllocatorPolicy, OrthorectifyBackendPolicy,
    OrthorectifyBufferPolicy, OrthorectifyCancellation, OrthorectifyComputeBackend,
    OrthorectifyFileCompletion, OrthorectifyFileOptions, OrthorectifyFilePlan,
    OrthorectifyFileReceipt, OrthorectifyGeometryReceipt, OrthorectifyGeometryView,
    OrthorectifyGrid, OrthorectifyHostBuffers, OrthorectifyOptions, OrthorectifyPlan,
    OrthorectifyReceipt, OrthorectifyTile, TerrainVerticalDatum, TileShape,
};

use crate::{GeoGrid, ReprojectPlan};
#[cfg(feature = "nvtiff")]
use crate::{NvTiffDecode, NvTiffPrepared, NvTiffWindowExecution, NvTiffWindowPrepared};
#[cfg(all(feature = "cuda", feature = "orthorect"))]
use crate::{
    OrthorectifyCudaExecution, OrthorectifyCudaFileArena, OrthorectifyCudaFileOutput,
    OrthorectifyCudaGeometry, OrthorectifyCudaSampleIo, OrthorectifyCudaTerrain,
    OrthorectifyDeviceFileReceiptV2, OrthorectifyPrepared,
};
use std::ffi::CStr;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::rc::Rc;
use std::slice;
use std::sync::Arc;

mod capabilities;
mod codecs;
mod common;
mod composite;
mod composite_receipt;
mod descriptors;
mod file_warp_abi;
mod geolocation;
mod grid_utilities;
mod io;
mod layout;
mod memory;
mod ortho;
#[path = "../../extensions/sentinel2/ffi/physical.rs"]
mod physical;
mod point_sampling_abi;
mod reproject;
mod rpc_points_abi;
mod rpc_uncertainty;
#[allow(clippy::needless_return)]
mod sample_minimum;
mod sentinel2;
#[path = "../../extensions/sentinel2/ffi/surface_geometry.rs"]
mod surface_geometry;
#[path = "../../extensions/sentinel2/ffi/surface_lut.rs"]
mod surface_lut;
#[path = "../../extensions/sentinel2/ffi/surface_reflectance.rs"]
mod surface_reflectance;
#[path = "../../extensions/sentinel2/ffi/surface_source.rs"]
mod surface_source;
#[cfg(test)]
pub(crate) use sentinel2::assert_optional_metadata;
mod validity;
mod warp;
mod warp_host;

#[cfg(test)]
use codecs::*;
pub(crate) use common::contain_panic;
#[allow(unused_imports)]
use common::unavailable_owned_ffi_slot;
#[cfg(test)]
use common::ERROR_CAPACITY;
use common::{
    abi, call, close_owned_ffi_slot, close_owned_ffi_slot_validated, error_code, ffi_byte_span,
    ffi_control_alias, ffi_error_aliases, ffi_error_aliases_opaque, ffi_opaque_alias,
    initialize_required_handle_pair, initialize_string_output, initialize_versioned_output,
    owner_slot_aliases_error, raw_ranges_overlap, release_boxed, validate_flags,
    validate_v1_header, validate_zero_reserved, write_error, write_error_message, CError, Code,
    FfiByteSpan,
};
#[allow(unused_imports)]
pub(crate) use composite::*;
pub(crate) use composite_receipt::*;
pub(crate) use descriptors::*;
pub(crate) use io::*;
pub(crate) use layout::*;
#[allow(unused_imports)]
pub(crate) use ortho::*;
#[allow(unused_imports)]
pub(crate) use reproject::*;
#[allow(unused_imports)]
pub(crate) use warp::*;
#[allow(unused_imports)]
pub(crate) use warp_host::*;
/// Experimental NPP comparison surface. This intentionally returns the raw
/// `NppStatus` and is declared outside the stable cugeo-raster ABI header.
#[cfg(feature = "npp")]
#[no_mangle]
pub unsafe extern "C" fn cugeo_raster_npp_affine_u16(
    source: *const u16,
    source_width: usize,
    source_height: usize,
    source_row_stride: usize,
    destination: *mut u16,
    destination_width: usize,
    destination_height: usize,
    destination_row_stride: usize,
    bands: usize,
    destination_to_source: *const f64,
    interpolation: u32,
    stream: usize,
) -> c_int {
    cugeo_raster_npp_affine_u16_impl(
        source,
        source_width,
        source_height,
        source_row_stride,
        destination,
        destination_width,
        destination_height,
        destination_row_stride,
        bands,
        destination_to_source,
        interpolation,
        stream,
    )
}

#[cfg(test)]
mod tests;

#[cfg(any(feature = "nvjpeg2k", feature = "nvtiff"))]
use common::sampling_io;

#[cfg(not(feature = "extension-sentinel2"))]
fn extension_unavailable() -> Error {
    Error::Unsupported("missing-capability: the Sentinel-2 extension is omitted".into())
}
