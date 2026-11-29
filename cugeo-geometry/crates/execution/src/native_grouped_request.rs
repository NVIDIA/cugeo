// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loaded-image runtime behind local-file query execution.
//!
//! Image discovery is application bootstrap work. This module resolves one
//! exact public cugeo-geometry-cudf image, reads the spatial SDK identity the image
//! was built against from its build identity, and implements the
//! request-local C-ABI choreography of
//! [`crate::file_query::FileQueryRuntime`].
//! It does not make the backend operational or qualified.

mod abi_support;
mod build_identity;
mod device_allocator;
mod device_export;
mod discovery;
mod file_query_runtime;
mod file_sources;
mod geometry_occurrences;
mod geoparquet_write;
mod handles;
mod host_columns;
mod host_geoarrow;
mod host_table;
mod library_conflict;
mod parquet_scan;
mod prepared;
mod projected_load;
mod region_partitions;
mod registered_geometry;
mod registered_scan;
mod registered_source;
mod resident_exhaustion;
mod runtime;
mod scan_execute;
mod streaming;
mod symbols;
#[cfg(test)]
mod tests;
mod vector_file_load;
mod warm;

use crate::data::c_abi::CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST;
use crate::{
    data::{
        c_abi::{
            host_export_storage, CugeoGeometryCudaGeometry, CugeoGeometryCudfBuildIdentityInfo,
            CugeoGeometryCudfBytes, CugeoGeometryCudfChunkReplay, CugeoGeometryCudfColumnDesc,
            CugeoGeometryCudfContext, CugeoGeometryCudfContextDesc, CugeoGeometryCudfContextInfo,
            CugeoGeometryCudfCrsDefinition, CugeoGeometryCudfCsvGeometryReport,
            CugeoGeometryCudfCsvSource, CugeoGeometryCudfCsvSourceDesc,
            CugeoGeometryCudfCsvSourceInfo, CugeoGeometryCudfCudaAccess,
            CugeoGeometryCudfDecodeRejections, CugeoGeometryCudfDeviceMemoryInfo,
            CugeoGeometryCudfDeviceReservation, CugeoGeometryCudfDiagnostic,
            CugeoGeometryCudfDigest256, CugeoGeometryCudfExecuteDesc,
            CugeoGeometryCudfExecutionInput, CugeoGeometryCudfExternalOwner,
            CugeoGeometryCudfFilegdbSelection, CugeoGeometryCudfFilegdbSource,
            CugeoGeometryCudfFilegdbSourceDesc, CugeoGeometryCudfFilegdbSourceInfo,
            CugeoGeometryCudfFlatGeobufSelection, CugeoGeometryCudfFlatGeobufSource,
            CugeoGeometryCudfFlatGeobufSourceDesc, CugeoGeometryCudfFlatGeobufSourceInfo,
            CugeoGeometryCudfGeojsonSource, CugeoGeometryCudfGeojsonSourceDesc,
            CugeoGeometryCudfGeojsonSourceInfo, CugeoGeometryCudfGeopackageSource,
            CugeoGeometryCudfGeopackageSourceDesc, CugeoGeometryCudfGeopackageSourceInfo,
            CugeoGeometryCudfHostColumnLayout, CugeoGeometryCudfHostTableLayout,
            CugeoGeometryCudfIdentity, CugeoGeometryCudfKmlSource, CugeoGeometryCudfKmlSourceDesc,
            CugeoGeometryCudfKmlSourceInfo, CugeoGeometryCudfMemoryEnvelope,
            CugeoGeometryCudfMutableHostColumnDesc, CugeoGeometryCudfMutableHostTableDesc,
            CugeoGeometryCudfOsmPbfSource, CugeoGeometryCudfOsmPbfSourceDesc,
            CugeoGeometryCudfOsmPbfSourceInfo, CugeoGeometryCudfOwnedProgramDesc,
            CugeoGeometryCudfParquetColumnInfo, CugeoGeometryCudfParquetFilteredReadInfo,
            CugeoGeometryCudfParquetProjection, CugeoGeometryCudfParquetRangeReadInfo,
            CugeoGeometryCudfParquetRowFilter, CugeoGeometryCudfParquetRowRange,
            CugeoGeometryCudfParquetScanPlanInfo, CugeoGeometryCudfParquetScanRequest,
            CugeoGeometryCudfParquetSource, CugeoGeometryCudfParquetSourceDesc,
            CugeoGeometryCudfParquetSourceInfo, CugeoGeometryCudfPinnedHostStagingInfo,
            CugeoGeometryCudfProgram, CugeoGeometryCudfProgramInfo,
            CugeoGeometryCudfProviderGeometrySidecarDesc,
            CugeoGeometryCudfProviderSpatialTableDesc, CugeoGeometryCudfProviderWkbDeclarationDesc,
            CugeoGeometryCudfResult, CugeoGeometryCudfResultContractIdentity,
            CugeoGeometryCudfResultInfo, CugeoGeometryCudfResultStream,
            CugeoGeometryCudfShapefileSource, CugeoGeometryCudfShapefileSourceDesc,
            CugeoGeometryCudfShapefileSourceInfo, CugeoGeometryCudfSourceGeometryInfo,
            CugeoGeometryCudfTable, CugeoGeometryCudfTableChunkStream,
            CugeoGeometryCudfTableColumnInfo, CugeoGeometryCudfTableCudaColumnView,
            CugeoGeometryCudfTableDesc, CugeoGeometryCudfTableInfo,
            CugeoGeometryCudfTablePartitionStream, CugeoGeometryCudfValidityDesc,
            CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_AXES_XY,
            CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROFILE, CUGEO_GEOMETRY_CUDF_BUILD_CUDA_PROVIDER,
            CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE, CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN,
            CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES, CUGEO_GEOMETRY_CUDF_DIGEST_SHA256,
            CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_ALL, CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_BBOX,
            CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION, CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE,
            CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_AUTO, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL, CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW,
            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB,
            CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
            CUGEO_GEOMETRY_CUDF_MAX_BUILD_COMPONENTS, CUGEO_GEOMETRY_CUDF_MEMORY_EXPORT,
            CUGEO_GEOMETRY_CUDF_MEMORY_INPUT, CUGEO_GEOMETRY_CUDF_MEMORY_RELATIONAL,
            CUGEO_GEOMETRY_CUDF_MEMORY_SPATIAL,
            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL,
            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE,
            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL,
            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE,
            CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE,
            CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM, CUGEO_GEOMETRY_CUDF_PRODUCER_READY,
            CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY, CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING,
            CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD, CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
            CUGEO_GEOMETRY_CUDF_SEMANTIC_READ, CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_AUTO,
            CUGEO_GEOMETRY_CUDF_SHAPE_RELATION, CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP,
            CUGEO_GEOMETRY_CUDF_SUCCESS, CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
            CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE, CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
            CUGEO_GEOMETRY_CUDF_TYPE_DATE, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL,
            CUGEO_GEOMETRY_CUDF_TYPE_DURATION, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY,
            CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC,
            CUGEO_GEOMETRY_CUDF_TYPE_TEXT, CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP,
            CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
            CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS,
        },
        HostColumnValues,
    },
    file_query::FileQueryRuntime,
    grouped_request::{
        GroupedHostColumn, GroupedHostResult, GroupedInputProjection, GroupedLoadedInput,
        GroupedRequestLimits, RowFilterLiteral,
    },
};
use cugeo_geometry_cuda::raw::{
    CudaWkbColumnDesc as CugeoGeometryCudaCudaWkbColumnDesc,
    CudaWkbDecodeReport as CugeoGeometryCudaCudaWkbDecodeReport,
    GeometryIdentity as CugeoGeometryCudaGeometryIdentity,
    GeometryInfo as CugeoGeometryCudaGeometryInfo,
    ASSURANCE_MISSING as CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,
    AXES_MASK_XY as CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
    FAMILY_GEOMETRYCOLLECTION as CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION,
    FAMILY_LINESTRING as CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING,
    FAMILY_MULTILINESTRING as CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
    FAMILY_MULTIPOINT as CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT,
    FAMILY_MULTIPOLYGON as CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,
    FAMILY_POINT as CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
    FAMILY_POLYGON as CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, POINT as CUGEO_GEOMETRY_CUDA_POINT,
    REGION as CUGEO_GEOMETRY_CUDA_REGION, WKB as CUGEO_GEOMETRY_CUDA_WKB,
    WKB_DECODE_PROJECT_XY as CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY,
    WKB_EXPLICIT_SRID as CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID,
    WKB_OFFSETS_INT64 as CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64,
    WKB_RECORD_SRID as CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID,
    WKB_ROW_FAMILY_NOT_REQUESTED as CUGEO_GEOMETRY_CUDA_WKB_ROW_FAMILY_NOT_REQUESTED,
    WKB_ROW_GEOMETRY_COLLECTION as CUGEO_GEOMETRY_CUDA_WKB_ROW_GEOMETRY_COLLECTION,
    WKB_VALIDITY_ALL_VALID as CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID,
    WKB_VALIDITY_ARROW_BITMAP as CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP,
};
use cugeo_geometry_plan::{
    Crs, DataType, Family, Field, FieldId, PropertyState, PropertyValue, TimeUnit, ValueType,
};
use libloading::Library;

#[path = "native_csv_source.rs"]
mod csv_source;
use std::{
    collections::BTreeMap,
    error::Error as StdError,
    ffi::{c_char, c_void, OsStr},
    fmt,
    mem::size_of,
    path::{Path, PathBuf},
    ptr,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

#[cfg(feature = "cudf-request")]
pub fn query_profile_enabled() -> bool {
    std::env::var_os("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE").is_some_and(|value| value == "1")
}

#[cfg(feature = "cudf-request")]
pub fn query_profile_ms(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

// Per-query stage accounting on the query's thread (native execution invokes
// the streamed-chunk producer on the calling thread). Every top-level profile
// stage adds its elapsed time once, so the end_to_end stage can report the
// time no stage covers.
#[cfg(feature = "cudf-request")]
thread_local! {
    static QUERY_PROFILE_ATTRIBUTED_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    static QUERY_PROFILE_NATIVE_EXECUTE_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
    static QUERY_PROFILE_PRODUCER_MS: std::cell::Cell<f64> = const { std::cell::Cell::new(0.0) };
}

/// Start attributing a new query's top-level stages.
#[cfg(feature = "cudf-request")]
pub(crate) fn query_profile_begin() {
    QUERY_PROFILE_ATTRIBUTED_MS.with(|total| total.set(0.0));
    QUERY_PROFILE_NATIVE_EXECUTE_MS.with(|total| total.set(0.0));
    QUERY_PROFILE_PRODUCER_MS.with(|total| total.set(0.0));
}

/// Elapsed milliseconds of one top-level profile stage, counted toward the
/// query's attributed time. Sub-stage timers use [`query_profile_ms`].
#[cfg(feature = "cudf-request")]
pub(crate) fn query_profile_stage_ms(start: std::time::Instant) -> f64 {
    let elapsed = query_profile_ms(start);
    QUERY_PROFILE_ATTRIBUTED_MS.with(|total| total.set(total.get() + elapsed));
    elapsed
}

/// Run one native execution and attribute its time less the streamed-chunk
/// producer calls it makes, whose loads report their own top-level stages.
/// This is the interval the native `operator` stage times around its
/// dispatch.
#[cfg(feature = "cudf-request")]
fn query_profile_native_execute<T>(execute: impl FnOnce() -> T) -> T {
    let producer_before = QUERY_PROFILE_PRODUCER_MS.with(std::cell::Cell::get);
    let start = std::time::Instant::now();
    let output = execute();
    let elapsed = query_profile_ms(start);
    let producer = QUERY_PROFILE_PRODUCER_MS.with(std::cell::Cell::get) - producer_before;
    let exclusive = (elapsed - producer).max(0.0);
    QUERY_PROFILE_ATTRIBUTED_MS.with(|total| total.set(total.get() + exclusive));
    QUERY_PROFILE_NATIVE_EXECUTE_MS.with(|native| native.set(native.get() + exclusive));
    output
}

/// (attributed, native execute) milliseconds since [`query_profile_begin`].
#[cfg(feature = "cudf-request")]
pub(crate) fn query_profile_totals() -> (f64, f64) {
    (
        QUERY_PROFILE_ATTRIBUTED_MS.with(std::cell::Cell::get),
        QUERY_PROFILE_NATIVE_EXECUTE_MS.with(std::cell::Cell::get),
    )
}

/// Request-context and execute-envelope budgets for the loaded image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeGroupedResources {
    pub device_ordinal: i32,
    pub input_device_bytes: u64,
    pub spatial_device_bytes: u64,
    pub relational_device_bytes: u64,
    pub export_device_bytes: u64,
    pub composite_device_bytes: u64,
    pub pinned_host_bytes: u64,
    /// `cugeo_geometry_cudf_context_desc.device_memory_limit_bytes`: 0 for none.
    pub device_memory_limit_bytes: u64,
}

impl NativeGroupedResources {
    /// The retained Phase 4 development envelope; applications may choose a
    /// smaller measured envelope, but must keep every domain explicit.
    pub const fn phase4_development() -> Self {
        const MIB: u64 = 1024 * 1024;
        Self {
            device_ordinal: 0,
            input_device_bytes: 64 * MIB,
            spatial_device_bytes: 512 * MIB,
            relational_device_bytes: 256 * MIB,
            export_device_bytes: MIB,
            composite_device_bytes: 833 * MIB + 16,
            pinned_host_bytes: MIB,
            device_memory_limit_bytes: 0,
        }
    }
}

/// What the process device pool does with its free blocks once the process
/// has run no execution on a context that allocates from it for the idle
/// interval, or when a context is released
/// (`CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceReservePolicy {
    /// Return them to the device (the backend's default).
    #[default]
    Release,
    /// Keep them for later executions; the driver returns them at exit.
    Retain,
}

/// What a reservation did (`CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceReservationOutcome {
    /// The pool holds the target bytes as its reserve.
    Reserved,
    /// A discrete device, a caller's device allocator or no process pool:
    /// nothing was reserved.
    NotApplicable,
    /// The pool's allocation failed and the pool was trimmed back; the query
    /// grows the pool on demand.
    Refused,
}

impl DeviceReservationOutcome {
    /// The name the profile record and the bindings report.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Reserved => "reserved",
            Self::NotApplicable => "not_applicable",
            Self::Refused => "refused",
        }
    }
}

/// One `cugeo_geometry_cudf_device_reserve_grow` call's record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceReservation {
    pub outcome: DeviceReservationOutcome,
    pub requested_bytes: u64,
    /// min(requested, the limit in force); 0 when not applicable.
    pub target_bytes: u64,
    /// The pool's reserve before and after the call, as
    /// [`PreloadedImage::device_reserve_bytes`] reads it.
    pub reserve_before_bytes: u64,
    pub reserve_after_bytes: u64,
    pub elapsed_ns: u64,
    /// The CUresult of the refused allocation; 0 otherwise.
    pub cuda_status: i32,
}

impl DeviceReservation {
    fn from_record(
        record: &CugeoGeometryCudfDeviceReservation,
    ) -> Result<Self, NativeGroupedRequestError> {
        let outcome = match record.outcome {
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED => DeviceReservationOutcome::Reserved,
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE => {
                DeviceReservationOutcome::NotApplicable
            }
            CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED => DeviceReservationOutcome::Refused,
            other => {
                return Err(NativeGroupedRequestError::contract(
                    "cugeo_geometry_cudf_device_reserve_grow",
                    format!("unrecognized reservation outcome {other}"),
                ))
            }
        };
        Ok(Self {
            outcome,
            requested_bytes: record.requested_bytes,
            target_bytes: record.target_bytes,
            reserve_before_bytes: record.reserve_before_bytes,
            reserve_after_bytes: record.reserve_after_bytes,
            elapsed_ns: record.elapsed_ns,
            cuda_status: record.cuda_status,
        })
    }
}

/// libcudf's pinned host staging in this process
/// (`cugeo_geometry_cudf_pinned_host_staging_get`). Every context creation wraps libcudf's
/// process pinned resource in the backend's fallback, which serves a failed
/// pinned staging allocation from pageable host memory: the query's result
/// is the same and its copies slower. On a device without pageable memory
/// access it serves only the backend's own calls. A request neither can
/// serve fails the query with `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`. Counters are
/// cumulative for the process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedHostStaging {
    /// libcudf's process pinned resource is the backend's fallback.
    pub wrapped: bool,
    /// Every visible device has pageable memory access, so the fallback
    /// serves pageable memory to every caller; otherwise only to the
    /// backend's calls, and to those only while libcudf hands no pinned
    /// block to a kernel by configuration.
    pub pageable_permitted: bool,
    /// libcudf's default pinned pool could not reserve its initial block, so
    /// its default resource allocates pinned memory per request.
    pub default_pool_unreserved: bool,
    /// Staging allocations the wrapped pinned resources served.
    pub pinned_allocations: u64,
    /// Staging allocations served from pageable memory instead.
    pub pageable_allocations: u64,
    /// Pageable blocks not yet freed.
    pub pageable_live: u64,
    /// Pageable blocks kept because their release stream could not be
    /// synchronized.
    pub pageable_retained: u64,
    /// Requests neither pinned nor pageable memory served.
    pub host_allocation_failures: u64,
}

/// Immutable bootstrap configuration for one exact image.
#[derive(Clone, Debug)]
pub struct NativeGroupedRuntimeConfig {
    pub resources: NativeGroupedResources,
    /// Optional independent image pin checked against `cugeo_geometry_cudf_get_build_identity`.
    pub expected_backend_digest: Option<CugeoGeometryCudfDigest256>,
    /// Application opt-in: on load, set the process-wide device reserve
    /// policy (`cugeo_geometry_cudf_device_reserve_policy_set`). Under the backend's
    /// default the process device pool keeps its free blocks while the
    /// process runs executions and returns them once it has run none on a
    /// context that allocates from the pool for the backend's idle interval
    /// (1 s), and when a context is released.
    /// [`DeviceReservePolicy::Retain`] keeps them at both points instead of
    /// trimming them, which suits a process that exits after its queries;
    /// only the process owner should choose it. `Release` leaves the
    /// process's policy as it is (the backend's default unless an earlier
    /// load chose `Retain`).
    /// Budgets of contexts that allocate from the pool, sized from the
    /// device's free memory, add the retained reserve
    /// ([`PreloadedImage::device_reserve_bytes`]), read with the free memory
    /// as one sample, as the local-file query entry points do; a context with
    /// a device allocator adds the allocator's report instead.
    pub device_reserve: DeviceReservePolicy,
    /// Application opt-in: on load, the initial size of libcudf's default
    /// pinned pool for the process (`cugeo_geometry_cudf_pinned_host_pool_size_set`),
    /// applied by the first context creation if libcudf has not created its
    /// default resource yet; `LIBCUDF_PINNED_POOL_SIZE` overrides it. `None`
    /// leaves libcudf's own default. Only the process owner should choose it.
    pub pinned_host_pool_bytes: Option<u64>,
    /// The caller's device allocator every context allocates from; `None`
    /// for the process device pool.
    pub device_allocator: Option<CallerDeviceAllocator>,
}

impl NativeGroupedRuntimeConfig {
    pub fn new(resources: NativeGroupedResources) -> Self {
        Self {
            resources,
            expected_backend_digest: None,
            device_reserve: DeviceReservePolicy::Release,
            pinned_host_pool_bytes: None,
            device_allocator: None,
        }
    }

    /// The choice of an application that owns its process and exits after
    /// its queries (the local-file CLI): a retained device reserve, which the
    /// driver returns at exit sooner than a trim once the process idles or a
    /// context is released would, and libcudf's pinned pool started at
    /// [`QUERY_PINNED_POOL_BYTES`](crate::query_cli::QUERY_PINNED_POOL_BYTES).
    pub fn set_process_owner(&mut self) {
        self.device_reserve = DeviceReservePolicy::Retain;
        self.pinned_host_pool_bytes = Some(crate::query_cli::QUERY_PINNED_POOL_BYTES);
    }
}

/// Identity of the spatial SDK the loaded image was built against, read from
/// the image's own build identity. Context creation hands it back to the image
/// so a context is bound to the SDK it will execute with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeSpatialIdentity {
    pub provider: Vec<u8>,
    pub profile: Vec<u8>,
    pub qualification_digest: CugeoGeometryCudfDigest256,
    pub component_digest: CugeoGeometryCudfDigest256,
}

/// Error returned by the exact loaded-image runtime.
#[derive(Debug)]
pub struct NativeGroupedRequestError {
    operation: &'static str,
    status: Option<i32>,
    detail: String,
    /// A NotExecutable refusal of a join side by the family the data shows
    /// (see [`FileQueryRuntime::refuses_observed_family`]).
    observed_family_refusal: bool,
    /// The column and family a refused decode met, when the refusal is a
    /// decode's (see [`FileQueryRuntime::refuted_family`]).
    refuted: Option<crate::file_query::RefutedFamily>,
    /// A capability gap this runtime found in Rust, not through a native status
    /// (see [`FileQueryRuntime::refuses_capability`]).
    capability_gap: bool,
    /// The resident library that kept the image from loading.
    conflicting_library: Option<Box<ConflictingLibrary>>,
    /// The message is `detail` alone, without the operation (see
    /// [`NativeGroupedRequestError::check`]).
    bare_detail: bool,
    /// A check Rust makes found no device memory to give (see
    /// [`NativeGroupedRequestError::device_memory_exhausted`]).
    exhausted_device: bool,
    /// An execution raised the decode rejection an input table carries (see
    /// [`FileQueryRuntime::raises_input_rejection`]); its operation is
    /// [`INPUT_DECODE`], whichever execution call raised it.
    input_row_rejected: bool,
}

/// The operation of an input's decode rejection that an execution raises:
/// the same for a complete, streamed or partitioned execution.
const INPUT_DECODE: &str = "input decode";

impl NativeGroupedRequestError {
    fn load(operation: &'static str, detail: impl fmt::Display) -> Self {
        Self {
            operation,
            status: None,
            detail: detail.to_string(),
            observed_family_refusal: false,
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected: false,
        }
    }

    fn native(
        operation: &'static str,
        status: i32,
        diagnostic: &CugeoGeometryCudfDiagnostic,
    ) -> Self {
        let message = diagnostic
            .message
            .iter()
            .take_while(|byte| **byte != 0)
            .map(|byte| byte.to_ne_bytes()[0])
            .collect::<Vec<_>>();
        let detail = String::from_utf8_lossy(&message).into_owned();
        let input_row_rejected = status != crate::data::c_abi::CUGEO_GEOMETRY_CUDF_SUCCESS
            && diagnostic.status == status
            && diagnostic.reason
                == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED
            && crate::data::c_abi::validate_diagnostic_metadata(diagnostic).is_ok();
        Self {
            operation: if input_row_rejected {
                INPUT_DECODE
            } else {
                operation
            },
            status: Some(operation_status(status, diagnostic)),
            observed_family_refusal: status
                == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE
                && diagnostic.status == status
                && diagnostic.reason
                    == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL
                && crate::data::c_abi::validate_diagnostic_metadata(diagnostic).is_ok(),
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected,
            detail,
        }
    }

    fn map_detail(mut self, map: impl FnOnce(&str) -> String) -> Self {
        self.detail = map(&self.detail);
        self
    }

    fn not_executable(operation: &'static str, detail: impl Into<String>) -> Self {
        Self {
            operation,
            status: Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE),
            detail: detail.into(),
            observed_family_refusal: false,
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected: false,
        }
    }

    /// A failure a check Rust makes outside any native call, such as the
    /// bootstrap's digest pin: no native status, and `detail` alone is its
    /// message; `operation` names what failed.
    pub(crate) fn check(operation: &'static str, detail: impl Into<String>) -> Self {
        Self {
            bare_detail: true,
            ..Self::contract(operation, detail)
        }
    }

    /// A check Rust makes that found no device memory to give: no native
    /// status, a resource limit that exhausts device memory
    /// ([`Self::exhausts_device_memory`]), and `detail` alone is its message.
    pub(crate) fn device_memory_exhausted(
        operation: &'static str,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            exhausted_device: true,
            ..Self::check(operation, detail)
        }
    }

    /// A failure a check Rust makes found, with no native status.
    pub(crate) fn contract(operation: &'static str, detail: impl Into<String>) -> Self {
        Self {
            operation,
            status: None,
            detail: detail.into(),
            observed_family_refusal: false,
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected: false,
        }
    }

    pub(crate) fn abi(error: crate::data::c_abi::CAbiError) -> Self {
        Self {
            status: Some(error.code() as i32),
            ..Self::contract("parameter encoding", error.to_string())
        }
    }

    /// This failure of the decode of `geometry`, when it is a malformed
    /// record (`CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH`) the decode could not admit for want
    /// of a capability ([`GroupedInputProjection::refuses_malformed_rows`]):
    /// `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`, a missing capability, with the decoder's
    /// detail. `None` for any other failure.
    pub(crate) fn unadmitted_malformed_record(
        &self,
        projection: &GroupedInputProjection,
        geometry: &crate::grouped_request::GroupedGeometryProjection,
    ) -> Option<Self> {
        (self.status == Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH)
            && projection.refuses_malformed_rows(geometry))
        .then(|| {
            Self::not_executable(
                self.operation,
                format!(
                    "a malformed WKB record in a column the query also reads other than \
                     through ST_GeomFromWKB is not deferred to the rows that evaluate it: {}",
                    self.detail
                ),
            )
        })
    }

    /// An input or route this runtime has no native execution route for,
    /// refused in Rust rather than through a native status: a missing
    /// capability.
    pub(crate) fn capability_gap(operation: &'static str, detail: impl Into<String>) -> Self {
        Self {
            capability_gap: true,
            ..Self::contract(operation, detail)
        }
    }

    /// Whether this runtime refused the input or route in Rust, rather than
    /// through a native status, because it has no native execution route
    /// for it.
    pub const fn is_capability_gap(&self) -> bool {
        self.capability_gap
    }

    /// An image that did not load.
    fn image_load(failure: ImageLoadFailure) -> Self {
        let detail = failure.to_string();
        Self {
            conflicting_library: failure.into_conflict().map(Box::new),
            ..Self::load("load libcugeo_geometry_cudf", detail)
        }
    }

    /// The library another component loaded into the process first, under a
    /// soname the image needs, that kept the image from loading; the image
    /// cannot load in this process.
    pub fn conflicting_library(&self) -> Option<&ConflictingLibrary> {
        self.conflicting_library.as_deref()
    }

    /// A native failure with `status`, as a native call reports it.
    #[cfg(test)]
    pub(crate) fn native_for_test(operation: &'static str, status: i32, detail: &str) -> Self {
        Self {
            operation,
            status: Some(status),
            detail: detail.to_owned(),
            observed_family_refusal: false,
            refuted: None,
            capability_gap: false,
            conflicting_library: None,
            bare_detail: false,
            exhausted_device: false,
            input_row_rejected: false,
        }
    }

    pub const fn operation(&self) -> &'static str {
        self.operation
    }

    pub const fn status(&self) -> Option<i32> {
        self.status
    }

    /// The layer that raised this failure outside a query stage:
    /// [`RejectionLayer::Native`](crate::file_query::RejectionLayer::Native)
    /// when a native call returned a status, `None` for a check Rust makes.
    pub const fn layer(&self) -> Option<crate::file_query::RejectionLayer> {
        match self.status {
            Some(_) => Some(crate::file_query::RejectionLayer::Native),
            None => None,
        }
    }

    /// The status this failure classifies as: its native status, or
    /// `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`, the status of device memory that ran out,
    /// for a check Rust makes that found no device memory to give
    /// ([`Self::device_memory_exhausted`]). `None` for every other check.
    const fn classifying_status(&self) -> Option<i32> {
        match self.status {
            Some(status) => Some(status),
            None if self.exhausted_device => {
                Some(crate::data::c_abi::CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED)
            }
            None => None,
        }
    }

    /// Whether the failure exhausts host memory
    /// (`cugeo_geometry_cudf_status_exhausts_host_memory`, such as
    /// `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`).
    pub const fn exhausts_host_memory(&self) -> bool {
        match self.classifying_status() {
            Some(status) => {
                crate::data::c_abi::cugeo_geometry_cudf_status_exhausts_host_memory(status)
            }
            None => false,
        }
    }

    /// Whether the failure exhausts device memory or another extent the
    /// memory budget sets (`cugeo_geometry_cudf_status_exhausts_resources`, other than
    /// host memory): by its native status, or a check Rust makes that found
    /// no device memory to give ([`Self::device_memory_exhausted`]).
    pub const fn exhausts_device_memory(&self) -> bool {
        match self.classifying_status() {
            Some(status) => {
                crate::data::c_abi::cugeo_geometry_cudf_status_exhausts_resources(status)
                    && !self.exhausts_host_memory()
            }
            None => false,
        }
    }

    /// The refusal class of this failure outside a query stage
    /// ([`RefusalClass::of_native_status`](crate::failure::RefusalClass::of_native_status)
    /// of its native status; a check that found no device memory to give is
    /// a resource limit). A Rust capability refusal reports
    /// [`crate::failure::RefusalClass::MissingCapability`]. `None` for a
    /// failure that is not a refusal.
    pub const fn refusal_class(&self) -> Option<crate::failure::RefusalClass> {
        match self.classifying_status() {
            Some(status) => crate::failure::RefusalClass::of_native_status(status),
            None if self.capability_gap => Some(crate::failure::RefusalClass::MissingCapability),
            None => None,
        }
    }

    /// The SQLSTATE of this failure outside a query stage: its status's
    /// ([`cugeo_geometry_cudf_status_sqlstate`](crate::data::c_abi::cugeo_geometry_cudf_status_sqlstate)),
    /// else its refusal class's, exhausted when the failure exhausts device
    /// or host memory. A check that found no device memory to give reports
    /// `CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED`'s. `None` when neither determines one.
    pub const fn sqlstate(&self) -> Option<&'static str> {
        if let Some(status) = self.classifying_status() {
            if let Some(state) = crate::data::c_abi::cugeo_geometry_cudf_status_sqlstate(status) {
                return Some(state);
            }
        }
        match self.refusal_class() {
            Some(class) => {
                Some(class.sqlstate(self.exhausts_device_memory() || self.exhausts_host_memory()))
            }
            None => None,
        }
    }
}

impl fmt::Display for NativeGroupedRequestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.bare_detail {
            formatter.write_str(&self.detail)
        } else if let Some(status) = self.status {
            write!(
                formatter,
                "{} failed with cugeo-geometry-cudf status {status}: {}",
                self.operation, self.detail
            )
        } else {
            write!(formatter, "{} failed: {}", self.operation, self.detail)
        }
    }
}

impl StdError for NativeGroupedRequestError {}

use abi_support::*;
pub(crate) use build_identity::validated_build_identity;
pub use build_identity::{digest_hex, NativeBuildComponent, NativeBuildIdentity};
pub use device_allocator::{CallerDeviceAllocator, DeviceMemoryResource};
pub use device_export::{
    live_device_export_schemas, ArrowDecimalWidth, ExportHold, NativeArrowDeviceExport,
    NativeResultCudaContext,
};
use discovery::*;
use file_query_runtime::*;
use file_sources::*;
pub use geoparquet_write::GeoParquetWriteError;
pub use handles::*;
use host_columns::*;
pub use host_geoarrow::HostGeoArrow;
pub use host_table::{HostResultColumn, HostResultTable, HostResultValues};
pub use library_conflict::ConflictingLibrary;
pub(crate) use library_conflict::{open_image, ImageLoadFailure};
#[cfg(test)]
pub(crate) use parquet_scan::{row_filter_operands, RowFilterOperands};
use prepared::PreparedLoad;
pub use prepared::{PreparedGeometry, PreparedGeometryInfo, PreparedLeaseHold};
use projected_load::{geometry_decode_kind, DecodedGeometry, DecodedRejections};
pub use registered_source::{
    ArrowBatchesError, ArrowGeometryColumn, ArrowGeometryEncoding, ArrowProducerRecords,
    ArrowSourceImport, RegisteredTable,
};
use resident_exhaustion::*;
pub use runtime::*;
use streaming::*;
use symbols::*;
