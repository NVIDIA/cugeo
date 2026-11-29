// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product command-line configuration for executing SQL over local files.
//!
//! File paths remain process configuration: they are discovered and bound to
//! SQL relations before the unchanged query is compiled.

#[cfg(feature = "cudf-request")]
use crate::failure::RefusalClass;
#[cfg(feature = "cudf-request")]
use crate::{
    data::{c_abi::CugeoGeometryCudfDigest256, HostColumnValues},
    file_query::{
        BoundQuery, BoundQueryOptions, FileQueryConfig, FileQueryError, FileQueryRuntime,
        FileQueryStage,
    },
    grouped_request::{GroupedHostResult, GroupedRequestLimits},
    native_grouped_request::{
        digest_hex, query_profile_begin, query_profile_ms, query_profile_stage_ms,
        query_profile_totals, ConflictingLibrary, DeviceReservation, NativeBuildIdentity,
        NativeGroupedRequestError, NativeGroupedRequestRuntime, NativeGroupedResources,
        NativeGroupedRuntimeConfig, PreloadedImage,
    },
};
use crate::{
    planning::physical::select::{Fusion, SelectOptions, UniqueKeys},
    source::{CsvGeometry, CsvSourceOptions, LocalFileCatalog},
};
#[cfg(feature = "cudf-request")]
use cugeo_geometry_plan::SemanticEnvironment;
#[cfg(feature = "cudf-request")]
use std::io;
use std::{
    ffi::OsString,
    fmt,
    path::{Path, PathBuf},
};

mod args;
#[cfg(feature = "cudf-request")]
mod failure;
mod float8;
mod output;
mod process_env;
pub use args::*;
#[cfg(feature = "cudf-request")]
pub use failure::*;
pub use float8::{float8_text, FLOAT8_TEXT_BYTES};
pub use output::*;
pub use process_env::*;

macro_rules! usage {
    ($test_options:literal) => {
        concat!(
            r#"Usage: cugeo-geometry-query --sql FILE (--table RELATION=PATH | --csv RELATION=PATH GEOMETRY | --filegdb RELATION=PATH LAYER | --kml RELATION=PATH LAYER | --geopackage RELATION=PATH LAYER | --osm-pbf RELATION=PATH LAYER) ...

Execute unchanged SQL against explicitly mapped local datasets.

Options:
  --sql FILE             Read the SQL query from FILE (required)
  --table RELATION=PATH  Map a SQL relation to a local file or dataset path
                         (repeatable; --table or --csv is required); a
                         .shp is an ESRI Shapefile; .fgb is FlatGeobuf;
                         .geojson/.json and .geojsonl/.geojsons/.ndjson
                         select GeoJSON readers (discovery only: queries
                         cannot load their rows); other paths are Parquet
  --csv RELATION=PATH GEOMETRY
                         Map a SQL relation to a CSV file with a header row
                         and a declared GEOMETRY (repeatable): none,
                         point:XCOLUMN,YCOLUMN, wkt:COLUMN or hexwkb:COLUMN.
                         The geometry is the Binary column "geometry", read
                         with ST_GeomFromWKB(geometry). The CLI declaration
                         has SRID 0; an optional literal second argument
                         overrides it. A trailing @0 is
                         accepted; other @SRID declarations are refused.
  --filegdb RELATION=PATH LAYER
                         Map one exact logical layer of a FileGDB directory.
                         LAYER is the exact catalog name, also for a table in
                         a feature dataset. Geometry is canonical Geometry.
  --geopackage RELATION=PATH LAYER
                         Map one exact GeoPackage feature layer.
  --kml RELATION=PATH LAYER
                         Map one exact KML logical layer. A .kml file with
                         one layer also accepts --table RELATION=PATH.
  --osm-pbf RELATION=PATH LAYER
                         Map one exact OSM PBF logical layer.
  --force-generic        Select only generic stage implementations (no fused
                         regions).
  --unique-key RELATION.COLUMN
                         Declare COLUMN a key of the mapped RELATION: no two
                         rows share a value and none is NULL (repeatable;
                         never checked). An AVG over KNN pairs grouped by a
                         query-side key keeps PostgreSQL's per-row fold order
                         bit for bit; other averages use the tolerance contract.
  --device-memory-limit SIZE
                         Cap the device memory the query holds at once (its
                         tables, libcudf temporaries and spatial indexes) at
                         SIZE bytes; K, M, G and T (or KiB, MiB, GiB, TiB)
                         are binary multiples. At the cap the query spills
                         and retries as on a full device. At least 1 GiB.
                         On an integrated device the memory the query takes
                         beyond its pool's reserve is also capped, with or
                         without this option, at the device's allocatable
                         memory less a host reserve; a pool that grows to
                         serve a lending allocation can pass that cap
                         (backends/cudf/contracts/device-memory.md).
  --device-reserve SIZE|limit
                         On an integrated device, grow the process device
                         pool by SIZE bytes (units as above), or by the
                         limit in force with "limit", once the query's
                         context exists and before it reads input, so the
                         query takes memory the pool already holds instead
                         of growing it on demand. Capped at the limit in
                         force; lasts the one query (cugeo-geometry-query keeps the
                         pool's reserve until it exits). Does nothing on a
                         discrete device or with a device allocator. A
                         refused growth is trimmed back and the query runs
                         as without the option; a failed one prints an
                         sx_query_device_reserve_error record and the query
                         runs on.
  --help                 Print this help
"#,
            $test_options,
            r#"
Output:
  UTF-8 TSV with one header row. NULL is \\N; backslash, tab, newline, and
  carriage return in text are escaped as \\\\, \\t, \\n, and \\r. Binary
  (bytea) values use PostgreSQL's hex output, so they read \\\\x0102...

Bootstrap environment:
  CUGEO_GEOMETRY_CUDF_LIBRARY
  CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST (optional stricter image pin)
"#
        )
    };
}

#[cfg(not(feature = "test-device-allocator"))]
pub const USAGE: &str = usage!("");

#[cfg(feature = "test-device-allocator")]
pub const USAGE: &str = usage!(
    r#"
Test support:
  --device-allocator-library PATH
                         Load the test device allocator library at PATH and
                         run every context in host-allocator mode: all of
                         its device memory, the spatial child's included,
                         comes from that allocator.
"#
);

/// The bytes a query entry point asks the process device pool to hold ahead
/// of a query (`cugeo_geometry_cudf_device_reserve_grow`): cugeo-geometry-query's `--device-reserve`,
/// a session's `device_reserve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceReserveRequest {
    /// These bytes, capped at the context's limit in force; nonzero.
    Bytes(u64),
    /// The context's limit in force (`u64::MAX`, which the cap brings down).
    Limit,
}

impl DeviceReserveRequest {
    /// The `requested_bytes` of `cugeo_geometry_cudf_device_reserve_grow`.
    pub const fn requested_bytes(self) -> u64 {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Limit => u64::MAX,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QueryCliConfig {
    pub sql_path: PathBuf,
    pub file_catalog: LocalFileCatalog,
    /// Planner Select options (`--force-generic`).
    pub select: SelectOptions,
    /// Declared key columns (`--unique-key`).
    pub unique_keys: UniqueKeys,
    /// Device memory limit in bytes (`--device-memory-limit`); 0 for none.
    pub device_memory_limit_bytes: u64,
    /// The process pool's growth ahead of the query (`--device-reserve`).
    pub device_reserve: Option<DeviceReserveRequest>,
    /// Test device allocator library (`--device-allocator-library`).
    #[cfg(feature = "test-device-allocator")]
    pub device_allocator_library: Option<PathBuf>,
}

/// Fully loaded handoff to the local-file query engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalFileQueryRequest {
    pub sql: String,
    pub sql_path: PathBuf,
    pub file_catalog: LocalFileCatalog,
}

/// Exact native artifacts selected by process bootstrap.
#[cfg(feature = "cudf-request")]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeQueryBootstrap {
    pub library: PathBuf,
    pub expected_backend_digest: Option<CugeoGeometryCudfDigest256>,
    /// A test device allocator library for every context (host-allocator
    /// mode); never set from the environment.
    #[cfg(feature = "test-device-allocator")]
    pub device_allocator_library: Option<PathBuf>,
}

#[cfg(feature = "cudf-request")]
impl NativeQueryBootstrap {
    /// # Errors
    /// Returns bootstrap configuration errors for missing/invalid native image
    /// selection or expected backend digest.
    pub fn from_process_env() -> Result<Self, LocalFileQueryError> {
        Self::from_lookup(std::env::var_os)
    }

    /// Frees available KvikIO CUDA-pinned POSIX bounce buffers after validating
    /// this image and its expected digest. Returns bytes freed after successful
    /// context cleanup. The ordinal supplies a primary CUDA context for portable
    /// host frees, not a device filter on this process-wide cache.
    ///
    /// Borrowers remain valid and may return or refill the cache later. This
    /// neither drains I/O nor synchronizes streams; callers seeking clean exit
    /// must complete their work and return its buffers while CUDA remains live.
    /// Errors may follow partial frees; cleanup failure can prevent context
    /// restoration. This does not trim libcudf's default pinned pool or device
    /// reserve, or change process-owner policy.
    ///
    /// # Errors
    /// Returns image/identity/device or native cache-trim/cleanup errors;
    /// some buffers may already have been freed when cleanup fails.
    pub fn trim_io_pinned_cache(&self, device_ordinal: i32) -> Result<u64, LocalFileQueryError> {
        // SAFETY: bootstrap selects the same trusted native image as execution.
        unsafe {
            crate::native_grouped_request::trim_io_pinned_cache(
                self.library.as_os_str(),
                self.expected_backend_digest,
                device_ordinal,
            )
        }
        .map_err(LocalFileQueryError::image_load)
    }

    fn from_lookup(
        mut lookup: impl FnMut(&'static str) -> Option<OsString>,
    ) -> Result<Self, LocalFileQueryError> {
        fn path(
            lookup: &mut impl FnMut(&'static str) -> Option<OsString>,
            name: &'static str,
        ) -> Result<PathBuf, LocalFileQueryError> {
            let value = lookup(name).ok_or(LocalFileQueryError::MissingEnvironment(name))?;
            if value.is_empty() {
                return Err(LocalFileQueryError::EmptyEnvironment(name));
            }
            Ok(PathBuf::from(value))
        }

        let library = path(&mut lookup, "CUGEO_GEOMETRY_CUDF_LIBRARY")?;
        let expected_backend_digest = lookup("CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST")
            .map(|value| {
                value
                    .into_string()
                    .map_err(|_| LocalFileQueryError::InvalidDigest("must be valid UTF-8"))
                    .and_then(|value| parse_digest(&value))
            })
            .transpose()?;
        Ok(Self {
            library,
            expected_backend_digest,
            #[cfg(feature = "test-device-allocator")]
            device_allocator_library: None,
        })
    }
}

/// The build identity of the bootstrapped image, the one query execution
/// loads. Reads static image data without initializing CUDA. A configured
/// `CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST` pin is enforced as execution
/// enforces it, so a reported identity is one a query would accept.
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image-load, build-identity validation or expected-backend-digest errors.
pub fn native_build_identity(
    bootstrap: &NativeQueryBootstrap,
) -> Result<NativeBuildIdentity, LocalFileQueryError> {
    accepted_image(bootstrap).map(|(_, identity)| identity)
}

/// The bootstrapped image, preloaded, and its build identity, once the
/// identity and any digest pin are accepted as execution accepts them.
/// Reads static image data without initializing CUDA. A process owner sets
/// the device reserve policy through it
/// ([`PreloadedImage::set_device_reserve_policy`]).
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image-load, build-identity validation or expected-backend-digest errors.
pub fn accepted_image(
    bootstrap: &NativeQueryBootstrap,
) -> Result<(PreloadedImage, NativeBuildIdentity), LocalFileQueryError> {
    // SAFETY: process bootstrap supplies the explicitly selected image path,
    // the same one query execution loads.
    let image = unsafe { NativeGroupedRequestRuntime::preload(&bootstrap.library) }
        .map_err(LocalFileQueryError::image_load)?;
    let identity = image
        .build_identity()
        .map_err(LocalFileQueryError::native)?;
    if let Some(expected) = bootstrap.expected_backend_digest {
        if identity.complete_backend_digest != expected {
            return Err(LocalFileQueryError::native(
                NativeGroupedRequestError::check(
                    "backend digest pin",
                    format!(
                        "the loaded image's complete backend digest {} does not match \
                         CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST {}",
                        digest_hex(&identity.complete_backend_digest),
                        digest_hex(&expected)
                    ),
                ),
            ));
        }
    }
    Ok((image, identity))
}

/// Development resource budget for local-file queries: one device budget
/// shared by every memory domain, taken from the device memory that is free
/// when the query's context is created.
///
/// Headroom is `min(max(total / 8, 2 GiB), free / 2)` for uncharged scratch
/// and context growth. No free MiB is device-memory exhaustion
/// ([`NativeGroupedRequestError::exhausts_device_memory`]). Each domain
/// (input, spatial, relational, export) may use the whole budget; native
/// charges them against the one composite budget rather than fixed shares.
/// The declared host envelope is the physical host memory, which really bounds
/// host staging, and stays the same for every context in the process.
///
/// A nonzero `device_memory_limit_bytes` caps the budget too, and is passed to
/// the context, which then holds at most that many device bytes at once.
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns a device-memory resource error when the available envelope
/// cannot satisfy the configured minimum.
pub fn local_file_development_resources(
    device_ordinal: i32,
    free_device_bytes: u64,
    total_device_bytes: u64,
    host_memory_bytes: u64,
    device_memory_limit_bytes: u64,
) -> Result<NativeGroupedResources, LocalFileQueryError> {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    let headroom = (total_device_bytes / 8)
        .max(2 * GIB)
        .min(free_device_bytes / 2);
    let mut budget = (free_device_bytes - headroom) / MIB * MIB;
    if device_memory_limit_bytes != 0 {
        budget = budget.min(device_memory_limit_bytes);
    }
    if budget == 0 {
        return Err(LocalFileQueryError::native(
            NativeGroupedRequestError::device_memory_exhausted(
                "device memory",
                format!("device {device_ordinal} is out of memory: {free_device_bytes} bytes free"),
            ),
        ));
    }
    Ok(NativeGroupedResources {
        device_ordinal,
        input_device_bytes: budget,
        spatial_device_bytes: budget,
        relational_device_bytes: budget,
        export_device_bytes: budget,
        composite_device_bytes: budget,
        pinned_host_bytes: host_memory_bytes.max(MIB),
        device_memory_limit_bytes,
    })
}

/// Physical host memory in bytes, or zero when the platform cannot report it.
#[cfg(feature = "cudf-request")]
fn host_memory_bytes() -> u64 {
    // SAFETY: sysconf has no preconditions and only reads system limits.
    let (pages, page_bytes) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGESIZE),
        )
    };
    u64::try_from(pages)
        .unwrap_or(0)
        .saturating_mul(u64::try_from(page_bytes).unwrap_or(0))
}

/// Total bytes of one CUDA device. The guard keeps the device's primary
/// context retained until it is dropped, so a native context created
/// meanwhile adopts it rather than re-creating it. The free bytes come from
/// the native library ([`session_device_room`]), which sizes work from
/// the same reading.
#[cfg(feature = "cudf-request")]
struct PrimaryDeviceMemory {
    driver: libloading::Library,
    device: i32,
    total: u64,
}

#[cfg(feature = "cudf-request")]
impl PrimaryDeviceMemory {
    fn query(ordinal: i32) -> Result<Self, LocalFileQueryError> {
        use std::ffi::c_void;
        type Init = unsafe extern "C" fn(u32) -> i32;
        type DeviceGet = unsafe extern "C" fn(*mut i32, i32) -> i32;
        type Retain = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
        type TotalMem = unsafe extern "C" fn(*mut usize, i32) -> i32;
        let failed = |detail: String| {
            LocalFileQueryError::native(NativeGroupedRequestError::check(
                "device memory",
                format!("device memory: {detail}"),
            ))
        };
        let missing = |error: libloading::Error| failed(error.to_string());
        let check = |name: &str, status: i32| {
            (status == 0)
                .then_some(())
                .ok_or_else(|| failed(format!("{name} returned CUDA status {status}")))
        };
        // SAFETY: libcuda.so.1 is the CUDA driver the native backend itself
        // loads; every symbol below is declared with its cuda.h signature.
        unsafe {
            let driver = libloading::Library::new("libcuda.so.1").map_err(missing)?;
            let init = *driver.get::<Init>(b"cuInit\0").map_err(missing)?;
            let device_get = *driver.get::<DeviceGet>(b"cuDeviceGet\0").map_err(missing)?;
            let retain = *driver
                .get::<Retain>(b"cuDevicePrimaryCtxRetain\0")
                .map_err(missing)?;
            let total_mem = *driver
                .get::<TotalMem>(b"cuDeviceTotalMem_v2\0")
                .map_err(missing)?;
            check("cuInit", init(0))?;
            let mut device = 0;
            check("cuDeviceGet", device_get(&mut device, ordinal))?;
            let mut context = std::ptr::null_mut();
            check("cuDevicePrimaryCtxRetain", retain(&mut context, device))?;
            let mut memory = Self {
                driver,
                device,
                total: 0,
            };
            let mut total = 0_usize;
            check("cuDeviceTotalMem", total_mem(&mut total, device))?;
            memory.total = total as u64;
            Ok(memory)
        }
    }
}

/// The two native readings a session's budget is sized from: the device's
/// free bytes as native admission reads them
/// ([`PreloadedImage::device_free_bytes`]) and the bytes the process device
/// pool holds as its reserve ([`PreloadedImage::device_reserve_bytes`]).
#[cfg(feature = "cudf-request")]
trait DeviceMemoryReadings {
    fn free_bytes(&self, ordinal: i32) -> Result<u64, NativeGroupedRequestError>;
    fn pool_reserve_bytes(&self, ordinal: i32) -> Result<u64, NativeGroupedRequestError>;
}

#[cfg(feature = "cudf-request")]
impl DeviceMemoryReadings for PreloadedImage {
    fn free_bytes(&self, ordinal: i32) -> Result<u64, NativeGroupedRequestError> {
        self.device_free_bytes(ordinal)
    }
    fn pool_reserve_bytes(&self, ordinal: i32) -> Result<u64, NativeGroupedRequestError> {
        self.device_reserve_bytes(ordinal)
    }
}

#[cfg(feature = "cudf-request")]
impl DeviceMemoryReadings for NativeGroupedRequestRuntime {
    fn free_bytes(&self, ordinal: i32) -> Result<u64, NativeGroupedRequestError> {
        self.device_free_bytes(ordinal)
    }
    fn pool_reserve_bytes(&self, ordinal: i32) -> Result<u64, NativeGroupedRequestError> {
        self.device_reserve_bytes(ordinal)
    }
}

/// The device memory a session's budget is sized from: `free`, the device's
/// free bytes, and `reserve`, the bytes the session's allocations can reuse
/// that the device does not report free. Their sum is the session's room.
#[cfg(feature = "cudf-request")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SessionDeviceRoom {
    free: u64,
    reserve: u64,
}

#[cfg(feature = "cudf-request")]
impl SessionDeviceRoom {
    fn bytes(self) -> u64 {
        self.free.saturating_add(self.reserve)
    }
}

/// How many times a pool session's sample is taken before the smallest is
/// used.
#[cfg(feature = "cudf-request")]
const POOL_ROOM_SAMPLES: usize = 4;

/// The room of a session on `ordinal`, read now.
///
/// `allocator_reserve` is `Some` for a session with an application
/// allocator: what that allocator reports it can still lend. Its room is the
/// device's free bytes plus that; the process pool's reserve is never read,
/// since the session allocates nothing from the pool.
///
/// `None` counts the pool reserve with device free bytes. A release moves
/// bytes between these readings, so the reserve is sampled on both sides of
/// the free-byte reading. Equal reserve readings admit the sample; after
/// [`POOL_ROOM_SAMPLES`] unsettled samples the smallest room, using each
/// sample's smaller reserve, prevents overstatement. Native reading errors
/// propagate.
#[cfg(feature = "cudf-request")]
fn session_device_room(
    readings: &impl DeviceMemoryReadings,
    ordinal: i32,
    allocator_reserve: Option<u64>,
) -> Result<SessionDeviceRoom, LocalFileQueryError> {
    let native = LocalFileQueryError::native;
    if let Some(reserve) = allocator_reserve {
        let free = readings.free_bytes(ordinal).map_err(native)?;
        return Ok(SessionDeviceRoom { free, reserve });
    }
    let mut smallest: Option<SessionDeviceRoom> = None;
    for _ in 0..POOL_ROOM_SAMPLES {
        let before = readings.pool_reserve_bytes(ordinal).map_err(native)?;
        let free = readings.free_bytes(ordinal).map_err(native)?;
        let after = readings.pool_reserve_bytes(ordinal).map_err(native)?;
        let room = SessionDeviceRoom {
            free,
            reserve: before.min(after),
        };
        if before == after {
            return Ok(room);
        }
        if smallest.is_none_or(|smallest| room.bytes() < smallest.bytes()) {
            smallest = Some(room);
        }
    }
    Ok(smallest.expect("POOL_ROOM_SAMPLES is not zero"))
}

#[cfg(feature = "cudf-request")]
impl Drop for PrimaryDeviceMemory {
    fn drop(&mut self) {
        type Release = unsafe extern "C" fn(i32) -> i32;
        // SAFETY: releases exactly the retain taken in `query` on the same
        // driver library, which is still loaded.
        unsafe {
            if let Ok(release) = self
                .driver
                .get::<Release>(b"cuDevicePrimaryCtxRelease_v2\0")
            {
                release(self.device);
            }
        }
    }
}

#[cfg(feature = "cudf-request")]
#[derive(Debug)]
pub enum LocalFileQueryError {
    MissingEnvironment(&'static str),
    EmptyEnvironment(&'static str),
    InvalidDigest(&'static str),
    /// The process could not load the native image or set up its device:
    /// a native call's failure, with its status, or a check Rust makes
    /// (the digest pin, the CUDA driver's device memory report, a device
    /// with no free memory), without one.
    Native(Box<NativeGroupedRequestError>),
    /// The image cannot load in this process: another component loaded a
    /// library under a soname the image needs, from another series, first.
    /// A missing capability of the process, found before any device
    /// allocation.
    ConflictingLibrary(ConflictingLibrary),
    /// Sizing a query's envelopes from the device memory free at its start
    /// failed: a native call's failure, with its status, or a check Rust
    /// makes, without one. The context exists, and a later query may fit.
    QuerySizing(Box<NativeGroupedRequestError>),
    /// A query failure no query stage raised, such as a result that has no
    /// text output or a query on a context a panic left without a runtime.
    Query(String),
    /// A failure of a query stage, with the layer that raised it, its
    /// refusal class and the native status code when the native image
    /// raised it.
    Failed(FileQueryError),
    /// A frontend conversion refusal, without a native call or session.
    FrontendExport(crate::failure::FrontendExportFailure),
    /// A session query that ran out of memory: device memory, beside the
    /// results the session's caller still holds, or host memory.
    /// `error` is the failure that ran out, a query stage's
    /// ([`Self::Failed`]) or the query's sizing ([`Self::QuerySizing`]); its
    /// stage, native failure, class and SQLSTATE are this error's.
    ResourceLimit {
        error: Box<LocalFileQueryError>,
        memory: ExhaustedMemory,
    },
    /// A query on a closed session.
    SessionClosed,
    /// A session device memory limit that is nonzero and below the native
    /// minimum context limit: a configuration no release of results fixes.
    DeviceMemoryLimitBelowMinimum {
        limit: u64,
        minimum: u64,
    },
    Output(io::Error),
}

/// The memory a [`LocalFileQueryError::ResourceLimit`] ran out of.
#[cfg(feature = "cudf-request")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExhaustedMemory {
    /// Device memory or the session's device memory limit
    /// ([`FileQueryError::exhausts_device_memory`]).
    Device {
        /// Device bytes held by live results of the same session.
        retained_device_bytes: u64,
        retained_results: usize,
    },
    /// Host memory ([`FileQueryError::exhausts_host_memory`]): pinned memory
    /// and its pageable fallback, a context's host allocator or the SDK's own
    /// host allocations could not serve an allocation. The session's results
    /// hold device memory, so releasing them does not free it.
    Host,
}

#[cfg(feature = "cudf-request")]
impl fmt::Display for LocalFileQueryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEnvironment(name) => {
                write!(
                    formatter,
                    "required bootstrap environment variable {name} is not set"
                )
            }
            Self::EmptyEnvironment(name) => {
                write!(formatter, "bootstrap environment variable {name} is empty")
            }
            Self::InvalidDigest(detail) => {
                write!(formatter, "CUGEO_GEOMETRY_CUDF_EXPECTED_BACKEND_DIGEST {detail}")
            }
            Self::Native(error) => write!(formatter, "native bootstrap failed: {error}"),
            Self::QuerySizing(error) => {
                write!(formatter, "sizing the query's device memory: {error}")
            }
            Self::ConflictingLibrary(conflict) => {
                write!(formatter, "native bootstrap refused: {conflict}")
            }
            Self::Query(detail) => formatter.write_str(detail),
            Self::Failed(error) => error.fmt(formatter),
            Self::FrontendExport(error) => error.fmt(formatter),
            Self::ResourceLimit {
                error,
                memory:
                    ExhaustedMemory::Device {
                        retained_device_bytes,
                        retained_results,
                    },
            } => write!(
                formatter,
                "{error} (resource limit: {retained_results} live results of this session retain {retained_device_bytes} device bytes)"
            ),
            Self::ResourceLimit {
                error,
                memory: ExhaustedMemory::Host,
            } => write!(formatter, "{error} (resource limit: host memory ran out)"),
            Self::SessionClosed => formatter.write_str("the session is closed"),
            Self::DeviceMemoryLimitBelowMinimum { limit, minimum } => write!(
                formatter,
                "the session device memory limit of {limit} bytes is below the {minimum}-byte minimum"
            ),
            Self::Output(source) => write!(formatter, "cannot write TSV result: {source}"),
        }
    }
}

#[cfg(feature = "cudf-request")]
impl LocalFileQueryError {
    fn frontend_export_failure(&self) -> Option<&crate::failure::FrontendExportFailure> {
        match self {
            Self::FrontendExport(error) => Some(error),
            Self::ResourceLimit { error, .. } => error.frontend_export_failure(),
            _ => None,
        }
    }

    /// The query stage or frontend export step, absent outside either path.
    pub fn stage(&self) -> Option<&'static str> {
        self.frontend_export_failure()
            .map(|error| error.stage())
            .or_else(|| self.stage_failure().map(|error| error.stage().as_str()))
    }

    /// The query stage failure behind this error: its stage, layer, refusal
    /// class and native status. `None` for bootstrap, configuration, session
    /// and output failures, which no query stage raised.
    pub fn stage_failure(&self) -> Option<&FileQueryError> {
        match self {
            Self::Failed(error) => Some(error),
            Self::ResourceLimit { error, .. } => error.stage_failure(),
            _ => None,
        }
    }

    /// The native failure outside any query stage behind this error: a
    /// bootstrap's ([`Self::Native`]) or a query sizing's
    /// ([`Self::QuerySizing`]), also as a session's resource limit.
    /// `None` for every other variant.
    pub fn native_failure(&self) -> Option<&NativeGroupedRequestError> {
        match self {
            Self::Native(error) | Self::QuerySizing(error) => Some(error.as_ref()),
            Self::ResourceLimit { error, .. } => error.native_failure(),
            _ => None,
        }
    }

    /// The layer that raised the failure: a query stage's, or
    /// [`RejectionLayer::Native`](crate::file_query::RejectionLayer::Native)
    /// for a native failure outside a stage that has a native status
    /// ([`NativeGroupedRequestError::layer`]); frontend for an export refusal.
    /// `None` otherwise.
    pub fn layer(&self) -> Option<crate::file_query::RejectionLayer> {
        if let Some(error) = self.frontend_export_failure() {
            return Some(error.layer());
        }
        match (self.stage_failure(), self.native_failure()) {
            (Some(error), _) => Some(error.layer()),
            (None, Some(error)) => error.layer(),
            (None, None) => None,
        }
    }

    /// Whether the failure ran out of device memory or another extent the
    /// memory budget sets: a query stage's
    /// ([`FileQueryError::exhausts_device_memory`]), else the native
    /// status's outside a stage
    /// ([`NativeGroupedRequestError::exhausts_device_memory`]).
    pub fn exhausts_device_memory(&self) -> bool {
        match (self.stage_failure(), self.native_failure()) {
            (Some(error), _) => error.exhausts_device_memory(),
            (None, Some(error)) => error.exhausts_device_memory(),
            (None, None) => false,
        }
    }

    /// Whether the failure ran out of host memory: a query stage's
    /// ([`FileQueryError::exhausts_host_memory`]), else the native status's
    /// outside a stage ([`NativeGroupedRequestError::exhausts_host_memory`]),
    /// or a frontend export's host-exhaustion flag.
    pub fn exhausts_host_memory(&self) -> bool {
        if let Some(error) = self.frontend_export_failure() {
            return error.exhausts_host_memory();
        }
        match (self.stage_failure(), self.native_failure()) {
            (Some(error), _) => error.exhausts_host_memory(),
            (None, Some(error)) => error.exhausts_host_memory(),
            (None, None) => false,
        }
    }

    /// The class of a refusal: a query stage's, a native failure's outside
    /// a stage ([`NativeGroupedRequestError::refusal_class`]), or
    /// [`RefusalClass::MissingCapability`] for a conflicting library. `None`
    /// for a failure that is not a refusal. Frontend export refusals retain
    /// their class.
    pub fn refusal_class(&self) -> Option<RefusalClass> {
        if let Some(error) = self.frontend_export_failure() {
            return Some(error.refusal_class());
        }
        match (self, self.stage_failure(), self.native_failure()) {
            (Self::ConflictingLibrary(_), _, _) => Some(RefusalClass::MissingCapability),
            (_, Some(error), _) => error.refusal_class(),
            (_, None, Some(error)) => error.refusal_class(),
            (_, None, None) => None,
        }
    }

    /// The SQLSTATE of the failure: a query stage's
    /// ([`FileQueryError::sqlstate`]), a native failure's outside a stage
    /// ([`NativeGroupedRequestError::sqlstate`]), else its refusal class's
    /// ([`RefusalClass::sqlstate`]), including frontend export refusals.
    /// `None` when none determines one.
    pub fn sqlstate(&self) -> Option<&'static str> {
        if let Some(error) = self.frontend_export_failure() {
            return Some(error.sqlstate());
        }
        match (self.stage_failure(), self.native_failure()) {
            (Some(error), _) => error.sqlstate(),
            (None, Some(error)) => error.sqlstate(),
            (None, None) => self.refusal_class().map(|class| class.sqlstate(false)),
        }
    }

    /// A bootstrap's native failure ([`Self::Native`]).
    pub(crate) fn native(error: NativeGroupedRequestError) -> Self {
        Self::Native(Box::new(error))
    }

    /// A failure to load the bootstrapped image.
    pub(crate) fn image_load(error: NativeGroupedRequestError) -> Self {
        match error.conflicting_library() {
            Some(conflict) => Self::ConflictingLibrary(conflict.clone()),
            None => Self::native(error),
        }
    }

    /// The cugeo-geometry-cudf status code (`CUGEO_GEOMETRY_CUDF_*`) of a failure the native image
    /// raised, in a query stage or outside one, such as
    /// `CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE`.
    pub fn native_status(&self) -> Option<i32> {
        match (self.stage_failure(), self.native_failure()) {
            (Some(error), _) => error.native_status(),
            (None, Some(error)) => error.status(),
            (None, None) => None,
        }
    }
}

#[cfg(feature = "cudf-request")]
impl std::error::Error for LocalFileQueryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Output(source) => Some(source),
            _ => None,
        }
    }
}

/// A native failure outside the adapter, typed with the stage and layer
/// that raised it (and its resource class) exactly as adapter failures are.
#[cfg(feature = "cudf-request")]
fn native_query_error(
    stage: FileQueryStage,
    error: crate::native_grouped_request::NativeGroupedRequestError,
) -> LocalFileQueryError {
    LocalFileQueryError::Failed(FileQueryError::runtime::<NativeGroupedRequestRuntime>(
        stage, error,
    ))
}

/// Discover the mapped Parquet schemas, compile the query-specific capability
/// offer, and execute the grouped query against the exact bootstrapped image.
/// Geometry is EWKB, as in every entry point of this module but
/// [`QuerySession`].
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image/device/bootstrap errors or a staged query error for SQL,
/// source discovery/binding, planning, admission, execution or host delivery failure.
pub fn execute_local_file_query(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    execute_local_file_query_with_expected_rows(request, bootstrap, &[])
}

/// Execute a local-file query after asserting the native Parquet metadata row
/// count for each named relation. This is intended for profiled acceptance
/// runs whose result oracle is only meaningful for one exact dataset scale.
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image/device/bootstrap errors or a staged query error for SQL,
/// source discovery/binding, planning, admission, execution or host delivery failure.
pub fn execute_local_file_query_with_expected_rows(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    expected_rows: &[(&str, u64)],
) -> Result<GroupedHostResult, LocalFileQueryError> {
    execute_local_file_query_with_options(
        request,
        bootstrap,
        expected_rows,
        SelectOptions::default(),
        &UniqueKeys::new(),
        0,
        None,
    )
}

/// [`execute_local_file_query_with_expected_rows`] with explicit planner
/// Select options (the `cugeo-geometry-query --force-generic` flag), declared key
/// columns (`--unique-key`), a device memory limit in bytes
/// (`--device-memory-limit`, 0 for none) and the process pool's growth ahead
/// of the query (`--device-reserve`, `None` for none).
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image/device/bootstrap errors or a staged query error for SQL,
/// source discovery/binding, planning, admission, execution or host delivery failure.
pub fn execute_local_file_query_with_options(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    expected_rows: &[(&str, u64)],
    select: SelectOptions,
    unique_keys: &UniqueKeys,
    device_memory_limit_bytes: u64,
    device_reserve: Option<DeviceReserveRequest>,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    execute_query_configured(
        &request.sql,
        &request.file_catalog,
        bootstrap,
        expected_rows,
        QueryDevice::local(true, device_memory_limit_bytes, device_reserve),
        |config| {
            config.select = select;
            config.unique_keys = unique_keys.clone();
        },
    )
}

/// [`execute_local_file_query_with_expected_rows`] with `configure` applied to
/// the adapter configuration after source discovery has set its catalog,
/// request limits and geometry hints.
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image/device/bootstrap errors or a staged query error for SQL,
/// source discovery/binding, planning, admission, execution or host delivery failure.
pub fn execute_local_file_query_configured(
    request: &LocalFileQueryRequest,
    bootstrap: &NativeQueryBootstrap,
    expected_rows: &[(&str, u64)],
    configure: impl FnOnce(&mut FileQueryConfig),
) -> Result<GroupedHostResult, LocalFileQueryError> {
    execute_query_configured(
        &request.sql,
        &request.file_catalog,
        bootstrap,
        expected_rows,
        QueryDevice::local(true, 0, None),
        configure,
    )
}

/// Execute SQL for an embedding host, returning an independently owned host
/// result after native query resources have been released. Unlike the CLI,
/// embeddings make no process-owner choices: libcudf's process-wide pinned
/// resource stays as it is, and the device pool's free blocks are returned to
/// the device when the query's native context is released, before this
/// returns, unless the process's owner chose to retain them (the choice is
/// process-wide: a local-file query entry point of this module, run earlier
/// in the same process, makes it).
#[cfg(feature = "cudf-request")]
/// # Errors
/// Returns image/device/bootstrap errors or a staged query error for SQL,
/// source discovery/binding, planning, admission, execution or host delivery failure.
pub fn execute_sql(
    sql: &str,
    file_catalog: &LocalFileCatalog,
    bootstrap: &NativeQueryBootstrap,
) -> Result<GroupedHostResult, LocalFileQueryError> {
    execute_query_configured(
        sql,
        file_catalog,
        bootstrap,
        &[],
        QueryDevice::local(false, 0, None),
        |_| {},
    )
}

/// The host result of `sql`, its geometry in EWKB unless
/// `configure` asks for another encoding.
#[cfg(feature = "cudf-request")]
fn execute_query_configured(
    sql: &str,
    file_catalog: &LocalFileCatalog,
    bootstrap: &NativeQueryBootstrap,
    expected_rows: &[(&str, u64)],
    device: QueryDevice,
    configure: impl FnOnce(&mut FileQueryConfig),
) -> Result<GroupedHostResult, LocalFileQueryError> {
    let profile = crate::native_grouped_request::query_profile_enabled();
    let total_start = std::time::Instant::now();
    let result = run_query(
        sql,
        file_catalog,
        bootstrap,
        expected_rows,
        device,
        |config| {
            config.result_geometry_encoding = crate::file_query::ResultGeometryEncoding::Ewkb;
            configure(config);
        },
        |runtime, context, request, sources| {
            crate::file_query::execute_bound_query_in_context(runtime, context, request, sources)
        },
    )?;
    if profile {
        // The published result schema, as PostgreSQL type names (the case
        // table checks a case's `[compare] pg_types` against this line).
        let columns = result
            .columns()
            .iter()
            .map(|column| {
                serde_json::json!({
                    "name": column.field().name,
                    "type": postgres_type_name(&column.field().value_type.data),
                })
            })
            .collect::<Vec<_>>();
        eprintln!(
            "{}",
            serde_json::json!({
                "cugeo_geometry_cudf_query_profile": 1,
                "stage": "result_schema",
                "columns": columns,
            })
        );
    }
    if profile {
        // unattributed_ms is the end-to-end time no top-level stage covers.
        // native_execute_ms is the attributed native execution time, which
        // the native `operator` stage breaks down.
        let elapsed = query_profile_ms(total_start);
        let (attributed, native_execute) = query_profile_totals();
        eprintln!(
            "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"end_to_end\",\"elapsed_ms\":{elapsed:.3},\"attributed_ms\":{attributed:.3},\"native_execute_ms\":{native_execute:.3},\"unattributed_ms\":{:.3}}}",
            elapsed - attributed,
        );
    }
    Ok(result)
}

#[cfg(feature = "cudf-request")]
fn validate_expected_rows(
    discovery: &crate::native_grouped_request::NativeFileCatalogDiscovery,
    expected_rows: &[(&str, u64)],
) -> Result<(), LocalFileQueryError> {
    for (name, expected) in expected_rows {
        let relation = crate::source::FileRelation::new(*name)
            .map_err(|error| LocalFileQueryError::Query(error.to_string()))?;
        let actual = discovery
            .bound_catalog()
            .iter()
            .find(|source| source.relation() == &relation)
            .map(|source| source.row_count())
            .ok_or_else(|| {
                LocalFileQueryError::Query(format!(
                    "expected input-row assertion names unmapped relation {relation}"
                ))
            })?
            .ok_or_else(|| {
                LocalFileQueryError::Query(format!(
                    "input relation {relation} has an unknown row count at discovery \
                     (a Shapefile's live rows are known only after its .dbf is read; \
                     a FlatGeobuf header may declare 0 features), so it has no \
                     input-row assertion"
                ))
            })?;
        if actual != *expected {
            return Err(LocalFileQueryError::Query(format!(
                "input relation {relation} has {actual} rows, expected {expected}"
            )));
        }
    }
    Ok(())
}

/// The device a query runs on and the process-level choices it may make.
#[cfg(feature = "cudf-request")]
#[derive(Clone, Debug)]
struct QueryDevice {
    ordinal: i32,
    /// Whether the caller owns the process (the CLI) and may make
    /// process-wide choices.
    process_owner: bool,
    /// The query context's device memory limit in bytes, 0 for none.
    device_memory_limit_bytes: u64,
    /// The process pool's growth ahead of work, made once the context
    /// exists; `None` for none.
    device_reserve: Option<DeviceReserveRequest>,
    /// Size each query's envelopes from the device's free memory when it
    /// starts, within context envelopes sized from total device memory.
    /// Only without a device memory limit; otherwise the context's
    /// envelopes, sized once, serve every query.
    budget_per_query: bool,
    /// The caller's device allocator for the context; `None` for the
    /// process device pool.
    device_allocator: Option<crate::native_grouped_request::CallerDeviceAllocator>,
}

#[cfg(feature = "cudf-request")]
impl QueryDevice {
    /// Device 0 on the process device pool, with one context budget sized
    /// when it opens: the local-file query entry points' device.
    fn local(
        process_owner: bool,
        device_memory_limit_bytes: u64,
        device_reserve: Option<DeviceReserveRequest>,
    ) -> Self {
        Self {
            ordinal: 0,
            process_owner,
            device_memory_limit_bytes,
            device_reserve,
            budget_per_query: false,
            device_allocator: None,
        }
    }
}

/// Bootstrap the image on `device`, discover `file_catalog` in a fresh
/// native context, and hand the runtime, context, bound query and sources to
/// `run`. The context (and the file sources opened through it) is released
/// before this returns; whatever `run` returns may outlive it.
#[cfg(feature = "cudf-request")]
fn run_query<T>(
    sql: &str,
    file_catalog: &LocalFileCatalog,
    bootstrap: &NativeQueryBootstrap,
    expected_rows: &[(&str, u64)],
    device: QueryDevice,
    configure: impl FnOnce(&mut FileQueryConfig),
    run: impl FnOnce(
        &mut NativeGroupedRequestRuntime,
        &mut crate::native_grouped_request::NativeGroupedContext,
        &BoundQuery,
        &crate::source::BoundFileCatalog,
    ) -> Result<T, FileQueryError>,
) -> Result<T, LocalFileQueryError> {
    query_profile_begin();
    let mut native = QueryNative::open(bootstrap, device)?;
    let assignments = crate::file_query::sql_source_assignments(file_catalog)
        .map_err(LocalFileQueryError::Failed)?;
    let result = native.run(
        assignments,
        |discovery| validate_expected_rows(discovery, expected_rows),
        |discovery, semantics, options| {
            crate::file_query::compile_discovered(sql, discovery, semantics, configure, options)
        },
        run,
    );
    let profile = crate::native_grouped_request::query_profile_enabled();
    let release_start = std::time::Instant::now();
    drop(native);
    if profile {
        eprintln!(
            "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"context_release\",\"elapsed_ms\":{:.3}}}",
            query_profile_stage_ms(release_start),
        );
    }
    result
}

/// A loaded runtime and one native context on its device, serving one or
/// more queries in turn. Dropping it releases the caller's reference to
/// the context; native results retain the context until their own release.
#[cfg(feature = "cudf-request")]
struct QueryNative {
    /// Lent to each query's adapter while the query runs.
    runtime: Option<NativeGroupedRequestRuntime>,
    context: crate::native_grouped_request::NativeGroupedContext,
    /// The device and its total bytes, read when the context opened, when
    /// each query sizes its envelopes from the device's free memory at its
    /// start.
    budget_per_query: Option<(i32, u64)>,
    /// The caller's device allocator the context allocates from, whose
    /// reported free reserve counts as free device memory.
    device_allocator: Option<crate::native_grouped_request::CallerDeviceAllocator>,
    /// The process pool's growth made when the context opened; `None` when
    /// none was requested or the call failed.
    reservation: Option<DeviceReservation>,
}

/// The record a failed reservation prints to stderr; the query runs on, its
/// pool growing on demand.
#[cfg(feature = "cudf-request")]
fn device_reserve_error_record(
    request: DeviceReserveRequest,
    error: &NativeGroupedRequestError,
) -> serde_json::Value {
    let status = error.status();
    serde_json::json!({
        "sx_query_device_reserve_error": 1,
        "requested_bytes": request.requested_bytes(),
        "native_status": status,
        "native_status_name": status.and_then(crate::data::c_abi::cugeo_geometry_cudf_status_name),
        "message": error.to_string(),
    })
}

/// The bytes a caller's device allocator reports it can still lend from
/// memory it holds, which the device does not count as free: `None` without
/// an allocator, 0 for an allocator that reports nothing.
#[cfg(feature = "cudf-request")]
fn allocator_reserve_bytes(
    allocator: Option<&crate::native_grouped_request::CallerDeviceAllocator>,
) -> Option<u64> {
    allocator.map(crate::native_grouped_request::CallerDeviceAllocator::available_bytes)
}

// SAFETY: every `Rc` copy is confined to the context, including cached source,
// program and descriptor handles retained between queries. SessionResult,
// SessionChunks and PreparedLeaseHold contain no `Rc`, as their derived Send
// bounds enforce. Registered and prepared objects shared with caller handles
// sit behind the registry mutex; that state is Send + Sync by derivation
// (`native_grouped_request/prepared.rs` asserts it at compile time). Native
// context and runtime handles may be used from any one thread at a time,
// which `&mut self` on every method ensures.
#[cfg(feature = "cudf-request")]
unsafe impl Send for QueryNative {}

#[cfg(feature = "cudf-request")]
impl fmt::Debug for QueryNative {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("QueryNative")
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "cudf-request")]
impl QueryNative {
    /// Load the bootstrapped image and create a native context on `device`,
    /// with a device budget sized from the device's free memory now (and
    /// capped by `device.device_memory_limit_bytes`), or, with
    /// `device.budget_per_query`, from its total memory, each query then
    /// running under envelopes sized from the free memory at its start.
    fn open(
        bootstrap: &NativeQueryBootstrap,
        device: QueryDevice,
    ) -> Result<Self, LocalFileQueryError> {
        let profile = crate::native_grouped_request::query_profile_enabled();
        let total_start = std::time::Instant::now();
        let QueryDevice {
            ordinal,
            process_owner,
            device_memory_limit_bytes,
            device_reserve,
            budget_per_query,
            device_allocator,
        } = device;
        let budget_per_query = budget_per_query && device_memory_limit_bytes == 0;
        let (device_memory, device_ms, preloaded, preload_ms) = std::thread::scope(|scope| {
            let preload = scope.spawn(|| {
                let start = std::time::Instant::now();
                // SAFETY: process bootstrap supplies the explicitly selected image
                // path, the same one `load` receives below.
                let loaded = unsafe { NativeGroupedRequestRuntime::preload(&bootstrap.library) }
                    .map_err(LocalFileQueryError::image_load);
                (loaded, query_profile_ms(start))
            });
            // Held until the native context exists, which then reuses this
            // primary CUDA context.
            let device_start = std::time::Instant::now();
            let device_memory = PrimaryDeviceMemory::query(ordinal);
            let device_ms = query_profile_ms(device_start);
            let (preloaded, preload_ms) = preload.join().unwrap_or_else(|_| {
                let panicked = LocalFileQueryError::native(NativeGroupedRequestError::check(
                    "load libcugeo_geometry_cudf",
                    "image preload panicked",
                ));
                (Err(panicked), 0.0)
            });
            (device_memory, device_ms, preloaded, preload_ms)
        });
        let device_memory = device_memory?;
        let image = preloaded?;
        #[cfg(feature = "test-device-allocator")]
        let device_allocator = match &bootstrap.device_allocator_library {
            // SAFETY: the caller names a library built for this entry point.
            Some(path) => Some(
                unsafe {
                    crate::native_grouped_request::CallerDeviceAllocator::load(path, ordinal)
                }
                .map_err(|detail| {
                    LocalFileQueryError::native(NativeGroupedRequestError::check(
                        "load device allocator",
                        detail,
                    ))
                })?,
            ),
            None => device_allocator,
        };
        let room = session_device_room(
            &image,
            device_memory.device,
            allocator_reserve_bytes(device_allocator.as_ref()),
        )?;
        let (device_free_bytes, device_reserve_bytes) = (room.free, room.reserve);
        let free_device_bytes = room.bytes();
        let resources = local_file_development_resources(
            ordinal,
            if budget_per_query {
                device_memory.total
            } else {
                free_device_bytes
            },
            device_memory.total,
            host_memory_bytes(),
            device_memory_limit_bytes,
        )?;
        let mut runtime_config = NativeGroupedRuntimeConfig::new(resources);
        runtime_config.expected_backend_digest = bootstrap.expected_backend_digest;
        // Only the process-owning CLI makes process-wide choices.
        if process_owner {
            runtime_config.set_process_owner();
        }
        runtime_config.device_allocator = device_allocator.clone();
        let image_start = std::time::Instant::now();
        // SAFETY: process bootstrap supplies the explicitly selected image path,
        // plus an optional independently pinned digest.
        let mut runtime =
            unsafe { NativeGroupedRequestRuntime::load(&bootstrap.library, runtime_config) }
                .map_err(LocalFileQueryError::image_load)?;
        let image_ms = query_profile_ms(image_start);
        if profile {
            eprintln!(
            "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"bootstrap\",\"elapsed_ms\":{:.3},\"image_load_ms\":{image_ms:.3},\"image_preload_ms\":{preload_ms:.3},\"device_memory_ms\":{device_ms:.3},\"device_free_bytes\":{},\"device_reserve_bytes\":{device_reserve_bytes},\"device_total_bytes\":{},\"input_device_bytes\":{},\"spatial_device_bytes\":{},\"relational_device_bytes\":{},\"device_memory_limit_bytes\":{}}}",
            query_profile_stage_ms(total_start),
            device_free_bytes,
            device_memory.total,
            resources.input_device_bytes,
            resources.spatial_device_bytes,
            resources.relational_device_bytes,
            resources.device_memory_limit_bytes,
        );
        }

        let request_limits = GroupedRequestLimits::default();
        let context_start = std::time::Instant::now();
        let context = FileQueryRuntime::create_context(&mut runtime, request_limits)
            .map_err(|error| native_query_error(FileQueryStage::ContextCreation, error))?;
        let device_memory_total = device_memory.total;
        drop(device_memory);
        if profile {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"context_create\",\"elapsed_ms\":{:.3}}}",
                query_profile_ms(context_start),
            );
        }
        let reservation = device_reserve.and_then(|request| {
            runtime
                .reserve_device(&context, request.requested_bytes())
                .map_err(|error| eprintln!("{}", device_reserve_error_record(request, &error)))
                .ok()
        });
        Ok(Self {
            runtime: Some(runtime),
            context,
            budget_per_query: budget_per_query.then_some((ordinal, device_memory_total)),
            device_allocator,
            reservation,
        })
    }

    /// The process pool's growth made when the context opened.
    fn reservation(&self) -> Option<DeviceReservation> {
        self.reservation
    }

    /// libcudf's pinned host staging in this process, when the runtime is
    /// present.
    fn pinned_host_staging(
        &self,
    ) -> Option<Result<crate::native_grouped_request::PinnedHostStaging, NativeGroupedRequestError>>
    {
        self.runtime
            .as_ref()
            .map(NativeGroupedRequestRuntime::pinned_host_staging)
    }

    /// The envelopes the next query runs under, when the runtime is present.
    fn query_resources(&self) -> Option<crate::native_grouped_request::NativeGroupedResources> {
        self.runtime
            .as_ref()
            .map(NativeGroupedRequestRuntime::query_resources)
    }

    /// Register a prepared geometry object for `column` of the Parquet
    /// source at `path` on this context.
    fn prepare_geometry(
        &mut self,
        path: std::path::PathBuf,
        column: String,
    ) -> crate::native_grouped_request::PreparedGeometry {
        self.context.prepare_geometry(path, column)
    }

    /// Whether a query panicked while it held the runtime, which leaves
    /// this context unable to run more queries.
    fn is_poisoned(&self) -> bool {
        self.runtime.is_none()
    }

    /// With a per-query budget, size the next query's envelopes from the
    /// device's free memory and pool reserves now, as a fresh context's are,
    /// counting the retained state of prepared objects and registered table
    /// columns no query leases as free: an allocation that needs it
    /// releases it (`NativeGroupedContext::reclaimable_bytes`). It runs
    /// before the query is planned, while every object and table it names is
    /// leased.
    /// A failure is the query's (`LocalFileQueryError::QuerySizing`), not
    /// the bootstrap's: the context exists and a later query may fit.
    fn size_query(&mut self) -> Result<(), LocalFileQueryError> {
        let (Some((ordinal, device_total)), Some(runtime)) =
            (self.budget_per_query, self.runtime.as_mut())
        else {
            return Ok(());
        };
        let reclaimable = self.context.reclaimable_bytes();
        let sized = (|| {
            let room = session_device_room(
                &*runtime,
                ordinal,
                allocator_reserve_bytes(self.device_allocator.as_ref()),
            )?;
            let resources = local_file_development_resources(
                ordinal,
                room.bytes().saturating_add(reclaimable),
                device_total,
                host_memory_bytes(),
                0,
            )?;
            runtime
                .set_query_resources(Some(resources))
                .map_err(LocalFileQueryError::native)
        })();
        sized.map_err(|error| match error {
            LocalFileQueryError::Native(error) => LocalFileQueryError::QuerySizing(error),
            other => other,
        })
    }

    /// Run `register` with the runtime and this context, under envelopes
    /// sized as a query's are. Its failure is an input-load failure.
    fn register<T>(
        &mut self,
        register: impl FnOnce(
            &NativeGroupedRequestRuntime,
            &crate::native_grouped_request::NativeGroupedContext,
        )
            -> Result<T, crate::native_grouped_request::NativeGroupedRequestError>,
    ) -> Result<T, LocalFileQueryError> {
        self.size_query()?;
        let Some(runtime) = self.runtime.as_ref() else {
            return Err(LocalFileQueryError::Query(
                "a previous query on this context panicked while it held the runtime".to_owned(),
            ));
        };
        register(runtime, &self.context)
            .map_err(|error| native_query_error(FileQueryStage::InputLoad, error))
    }

    /// Discover assignments and compile once before handing the runtime,
    /// context, bound request and sources to `run`, with the prepared geometry objects and
    /// registered tables it names leased (`NativeGroupedContext::begin_prepared`)
    /// until its plan narrows the leases to what it reads. The file
    /// sources opened for the query are released, and the leases ended,
    /// before this returns or unwinds. A panic that leaves the
    /// runtime taken makes every later query on this context an error.
    fn run<T>(
        &mut self,
        assignments: Vec<(crate::source::BoundParquetSource, String)>,
        validate: impl FnOnce(
            &crate::native_grouped_request::NativeFileCatalogDiscovery,
        ) -> Result<(), LocalFileQueryError>,
        compile: impl FnOnce(
            &crate::native_grouped_request::NativeFileCatalogDiscovery,
            &SemanticEnvironment,
            &BoundQueryOptions,
        ) -> Result<BoundQuery, FileQueryError>,
        run: impl FnOnce(
            &mut NativeGroupedRequestRuntime,
            &mut crate::native_grouped_request::NativeGroupedContext,
            &BoundQuery,
            &crate::source::BoundFileCatalog,
        ) -> Result<T, FileQueryError>,
    ) -> Result<T, LocalFileQueryError> {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.context
                .begin_prepared(assignments.iter().map(|(source, _)| source))
                .map_err(|error| native_query_error(FileQueryStage::InputLoad, error))?;
            self.size_query()?;
            self.run_with_sources(assignments, validate, compile, run)
        }));
        self.context.release_sources();
        self.context.end_prepared();
        result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    fn run_with_sources<T>(
        &mut self,
        assignments: Vec<(crate::source::BoundParquetSource, String)>,
        validate: impl FnOnce(
            &crate::native_grouped_request::NativeFileCatalogDiscovery,
        ) -> Result<(), LocalFileQueryError>,
        compile: impl FnOnce(
            &crate::native_grouped_request::NativeFileCatalogDiscovery,
            &SemanticEnvironment,
            &BoundQueryOptions,
        ) -> Result<BoundQuery, FileQueryError>,
        run: impl FnOnce(
            &mut NativeGroupedRequestRuntime,
            &mut crate::native_grouped_request::NativeGroupedContext,
            &BoundQuery,
            &crate::source::BoundFileCatalog,
        ) -> Result<T, FileQueryError>,
    ) -> Result<T, LocalFileQueryError> {
        let profile = crate::native_grouped_request::query_profile_enabled();
        let Some(runtime) = self.runtime.as_mut() else {
            return Err(LocalFileQueryError::Query(
                "a previous query on this context panicked while it held the runtime".to_owned(),
            ));
        };
        let context = &mut self.context;
        let request_limits = GroupedRequestLimits::default();
        let discovery_start = std::time::Instant::now();
        let discovery = runtime
            .discover_local_file_catalog_in(context, assignments)
            .map_err(|error| native_query_error(FileQueryStage::InputLoad, error))?;
        if profile {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"schema_discovery\",\"elapsed_ms\":{:.3}}}",
                query_profile_stage_ms(discovery_start),
            );
        }
        validate(&discovery)?;
        let options = BoundQueryOptions {
            request_limits,
            geometry_hints: discovery.geometry_hints().clone(),
            observed_families: discovery.observed_families().clone(),
            ..BoundQueryOptions::default()
        };
        let request = compile(&discovery, &SemanticEnvironment::default(), &options)
            .map_err(LocalFileQueryError::Failed)?;
        let runtime = self
            .runtime
            .take()
            .expect("the runtime is present: it was borrowed above");
        let mut runtime = runtime;
        let result = run(
            &mut runtime,
            &mut self.context,
            &request,
            discovery.bound_catalog(),
        )
        .map_err(LocalFileQueryError::Failed);
        self.runtime = Some(runtime);
        result
    }
}

#[cfg(feature = "cudf-request")]
mod session;
#[cfg(feature = "cudf-request")]
pub use session::{QuerySession, RetainedLedger, SessionChunks, SessionMemory, SessionResult};

#[cfg(test)]
mod tests;
