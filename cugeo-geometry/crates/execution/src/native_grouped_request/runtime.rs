// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

/// Evidence for a planner-proven filtered scan: the scanner table holds only
/// the matching rows, each carrying its original dataset row ordinal.
pub(super) struct FilteredRowDomain {
    pub(super) source_rows: Vec<u64>,
    pub(super) source_row_count: u64,
    pub(super) row_groups_read: u64,
    pub(super) row_groups_total: u64,
    pub(super) row_groups_pruned: u64,
}

/// One projected Parquet scanner read and its evidence.
pub(super) struct ProjectedSourceRead {
    pub(super) table: NativeScannerTable,
    pub(super) filtered: Option<FilteredRowDomain>,
    /// Dataset files the read decoded, when its read info reports them
    /// (range and filtered reads; a complete read decodes every file).
    pub(super) files_read: Option<u64>,
}

/// A projected Parquet read and what its import needs from before it
/// (`read_parquet_projected`).
pub(super) struct ParquetProjectedRead {
    pub(super) parquet_source: Option<Rc<NativeParquetSourceHandle>>,
    pub(super) release_decoded_wkb: bool,
    pub(super) geometry_kinds: Vec<u32>,
    pub(super) geometry_srids: Vec<DecodeSrid>,
    pub(super) prepared: Vec<PreparedLoad>,
    pub(super) omitted: Vec<usize>,
    pub(super) read: ProjectedSourceRead,
    /// Milliseconds the read took on the thread that ran it.
    pub(super) read_ms: f64,
}

pub(super) struct LoadedImage {
    _library: Library,
    pub(super) symbols: NativeSymbols,
}

/// File identity of a loaded image path. Loaded images are never unmapped (see
/// [`cugeo_geometry_cuda::open_resident_image`]), so a replaced or rewritten file at
/// a loaded path cannot be loaded afresh in this process and is rejected.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ImageFileIdentity {
    device: u64,
    inode: u64,
    bytes: u64,
    modified_ns: i128,
}

impl ImageFileIdentity {
    fn of(path: &OsStr) -> Option<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let metadata = std::fs::metadata(path).ok()?;
            Some(Self {
                device: metadata.dev(),
                inode: metadata.ino(),
                bytes: metadata.len(),
                modified_ns: i128::from(metadata.mtime()) * 1_000_000_000
                    + i128::from(metadata.mtime_nsec()),
            })
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            None
        }
    }
}

/// Images loaded by this process, reused by later requests for the same
/// unchanged path so each image is opened and its symbols resolved once.
///
/// Entries are never evicted: a loaded image stays mapped for the lifetime of
/// the process, even after every runtime using it has dropped. The image is
/// resident in any case (`-z nodelete` and `RTLD_NODELETE`), and a later
/// dlopen of the same path returns it, so a file replaced at a loaded path is
/// an error rather than a silent reuse of the old image.
static LOADED_IMAGES: Mutex<Vec<(std::ffi::OsString, ImageFileIdentity, Arc<LoadedImage>)>> =
    Mutex::new(Vec::new());

/// The loaded image at `path`: the process's cached image when the file is
/// unchanged, otherwise a fresh open whose symbols are resolved and cached.
///
/// # Safety
///
/// As [`NativeGroupedRequestRuntime::load`].
unsafe fn resident_image(path: &OsStr) -> Result<Arc<LoadedImage>, NativeGroupedRequestError> {
    let identity = ImageFileIdentity::of(path);
    let mut images = LOADED_IMAGES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let loaded = images.iter().find(|(loaded, _, _)| loaded == path);
    if let (Some((_, loaded_identity, _)), Some(identity)) = (loaded, identity) {
        if *loaded_identity != identity {
            return Err(NativeGroupedRequestError::load(
                "load libcugeo_geometry_cudf",
                "the image file changed after this process loaded it; loaded images stay \
                 resident, so restart the process to use the new image",
            ));
        }
    }
    let cached = loaded
        .filter(|_| identity.is_some())
        .map(|(_, _, image)| Arc::clone(image));
    let image = match cached {
        Some(image) => image,
        None => {
            // SAFETY: delegated to the caller by this function's safety contract.
            let library = unsafe { open_image(Path::new(path)) }
                .map_err(NativeGroupedRequestError::image_load)?;
            // SAFETY: the same contract guarantees the selected image
            // implements the frozen public surface resolved here.
            let symbols = unsafe { NativeSymbols::load(&library) }?;
            let image = Arc::new(LoadedImage {
                _library: library,
                symbols,
            });
            let mut output = build_identity_info();
            let mut diagnostic = new_diagnostic();
            let status = unsafe {
                (image.symbols.get_build_identity)(
                    CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
                    64,
                    &mut output,
                    &mut diagnostic,
                )
            };
            super::build_identity::check_build_identity_status(status)?;
            if let Some(identity) = identity {
                images.push((path.to_owned(), identity, Arc::clone(&image)));
            }
            image
        }
    };
    drop(images);
    Ok(image)
}

/// An image [`NativeGroupedRequestRuntime::preload`] opened. No runtime has
/// checked its identity yet, so it answers only process-wide queries.
pub struct PreloadedImage {
    pub(super) image: Arc<LoadedImage>,
}

impl PreloadedImage {
    /// The free bytes of `device_ordinal` that the native library sizes its
    /// work from, read now (`cugeo_geometry_cudf_device_free_get`): the driver's free
    /// figure, or on an integrated device the larger of that and the memory
    /// `/proc/meminfo` leaves allocatable, page cache included. The pool's
    /// reserve ([`Self::device_reserve_bytes`]) is not part of it.
    ///
    /// # Errors
    /// Propagates native status for an invalid device ordinal, memory query or
    /// pool operation failure.
    pub fn device_free_bytes(&self, device_ordinal: i32) -> Result<u64, NativeGroupedRequestError> {
        let mut free = 0_u64;
        let mut diagnostic = new_diagnostic();
        // SAFETY: the output and diagnostic are initialized and live for the call.
        let status = unsafe {
            (self.image.symbols.device_free_get)(device_ordinal, &mut free, &mut diagnostic)
        };
        check_status("cugeo_geometry_cudf_device_free_get", status, &diagnostic)?;
        Ok(free)
    }

    /// The bytes the process device pool on `device_ordinal` holds free for
    /// reuse, left in place (`cugeo_geometry_cudf_device_reserve_get`); 0 before any
    /// context has made the pool. The device does not report them as free,
    /// yet the pool reuses them first and returns them when other work needs
    /// them, so budgets of contexts that allocate from the pool, sized from
    /// the device's free bytes, add them. A release between this reading and
    /// [`Self::device_free_bytes`] moves bytes from one to the other; a
    /// budget reads the reserve on both sides of the free bytes and reads
    /// again when the two differ.
    ///
    /// # Errors
    /// Propagates native status for an invalid device ordinal, memory query or
    /// pool operation failure.
    pub fn device_reserve_bytes(
        &self,
        device_ordinal: i32,
    ) -> Result<u64, NativeGroupedRequestError> {
        let mut reserve = 0_u64;
        let mut diagnostic = new_diagnostic();
        // SAFETY: the output and diagnostic are initialized and live for the call.
        let status = unsafe {
            (self.image.symbols.device_reserve_get)(device_ordinal, &mut reserve, &mut diagnostic)
        };
        check_status(
            "cugeo_geometry_cudf_device_reserve_get",
            status,
            &diagnostic,
        )?;
        Ok(reserve)
    }

    /// libcudf's pinned host staging in this process, sampled at the call
    /// (`cugeo_geometry_cudf_pinned_host_staging_get`); it never changes the staging.
    ///
    /// # Errors
    /// Propagates native pinned-staging observation failures.
    pub fn pinned_host_staging(&self) -> Result<PinnedHostStaging, NativeGroupedRequestError> {
        pinned_host_staging(&self.image)
    }

    /// Sets the process-wide device reserve policy
    /// (`cugeo_geometry_cudf_device_reserve_policy_set`) for every context of the process,
    /// open ones included, from their next execution end or destruction.
    /// The process owner's choice; does not initialize CUDA.
    ///
    /// # Errors
    /// Propagates native reserve-policy configuration failures.
    pub fn set_device_reserve_policy(
        &self,
        policy: DeviceReservePolicy,
    ) -> Result<(), NativeGroupedRequestError> {
        set_device_reserve_policy(&self.image, policy)
    }
}

pub(super) fn set_device_reserve_policy(
    image: &LoadedImage,
    policy: DeviceReservePolicy,
) -> Result<(), NativeGroupedRequestError> {
    let policy = match policy {
        DeviceReservePolicy::Release => CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE,
        DeviceReservePolicy::Retain => CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN,
    };
    let mut diagnostic = new_diagnostic();
    // SAFETY: the diagnostic is initialized and live for the call.
    let status = unsafe { (image.symbols.device_reserve_policy_set)(policy, &mut diagnostic) };
    check_status(
        "cugeo_geometry_cudf_device_reserve_policy_set",
        status,
        &diagnostic,
    )
}

pub(super) fn pinned_host_staging(
    image: &LoadedImage,
) -> Result<PinnedHostStaging, NativeGroupedRequestError> {
    let mut info = CugeoGeometryCudfPinnedHostStagingInfo::new();
    let mut diagnostic = new_diagnostic();
    // SAFETY: the output and diagnostic are initialized and live for the call.
    let status = unsafe { (image.symbols.pinned_host_staging_get)(&mut info, &mut diagnostic) };
    check_status(
        "cugeo_geometry_cudf_pinned_host_staging_get",
        status,
        &diagnostic,
    )?;
    Ok(PinnedHostStaging {
        wrapped: info.wrapped != 0,
        pageable_permitted: info.pageable_permitted != 0,
        default_pool_unreserved: info.default_pool_unreserved != 0,
        pinned_allocations: info.pinned_allocations,
        pageable_allocations: info.pageable_allocations,
        pageable_live: info.pageable_live,
        pageable_retained: info.pageable_retained,
        host_allocation_failures: info.host_allocation_failures,
    })
}

/// Concrete runtime for one exact loaded `libcugeo_geometry_cudf` image.
pub struct NativeGroupedRequestRuntime {
    pub(super) image: Arc<LoadedImage>,
    pub(super) config: NativeGroupedRuntimeConfig,
    pub(super) backend_digest: CugeoGeometryCudfDigest256,
    pub(super) spatial: NativeSpatialIdentity,
    /// Test-only: a partitionable input loaded resident under
    /// `CUGEO_GEOMETRY_CUDF_TEST_RESIDENT_EXHAUSTION` (`resident_exhaustion`).
    pub(super) resident_exhaustion_armed: bool,
    /// The envelopes the next queries run under, within the context
    /// envelopes of `config.resources`; `None` runs them under those.
    pub(super) query_resources: Option<NativeGroupedResources>,
}

/// Owned authoritative source facts; Binary declarations still require decode intent.
#[derive(Clone, Debug)]
pub struct SourceGeometryDeclaration {
    pub name: String,
    pub encoding: String,
    pub supported_encoding: bool,
    pub families: u32,
    pub axes: u32,
    pub srid: i32,
    pub edges: u32,
    pub crs_state: u32,
    pub crs_format: u32,
    pub crs: String,
    pub primary: bool,
}

/// Canonical declarations and physical bindings in source assignment order.
pub struct NativeFileCatalogDiscovery {
    declarations: Vec<cugeo_geometry_plan::InputSchema>,
    geometry_hints: crate::planning::physical::select::GeometryHints,
    observed_families: crate::planning::physical::select::ObservedFamilies,
    geometry_srids: BTreeMap<(String, String), i32>,
    source_geometry: BTreeMap<(String, String), SourceGeometryDeclaration>,
    bound_catalog: crate::source::BoundFileCatalog,
}

impl NativeFileCatalogDiscovery {
    pub fn source_geometry(&self) -> &BTreeMap<(String, String), SourceGeometryDeclaration> {
        &self.source_geometry
    }

    pub fn declarations(&self) -> &[cugeo_geometry_plan::InputSchema] {
        &self.declarations
    }

    /// Declared GeoParquet `geometry_types` of the discovered WKB columns
    /// (nonzero masks only; native reports an unrecognized declaration as
    /// undeclared).
    pub fn geometry_hints(&self) -> &crate::planning::physical::select::GeometryHints {
        &self.geometry_hints
    }

    /// Families observed in the undeclared Binary columns' data: those the
    /// Parquet row-group statistics of every (or some) row group bound
    /// (nonzero masks only). Observations, never declarations.
    pub fn observed_families(&self) -> &crate::planning::physical::select::ObservedFamilies {
        &self.observed_families
    }

    /// The SRID each source reader reports for its geometry columns, keyed
    /// like [`Self::geometry_hints`]; 0 where the reader knows none. A
    /// GeoJSON geometry column is 4326, RFC 7946's OGC CRS84.
    pub fn geometry_srids(&self) -> &BTreeMap<(String, String), i32> {
        &self.geometry_srids
    }

    pub fn bound_catalog(&self) -> &crate::source::BoundFileCatalog {
        &self.bound_catalog
    }
}

impl NativeGroupedRequestRuntime {
    /// The free bytes of `device_ordinal`, as
    /// [`PreloadedImage::device_free_bytes`] reports them.
    ///
    /// # Errors
    /// Propagates [`PreloadedImage::device_free_bytes`] errors.
    pub fn device_free_bytes(&self, device_ordinal: i32) -> Result<u64, NativeGroupedRequestError> {
        PreloadedImage {
            image: Arc::clone(&self.image),
        }
        .device_free_bytes(device_ordinal)
    }

    /// The bytes the process device pool on `device_ordinal` holds free for
    /// reuse, as [`PreloadedImage::device_reserve_bytes`] reports them.
    ///
    /// # Errors
    /// Propagates [`PreloadedImage::device_reserve_bytes`] errors.
    pub fn device_reserve_bytes(
        &self,
        device_ordinal: i32,
    ) -> Result<u64, NativeGroupedRequestError> {
        PreloadedImage {
            image: Arc::clone(&self.image),
        }
        .device_reserve_bytes(device_ordinal)
    }

    /// Run later executions and streamed reads under `resources`: the
    /// spatial, relational and export envelopes of each `cugeo_geometry_cudf_execute` and
    /// the input envelope that sizes streamed chunks. `None` runs them under
    /// the context envelopes the runtime was loaded with.
    ///
    /// # Errors
    /// Returns a contract error unless every query envelope is nonzero, within
    /// the context envelope and on the same device/limit; leaves configuration unchanged.
    pub fn set_query_resources(
        &mut self,
        resources: Option<NativeGroupedResources>,
    ) -> Result<(), NativeGroupedRequestError> {
        if let Some(query) = resources {
            let context = self.config.resources;
            let within = |query: u64, context: u64| query != 0 && query <= context;
            if query.device_ordinal != context.device_ordinal
                || query.device_memory_limit_bytes != context.device_memory_limit_bytes
                || !within(query.input_device_bytes, context.input_device_bytes)
                || !within(query.spatial_device_bytes, context.spatial_device_bytes)
                || !within(
                    query.relational_device_bytes,
                    context.relational_device_bytes,
                )
                || !within(query.export_device_bytes, context.export_device_bytes)
                || !within(query.composite_device_bytes, context.composite_device_bytes)
            {
                return Err(NativeGroupedRequestError::contract(
                    "set query resources",
                    "query envelopes must be nonzero and within the context envelopes",
                ));
            }
        }
        self.query_resources = resources;
        Ok(())
    }

    /// The envelopes a query runs under (see [`Self::set_query_resources`]).
    pub fn query_resources(&self) -> NativeGroupedResources {
        self.query_resources.unwrap_or(self.config.resources)
    }

    /// Opens the image at `path` and resolves its symbols without touching
    /// the CUDA driver, so a later [`Self::load`] of the unchanged file finds
    /// it loaded. Lets a caller overlap the dynamic loading of the image and
    /// its libraries with CUDA initialization on another thread.
    ///
    /// # Safety
    ///
    /// As [`Self::load`].
    ///
    /// # Errors
    /// Returns image-load/symbol or ABI/build-identity errors.
    pub unsafe fn preload(
        path: impl AsRef<OsStr>,
    ) -> Result<PreloadedImage, NativeGroupedRequestError> {
        // SAFETY: delegated to the caller by this function's safety contract.
        unsafe { resident_image(path.as_ref()) }.map(|image| PreloadedImage { image })
    }

    /// Load and pin one exact public cugeo-geometry-cudf image.
    ///
    /// # Safety
    ///
    /// `path` must identify a trusted current C ABI cugeo-geometry-cudf image and all of its
    /// transitive native dependencies must remain ABI-compatible for this
    /// process. The library is retained until the runtime and all handles drop.
    ///
    /// # Errors
    /// Returns loader/symbol, ABI/build identity or configuration errors,
    /// including a backend digest mismatch; propagates native bootstrap failures.
    pub unsafe fn load(
        path: impl AsRef<OsStr>,
        config: NativeGroupedRuntimeConfig,
    ) -> Result<Self, NativeGroupedRequestError> {
        validate_bootstrap_config(&config)?;
        // SAFETY: delegated to the caller by this function's safety contract.
        let (image, backend_digest, spatial) =
            unsafe { validated_image(path.as_ref(), config.expected_backend_digest) }?;
        // Only after the image's identity (and any pinned digest) is accepted.
        if config.device_reserve == DeviceReservePolicy::Retain {
            set_device_reserve_policy(&image, DeviceReservePolicy::Retain)?;
        }
        if let Some(initial_bytes) = config.pinned_host_pool_bytes {
            let mut diagnostic = new_diagnostic();
            // SAFETY: the diagnostic is initialized and live for the call.
            let status = unsafe {
                (image.symbols.pinned_host_pool_size_set)(initial_bytes, &mut diagnostic)
            };
            check_status(
                "cugeo_geometry_cudf_pinned_host_pool_size_set",
                status,
                &diagnostic,
            )?;
        }
        Ok(Self {
            image,
            config,
            backend_digest,
            spatial,
            resident_exhaustion_armed: false,
            query_resources: None,
        })
    }

    pub const fn complete_backend_digest(&self) -> CugeoGeometryCudfDigest256 {
        self.backend_digest
    }

    /// libcudf's pinned host staging in this process, sampled at the call
    /// (`cugeo_geometry_cudf_pinned_host_staging_get`); it never changes the staging.
    ///
    /// # Errors
    /// Propagates native pinned-staging observation failures.
    pub fn pinned_host_staging(&self) -> Result<PinnedHostStaging, NativeGroupedRequestError> {
        pinned_host_staging(&self.image)
    }

    /// Returns the process device pool's free blocks on `device_ordinal` to
    /// the device now, whatever the reserve policy, and the bytes returned
    /// (`cugeo_geometry_cudf_device_reserve_release`).
    ///
    /// # Errors
    /// Propagates native status for an invalid device ordinal, memory query or
    /// pool operation failure.
    pub fn release_device_reserve(
        &self,
        device_ordinal: i32,
    ) -> Result<u64, NativeGroupedRequestError> {
        let mut released = 0_u64;
        let mut diagnostic = new_diagnostic();
        // SAFETY: the output and diagnostic are initialized and live for the call.
        let status = unsafe {
            (self.image.symbols.device_reserve_release)(
                device_ordinal,
                &mut released,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_device_reserve_release",
            status,
            &diagnostic,
        )?;
        Ok(released)
    }

    /// Grows the process device pool's reserve ahead of a query on
    /// `context` (`cugeo_geometry_cudf_device_reserve_grow`): on an integrated device whose
    /// context allocates from the process pool, by `requested_bytes` capped
    /// at the context's limit in force (`u64::MAX` asks for that limit);
    /// elsewhere it reserves nothing and reports
    /// [`DeviceReservationOutcome::NotApplicable`]. A refused allocation is
    /// trimmed back and reported as [`DeviceReservationOutcome::Refused`],
    /// not as an error. The reserve then follows the reserve policy. Only
    /// the process owner should call it.
    ///
    /// # Errors
    /// Returns `CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT` for zero bytes, or native memory-query,
    /// release, synchronization or trim errors. Allocation refusal is an outcome value.
    pub fn reserve_device(
        &self,
        context: &NativeGroupedContext,
        requested_bytes: u64,
    ) -> Result<DeviceReservation, NativeGroupedRequestError> {
        let mut record = CugeoGeometryCudfDeviceReservation::new();
        let mut diagnostic = new_diagnostic();
        // SAFETY: the context is live and the record and diagnostic are
        // initialized and live for the call.
        let status = unsafe {
            (self.image.symbols.device_reserve_grow)(
                context.raw,
                requested_bytes,
                &mut record,
                &mut diagnostic,
            )
        };
        check_status(
            "cugeo_geometry_cudf_device_reserve_grow",
            status,
            &diagnostic,
        )?;
        DeviceReservation::from_record(&record)
    }

    /// The spatial SDK identity the loaded image reports.
    pub const fn spatial_identity(&self) -> &NativeSpatialIdentity {
        &self.spatial
    }

    /// Inspect assigned sources in request order. Each pair supplies the
    /// physical binding and its canonical row domain. No namespace is installed.
    /// The returned count is owned by each bound source, including unknown counts.
    ///
    /// # Errors
    /// Returns source I/O/format/options errors, invalid discovered metadata or
    /// source-binding errors; context creation failures also propagate.
    pub fn discover_local_file_catalog(
        &mut self,
        assignments: Vec<(crate::source::BoundParquetSource, String)>,
        limits: GroupedRequestLimits,
    ) -> Result<NativeFileCatalogDiscovery, NativeGroupedRequestError> {
        let mut context = <Self as FileQueryRuntime>::create_context(self, limits)?;
        self.discover_local_file_catalog_in(&mut context, assignments)
    }

    /// Discover the catalog through a caller-owned request context.
    ///
    /// The opened Parquet sources stay attached to `context`, so a later
    /// projected load through the same context reuses the parsed footers
    /// instead of reopening each file.
    ///
    /// # Errors
    /// Returns source I/O/format/options errors, invalid discovered metadata or
    /// source-binding errors.
    pub fn discover_local_file_catalog_in(
        &mut self,
        context: &mut NativeGroupedContext,
        assignments: Vec<(crate::source::BoundParquetSource, String)>,
    ) -> Result<NativeFileCatalogDiscovery, NativeGroupedRequestError> {
        let profile = query_profile_enabled();
        let mut source_open_ms = 0.0;
        let mut declarations = Vec::with_capacity(assignments.len());
        let mut bound_sources = Vec::with_capacity(assignments.len());
        let mut geometry_hints = crate::planning::physical::select::GeometryHints::new();
        let mut observed_families = crate::planning::physical::select::ObservedFamilies::new();
        let mut geometry_srids = BTreeMap::new();
        let mut source_geometry = BTreeMap::new();
        for (mut source, row_domain) in assignments {
            let open_start = std::time::Instant::now();
            // The column records borrow bytes from their source handle, which
            // `_opened` keeps alive for this relation.
            let (_opened, row_count, column_infos) = match (source.registered(), source.path()) {
                (Some(table), _) => self.discover_registered_columns(context, table)?,
                (None, Some(path)) => match source.format() {
                    Some(crate::source::LocalFileFormat::Parquet) | None => {
                        self.discover_parquet_columns(context, path)?
                    }
                    Some(crate::source::LocalFileFormat::Shapefile) => {
                        self.discover_shapefile_columns(context, path)?
                    }
                    Some(crate::source::LocalFileFormat::FlatGeobuf) => {
                        self.discover_flatgeobuf_columns(context, path)?
                    }
                    Some(crate::source::LocalFileFormat::FileGdb) => {
                        let options = source.layer().ok_or_else(|| {
                            NativeGroupedRequestError::contract(
                                "discover FileGDB schema",
                                "an explicit logical layer is required",
                            )
                        })?;
                        self.discover_filegdb_columns(context, path, &options.layer)?
                    }
                    Some(crate::source::LocalFileFormat::Kml) => self.discover_kml_columns(
                        context,
                        path,
                        source.layer().map_or("", |o| o.layer.as_str()),
                    )?,
                    Some(crate::source::LocalFileFormat::GeoPackage) => self
                        .discover_geopackage_columns(
                            context,
                            path,
                            source.layer().map_or("", |o| o.layer.as_str()),
                        )?,
                    Some(crate::source::LocalFileFormat::OsmPbf) => self.discover_osm_pbf_columns(
                        context,
                        path,
                        source.layer().map_or("", |o| o.layer.as_str()),
                    )?,
                    Some(crate::source::LocalFileFormat::Csv) => {
                        let options = source.csv().ok_or_else(|| {
                            NativeGroupedRequestError::contract(
                                "discover CSV schema",
                                "a CSV source carries no declared mapping",
                            )
                        })?;
                        self.discover_csv_columns(context, path, options)?
                    }
                    Some(
                        format @ (crate::source::LocalFileFormat::GeoJson
                        | crate::source::LocalFileFormat::GeoJsonSeq),
                    ) => self.discover_geojson_columns(context, path, format)?,
                },
                (None, None) => {
                    return Err(NativeGroupedRequestError::contract(
                        "discover source schema",
                        "a catalog source has neither a path nor a registered table",
                    ))
                }
            };
            let native_encoding: Option<&[u8]> = match source.format() {
                None | Some(crate::source::LocalFileFormat::Parquet) => None,
                Some(crate::source::LocalFileFormat::Shapefile) => Some(b"Shapefile"),
                Some(crate::source::LocalFileFormat::FlatGeobuf) => Some(b"FlatGeobuf"),
                Some(crate::source::LocalFileFormat::Csv) => Some(b"CSV"),
                Some(crate::source::LocalFileFormat::FileGdb) => Some(b"FileGDB"),
                Some(crate::source::LocalFileFormat::Kml) => Some(b"KML"),
                Some(crate::source::LocalFileFormat::GeoPackage) => Some(b"GeoPackage"),
                Some(crate::source::LocalFileFormat::OsmPbf) => Some(b"OSM PBF"),
                Some(
                    crate::source::LocalFileFormat::GeoJson
                    | crate::source::LocalFileFormat::GeoJsonSeq,
                ) => Some(b"GeoJSON"),
            };
            source_open_ms += query_profile_ms(open_start);
            source.record_row_count(row_count);
            let mut columns = Vec::with_capacity(column_infos.len());
            let mut prunable_columns = std::collections::BTreeSet::new();
            let mut iso_wkb = std::collections::BTreeSet::new();
            let mut declared = Vec::new();
            let mut observed = Vec::new();
            let mut srids = Vec::new();
            for (ordinal, column) in (0_u64..).zip(column_infos) {
                if column.ordinal != ordinal
                    || column.nullable > 1
                    || column.primary_geometry > 1
                    || (column.primary_geometry == 1 && column.is_geometry != 1)
                {
                    return Err(NativeGroupedRequestError::contract(
                        "discover Parquet schema",
                        "source column ordinal or nullability is invalid",
                    ));
                }
                let name = String::from_utf8(borrowed_bytes(column.name)?).map_err(|_| {
                    NativeGroupedRequestError::contract(
                        "discover Parquet schema",
                        "Parquet column name is not UTF-8",
                    )
                })?;
                let nullable = column.nullable == 1;
                // A column the canonical types cannot describe (another
                // GeoParquet encoding, a UTC-adjusted timestamp,
                // a nested type) is registered as opaque: the source stays
                // queryable and only a query that references it fails.
                // Shapefile, FlatGeobuf and SRID-0 CSV geometry use Binary
                // without a byte form: ST_GeomFromWKB invokes the source's
                // decoder instead of decoding stored WKB bytes.
                let encoding = borrowed_bytes(column.geometry_encoding)?;
                if source.format() == Some(crate::source::LocalFileFormat::Parquet)
                    && column.is_geometry == 1
                    && encoding == b"WKB"
                    && column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY
                {
                    iso_wkb.insert(name.clone());
                }
                let wkb = column.is_geometry == 0
                    || ((encoding == b"WKB" || native_encoding == Some(encoding.as_slice()))
                        && column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY);
                let value_type = wkb
                    .then(|| {
                        discovered_value_type(
                            column.source_type,
                            column.logical_type,
                            nullable,
                            column.decimal_precision,
                            column.decimal_scale,
                            column.time_unit,
                            column.timestamp_adjusted_to_utc,
                            column.type_digest,
                        )
                    })
                    .flatten()
                    .unwrap_or_else(|| opaque_source_type(column.source_type, nullable));
                // GeoParquet WKB remains Binary here. Metadata is descriptive;
                // explicit ST_GeomFromWKB carries decode intent into planning.
                // Its declared families are a hint for Select.
                if column.is_geometry != 0 {
                    srids.push((name.clone(), column.geometry_srid));
                    let text = |value| {
                        String::from_utf8(borrowed_bytes(value)?).map_err(|_| {
                            NativeGroupedRequestError::contract(
                                "source geometry metadata",
                                "declaration is not UTF-8",
                            )
                        })
                    };
                    source_geometry.insert(
                        (source.input().as_str().to_owned(), name.clone()),
                        SourceGeometryDeclaration {
                            name: name.clone(),
                            encoding: text(column.geometry_encoding)?,
                            supported_encoding: wkb
                                || native_geoparquet_family(&encoding).is_some(),
                            families: column.geometry_family_mask,
                            axes: column.geometry_axes,
                            srid: column.geometry_srid,
                            edges: column.geometry_edges,
                            crs_state: column.geometry_crs_state,
                            crs_format: column.geometry_crs_format,
                            crs: text(column.geometry_crs)?,
                            primary: column.primary_geometry == 1,
                        },
                    );
                }
                if column.is_geometry == 1 && column.bbox_prunable == 1 {
                    prunable_columns.insert(name.clone());
                }
                if column.is_geometry != 0 && column.geometry_family_mask != 0 {
                    declared.push((name.clone(), column.geometry_family_mask));
                } else if let Some(family) = statistics_observation(&column) {
                    observed.push((name.clone(), family));
                }
                let declared_geometry = source.registered().is_some()
                    && (encoding == b"GeoArrow"
                        || encoding == b"GeometryWKB"
                        || encoding == b"NativeGeometry");
                let value_type = if declared_geometry {
                    let native_layout = encoding == b"GeoArrow" || encoding == b"NativeGeometry";
                    if (native_layout
                        && column.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY
                        && column.logical_type
                            != crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY)
                        || (!native_layout && column.geometry_family_mask != 0)
                    {
                        return Err(NativeGroupedRequestError::contract(
                            "discover native geometry source",
                            "native geometry facts are inconsistent",
                        ));
                    }
                    let families = if native_layout {
                        [
                            (CUGEO_GEOMETRY_CUDA_FAMILY_POINT, Family::Point),
                            (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING, Family::LineString),
                            (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, Family::Polygon),
                            (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT, Family::MultiPoint),
                            (
                                CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING,
                                Family::MultiLineString,
                            ),
                            (
                                CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON,
                                Family::MultiPolygon,
                            ),
                        ]
                        .into_iter()
                        .filter_map(|(mask, family)| {
                            (column.geometry_family_mask & mask != 0).then_some(family)
                        })
                        .collect()
                    } else {
                        Family::all()
                    };
                    let mut value = native_geometry_type(
                        &column,
                        families,
                        if column.geometry_axes == 0
                            || column.geometry_axes
                                == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_ANY
                        {
                            cugeo_geometry_plan::Axes::all()
                        } else {
                            [match column.geometry_axes {
                                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XYZ => {
                                    cugeo_geometry_plan::Axes::XYZ
                                }
                                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XYM => {
                                    cugeo_geometry_plan::Axes::XYM
                                }
                                crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XYZM => {
                                    cugeo_geometry_plan::Axes::XYZM
                                }
                                _ => cugeo_geometry_plan::Axes::XY,
                            }]
                            .into()
                        },
                    )?;
                    if encoding == b"NativeGeometry"
                        && column.geometry_srid == 0
                        && matches!(
                            column.geometry_crs_state,
                            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT
                                | crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER
                        )
                    {
                        if let DataType::Geometry(geometry) | DataType::Geography(geometry) =
                            &mut value.data
                        {
                            geometry.properties[0].value =
                                PropertyState::Uniform(Some(PropertyValue::Crs(Crs::Opaque {
                                    producer: "source:crs".into(),
                                    identity: String::from_utf8_lossy(&borrowed_bytes(
                                        column.geometry_crs,
                                    )?)
                                    .into_owned(),
                                })));
                        }
                    }
                    // A Geography result whose rows decided its CRS (EWKB
                    // metadata SRID 0, CRS state NULL) keeps each row's SRID;
                    // its records label the column.
                    if column.logical_type == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY
                        && column.geometry_srid == 0
                        && column.geometry_crs_state
                            == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL
                    {
                        if let DataType::Geography(geometry) = &mut value.data {
                            geometry.properties[0].value = PropertyState::Unknown;
                        }
                    }
                    value
                } else if source.format() == Some(crate::source::LocalFileFormat::Parquet)
                    && column.is_geometry == 1
                    && column.geometry_edges
                        == crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR
                    && native_geoparquet_family(&encoding).is_some()
                    && (column.geometry_srid != 0
                        || matches!(
                            column.geometry_crs_state,
                            crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL
                                | crate::data::c_abi::CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED
                        ))
                {
                    let axes = match column.geometry_axes {
                        0 => cugeo_geometry_plan::Axes::all(),
                        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XY => {
                            [cugeo_geometry_plan::Axes::XY].into()
                        }
                        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XYZ => {
                            [cugeo_geometry_plan::Axes::XYZ].into()
                        }
                        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XYM => {
                            [cugeo_geometry_plan::Axes::XYM].into()
                        }
                        crate::data::c_abi::CUGEO_GEOMETRY_CUDF_AXES_XYZM => {
                            [cugeo_geometry_plan::Axes::XYZM].into()
                        }
                        _ => {
                            return Err(NativeGroupedRequestError::contract(
                                "discover native GeoParquet geometry",
                                "invalid declared axes",
                            ))
                        }
                    };
                    native_geometry_type(
                        &column,
                        [native_geoparquet_family(&encoding).unwrap()].into(),
                        axes,
                    )?
                } else if native_encoding == Some(b"CSV")
                    && column.is_geometry != 0
                    && column.geometry_srid != 0
                {
                    let point = matches!(
                        source.csv().map(|options| &options.geometry),
                        Some(crate::source::CsvGeometry::PointXy { .. })
                    );
                    native_geometry_type(
                        &column,
                        if point {
                            [Family::Point].into()
                        } else {
                            Family::all()
                        },
                        if point {
                            [cugeo_geometry_plan::Axes::XY].into()
                        } else {
                            cugeo_geometry_plan::Axes::all()
                        },
                    )?
                } else if (native_encoding == Some(b"FileGDB")
                    || native_encoding == Some(b"GeoPackage")
                    || native_encoding == Some(b"KML")
                    || native_encoding == Some(b"OSM PBF"))
                    && column.is_geometry != 0
                {
                    let families = [
                        Family::Point,
                        Family::LineString,
                        Family::Polygon,
                        Family::MultiPoint,
                        Family::MultiLineString,
                        Family::MultiPolygon,
                        Family::GeometryCollection,
                    ]
                    .into_iter()
                    .filter(|family| {
                        (column.geometry_family_mask == 0 && native_encoding == Some(b"KML"))
                            || column.geometry_family_mask
                                & match family {
                                    Family::Point => 1,
                                    Family::LineString => 2,
                                    Family::Polygon => 4,
                                    Family::MultiPoint => 8,
                                    Family::MultiLineString => 16,
                                    Family::MultiPolygon => 32,
                                    Family::GeometryCollection => 64,
                                }
                                != 0
                    })
                    .collect();
                    let axes = [
                        (
                            CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
                            cugeo_geometry_plan::Axes::XY,
                        ),
                        (
                            cugeo_geometry_cuda::raw::AXES_MASK_XYZ,
                            cugeo_geometry_plan::Axes::XYZ,
                        ),
                        (
                            cugeo_geometry_cuda::raw::AXES_MASK_XYM,
                            cugeo_geometry_plan::Axes::XYM,
                        ),
                        (
                            cugeo_geometry_cuda::raw::AXES_MASK_XYZM,
                            cugeo_geometry_plan::Axes::XYZM,
                        ),
                    ]
                    .into_iter()
                    .filter_map(|(mask, axis)| (column.geometry_axes & mask != 0).then_some(axis))
                    .collect();
                    if (column.geometry_family_mask == 0 && native_encoding != Some(b"KML"))
                        || column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_BINARY
                    {
                        value_type
                    } else {
                        native_geometry_type(&column, families, axes)?
                    }
                } else if native_encoding == Some(b"GeoJSON") && column.is_geometry != 0 {
                    if column.geometry_family_mask != 0
                        || column.geometry_axes
                            != (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY
                                | cugeo_geometry_cuda::raw::AXES_MASK_XYZ)
                        || column.geometry_srid != 4326
                    {
                        return Err(NativeGroupedRequestError::contract(
                            "discover GeoJSON geometry",
                            "GeoJSON geometry facts are inconsistent",
                        ));
                    }
                    native_geometry_type(
                        &column,
                        Family::all(),
                        [
                            cugeo_geometry_plan::Axes::XY,
                            cugeo_geometry_plan::Axes::XYZ,
                        ]
                        .into(),
                    )?
                } else {
                    value_type
                };
                let id = u32::try_from(ordinal).map_err(|_| {
                    NativeGroupedRequestError::contract(
                        "discover source schema",
                        "source has more addressable columns than FieldId",
                    )
                })?;
                columns.push(Field {
                    id: FieldId(id),
                    name,
                    value_type,
                });
            }
            let input = source.input().as_str().to_owned();
            geometry_hints.extend(
                declared
                    .into_iter()
                    .map(|(column, mask)| ((input.clone(), column), mask)),
            );
            observed_families.extend(
                observed
                    .into_iter()
                    .map(|(column, family)| ((input.clone(), column), family)),
            );
            geometry_srids.extend(
                srids
                    .into_iter()
                    .map(|(column, srid)| ((input.clone(), column), srid)),
            );
            declarations.push(cugeo_geometry_plan::InputSchema {
                name: input,
                row_domain,
                fields: columns,
                shape: cugeo_geometry_plan::Shape::Relation,
                active_geometry: None,
                host: None,
            });
            source.record_bbox_prunable(prunable_columns);
            source.record_iso_wkb(iso_wkb);
            bound_sources.push(source);
        }
        let bound_catalog =
            crate::source::BoundFileCatalog::new(bound_sources).map_err(|error| {
                NativeGroupedRequestError::contract("bind discovered sources", error.to_string())
            })?;
        if profile {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"schema_discovery_sources\",\"source_open_ms\":{source_open_ms:.3},\"sources\":{}}}",
                declarations.len(),
            );
        }
        Ok(NativeFileCatalogDiscovery {
            source_geometry,
            declarations,
            geometry_hints,
            observed_families,
            geometry_srids,
            bound_catalog,
        })
    }
}

unsafe fn validated_image(
    path: &OsStr,
    expected: Option<CugeoGeometryCudfDigest256>,
) -> Result<
    (
        Arc<LoadedImage>,
        CugeoGeometryCudfDigest256,
        NativeSpatialIdentity,
    ),
    NativeGroupedRequestError,
> {
    // SAFETY: the caller supplies the trusted image required by `load`.
    let image = unsafe { resident_image(path) }?;
    let mut build = build_identity_info();
    let mut diagnostic = new_diagnostic();
    // SAFETY: output records are initialized and live for the call.
    let status = unsafe {
        (image.symbols.get_build_identity)(
            CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST.as_ptr(),
            64,
            &mut build,
            &mut diagnostic,
        )
    };
    super::build_identity::check_build_identity_status(status)?;
    if let Some(expected) = expected {
        if build.complete_backend_digest != expected {
            return Err(NativeGroupedRequestError::contract(
                "cugeo_geometry_cudf_get_build_identity",
                "loaded image does not match the bootstrapped complete backend digest",
            ));
        }
    }
    let (_, spatial) = validated_build_identity(&build).map_err(|detail| {
        NativeGroupedRequestError::contract("cugeo_geometry_cudf_get_build_identity", detail)
    })?;
    Ok((image, build.complete_backend_digest, spatial))
}

// The bootstrap supplies the trusted path, as for query execution. Identity
// validation precedes the trim without constructing a query resource envelope.
pub(crate) unsafe fn trim_io_pinned_cache(
    path: &OsStr,
    expected: Option<CugeoGeometryCudfDigest256>,
    device_ordinal: i32,
) -> Result<u64, NativeGroupedRequestError> {
    // SAFETY: delegated to the caller's bootstrap contract.
    let (image, _, _) = unsafe { validated_image(path, expected) }?;
    let mut released = 0;
    let mut diagnostic = new_diagnostic();
    // SAFETY: the image is retained and the outputs are initialized for the call.
    let status = unsafe {
        (image.symbols.io_pinned_cache_trim)(device_ordinal, &mut released, &mut diagnostic)
    };
    check_status(
        "cugeo_geometry_cudf_io_pinned_cache_trim",
        status,
        &diagnostic,
    )?;
    Ok(released)
}

/// The family observation the row-group statistics of one undeclared Binary
/// column support, if they cover any row group and bound a family.
fn statistics_observation(
    column: &crate::data::c_abi::CugeoGeometryCudfParquetColumnInfo,
) -> Option<crate::planning::physical::select::ObservedFamily> {
    use crate::data::c_abi::{
        CUGEO_GEOMETRY_CUDF_SOURCE_BINARY, CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE,
        CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_PARTIAL,
    };
    use crate::planning::physical::select::{ObservedCoverage, ObservedFamily};
    let coverage = match column.statistics_coverage {
        CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE => ObservedCoverage::Complete,
        CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_PARTIAL => ObservedCoverage::Partial,
        _ => return None,
    };
    (column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && column.statistics_family_mask != 0)
        .then_some(ObservedFamily {
            axes_mask: column.statistics_axes_mask,
            mask: column.statistics_family_mask,
            coverage,
            refuted: false,
        })
}
