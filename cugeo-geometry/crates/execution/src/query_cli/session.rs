// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The query session, its native context, the results its caller
//! retains, the session's device memory choices (limit, allocator and
//! reservation ahead of work) and
//! the Arrow width its results export Decimals at.

use super::{
    query_profile_begin, DeviceReserveRequest, ExhaustedMemory, LocalFileQueryError,
    NativeQueryBootstrap, QueryDevice, QueryNative,
};
use crate::{
    data::arrow::SchemaCopy,
    data::arrow::{ArrowDeviceArray, ArrowSchema},
    data::c_abi::{
        CugeoGeometryCudfResultInfo, CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
    },
    file_query::{
        BoundQuery, BoundQueryOptions, FileQueryError, FileQueryStage, ResultGeometryEncoding,
        RetainedResult,
    },
    grouped_request::GroupedHostResult,
    native_grouped_request::{
        ArrowBatchesError, ArrowDecimalWidth, ArrowGeometryColumn, ArrowProducerRecords,
        CallerDeviceAllocator, DeviceReservation, ExportHold, HostResultTable,
        NativeArrowDeviceExport, NativeGroupedRequestError, NativeGroupedRequestRuntime,
        NativeGroupedResources, NativeGroupedResult, NativeResultCudaContext, NativeResultStream,
        PreparedGeometry, PreparedLeaseHold, RegisteredTable,
    },
    planning::physical::select::SelectOptions,
    source::{BoundParquetSource, FileSource, LocalFileCatalog},
};
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// A session pins its bootstrap image path/digest and CUDA device ordinal.
/// The first native use opens its context. Verified preparations, native programs
/// and Parquet footers may persist across queries; uncached sources are released
/// on return. A panic during execution invalidates the context; the next native
/// use opens another, invalidating prepared objects bound to the old context.
///
/// Without a device memory limit, each query sizes envelopes from current free
/// device bytes plus allocator reserve and idle evictable state. Other processes
/// and retained results reduce that room. With a limit, the budget is sized once
/// at context creation and capped by the limit. Live results, device exports and
/// query work share it; results stay charged until released. Integrated devices
/// also apply `backends/cudf/contracts/device-memory.md`'s allocatable
/// memory bound, including its exception for lending allocations the pool serves
/// by growing. Device-memory exhaustion retries after evicting idle indexes,
/// then idle rebuildable geometry, before falling back to partitions.
///
/// Prepared geometry and registered tables retain decoded geometry and indexes
/// in the context, charged to its device memory. Without a limit, idle state may
/// be released when an allocation or a cugeo-geometry-cuda child's input needs room.
/// [`Self::close`] releases the session's context reference and refuses further
/// queries with [`LocalFileQueryError::SessionClosed`]. Returned results remain
/// valid and keep the context alive until their last release.
///
/// Memory exhaustion reported as `Failed` or `QuerySizing` becomes
/// [`LocalFileQueryError::ResourceLimit`], naming retained result bytes for device
/// exhaustion or host memory for `CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED`. Initial context
/// envelope-sizing exhaustion remains `LocalFileQueryError::Native`.
///
/// With [`SessionMemory::device_allocator`], every device byte comes from the
/// caller's allocator under the same accounting and limits. Contexts, results
/// and exports retain it. Envelope and spill decisions count free device bytes
/// plus [`DeviceMemoryResource::available_bytes`](crate::native_grouped_request::DeviceMemoryResource::available_bytes);
/// without that report, unlent memory held by the allocator counts as used.
#[derive(Debug)]
pub struct QuerySession {
    bootstrap: NativeQueryBootstrap,
    device_ordinal: i32,
    memory: SessionMemory,
    decimal_width: ArrowDecimalWidth,
    select: SelectOptions,
    ledger: RetainedLedger,
    native: Option<QueryNative>,
    closed: bool,
}

/// A session's device memory choices.
#[derive(Clone, Debug, Default)]
pub struct SessionMemory {
    /// The context's device memory limit in bytes; 0 for none.
    pub device_memory_limit_bytes: u64,
    /// The caller's device allocator; `None` for the process device pool.
    pub device_allocator: Option<CallerDeviceAllocator>,
    /// The process pool's growth ahead of work, made each time the session
    /// opens its native context; `None` for none.
    pub device_reserve: Option<DeviceReserveRequest>,
}

#[derive(Debug)]
struct RetainedBytes(u64);

/// The device bytes a session's live results and their device exports
/// retain. A clone reads the same ledger, without the session, while the
/// session runs a query. A read drops the entries of released results; a
/// track drops them once the entries have doubled since the last drop, so
/// tracking is amortized O(1) and the entries stay at most twice the most
/// results live at once, or 16 when that is larger, however many queries the
/// session ran.
#[derive(Clone, Debug, Default)]
pub struct RetainedLedger(Arc<Mutex<LedgerEntries>>);

/// Entries a ledger holds before its first drop of released results.
const LEDGER_MIN_PRUNE: usize = 16;

#[derive(Debug, Default)]
struct LedgerEntries {
    entries: Vec<Weak<RetainedBytes>>,
    /// The entry count at which the next track drops released results.
    prune_above: usize,
    /// Entries examined by drops, for the amortized-cost test.
    #[cfg(test)]
    examined: usize,
}

impl LedgerEntries {
    fn prune(&mut self) {
        #[cfg(test)]
        {
            self.examined += self.entries.len();
        }
        self.entries.retain(|entry| entry.strong_count() != 0);
        self.prune_above = (2 * self.entries.len()).max(LEDGER_MIN_PRUNE);
    }
}

impl RetainedLedger {
    /// The retained bytes, and how many results retain them.
    pub fn retained_device_bytes(&self) -> (u64, usize) {
        let mut ledger = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        ledger.prune();
        let bytes = ledger
            .entries
            .iter()
            .filter_map(Weak::upgrade)
            .map(|live| live.0)
            .fold(0u64, u64::saturating_add);
        (bytes, ledger.entries.len())
    }

    fn track(&self, bytes: &Arc<RetainedBytes>) {
        let mut ledger = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if ledger.entries.len() >= ledger.prune_above.max(LEDGER_MIN_PRUNE) {
            ledger.prune();
        }
        ledger.entries.push(Arc::downgrade(bytes));
    }
}

/// A native result a session returned. It owns one reference to the native
/// result, and through it the session's native context and loaded image;
/// dropping it releases them, on any thread, whether or not the session is
/// still open.
pub struct SessionResult {
    native: NativeGroupedResult,
    fields: Vec<cugeo_geometry_plan::Field>,
    info: CugeoGeometryCudfResultInfo,
    retained: Arc<RetainedBytes>,
    schema: Option<Arc<SchemaCopy>>,
    decimal_width: ArrowDecimalWidth,
}

impl QuerySession {
    /// A session on CUDA device `device_ordinal` with `memory`'s limit and
    /// allocator. Touches neither the image nor the device until first native use.
    ///
    /// # Errors
    /// Returns `DeviceMemoryLimitBelowMinimum` for a nonzero limit below
    /// `CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES`.
    pub fn new(
        bootstrap: NativeQueryBootstrap,
        device_ordinal: i32,
        memory: SessionMemory,
    ) -> Result<Self, LocalFileQueryError> {
        let limit = memory.device_memory_limit_bytes;
        if limit != 0 && limit < u64::from(CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES) {
            return Err(LocalFileQueryError::DeviceMemoryLimitBelowMinimum {
                limit,
                minimum: u64::from(CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES),
            });
        }
        Ok(Self {
            bootstrap,
            device_ordinal,
            memory,
            decimal_width: ArrowDecimalWidth::ByPrecision,
            select: SelectOptions::default(),
            ledger: RetainedLedger::default(),
            native: None,
            closed: false,
        })
    }

    /// This session selecting every query's stage program with `select`
    /// (the default fusion unless set).
    pub fn with_select_options(mut self, select: SelectOptions) -> Self {
        self.select = select;
        self
    }

    /// This session with every result's schema, device and host export
    /// publishing Decimals at `decimal_width`
    /// ([`ArrowDecimalWidth::ByPrecision`] unless set).
    pub fn with_decimal_width(mut self, decimal_width: ArrowDecimalWidth) -> Self {
        self.decimal_width = decimal_width;
        self
    }

    pub fn decimal_width(&self) -> ArrowDecimalWidth {
        self.decimal_width
    }

    pub fn device_ordinal(&self) -> i32 {
        self.device_ordinal
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Refuse further queries and release the session's references to its
    /// native context and its caller device allocator. Live results keep the
    /// context, and through it the allocator, and their native state.
    pub fn close(&mut self) {
        self.closed = true;
        self.native = None;
        self.memory.device_allocator = None;
    }

    /// Device bytes retained by this session's live results and their
    /// device exports, and how many results those are.
    pub fn retained_device_bytes(&self) -> (u64, usize) {
        self.ledger.retained_device_bytes()
    }

    /// The context's current device envelopes; `None` before first native use,
    /// after `close`, or while a query holds the runtime.
    pub fn query_resources(&self) -> Option<NativeGroupedResources> {
        self.native.as_ref().and_then(QueryNative::query_resources)
    }

    /// libcudf's pinned host staging in this process
    /// ([`PinnedHostStaging`](crate::native_grouped_request::PinnedHostStaging)),
    /// sampled at the call through the session's image; `None` before first native
    /// use, after `close` and while a query runs elsewhere with the
    /// runtime. A failure is the native call's, with its status.
    pub fn pinned_host_staging(
        &self,
    ) -> Option<Result<crate::native_grouped_request::PinnedHostStaging, NativeGroupedRequestError>>
    {
        self.native
            .as_ref()
            .and_then(QueryNative::pinned_host_staging)
    }

    /// This session's ledger of retained bytes.
    pub fn ledger(&self) -> RetainedLedger {
        self.ledger.clone()
    }

    /// A prepared geometry object for geometry column `column` of the
    /// Parquet file or dataset `source` describes, held on this session's
    /// native context (see [`PreparedGeometry`]), whose first use opens the
    /// context. A query reads it through a relation
    /// [`LocalFileCatalog::insert_prepared`] maps to it. Nothing is read
    /// until such a query loads it. Closing the session, or replacing a
    /// context a query left unusable, releases what the context retains for
    /// it; a query naming it afterwards fails. A description
    /// [`FileSource::prepared_parquet_path`] refuses fails at
    /// [`FileQueryStage::SourceBinding`] with that refusal's class.
    ///
    /// # Errors
    /// Returns source-binding refusal for a non-Parquet/invalid source descriptor
    /// or session/context bootstrap errors.
    pub fn prepare_geometry(
        &mut self,
        source: &FileSource,
        column: impl Into<String>,
    ) -> Result<PreparedGeometry, LocalFileQueryError> {
        let path = source
            .prepared_parquet_path()
            .map_err(|error| LocalFileQueryError::Failed(FileQueryError::source_binding(&error)))?
            .to_owned();
        Ok(self.native()?.prepare_geometry(path, column.into()))
    }

    /// The reservation made when the session's native context last opened:
    /// `None` before it opens, without `SessionMemory::device_reserve`, or
    /// when the call failed (its error record went to stderr).
    pub fn device_reservation(&self) -> Option<DeviceReservation> {
        self.native.as_ref().and_then(QueryNative::reservation)
    }

    /// The session's native context, opened on first use and again after a
    /// query left the previous one unusable.
    fn native(&mut self) -> Result<&mut QueryNative, LocalFileQueryError> {
        if self.closed {
            return Err(LocalFileQueryError::SessionClosed);
        }
        if self.native.as_ref().is_some_and(QueryNative::is_poisoned) {
            self.native = None;
        }
        match &mut self.native {
            Some(native) => Ok(native),
            empty => {
                let device = QueryDevice {
                    ordinal: self.device_ordinal,
                    process_owner: false,
                    device_memory_limit_bytes: self.memory.device_memory_limit_bytes,
                    device_reserve: self.memory.device_reserve,
                    budget_per_query: true,
                    device_allocator: self.memory.device_allocator.clone(),
                };
                let opened = QueryNative::open(&self.bootstrap, device).map_err(|failure| {
                    let (bytes, results) = self.ledger.retained_device_bytes();
                    session_error(failure, bytes, results)
                })?;
                Ok(empty.insert(opened))
            }
        }
    }

    /// Order prior work on `producer_stream` before a data-dependent cuDF
    /// producer, on this session's lazily opened native context. The current
    /// CUDA context must match the session; the call preserves it. Handoff
    /// failures use the input-load stage and native rejection layer.
    ///
    /// # Safety
    /// `producer_stream` is a live caller-owned CUDA stream handle (or CUDA
    /// default stream) and stays live until this call returns.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or native context/stream-ordering errors.
    pub unsafe fn order_cudf_producer(
        &mut self,
        producer_stream: u64,
    ) -> Result<(), LocalFileQueryError> {
        let ordered = self.native()?.register(|runtime, context| {
            // SAFETY: the caller keeps the stream live for this call.
            unsafe { runtime.order_cudf_producer(context, producer_stream) }
        });
        ordered.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Register an Arrow producer's records as a source table of this
    /// session (see
    /// [`crate::native_grouped_request::NativeGroupedRequestRuntime::register_arrow`]): host
    /// batches are uploaded, CUDA batches normalized on the device, and a
    /// single CUDA batch borrowed unless `copy`. `geometries` names binary
    /// columns that hold WKB or EWKB; GeoArrow extension columns are found by
    /// name. A table that does not fit the session's device memory is
    /// [`LocalFileQueryError::ResourceLimit`]. Only this session's queries
    /// read the table; it stays valid after the session closes. The table
    /// is a prepared geometry object of this session's context
    /// ([`RegisteredTable::prepared_geometry`]).
    ///
    /// # Errors
    /// Returns session/bootstrap errors or native context, schema/geometry,
    /// selection, import/registration and resource failures; resource errors retain
    /// session memory accounting.
    pub fn register_arrow(
        &mut self,
        records: ArrowProducerRecords,
        geometries: &[ArrowGeometryColumn],
        copy: bool,
    ) -> Result<RegisteredTable, LocalFileQueryError> {
        let registered = self.native()?.register(|runtime, context| {
            runtime.register_arrow(context, records, geometries, copy)
        });
        registered.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Local exact-WKB equality labels of selected geometry source columns.
    /// Requires a live owning session; the scalar output retains its storage.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or native context, schema/geometry,
    /// selection, import/registration and resource failures; resource errors retain
    /// session memory accounting.
    pub fn factorize_geometry(
        &mut self,
        table: &RegisteredTable,
        ordinals: &[u64],
    ) -> Result<RegisteredTable, LocalFileQueryError> {
        let keys = self
            .native()?
            .register(|runtime, context| runtime.factorize_geometry(context, table, ordinals));
        keys.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Select native geometry columns, decoding encoded ingress once. Requires
    /// this live Session; output owns geometry independently of logical closure.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or native context, schema/geometry,
    /// selection, import/registration and resource failures; resource errors retain
    /// session memory accounting.
    pub fn geometry_source(
        &mut self,
        table: &RegisteredTable,
        ordinals: &[u64],
    ) -> Result<RegisteredTable, LocalFileQueryError> {
        let result = self
            .native()?
            .register(|runtime, context| runtime.geometry_source(context, table, ordinals));
        result.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Whether this live Session's retained geometry column has any non-NULL
    /// row, including EMPTY. Uses immutable owner facts without device work.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or an `InputLoad` error for invalid table
    /// context, absent geometry column or native inspection failure.
    pub fn geometry_has_present(
        &mut self,
        table: &RegisteredTable,
        column: &str,
    ) -> Result<bool, LocalFileQueryError> {
        self.native()?
            .context
            .geometry_has_present(table, column)
            .map_err(|error| super::native_query_error(FileQueryStage::InputLoad, error))
    }

    /// Bind two original geometry registrations owned by this Session. Each
    /// input names a zero-based geometry column and transfers one immutable
    /// Arrow CUDA batch containing a non-nullable uint64 position map.
    /// `UINT64_MAX` denotes a missing partner. Other positions address source
    /// rows, including NULL and EMPTY geometry.
    ///
    /// Each returned registration retains its source, map and release owner
    /// through the binding's final release and any in-flight execution. Keep
    /// the Arrow records, buffers and optional CUDA readiness event live and
    /// unchanged until release. Execution waits on that event before reading
    /// the map. A producer without an event supplies ready buffers.
    ///
    /// # Errors
    /// Returns session startup, source context, record shape, geometry or
    /// resource errors. Native admission and execution check map types,
    /// positions and paired row domains and report typed native failures.
    pub fn geometry_occurrences(
        &mut self,
        sources: [(&RegisteredTable, u64, ArrowProducerRecords); 2],
    ) -> Result<[RegisteredTable; 2], LocalFileQueryError> {
        let result = self
            .native()?
            .register(|runtime, context| runtime.geometry_occurrences(context, sources));
        result.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Gather geometry through an owned Arrow CUDA uint64 map bound to map_source.
    /// Native owner/version/extent checks require this live owning Session.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or native context, schema/geometry,
    /// selection, import/registration and resource failures; resource errors retain
    /// session memory accounting.
    pub fn gather_geometry(
        &mut self,
        table: &RegisteredTable,
        map_source: &RegisteredTable,
        map: ArrowProducerRecords,
    ) -> Result<RegisteredTable, LocalFileQueryError> {
        let gathered = self
            .native()?
            .register(|runtime, context| runtime.gather_geometry(context, table, map_source, map));
        gathered.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Register the batches `next` pulls, of `schema`, as a source table of
    /// this session, as [`Self::register_arrow`] registers them, one batch at
    /// a time
    /// ([`crate::native_grouped_request::NativeGroupedRequestRuntime::register_arrow_batches`]):
    /// each batch is normalized on the device and released before the next
    /// is pulled. A first CUDA batch is held until the second is pulled when
    /// `copy` is false, and a source of that one batch is borrowed. `next`
    /// returns `Ok(None)` at the end of the source; its error
    /// ([`ArrowBatchesError::Producer`]) and a refusal
    /// ([`ArrowBatchesError::Registration`]) end the registration with no
    /// later pull. The schema and every batch the table does not borrow are
    /// released before this returns.
    ///
    /// # Errors
    /// Returns `Producer` for callback failures or `Registration` for session,
    /// schema, import, context or native resource failures.
    pub fn register_arrow_batches<E>(
        &mut self,
        schema: ArrowSchema,
        geometries: &[ArrowGeometryColumn],
        copy: bool,
        next: impl FnMut() -> Result<Option<ArrowDeviceArray>, E>,
    ) -> Result<RegisteredTable, ArrowBatchesError<E, LocalFileQueryError>> {
        let schema = ProducerSchema(schema);
        let native = self.native().map_err(ArrowBatchesError::Registration)?;
        let registered = native.register(|runtime, context| {
            match runtime.register_arrow_batches(context, schema.take(), geometries, copy, next) {
                Ok(table) => Ok(Ok(table)),
                Err(ArrowBatchesError::Producer(error)) => Ok(Err(error)),
                Err(ArrowBatchesError::Registration(error)) => Err(error),
            }
        });
        match registered {
            Ok(Ok(table)) => Ok(table),
            Ok(Err(error)) => Err(ArrowBatchesError::Producer(error)),
            Err(failure) => {
                let (bytes, results) = self.ledger.retained_device_bytes();
                Err(ArrowBatchesError::Registration(session_error(
                    failure, bytes, results,
                )))
            }
        }
    }

    /// Register `result`, a result of this session, as a source table with
    /// a new row domain; the table retains the result's device storage and
    /// is a prepared geometry object as [`Self::register_arrow`]'s is.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or native context, schema/geometry,
    /// selection, import/registration and resource failures; resource errors retain
    /// session memory accounting.
    pub fn register_result(
        &mut self,
        result: &SessionResult,
        source_geometry: &[crate::native_grouped_request::SourceGeometryDeclaration],
    ) -> Result<RegisteredTable, LocalFileQueryError> {
        let registered = self.native()?.register(|runtime, context| {
            runtime.register_result(context, &result.native, source_geometry)
        });
        registered.map_err(|failure| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(failure, bytes, results)
        })
    }

    /// Execute `sql` over `file_catalog` and return the result retained on
    /// the device, its geometry fields published in `geometry_encoding`
    /// (see [`crate::planning::physical::contract::result_geometry_layout`]).
    ///
    /// # Errors
    /// Returns session/bootstrap errors or staged source, compilation, planning,
    /// native admission/execution and result-contract failures.
    pub fn execute(
        &mut self,
        sql: &str,
        file_catalog: &LocalFileCatalog,
        geometry_encoding: ResultGeometryEncoding,
    ) -> Result<SessionResult, LocalFileQueryError> {
        let assignments = crate::file_query::sql_source_assignments(file_catalog)
            .map_err(LocalFileQueryError::Failed)?;
        self.execute_compiled(
            assignments,
            geometry_encoding,
            |discovery, semantics, options| {
                crate::file_query::compile_discovered(sql, discovery, semantics, |_| {}, options)
            },
        )
    }

    /// Discover assigned sources and invoke `compile` once before execution.
    /// Assignment order defines declaration order. The compiler builds its own
    /// matching snapshot; ordinary errors release query sources and leases and
    /// leave the session usable. Returned results own their native storage.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or staged source, compilation, planning,
    /// native admission/execution and result-contract failures.
    pub fn execute_compiled(
        &mut self,
        assignments: Vec<(BoundParquetSource, String)>,
        geometry_encoding: ResultGeometryEncoding,
        compile: impl FnOnce(
            &crate::native_grouped_request::NativeFileCatalogDiscovery,
            &cugeo_geometry_plan::SemanticEnvironment,
            &BoundQueryOptions,
        ) -> Result<BoundQuery, FileQueryError>,
    ) -> Result<SessionResult, LocalFileQueryError> {
        query_profile_begin();
        let select = self.select;
        let native = self.native()?;
        let retained = native
            .run(
                assignments,
                |_| Ok(()),
                |discovery, semantics, options| {
                    let mut options = options.clone();
                    options.select = select;
                    options.result_geometry_encoding = geometry_encoding;
                    compile(discovery, semantics, &options)
                },
                crate::file_query::execute_bound_retained_in_context,
            )
            .map_err(|failure| {
                let (bytes, results) = self.ledger.retained_device_bytes();
                session_error(failure, bytes, results)
            })?;
        let RetainedResult { result, fields } = retained;
        retain(&self.ledger, result, fields, self.decimal_width)
    }

    /// [`Self::execute`] whose result is read in chunks
    /// ([`SessionChunks`]), as libcudf's chunked readers read a file.
    /// `chunk_read_limit` bounds each chunk's retained device bytes, at least
    /// one row per chunk (0: the plan's batches). A plan whose result does
    /// not stream (`StagePlan::result_stream`) returns its whole result as
    /// the one chunk. The stream's first chunk is computed here, so a
    /// failure the plan can recover from (a retry or replan) is recovered
    /// before this returns. Until the stream ends, the prepared objects and
    /// registered table columns it reads keep their retained state.
    ///
    /// # Errors
    /// Returns session/bootstrap errors or staged source, compilation, planning,
    /// native admission/execution and result-contract failures. Chunked execution
    /// also rejects unsupported delivery; later batch errors occur on pull.
    pub fn execute_chunked(
        &mut self,
        sql: &str,
        file_catalog: &LocalFileCatalog,
        geometry_encoding: ResultGeometryEncoding,
        chunk_read_limit: u64,
    ) -> Result<SessionChunks, LocalFileQueryError> {
        let assignments = crate::file_query::sql_source_assignments(file_catalog)
            .map_err(LocalFileQueryError::Failed)?;
        self.execute_compiled_chunked(
            assignments,
            geometry_encoding,
            chunk_read_limit,
            |discovery, semantics, options| {
                crate::file_query::compile_discovered(sql, discovery, semantics, |_| {}, options)
            },
        )
    }

    /// [`Self::execute_compiled`] with chunked result delivery under
    /// [`Self::execute_chunked`]'s publication, lease and lifetime rules.
    ///
    /// # Errors
    /// Propagates [`Self::execute_chunked`] errors.
    pub fn execute_compiled_chunked(
        &mut self,
        assignments: Vec<(BoundParquetSource, String)>,
        geometry_encoding: ResultGeometryEncoding,
        chunk_read_limit: u64,
        compile: impl FnOnce(
            &crate::native_grouped_request::NativeFileCatalogDiscovery,
            &cugeo_geometry_plan::SemanticEnvironment,
            &BoundQueryOptions,
        ) -> Result<BoundQuery, FileQueryError>,
    ) -> Result<SessionChunks, LocalFileQueryError> {
        query_profile_begin();
        let select = self.select;
        let native = self.native()?;
        let (batches, leases) = native
            .run(
                assignments,
                |_| Ok(()),
                |discovery, semantics, options| {
                    let mut options = options.clone();
                    options.select = select;
                    options.result_geometry_encoding = geometry_encoding;
                    compile(discovery, semantics, &options)
                },
                |runtime, context, request, sources| {
                    let batches = crate::file_query::execute_bound_stream_in_context(
                        runtime,
                        context,
                        request,
                        sources,
                        chunk_read_limit,
                    )?;
                    Ok((batches, context.hold_leases()))
                },
            )
            .map_err(|failure| {
                let (bytes, results) = self.ledger.retained_device_bytes();
                session_error(failure, bytes, results)
            })?;
        let (fields, mut pending, stream) = batches.into_parts();
        let mut stream = stream.map(|stream| (stream, leases));
        let schema = match (stream.as_mut(), pending.as_mut()) {
            (Some((stream, _)), _) => stream.export_schema(self.decimal_width),
            (None, Some(whole)) => whole.export_schema(self.decimal_width),
            (None, None) => {
                return Err(LocalFileQueryError::Query(
                    "a chunked delivery with neither a stream nor a whole result".to_owned(),
                ))
            }
        }
        .map_err(|error| {
            let (bytes, results) = self.ledger.retained_device_bytes();
            session_error(execution_error(error), bytes, results)
        })?;
        Ok(SessionChunks {
            streamed: stream.is_some(),
            fields,
            pending,
            stream,
            schema: Arc::new(schema),
            decimal_width: self.decimal_width,
            ledger: self.ledger.clone(),
        })
    }
}

fn execution_error(error: NativeGroupedRequestError) -> LocalFileQueryError {
    LocalFileQueryError::Failed(FileQueryError::runtime::<NativeGroupedRequestRuntime>(
        FileQueryStage::Execution,
        error,
    ))
}

/// `native` as a result the session's ledger counts.
fn retain(
    ledger: &RetainedLedger,
    native: NativeGroupedResult,
    fields: Vec<cugeo_geometry_plan::Field>,
    decimal_width: ArrowDecimalWidth,
) -> Result<SessionResult, LocalFileQueryError> {
    let info = native.info().map_err(execution_error)?;
    let bytes = Arc::new(RetainedBytes(info.retained_device_bytes));
    ledger.track(&bytes);
    Ok(SessionResult {
        native,
        fields,
        info,
        retained: bytes,
        schema: None,
        decimal_width,
    })
}

/// A query's result read in chunks ([`QuerySession::execute_chunked`]):
/// each chunk is a [`SessionResult`] of its own, with the fields and Arrow
/// schema of every other (but for each result's column owner and version
/// identities), valid after the chunks are dropped. Unordered results
/// promise the multiset of rows across the chunks, an ORDER BY result its
/// rows in order. A streamed result holds at least one row per chunk, or one
/// zero-row chunk when it has none.
///
/// The stream runs its execution only inside [`Self::has_next`] and
/// [`Self::read_chunk`], as a call on the session's context: callers
/// serialize them with the session's other calls. The chunks the caller
/// holds count against the session's device memory; when another chunk
/// cannot fit beside them, the call fails with a resource limit and the
/// stream ends. Any failure ends the stream: every later call returns it.
/// Dropping the chunks cancels the work not yet done.
pub struct SessionChunks {
    fields: Vec<cugeo_geometry_plan::Field>,
    pending: Option<NativeGroupedResult>,
    /// The stream, with the leases of what its execution reads.
    stream: Option<(NativeResultStream, PreparedLeaseHold)>,
    streamed: bool,
    schema: Arc<SchemaCopy>,
    decimal_width: ArrowDecimalWidth,
    ledger: RetainedLedger,
}

impl std::fmt::Debug for SessionChunks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionChunks")
            .field("streamed", &self.streamed)
            .field("pending", &self.pending.is_some())
            .field("open", &self.stream.is_some())
            .finish_non_exhaustive()
    }
}

impl SessionChunks {
    /// The result fields every chunk publishes, in order.
    pub fn fields(&self) -> &[cugeo_geometry_plan::Field] {
        &self.fields
    }

    /// Whether the chunks come from a result stream rather than one whole
    /// result.
    pub fn streamed(&self) -> bool {
        self.streamed
    }

    /// The Arrow schema of every chunk, but for its column owner and version
    /// identities; fixed before the first chunk.
    pub fn arrow_schema(&self) -> Arc<SchemaCopy> {
        Arc::clone(&self.schema)
    }

    /// Whether a chunk is left to read. Exact: on a stream it computes the
    /// next chunk, which [`Self::read_chunk`] then returns.
    ///
    /// # Errors
    /// Returns terminal stream/execution or result-retention errors, preserving
    /// session resource accounting.
    pub fn has_next(&mut self) -> Result<bool, LocalFileQueryError> {
        if self.pending.is_none() {
            if let Some((stream, _)) = self.stream.as_mut() {
                match stream.next_batch() {
                    Ok(Some(chunk)) => self.pending = Some(chunk),
                    Ok(None) => self.stream = None,
                    Err(error) => {
                        let (bytes, results) = self.ledger.retained_device_bytes();
                        return Err(session_error(execution_error(error), bytes, results));
                    }
                }
            }
        }
        Ok(self.pending.is_some())
    }

    /// The next chunk, or `None` once every chunk was read.
    ///
    /// # Errors
    /// Returns terminal stream/execution or result-retention errors, preserving
    /// session resource accounting.
    pub fn read_chunk(&mut self) -> Result<Option<SessionResult>, LocalFileQueryError> {
        if !self.has_next()? {
            return Ok(None);
        }
        let Some(chunk) = self.pending.take() else {
            return Ok(None);
        };
        retain(&self.ledger, chunk, self.fields.clone(), self.decimal_width).map(Some)
    }

    /// Cancel the work not yet done and drop a chunk computed but not read;
    /// chunks already read stay valid. Later reads return `None`.
    pub fn close(&mut self) {
        self.pending = None;
        self.stream = None;
    }
}

/// Reclassify memory exhaustion in `Failed`/`QuerySizing` as `ResourceLimit`.
/// Device exhaustion names retained results; host exhaustion names host memory.
/// Other variants, including native bootstrap errors, pass through.
pub(super) fn session_error(
    failure: LocalFileQueryError,
    retained_device_bytes: u64,
    retained_results: usize,
) -> LocalFileQueryError {
    if !matches!(
        failure,
        LocalFileQueryError::Failed(_) | LocalFileQueryError::QuerySizing(_)
    ) {
        return failure;
    }
    let memory = if failure.exhausts_host_memory() {
        ExhaustedMemory::Host
    } else if failure.exhausts_device_memory() {
        ExhaustedMemory::Device {
            retained_device_bytes,
            retained_results,
        }
    } else {
        return failure;
    };
    LocalFileQueryError::ResourceLimit {
        error: Box::new(failure),
        memory,
    }
}

impl SessionResult {
    /// The result fields in order, as the program publishes them.
    pub fn fields(&self) -> &[cugeo_geometry_plan::Field] {
        &self.fields
    }

    /// The Arrow width the result's exports publish its Decimals at, the
    /// session's when the query ran.
    pub fn decimal_width(&self) -> ArrowDecimalWidth {
        self.decimal_width
    }

    /// The native result record captured when the query returned.
    pub fn info(&self) -> &CugeoGeometryCudfResultInfo {
        &self.info
    }

    /// Copy the result into independently owned host columns.
    ///
    /// # Errors
    /// Returns native host-export or schema errors, invalid fields/ordinals,
    /// result-contract mismatch or export resource failures.
    pub fn export_host(&mut self) -> Result<GroupedHostResult, NativeGroupedRequestError> {
        self.native.export_host(&self.fields)
    }

    /// The result's Arrow schema, shared with its host table and copied from
    /// native metadata on first use. Allocates host metadata only.
    ///
    /// # Errors
    /// Returns native schema-export failures or invalid Arrow schema errors.
    pub fn arrow_schema(&mut self) -> Result<Arc<SchemaCopy>, NativeGroupedRequestError> {
        if let Some(schema) = &self.schema {
            return Ok(Arc::clone(schema));
        }
        let schema = Arc::new(self.native.export_schema(self.decimal_width)?);
        self.schema = Some(Arc::clone(&schema));
        Ok(schema)
    }

    /// Copy the result into an independently owned columnar host table with
    /// the Arrow schema of its device export. Synchronous; the result stays
    /// valid. Profiled as the `host_export` stage.
    ///
    /// # Errors
    /// Returns native host-export or schema errors, invalid fields/ordinals,
    /// result-contract mismatch or export resource failures.
    pub fn export_host_table(
        &mut self,
        ordinals: Option<&[usize]>,
    ) -> Result<HostResultTable, NativeGroupedRequestError> {
        let start = std::time::Instant::now();
        let schema = self.arrow_schema()?;
        let table = self
            .native
            .export_host_table(&self.fields, schema, ordinals)?;
        if crate::native_grouped_request::query_profile_enabled() {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"host_export\",\"elapsed_ms\":{:.3},\"rows\":{}}}",
                crate::native_grouped_request::query_profile_ms(start),
                table.row_count(),
            );
        }
        Ok(table)
    }

    /// The CUDA identity of the context the result retains.
    pub fn cuda_context(&self) -> NativeResultCudaContext {
        self.native.cuda_context()
    }

    /// Export the result through the Arrow C Device interface, bound to
    /// `stream` or unbound; see [`NativeGroupedResult::export_device`]. The
    /// roots outlive this result and its session, and until the array root
    /// and each child moved out of it are released the session counts this
    /// result's retained bytes; the schema root holds none. Bytes the export
    /// allocates itself (a Boolean bitmap, a zero-row offsets buffer, a
    /// Decimal widened to the session's decimal128) are not counted.
    ///
    /// # Safety
    ///
    /// As [`NativeGroupedResult::export_device`].
    ///
    /// # Errors
    /// Returns native stream/context, export-budget or Arrow export contract errors.
    pub unsafe fn export_device(
        &mut self,
        stream: Option<usize>,
    ) -> Result<NativeArrowDeviceExport, NativeGroupedRequestError> {
        // SAFETY: forwarded from this function's contract.
        let mut export = unsafe { self.native.export_device(stream, self.decimal_width) }?;
        let retained: ExportHold = self.retained.clone();
        export.hold(&retained);
        Ok(export)
    }
}

/// A schema moved out of its producer, released when dropped unless taken.
struct ProducerSchema(ArrowSchema);

impl ProducerSchema {
    fn take(mut self) -> ArrowSchema {
        std::mem::take(&mut self.0)
    }
}

impl Drop for ProducerSchema {
    fn drop(&mut self) {
        // SAFETY: this value owns the schema; a taken or released one is a
        // no-op.
        unsafe { crate::data::arrow::release_schema(&mut self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(ledger: &RetainedLedger) -> usize {
        ledger.0.lock().unwrap().entries.len()
    }

    #[test]
    fn released_results_leave_no_ledger_entries_behind() {
        let ledger = RetainedLedger::default();
        let held = Arc::new(RetainedBytes(7));
        ledger.track(&held);
        for bytes in 0..1000 {
            let released = Arc::new(RetainedBytes(bytes));
            ledger.track(&released);
            assert!(entries(&ledger) <= LEDGER_MIN_PRUNE);
        }
        let second = Arc::new(RetainedBytes(5));
        ledger.track(&second);
        assert_eq!(ledger.retained_device_bytes(), (12, 2));
        assert_eq!(entries(&ledger), 2);
        drop(second);
        drop(held);
        assert_eq!(ledger.retained_device_bytes(), (0, 0));
        assert_eq!(entries(&ledger), 0);
    }

    #[test]
    fn tracking_many_live_results_examines_each_entry_a_bounded_number_of_times() {
        let ledger = RetainedLedger::default();
        let results = 10_000u64;
        let held: Vec<_> = (0..results)
            .map(|bytes| {
                let live = Arc::new(RetainedBytes(bytes));
                ledger.track(&live);
                live
            })
            .collect();
        let examined = ledger.0.lock().unwrap().examined;
        // Doubling the threshold after each drop examines fewer than two
        // entries per track; a drop on every track would examine n^2 / 2.
        assert!(examined < 2 * held.len(), "{examined} entries examined");
        assert_eq!(entries(&ledger), held.len());
        let total = results * (results - 1) / 2;
        assert_eq!(ledger.retained_device_bytes(), (total, held.len()));
        drop(held);
        assert_eq!(ledger.retained_device_bytes(), (0, 0));
    }
}

#[cfg(test)]
mod query_session_live {
    use super::*;

    #[test]
    #[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
    fn compiler_failure_after_discovery_releases_sources_and_leases() {
        use crate::{data::c_abi::CUGEO_GEOMETRY_CUDF_IO_ERROR, source::FileRelation};
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/spatialbench-q10-local-files");
        let directory =
            std::env::temp_dir().join(format!("cugeo-compiler-cleanup-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("trip.parquet");
        std::fs::copy(fixture.join("trip.parquet"), &path).unwrap();
        let mut session = QuerySession::new(
            NativeQueryBootstrap::from_process_env().unwrap(),
            0,
            SessionMemory::default(),
        )
        .unwrap();
        let prepared = session
            .prepare_geometry(
                &FileSource {
                    path: fixture.join("zone.parquet"),
                    format: None,
                    options: Default::default(),
                },
                "z_boundary",
            )
            .unwrap();
        let mut files = LocalFileCatalog::new();
        files.insert_file("trip", &path).unwrap();
        files
            .insert_prepared(FileRelation::new("zone").unwrap(), &prepared)
            .unwrap();
        let sql = include_str!("../../tests/fixtures/spatialbench-q10-local-files/q10.sql");
        let compile_calls = crate::file_query::sql_compile_calls();
        let mut before = session
            .execute(sql, &files, ResultGeometryEncoding::Ewkb)
            .unwrap();
        assert_eq!(
            crate::file_query::sql_compile_calls() - compile_calls,
            1,
            "SQL session submission compiles once"
        );
        let identity = before.cuda_context().context_identity;
        let reclaimable = session.native().unwrap().context.reclaimable_bytes();
        assert!(reclaimable > 0, "a real prepared geometry was retained");
        let calls = std::cell::Cell::new(0);
        let error = session
            .execute_compiled(
                crate::file_query::sql_source_assignments(&files).unwrap(),
                ResultGeometryEncoding::Ewkb,
                |discovery, _, _| {
                    calls.set(calls.get() + 1);
                    assert_eq!(discovery.declarations().len(), files.len());
                    assert!(discovery
                        .bound_catalog()
                        .iter()
                        .all(|source| source.row_count().is_some()));
                    Err(FileQueryError::source_binding(
                        &crate::source::FileCatalogError::MissingInput("compiler-input".into()),
                    ))
                },
            )
            .err()
            .expect("request fails");
        assert_eq!(calls.get(), 1);
        assert_eq!(
            error.stage_failure().unwrap().stage(),
            FileQueryStage::SourceBinding
        );
        assert_eq!(
            session.native().unwrap().context.reclaimable_bytes(),
            reclaimable,
            "ordinary compiler failure ends the prepared leases"
        );
        std::fs::remove_file(&path).unwrap();
        let error = session
            .execute(sql, &files, ResultGeometryEncoding::Ewkb)
            .err()
            .expect("request fails");
        assert_eq!(
            error.native_status(),
            Some(CUGEO_GEOMETRY_CUDF_IO_ERROR),
            "sources must reopen after compiler failure"
        );
        std::fs::copy(fixture.join("trip.parquet"), &path).unwrap();
        let mut after = session
            .execute(sql, &files, ResultGeometryEncoding::Ewkb)
            .unwrap();
        assert_eq!(after.cuda_context().context_identity, identity);
        assert_eq!(after.export_host().unwrap(), before.export_host().unwrap());
        drop((after, before, prepared, session));
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    #[ignore = "live: needs CUGEO_GEOMETRY_CUDF_LIBRARY; run tools/live_tests.py"]
    fn discovered_source_rows_validate_before_compilation() {
        let mut session = QuerySession::new(
            NativeQueryBootstrap::from_process_env().unwrap(),
            0,
            SessionMemory::default(),
        )
        .unwrap();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let mut files = LocalFileCatalog::new();
        for (name, path) in [
            ("trip", "streamed-edges/trip-declared-point.parquet"),
            ("unknown", "shapefile/points.shp"),
        ] {
            files.insert_file(name, root.join(path)).unwrap();
        }
        let native = session.native().unwrap();
        let run = |native: &mut QueryNative, expected: &[(&str, u64)], sql: &str| {
            native.run(
                crate::file_query::sql_source_assignments(&files).unwrap(),
                |discovery| super::super::validate_expected_rows(discovery, expected),
                |discovery, semantics, options| {
                    crate::file_query::compile_discovered(
                        sql,
                        discovery,
                        semantics,
                        |_| {},
                        options,
                    )
                },
                crate::file_query::execute_bound_query_in_context,
            )
        };
        let valid = "SELECT t_tripkey FROM trip";
        assert_eq!(run(native, &[("trip", 14)], valid).unwrap().row_count(), 14);
        for expected in [("trip", 0), ("absent", 0), ("unknown", 0)] {
            let compiled = crate::file_query::sql_compile_calls();
            let error = run(native, &[expected], "SELECT missing FROM trip").unwrap_err();
            assert!(matches!(error, LocalFileQueryError::Query(_)), "{error}");
            assert_eq!(crate::file_query::sql_compile_calls(), compiled);
            assert_eq!(run(native, &[("trip", 14)], valid).unwrap().row_count(), 14);
        }
    }
}
