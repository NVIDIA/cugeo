// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::contain_panic;

/// Test-only override forcing streamed inputs into chunks of at most this many
/// rows, so SF1-scale inputs exercise the same bounded scan as larger data.
const SCAN_CHUNK_ROWS_OVERRIDE: &str = "CUGEO_GEOMETRY_CUDF_TEST_SCAN_CHUNK_ROWS";

/// Upper bound on one Parquet chunk's estimated device bytes. It bounds
/// libcudf decode temporaries independently of the input envelope and keeps
/// chunk binary columns below the 2 GiB point where libcudf switches to Int64
/// offsets (which the WKB decode also accepts). A registered range decodes no
/// Parquet and selects storage the registration already holds, so the share
/// alone bounds it.
pub(super) const STREAMED_CHUNK_BYTES_CEILING: u64 = 1 << 30;

/// Decoded XY point bytes per row, charged per geometry column on top of the
/// projected Parquet bytes when sizing a chunk.
pub(super) const DECODED_POINT_BYTES: u64 = 16;

/// The bytes of a WKB value's header: its byte order and its type.
pub(super) const WKB_HEADER_BYTES: u64 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StreamedScanBudget {
    pub(super) maximum_chunk_bytes: u64,
    pub(super) maximum_chunk_rows: u64,
}

/// Size streamed chunks from the input envelope left by resident inputs, or
/// from the test-only row override, within the context's per-table rows.
pub(super) fn streamed_scan_budget(
    resources: &NativeGroupedResources,
    resident: &[NativeGroupedTable],
    maximum_table_rows: u64,
) -> Result<StreamedScanBudget, NativeGroupedRequestError> {
    resident_scan_budget(
        std::env::var_os(SCAN_CHUNK_ROWS_OVERRIDE).as_deref(),
        resources,
        resident,
        maximum_table_rows,
    )
}

/// [`streamed_scan_budget`] without the test-only row override: the bytes
/// the input envelope gives a streamed scan's chunks, which decide whether
/// it reads ahead ([`reads_ahead`]) whatever rows the override bounds its
/// chunks to.
pub(super) fn streamed_scan_share(
    resources: &NativeGroupedResources,
    resident: &[NativeGroupedTable],
    maximum_table_rows: u64,
) -> Result<StreamedScanBudget, NativeGroupedRequestError> {
    resident_scan_budget(None, resources, resident, maximum_table_rows)
}

fn resident_scan_budget(
    row_override: Option<&OsStr>,
    resources: &NativeGroupedResources,
    resident: &[NativeGroupedTable],
    maximum_table_rows: u64,
) -> Result<StreamedScanBudget, NativeGroupedRequestError> {
    let resident_bytes = resident.iter().fold(0_u64, |total, table| {
        total.saturating_add(table.input_bytes)
    });
    scan_budget(
        row_override,
        resources.input_device_bytes,
        resident_bytes,
        maximum_table_rows,
    )
    .map(|budget| within_device_memory_limit(budget, resources.device_memory_limit_bytes))
}

/// Whether a streamed scan reads its next chunk while native execution holds
/// the current one: when its input `share` holds two chunks of the bytes its
/// sizing picks (`chunk`). Otherwise it reads each chunk when it is pulled,
/// at the same chunk size.
pub(super) fn reads_ahead(share: StreamedScanBudget, chunk: StreamedScanBudget) -> bool {
    chunk.maximum_chunk_bytes != 0
        && chunk
            .maximum_chunk_bytes
            .checked_mul(2)
            .is_some_and(|two| two <= share.maximum_chunk_bytes)
}

/// Under a device memory limit a chunk's estimated bytes are at most this
/// share of it, leaving the rest for its decode temporaries and the state
/// the execution holds while it reads.
pub(super) const LIMITED_CHUNK_SHARE: u64 = 4;

pub(super) fn within_device_memory_limit(
    budget: StreamedScanBudget,
    device_memory_limit_bytes: u64,
) -> StreamedScanBudget {
    if device_memory_limit_bytes == 0 || budget.maximum_chunk_bytes == 0 {
        return budget;
    }
    StreamedScanBudget {
        maximum_chunk_bytes: budget
            .maximum_chunk_bytes
            .min(device_memory_limit_bytes / LIMITED_CHUNK_SHARE),
        ..budget
    }
}

/// One chunk may use the whole input envelope left by resident inputs (the
/// previous chunk is released before the next is read, unless two chunks fit:
/// [`reads_ahead`]). Every chunk is one materialized table, so
/// its rows never exceed the context's per-table row envelope (the planner
/// also enforces the libcudf size_type bound). The override bounds rows only.
pub(super) fn scan_budget(
    row_override: Option<&OsStr>,
    input_device_bytes: u64,
    resident_bytes: u64,
    maximum_table_rows: u64,
) -> Result<StreamedScanBudget, NativeGroupedRequestError> {
    if maximum_table_rows == 0 {
        return Err(NativeGroupedRequestError::contract(
            "plan streamed scan",
            "the context admits no table rows",
        ));
    }
    if let Some(value) = row_override {
        let rows = value
            .to_str()
            .and_then(|text| text.parse::<u64>().ok())
            .filter(|rows| *rows > 0)
            .ok_or_else(|| {
                NativeGroupedRequestError::contract(
                    "plan streamed scan",
                    format!("{SCAN_CHUNK_ROWS_OVERRIDE} must be a positive row count"),
                )
            })?;
        return Ok(StreamedScanBudget {
            maximum_chunk_bytes: 0,
            maximum_chunk_rows: rows.min(maximum_table_rows),
        });
    }
    let available = input_device_bytes.saturating_sub(resident_bytes);
    if available == 0 {
        return Err(NativeGroupedRequestError::contract(
            "plan streamed scan",
            "resident inputs leave no input envelope for a streamed chunk",
        ));
    }
    Ok(StreamedScanBudget {
        maximum_chunk_bytes: available,
        maximum_chunk_rows: maximum_table_rows,
    })
}

/// `budget` as it bounds a Parquet chunk: its bytes also at most
/// [`STREAMED_CHUNK_BYTES_CEILING`]. A budget without a byte bound (a row
/// override) stays without one.
pub(super) fn within_parquet_chunk_ceiling(budget: StreamedScanBudget) -> StreamedScanBudget {
    if budget.maximum_chunk_bytes == 0 {
        return budget;
    }
    StreamedScanBudget {
        maximum_chunk_bytes: budget.maximum_chunk_bytes.min(STREAMED_CHUNK_BYTES_CEILING),
        ..budget
    }
}

/// `budget` as it bounds a registered range: at most the chunk share of the
/// device memory limit or, without one, of the `available_bytes` of device
/// memory queried, and no Parquet ceiling. A budget without a byte bound (a
/// row override) stays without one; a bounded one keeps at least one byte.
pub(super) fn registered_range_budget(
    budget: StreamedScanBudget,
    device_memory_limit_bytes: u64,
    available_bytes: u64,
) -> StreamedScanBudget {
    if budget.maximum_chunk_bytes == 0 {
        return budget;
    }
    let memory = match device_memory_limit_bytes {
        0 => available_bytes,
        limit => limit,
    };
    StreamedScanBudget {
        maximum_chunk_bytes: budget
            .maximum_chunk_bytes
            .min(memory / LIMITED_CHUNK_SHARE)
            .max(1),
        ..budget
    }
}

/// Test-only producer faults for the streamed-input protocol, selected by
/// [`STREAM_FAULT_OVERRIDE`]. Each fault fires once, on the first pull after
/// the first chunk, and proves that native execution rejects (or, for an
/// inserted empty chunk, tolerates) that producer behavior.
const STREAM_FAULT_OVERRIDE: &str = "CUGEO_GEOMETRY_CUDF_TEST_STREAM_FAULT";

/// Test-only override offering a Parquet stream as forward-only, so the cost
/// of the native paths that serve a stream they cannot rewind can be measured
/// over the same files.
pub(super) const STREAM_FORWARD_ONLY_OVERRIDE: &str =
    "CUGEO_GEOMETRY_CUDF_TEST_STREAM_FORWARD_ONLY";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StreamFault {
    /// Report the next chunk one row after where it really starts.
    Gap,
    /// End the stream before the planned chunks are exhausted.
    EarlyEnd,
    /// Fail the pull with a producer error.
    ProducerError,
    /// Panic in the pull.
    ProducerPanic,
    /// Insert one zero-row chunk before the next planned chunk.
    EmptyChunk,
    /// Fail every pull with an allocation failure (`resident_exhaustion`).
    Exhausted,
    /// Fail every chunk read ahead with an allocation failure.
    AheadExhausted,
}

pub(super) fn stream_fault() -> Result<Option<StreamFault>, NativeGroupedRequestError> {
    let Some(value) = std::env::var_os(STREAM_FAULT_OVERRIDE) else {
        return Ok(None);
    };
    match value.to_str() {
        Some("gap") => Ok(Some(StreamFault::Gap)),
        Some("early-end") => Ok(Some(StreamFault::EarlyEnd)),
        Some("producer-error") => Ok(Some(StreamFault::ProducerError)),
        Some("producer-panic") => Ok(Some(StreamFault::ProducerPanic)),
        Some("empty-chunk") => Ok(Some(StreamFault::EmptyChunk)),
        Some("ahead-exhausted") => Ok(Some(StreamFault::AheadExhausted)),
        _ => Err(NativeGroupedRequestError::contract(
            "execute streamed input",
            format!("unknown {STREAM_FAULT_OVERRIDE} value"),
        )),
    }
}

/// Position of a streamed scan over its planned chunks. The execute
/// descriptor carries chunk 0 on the first pass, so pulls start at chunk 1;
/// after a rewind they start again at chunk 0.
#[derive(Debug)]
pub(super) struct ChunkCursor<'a> {
    chunks: &'a [crate::file_query::ScanChunk],
    next: usize,
}

impl<'a> ChunkCursor<'a> {
    pub(super) fn new(chunks: &'a [crate::file_query::ScanChunk]) -> Self {
        Self { chunks, next: 1 }
    }

    /// A cursor whose first pull loads chunk 0 (no chunk is in the execute
    /// descriptor).
    pub(super) fn from_start(chunks: &'a [crate::file_query::ScanChunk]) -> Self {
        Self { chunks, next: 0 }
    }

    /// The chunk the next pull loads, if any.
    pub(super) fn peek(&self) -> Option<crate::file_query::ScanChunk> {
        self.chunks.get(self.next).copied()
    }

    pub(super) fn advance(&mut self) {
        self.next += 1;
    }

    pub(super) fn rewind(&mut self) {
        self.next = 0;
    }
}

/// Rust side of `cugeo_geometry_cudf_table_chunk_stream` and `cugeo_geometry_cudf_table_partition_stream`:
/// loads each planned chunk when the native execution pulls it, after
/// dropping the previous chunk. A rewind re-reads the planned row ranges from
/// the bound Parquet source, starting at chunk 0, so a Parquet stream is
/// REWINDABLE. Feeders of one execution share its context; the execution
/// calls them one at a time on its thread.
///
/// With `read_ahead`, the only feeder of its execution, over a Parquet file
/// read without a native geometry field, reads the next chunk's row range on
/// a worker of that scope, bound to the context's input stream, while the
/// execution holds the current chunk; a pull waits for it, then decodes its
/// geometry and imports it on the execution's thread, since executions
/// reconcile the spatial child's memory around their own work. A read that
/// ran out of memory is read again when pulled, and the feeder reads no
/// further chunk ahead. A read not returned is freed on rewind and when the
/// feeder drops.
pub(super) struct ChunkFeeder<'a, 's, 'e> {
    pub(super) runtime: &'a NativeGroupedRequestRuntime,
    pub(super) context: &'a std::cell::RefCell<&'a mut NativeGroupedContext>,
    pub(super) program: &'a NativeGroupedProgram,
    pub(super) source: &'a crate::source::BoundParquetSource,
    pub(super) projection: &'a GroupedInputProjection,
    pub(super) cursor: ChunkCursor<'a>,
    pub(super) current: Option<NativeGroupedTable>,
    pub(super) error: Option<NativeGroupedRequestError>,
    pub(super) panicked: bool,
    pub(super) fault: Option<StreamFault>,
    pub(super) read_ahead: Option<&'s std::thread::Scope<'s, 'e>>,
    pub(super) ahead: Option<ReadAhead<'a, 's>>,
}

/// One chunk being read on a worker. The worker holds the context through
/// `context`'s exclusive borrow until it is joined.
pub(super) struct ReadAhead<'a, 's> {
    chunk: crate::file_query::ScanChunk,
    worker: Option<std::thread::ScopedJoinHandle<'s, AheadLoad>>,
    context: Option<std::cell::RefMut<'a, &'a mut NativeGroupedContext>>,
}

/// A worker's chunk read.
pub(super) struct AheadLoad(Result<ParquetProjectedRead, NativeGroupedRequestError>);

// SAFETY: the scanner table's handle is reference counted atomically by the
// native library, which accepts its calls from any thread of the process; the
// context's Rust handles the read holds are used by one thread at a time, the
// worker until it is joined.
unsafe impl Send for AheadLoad {}

/// What a worker reads one chunk with.
struct AheadJob<'a> {
    runtime: &'a NativeGroupedRequestRuntime,
    context: *mut NativeGroupedContext,
    source: &'a crate::source::BoundParquetSource,
    projection: &'a GroupedInputProjection,
    chunk: crate::file_query::ScanChunk,
    exhausted: bool,
}

// SAFETY: the feeder that spawns the job holds the context's exclusive
// borrow until it joins the worker, and the execution thread runs only native
// code meanwhile, which reads none of the Rust objects the job borrows.
unsafe impl Send for AheadJob<'_> {}

impl AheadJob<'_> {
    fn run(self) -> AheadLoad {
        if self.exhausted {
            return AheadLoad(Err(injected_exhaustion(
                "cugeo_geometry_cudf_parquet_source_read_rows",
            )));
        }
        // SAFETY: the feeder's exclusive borrow outlives this job.
        let context = unsafe { &mut *self.context };
        let bound = bind_input_stream(self.runtime, context, true);
        let loaded = bound.and_then(|()| {
            self.runtime.read_parquet_projected(
                context,
                self.source,
                self.projection,
                Some(chunk_range(self.chunk)),
                true,
                false,
            )
        });
        let unbound = bind_input_stream(self.runtime, context, false);
        AheadLoad(unbound.and(loaded))
    }
}

fn chunk_range(chunk: crate::file_query::ScanChunk) -> CugeoGeometryCudfParquetRowRange {
    CugeoGeometryCudfParquetRowRange::span(chunk.first_row, chunk.row_count)
}

fn bind_input_stream(
    runtime: &NativeGroupedRequestRuntime,
    context: &NativeGroupedContext,
    bound: bool,
) -> Result<(), NativeGroupedRequestError> {
    let mut diagnostic = new_diagnostic();
    // SAFETY: the context is live and the diagnostic is initialized.
    let status = unsafe {
        (runtime.image.symbols.context_bind_input_stream)(
            context.raw,
            u32::from(bound),
            &mut diagnostic,
        )
    };
    check_status(
        "cugeo_geometry_cudf_context_bind_input_stream",
        status,
        &diagnostic,
    )
}

impl ReadAhead<'_, '_> {
    /// Waits for the worker and returns its load, or resumes its panic.
    fn join(&mut self) -> Result<ParquetProjectedRead, NativeGroupedRequestError> {
        let worker = self.worker.take().expect("a read ahead is joined once");
        let joined = worker.join();
        self.context = None;
        match joined {
            Ok(AheadLoad(loaded)) => loaded,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}

impl Drop for ReadAhead<'_, '_> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            // The read, or the error that replaced it, drops here.
            drop(worker.join());
            #[cfg(test)]
            READ_AHEAD_DISCARDED.with(|count| count.set(count.get() + 1));
        }
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static READ_AHEAD_STARTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(super) static READ_AHEAD_DISCARDED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(super) static READ_AHEAD_EXHAUSTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(super) static READ_AHEAD_SCANS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl<'a: 's, 's> ChunkFeeder<'a, 's, '_> {
    /// Native execution released every reference to earlier chunks before
    /// rewinding, so dropping ours frees the current chunk now.
    pub(super) fn rewind(&mut self) -> Result<(), NativeGroupedRequestError> {
        self.ahead = None;
        self.current = None;
        self.cursor.rewind();
        Ok(())
    }

    /// Starts reading the cursor's next chunk on a worker, when this feeder
    /// reads ahead and the stream has one.
    pub(super) fn read_next_ahead(&mut self) {
        let (Some(scope), Some(chunk)) = (self.read_ahead, self.cursor.peek()) else {
            return;
        };
        let mut context = self.context.borrow_mut();
        let job = AheadJob {
            runtime: self.runtime,
            context: &mut **context,
            source: self.source,
            projection: self.projection,
            chunk,
            exhausted: self.fault == Some(StreamFault::AheadExhausted),
        };
        #[cfg(test)]
        READ_AHEAD_STARTED.with(|count| count.set(count.get() + 1));
        self.ahead = Some(ReadAhead {
            chunk,
            worker: Some(scope.spawn(move || job.run())),
            context: Some(context),
        });
    }

    fn load(
        &mut self,
        chunk: crate::file_query::ScanChunk,
    ) -> Result<GroupedLoadedInput<NativeGroupedTable>, NativeGroupedRequestError> {
        if let Some(mut ahead) = self.ahead.take() {
            if ahead.chunk == chunk {
                match ahead.join() {
                    Ok(read) => {
                        return self.runtime.import_parquet_projected(
                            &mut self.context.borrow_mut(),
                            self.program,
                            self.source,
                            self.projection,
                            Some(chunk_range(chunk)),
                            read,
                        )
                    }
                    Err(error)
                        if error.exhausts_device_memory() || error.exhausts_host_memory() =>
                    {
                        // Memory the current chunk holds may stay short for
                        // the rest of the scan: read serially from here.
                        self.read_ahead = None;
                        #[cfg(test)]
                        READ_AHEAD_EXHAUSTED.with(|count| count.set(count.get() + 1));
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        self.runtime.load_parquet_projected(
            &mut self.context.borrow_mut(),
            self.program,
            self.source,
            self.projection,
            Some(chunk_range(chunk)),
            true,
        )
    }

    fn pull(
        &mut self,
    ) -> Result<Option<(*mut CugeoGeometryCudfTable, u64)>, NativeGroupedRequestError> {
        // Native execution released its references to the previous chunk
        // before pulling, so dropping ours frees it before the next read.
        let release_start = std::time::Instant::now();
        if self.current.take().is_some() && query_profile_enabled() {
            eprintln!(
                "{{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"chunk_release\",\"input\":\"{}\",\"elapsed_ms\":{:.3}}}",
                self.projection.relation().as_str(),
                query_profile_stage_ms(release_start),
            );
        }
        let Some(mut chunk) = self.cursor.peek() else {
            return Ok(None);
        };
        let mut reported_first_row = chunk.first_row;
        match self.fault.take() {
            Some(StreamFault::Gap) => reported_first_row += 1,
            Some(StreamFault::EarlyEnd) => return Ok(None),
            Some(StreamFault::ProducerError) => {
                return Err(NativeGroupedRequestError::contract(
                    "load streamed chunk",
                    "injected streamed producer failure",
                ))
            }
            Some(StreamFault::ProducerPanic) => panic!("injected streamed producer panic"),
            Some(StreamFault::EmptyChunk) => chunk.row_count = 0,
            Some(StreamFault::Exhausted) => {
                self.fault = Some(StreamFault::Exhausted);
                return Err(injected_exhaustion(
                    "cugeo_geometry_cudf_parquet_source_read_rows",
                ));
            }
            Some(StreamFault::AheadExhausted) => self.fault = Some(StreamFault::AheadExhausted),
            None => {}
        }
        let loaded = self.load(chunk)?;
        if loaded.relation() != self.projection.relation()
            || loaded.reads() != self.projection.reads()
            || loaded.row_domain() != self.projection.row_domain()
            || loaded.fields() != self.projection.fields()
            || loaded.row_count() != chunk.row_count
        {
            return Err(NativeGroupedRequestError::contract(
                "load streamed chunk",
                "chunk identity, fields or rows differ from the planned row range",
            ));
        }
        // Only a loaded chunk advances: a read that ran out of device memory
        // is pulled again once the consumer has freed some.
        if chunk.row_count != 0 {
            self.cursor.advance();
        }
        let table = loaded.into_table();
        // The consumer receives its own reference; ours is dropped on the
        // next pull or when the stream ends.
        // SAFETY: the table handle is live and owned by this image.
        unsafe { (self.runtime.image.symbols.table_retain)(table.raw) };
        let raw = table.raw;
        self.current = Some(table);
        self.read_next_ahead();
        Ok(Some((raw, reported_first_row)))
    }
}

/// `cugeo_geometry_cudf_table_chunk_next_fn` for [`ChunkFeeder`].
///
/// # Safety
/// `state` is the live `ChunkFeeder` installed by `execute_streamed`; the
/// output pointers are valid for writes.
pub(super) unsafe extern "C" fn next_streamed_chunk(
    state: *mut c_void,
    chunk: *mut *mut CugeoGeometryCudfTable,
    first_source_row: *mut u64,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    // SAFETY: guaranteed by the caller contract above.
    let feeder = unsafe { &mut *state.cast::<ChunkFeeder<'_, '_, '_>>() };
    // SAFETY: valid output pointers per the caller contract.
    unsafe {
        *chunk = ptr::null_mut();
        *first_source_row = 0;
    }
    let pull_start = std::time::Instant::now();
    let pulled = contain_panic(|| feeder.pull());
    QUERY_PROFILE_PRODUCER_MS.with(|total| total.set(total.get() + query_profile_ms(pull_start)));
    let failure = match pulled {
        Ok(Ok(Some((table, row)))) => {
            // SAFETY: valid output pointers per the caller contract.
            unsafe {
                *chunk = table;
                *first_source_row = row;
            }
            // A retried pull supersedes the allocation failure before it.
            feeder.error = None;
            return CUGEO_GEOMETRY_CUDF_SUCCESS;
        }
        Ok(Ok(None)) => {
            feeder.error = None;
            return CUGEO_GEOMETRY_CUDF_SUCCESS;
        }
        Ok(Err(error)) => Ok(error),
        Err(cause) => Err(cause),
    };
    // SAFETY: guaranteed by the caller contract above.
    unsafe { report_producer_failure(feeder, failure, diagnostic) }
}

/// `cugeo_geometry_cudf_table_chunk_rewind_fn` for [`ChunkFeeder`].
///
/// # Safety
/// `state` is the live `ChunkFeeder` installed by `execute_streamed`;
/// `diagnostic` is null or valid for writes.
pub(super) unsafe extern "C" fn rewind_streamed_chunks(
    state: *mut c_void,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    // SAFETY: guaranteed by the caller contract above.
    let feeder = unsafe { &mut *state.cast::<ChunkFeeder<'_, '_, '_>>() };
    let rewound = contain_panic(|| feeder.rewind());
    let failure = match rewound {
        Ok(Ok(())) => return CUGEO_GEOMETRY_CUDF_SUCCESS,
        Ok(Err(error)) => Ok(error),
        Err(cause) => Err(cause),
    };
    // SAFETY: guaranteed by the caller contract above.
    unsafe { report_producer_failure(feeder, failure, diagnostic) }
}

/// Records a failed producer callback on `feeder` and in `diagnostic`, and
/// returns its nonzero status.
///
/// # Safety
/// `diagnostic` is null or an initialized record valid for writes.
unsafe fn report_producer_failure(
    feeder: &mut ChunkFeeder<'_, '_, '_>,
    failure: Result<NativeGroupedRequestError, String>,
    diagnostic: *mut CugeoGeometryCudfDiagnostic,
) -> i32 {
    let (status, message) = match failure {
        Ok(error) => {
            let status = error.status.unwrap_or(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
            let message = error.to_string();
            feeder.error = Some(error);
            (
                if status == CUGEO_GEOMETRY_CUDF_SUCCESS {
                    CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
                } else {
                    status
                },
                message,
            )
        }
        Err(cause) => {
            feeder.panicked = true;
            (
                CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                format!("streamed chunk producer panicked: {cause}"),
            )
        }
    };
    if !diagnostic.is_null() {
        // SAFETY: the consumer passes an initialized diagnostic record.
        let record = unsafe { &mut *diagnostic };
        record.status = status;
        record.reason = crate::data::c_abi::CUGEO_GEOMETRY_CUDF_REASON_NONE;
        let bytes = message.as_bytes();
        let count = bytes.len().min(record.message.len() - 1);
        for (target, source) in record.message.iter_mut().zip(&bytes[..count]) {
            *target = *source as c_char;
        }
        record.message[count] = 0;
    }
    status
}

pub(super) struct NativeParquetSourceHandle {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfParquetSource,
}

impl Drop for NativeParquetSourceHandle {
    fn drop(&mut self) {
        // SAFETY: this is the sole Rust owner of the acquired source reference.
        unsafe { (self.image.symbols.parquet_source_release)(self.raw) };
    }
}

pub(super) struct NativeScannerTable {
    pub(super) image: Arc<LoadedImage>,
    pub(super) raw: *mut CugeoGeometryCudfTable,
}

impl Drop for NativeScannerTable {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: this is the sole Rust owner of the acquired table reference.
            unsafe { (self.image.symbols.table_release)(self.raw) };
        }
    }
}
