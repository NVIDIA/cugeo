// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchReadOperation {
    Positional,
    Vectored,
}

impl fmt::Display for BatchReadOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Positional => "positional TIFF read",
            Self::Vectored => "vectored TIFF read",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchMetric {
    SystemCalls,
    MissingBytes,
    PhysicalStorageRanges,
    CompletedRequests,
    RequestedBytes,
    OutputBytes,
    ConversionBytes,
    CacheHits,
    StoredBytes,
    DecodedBytes,
    UniqueBlocks,
    BlockReferences,
    DuplicateBlocks,
    Subbatches,
}

impl fmt::Display for BatchMetric {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::SystemCalls => "system-call",
            Self::MissingBytes => "missing-byte",
            Self::PhysicalStorageRanges => "physical-storage-range",
            Self::CompletedRequests => "completed-request",
            Self::RequestedBytes => "requested-byte",
            Self::OutputBytes => "output-byte",
            Self::ConversionBytes => "conversion-byte",
            Self::CacheHits => "cache-hit",
            Self::StoredBytes => "stored-byte",
            Self::DecodedBytes => "decoded-byte",
            Self::UniqueBlocks => "unique-block",
            Self::BlockReferences => "block-reference",
            Self::DuplicateBlocks => "duplicate-block",
            Self::Subbatches => "subbatch",
        })
    }
}

/// Allocation-free failure state used after read-many execution becomes
/// observable. It contains only typed discriminants, numeric diagnostics, and
/// static strings; formatting it into the receipt's inline message cannot
/// allocate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchRuntimeFailure {
    ReadRangeOverflow {
        offset: u64,
        length: u64,
    },
    ReadRangeExceedsFile {
        offset: u64,
        length: u64,
        file_length: u64,
    },
    ReadOffsetOverflow {
        offset: u64,
        advance: u64,
    },
    FileOffsetExceedsOffT {
        offset: u64,
    },
    IoVectorCountExceedsInt {
        count: usize,
    },
    UnexpectedEof {
        operation: BatchReadOperation,
        offset: u64,
    },
    Os {
        operation: BatchReadOperation,
        offset: u64,
        errno: Option<i32>,
        kind: std::io::ErrorKind,
    },
    ArenaRange {
        start: usize,
        end: usize,
        arena_length: usize,
    },
    CachedChunkShort {
        chunk_index: usize,
        required_end: usize,
        actual_length: usize,
    },
    PlannedChunkShort {
        chunk_index: usize,
        required_length: usize,
        actual_length: usize,
    },
    Codec {
        chunk_index: usize,
        compression: u16,
    },
    WorkerQueueUnavailable,
    WorkerResultQueueUnavailable,
    WorkerResultQueuePoisoned,
    WorkerQueueDisconnected {
        job_index: usize,
    },
    WorkerResultQueueDisconnected,
    WorkerPanicked {
        job_index: usize,
        worker_index: usize,
    },
    MetricOverflow(BatchMetric),
}

impl BatchRuntimeFailure {
    pub(crate) fn from_io_error(
        operation: BatchReadOperation,
        offset: u64,
        error: &std::io::Error,
    ) -> Self {
        Self::Os {
            operation,
            offset,
            errno: error.raw_os_error(),
            kind: error.kind(),
        }
    }
}

impl fmt::Display for BatchRuntimeFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ReadRangeOverflow { offset, length } => {
                write!(formatter, "batch TIFF read range {offset}+{length} overflows")
            }
            Self::ReadRangeExceedsFile {
                offset,
                length,
                file_length,
            } => write!(
                formatter,
                "batch TIFF read range {offset}..(+{length}) exceeds file length {file_length}"
            ),
            Self::ReadOffsetOverflow { offset, advance } => write!(
                formatter,
                "batch TIFF read offset {offset}+{advance} overflows"
            ),
            Self::FileOffsetExceedsOffT { offset } => {
                write!(formatter, "TIFF file offset {offset} exceeds off_t")
            }
            Self::IoVectorCountExceedsInt { count } => {
                write!(formatter, "TIFF iovec count {count} exceeds int")
            }
            Self::UnexpectedEof { operation, offset } => {
                write!(formatter, "unexpected EOF during {operation} at offset {offset}")
            }
            Self::Os {
                operation,
                offset,
                errno,
                kind,
            } => {
                write!(formatter, "{operation} at offset {offset}: ")?;
                if let Some(errno) = errno {
                    write!(
                        formatter,
                        "{} (errno {errno})",
                        std::io::Error::from_raw_os_error(errno)
                    )
                } else {
                    write!(formatter, "I/O error kind {kind:?}")
                }
            }
            Self::ArenaRange {
                start,
                end,
                arena_length,
            } => write!(
                formatter,
                "batch TIFF arena range {start}..{end} exceeds planned workspace length {arena_length}"
            ),
            Self::CachedChunkShort {
                chunk_index,
                required_end,
                actual_length,
            } => write!(
                formatter,
                "cached TIFF chunk {chunk_index} needs {required_end} bytes for its planned staging range but contains {actual_length}"
            ),
            Self::PlannedChunkShort {
                chunk_index,
                required_length,
                actual_length,
            } => write!(
                formatter,
                "TIFF chunk {chunk_index} needs {required_length} bytes for its planned decoded layout but materialized {actual_length}"
            ),
            Self::Codec {
                chunk_index,
                compression,
            } => write!(
                formatter,
                "portable TIFF codec failed for chunk {chunk_index} with compression {compression}"
            ),
            Self::WorkerQueueUnavailable => {
                formatter.write_str("parallel read-many worker queue is unavailable")
            }
            Self::WorkerResultQueueUnavailable => {
                formatter.write_str("parallel read-many worker result queue is unavailable")
            }
            Self::WorkerResultQueuePoisoned => {
                formatter.write_str("read-many worker result queue is poisoned")
            }
            Self::WorkerQueueDisconnected { job_index } => write!(
                formatter,
                "read-many native worker queue disconnected before job {job_index}"
            ),
            Self::WorkerResultQueueDisconnected => {
                formatter.write_str("read-many native worker result queue disconnected")
            }
            Self::WorkerPanicked {
                job_index,
                worker_index,
            } => write!(
                formatter,
                "read-many native worker {worker_index} panicked while reading job {job_index}"
            ),
            Self::MetricOverflow(metric) => {
                write!(formatter, "read-many {metric} metric overflow")
            }
        }
    }
}

include!("model.rs");

fn automatic_worker_ceiling(output_bytes: usize, available_parallelism: usize) -> usize {
    if output_bytes < AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES {
        1
    } else {
        available_parallelism.clamp(1, MAX_BATCH_WORKERS)
    }
}

fn resolved_worker_count(policy: ReadPolicy, output_bytes: usize) -> (usize, ReadWorkerSelection) {
    if policy.max_workers != 0 {
        return (policy.max_workers, ReadWorkerSelection::Explicit);
    }
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let selection = if output_bytes < AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES {
        ReadWorkerSelection::AutomaticSmallOutput
    } else {
        ReadWorkerSelection::AutomaticLargeOutput
    };
    (automatic_worker_ceiling(output_bytes, available), selection)
}

/// Pointer-free schema for one caller-owned native destination.
///
/// The exact minimum addressed extent is part of plan identity. Reusing a
/// plan may change the address and allocation size, but not its shape, scalar
/// type, strides, or minimum extent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadDestinationSpec {
    width: usize,
    height: usize,
    bands: usize,
    sample_type: NativeSampleType,
    row_stride_bytes: usize,
    pixel_stride_bytes: usize,
    band_stride_bytes: usize,
    required_extent_bytes: usize,
    layout: LayoutClass,
}

impl ReadDestinationSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: usize,
        height: usize,
        bands: usize,
        sample_type: NativeSampleType,
        row_stride_bytes: usize,
        pixel_stride_bytes: usize,
        band_stride_bytes: usize,
        minimum_extent_bytes: usize,
    ) -> Result<Self> {
        if width == 0 || height == 0 || bands == 0 {
            return Err(Error::InvalidArgument(
                "read-many destination width, height, and bands must be nonzero".into(),
            ));
        }
        let element = sample_type.size();
        if row_stride_bytes < element || pixel_stride_bytes < element || band_stride_bytes < element
        {
            return Err(Error::Buffer(
                "read-many destination strides must be positive and at least one sample".into(),
            ));
        }
        if row_stride_bytes % element != 0
            || pixel_stride_bytes % element != 0
            || band_stride_bytes % element != 0
        {
            return Err(Error::Buffer(
                "read-many destination strides must be sample-aligned".into(),
            ));
        }
        let required_extent_bytes = native_required_extent(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            sample_type,
        )?;
        if minimum_extent_bytes != required_extent_bytes {
            return Err(Error::Buffer(format!(
                "read-many minimum extent must be the exact addressed extent {required_extent_bytes}, not {minimum_extent_bytes}"
            )));
        }
        let layout = classify_layout(
            width,
            height,
            bands,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            element,
        )?;
        Ok(Self {
            width,
            height,
            bands,
            sample_type,
            row_stride_bytes,
            pixel_stride_bytes,
            band_stride_bytes,
            required_extent_bytes,
            layout,
        })
    }

    pub fn from_native(destination: &NativeRasterMut<'_>) -> Result<Self> {
        Self::new(
            destination.width(),
            destination.height(),
            destination.bands(),
            destination.sample_type(),
            destination.row_stride(),
            destination.pixel_stride(),
            destination.band_stride(),
            native_required_extent(
                destination.width(),
                destination.height(),
                destination.bands(),
                destination.row_stride(),
                destination.pixel_stride(),
                destination.band_stride(),
                destination.sample_type(),
            )?,
        )
    }

    pub const fn width(self) -> usize {
        self.width
    }

    pub const fn height(self) -> usize {
        self.height
    }

    pub const fn bands(self) -> usize {
        self.bands
    }

    pub const fn sample_type(self) -> NativeSampleType {
        self.sample_type
    }

    pub const fn row_stride_bytes(self) -> usize {
        self.row_stride_bytes
    }

    pub const fn pixel_stride_bytes(self) -> usize {
        self.pixel_stride_bytes
    }

    pub const fn band_stride_bytes(self) -> usize {
        self.band_stride_bytes
    }

    pub const fn minimum_extent_bytes(self) -> usize {
        self.required_extent_bytes
    }

    /// Compatibility spelling for the pointer-free minimum extent. Execution
    /// allocations may expose a larger forward extent.
    pub const fn extent_bytes(self) -> usize {
        self.required_extent_bytes
    }

    pub const fn required_extent_bytes(self) -> usize {
        self.required_extent_bytes
    }

    pub const fn layout(self) -> LayoutClass {
        self.layout
    }
}

/// Pointer-free identity and output schema for one request in a reusable plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadRequestSpec {
    request_id: u64,
    image_index: usize,
    window: Window,
    destination: ReadDestinationSpec,
}

impl ReadRequestSpec {
    pub const fn new(
        request_id: u64,
        image_index: usize,
        window: Window,
        destination: ReadDestinationSpec,
    ) -> Self {
        Self {
            request_id,
            image_index,
            window,
            destination,
        }
    }

    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    pub const fn image_index(&self) -> usize {
        self.image_index
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub const fn destination(&self) -> ReadDestinationSpec {
        self.destination
    }
}

/// One execution-time request borrowing caller-owned native output storage.
#[derive(Debug)]
pub struct ReadRequest<'a> {
    request_id: u64,
    image_index: usize,
    window: Window,
    destination: NativeRasterMut<'a>,
}

impl<'a> ReadRequest<'a> {
    pub const fn new(
        request_id: u64,
        image_index: usize,
        window: Window,
        destination: NativeRasterMut<'a>,
    ) -> Self {
        Self {
            request_id,
            image_index,
            window,
            destination,
        }
    }

    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    pub const fn image_index(&self) -> usize {
        self.image_index
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub const fn destination(&self) -> &NativeRasterMut<'a> {
        &self.destination
    }

    pub fn destination_mut(&mut self) -> &mut NativeRasterMut<'a> {
        &mut self.destination
    }

    pub fn destination_spec(&self) -> Result<ReadDestinationSpec> {
        ReadDestinationSpec::from_native(&self.destination)
    }
}

/// Per-request execution state. Values stay in caller order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadStatus {
    #[default]
    Pending,
    Completed,
    Cancelled,
    Failed,
}

/// Typed result for one request. Selected source byte counts describe this
/// request before cross-request deduplication; aggregate receipt counts are
/// deduplicated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadResult {
    request_id: u64,
    status: ReadStatus,
    backend: Backend,
    io_strategy: IoStrategy,
    selected_blocks: usize,
    requested_bytes: usize,
    stored_bytes: u64,
    decoded_bytes: usize,
    output_bytes: usize,
    conversion_bytes: usize,
}

impl Default for ReadResult {
    fn default() -> Self {
        Self {
            request_id: 0,
            status: ReadStatus::Pending,
            backend: Backend::Unavailable,
            io_strategy: IoStrategy::Unavailable,
            selected_blocks: 0,
            requested_bytes: 0,
            stored_bytes: 0,
            decoded_bytes: 0,
            output_bytes: 0,
            conversion_bytes: 0,
        }
    }
}

impl ReadResult {
    pub const fn request_id(&self) -> u64 {
        self.request_id
    }

    pub const fn status(&self) -> ReadStatus {
        self.status
    }

    pub const fn backend(&self) -> Backend {
        self.backend
    }

    /// Actual route for a completed request. Pending, cancelled, and failed
    /// requests retain the plan's qualified route because they did not
    /// complete an independently observable data path.
    pub const fn io_strategy(&self) -> IoStrategy {
        self.io_strategy
    }

    pub const fn selected_blocks(&self) -> usize {
        self.selected_blocks
    }

    pub const fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub const fn stored_bytes(&self) -> u64 {
        self.stored_bytes
    }

    pub const fn decoded_bytes(&self) -> usize {
        self.decoded_bytes
    }

    pub const fn output_bytes(&self) -> usize {
        self.output_bytes
    }

    pub const fn conversion_bytes(&self) -> usize {
        self.conversion_bytes
    }
}

/// Overall outcome when execution reached a normal cancellation boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadBatchCompletion {
    Complete,
    Cancelled,
    /// A runtime I/O failure after successful whole-array preflight. The
    /// receipt carries its diagnostic and exact completed/failed/pending
    /// statuses; validation and invariant failures before runnable work still
    /// return `Err` without a receipt.
    Failed,
}

/// Resource classes covered by read-many retained-capacity accounting.
///
/// Heap figures are deterministic requested element-storage bytes, not an
/// observation of allocator size classes or metadata. Worker stacks are the
/// sizes passed to the native thread builder; guard pages and other operating-
/// system thread resources are not byte-queryable through the Rust API.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadBatchMemoryResource {
    RustGlobalAllocator,
    SystemThreadStack,
}

/// Typed memory projection for one reusable native host batch plan.
///
/// The total is an enforced sum of deterministic requested capacities. It is
/// deliberately separate from measured allocator/RSS bytes, which this host
/// path cannot observe exactly and therefore reports as absent. The dataset's
/// separately owned encoded cache is reported here for visibility but is not
/// charged again to each plan's retained-byte budget; it may be shared by
/// multiple plans and may change after planning. Batch execution does not
/// insert cache misses, so such growth can only be caused by another dataset
/// operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadBatchMemoryInfo {
    payload_arena_required_bytes: usize,
    payload_arena_alignment_bytes: usize,
    peak_encoded_staging_bytes: usize,
    peak_endian_conversion_scratch_bytes: usize,
    codec_scratch_bytes: usize,
    schedule_bytes: usize,
    workspace_io_scratch_bytes: usize,
    worker_stack_bytes: usize,
    worker_queue_requested_bytes: usize,
    total_retained_host_requested_bytes: usize,
    retained_allocation_count: usize,
    worker_stack_count: usize,
    chunk_cache_capacity_bytes: usize,
    chunk_cache_resident_bytes: usize,
    chunk_cache_high_water_bytes: usize,
}

impl ReadBatchMemoryInfo {
    pub const fn payload_arena_required_bytes(self) -> usize {
        self.payload_arena_required_bytes
    }

    pub const fn payload_arena_alignment_bytes(self) -> usize {
        self.payload_arena_alignment_bytes
    }

    pub const fn peak_encoded_staging_bytes(self) -> usize {
        self.peak_encoded_staging_bytes
    }

    pub const fn peak_endian_conversion_scratch_bytes(self) -> usize {
        self.peak_endian_conversion_scratch_bytes
    }

    /// Peak reusable LZW/Deflate memory: decoded-chunk arena including the
    /// one-byte expansion guard plus every fixed owner-state allocation for
    /// the codec kinds retained by this plan. This is a named subset of the
    /// payload-arena and reusable-workspace totals, not an additional charge.
    pub const fn codec_scratch_bytes(self) -> usize {
        self.codec_scratch_bytes
    }

    pub const fn schedule_bytes(self) -> usize {
        self.schedule_bytes
    }

    pub const fn workspace_io_scratch_bytes(self) -> usize {
        self.workspace_io_scratch_bytes
    }

    pub const fn worker_stack_bytes(self) -> usize {
        self.worker_stack_bytes
    }

    pub const fn worker_queue_requested_bytes(self) -> usize {
        self.worker_queue_requested_bytes
    }

    pub const fn total_retained_host_requested_bytes(self) -> usize {
        self.total_retained_host_requested_bytes
    }

    /// Number of non-empty retained heap-storage requests represented by this
    /// projection. This is not a measured allocator-call count: channels and
    /// the global allocator may internally use a different number.
    pub const fn retained_allocation_count(self) -> usize {
        self.retained_allocation_count
    }

    pub const fn retained_heap_memory_resource(self) -> ReadBatchMemoryResource {
        ReadBatchMemoryResource::RustGlobalAllocator
    }

    pub const fn worker_stack_memory_resource(self) -> ReadBatchMemoryResource {
        ReadBatchMemoryResource::SystemThreadStack
    }

    pub const fn worker_stack_count(self) -> usize {
        self.worker_stack_count
    }

    /// Requested element-storage and stack sizes are deterministic and exact
    /// for the capacities cugeo-raster asks those resources to retain.
    pub const fn requested_byte_accounting_is_exact(self) -> bool {
        true
    }

    /// Exact allocator size-class, metadata, guard-page, and thread-runtime
    /// bytes are not exposed by the resources used by this host path.
    pub const fn allocator_bytes_are_exact(self) -> bool {
        false
    }

    /// This projection is computed from requested capacities, not sampled RSS
    /// or allocator instrumentation.
    pub const fn allocator_bytes_are_measured(self) -> bool {
        false
    }

    pub const fn chunk_cache_capacity_bytes(self) -> usize {
        self.chunk_cache_capacity_bytes
    }

    pub const fn chunk_cache_resident_bytes(self) -> usize {
        self.chunk_cache_resident_bytes
    }

    /// Projected cache high-water for batch execution. Batch cache hits retain
    /// existing entries but batch misses do not insert entries, so this equals
    /// resident bytes at planning time.
    pub const fn chunk_cache_high_water_bytes(self) -> usize {
        self.chunk_cache_high_water_bytes
    }

    pub const fn device_bytes(self) -> usize {
        0
    }

    pub const fn pinned_host_bytes(self) -> usize {
        0
    }

    pub const fn host_to_device_transfer_bytes(self) -> usize {
        0
    }

    pub const fn device_to_host_transfer_bytes(self) -> usize {
        0
    }
}

#[derive(Clone, PartialEq, Eq)]
struct FixedFailureMessage {
    bytes: [u8; FAILURE_MESSAGE_BYTES],
    len: usize,
}

impl FixedFailureMessage {
    fn from_failure(failure: BatchRuntimeFailure) -> Self {
        let mut message = Self {
            bytes: [0; FAILURE_MESSAGE_BYTES],
            len: 0,
        };
        let _ = write!(&mut message, "{failure}");
        message
    }

    fn as_str(&self) -> &str {
        // `fmt::Write` only copies complete UTF-8 scalar boundaries.
        unsafe { std::str::from_utf8_unchecked(&self.bytes[..self.len]) }
    }
}

impl Write for FixedFailureMessage {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let remaining = self.bytes.len() - self.len;
        let mut length = remaining.min(value.len());
        while !value.is_char_boundary(length) {
            length -= 1;
        }
        self.bytes[self.len..self.len + length].copy_from_slice(&value.as_bytes()[..length]);
        self.len += length;
        Ok(())
    }
}

impl fmt::Debug for FixedFailureMessage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("FixedFailureMessage")
            .field(&self.as_str())
            .finish()
    }
}

/// Aggregate actual execution metrics. Payload, block, conversion, and cache
/// counts are committed only for completed atomic sub-batches. System calls
/// additionally include attempts made by the failed current sub-batch so its
/// I/O diagnostic remains exact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadBatchReceipt {
    plan_id: u64,
    completion: ReadBatchCompletion,
    backend: Backend,
    io_strategy: IoStrategy,
    worker_count: usize,
    request_count: usize,
    completed_requests: usize,
    completed_prefix_count: usize,
    cancelled_requests: usize,
    failed_requests: usize,
    system_calls: u64,
    storage_read_time_ns: u64,
    decode_endian_predictor_time_ns: u64,
    scatter_conversion_time_ns: u64,
    unique_blocks: usize,
    duplicate_blocks: usize,
    requested_bytes: usize,
    stored_bytes: u64,
    decoded_bytes: usize,
    output_bytes: usize,
    conversion_bytes: usize,
    cache_hits: usize,
    subbatch_count: usize,
    peak_planned_live_bytes: usize,
    active_payload_high_water_bytes: usize,
    transient_host_high_water_bytes: usize,
    retained_plan_requested_bytes: usize,
    retained_allocation_count: usize,
    execution_allocation_count: usize,
    execution_allocation_bytes: usize,
    physical_storage_range_count: usize,
    codec_scratch_bytes: usize,
    failure_message: Option<FixedFailureMessage>,
}

impl ReadBatchReceipt {
    pub(crate) const fn retained_allocation_count(&self) -> usize {
        self.retained_allocation_count
    }
    pub const fn plan_id(&self) -> u64 {
        self.plan_id
    }

    pub const fn completion(&self) -> ReadBatchCompletion {
        self.completion
    }

    pub const fn backend(&self) -> Backend {
        self.backend
    }

    pub const fn io_strategy(&self) -> IoStrategy {
        self.io_strategy
    }

    /// Peak number of native workers assigned to an executed sub-batch. This
    /// is zero when cancellation prevents all work.
    pub const fn worker_count(&self) -> usize {
        self.worker_count
    }

    pub fn request_count(&self) -> usize {
        self.request_count
    }

    pub const fn completed_requests(&self) -> usize {
        self.completed_requests
    }

    pub const fn completed_prefix_count(&self) -> usize {
        self.completed_prefix_count
    }

    pub const fn cancelled_requests(&self) -> usize {
        self.cancelled_requests
    }

    pub const fn failed_requests(&self) -> usize {
        self.failed_requests
    }

    pub const fn system_calls(&self) -> u64 {
        self.system_calls
    }

    /// Caller-visible wall time spent probing cache and completing storage
    /// reads, aggregated across atomic sub-batches.
    pub const fn storage_read_time_ns(&self) -> u64 {
        self.storage_read_time_ns
    }

    /// Caller-visible wall time spent materializing native-endian spans.
    pub const fn decode_endian_predictor_time_ns(&self) -> u64 {
        self.decode_endian_predictor_time_ns
    }

    /// Caller-visible wall time spent scattering/converting into outputs.
    pub const fn scatter_conversion_time_ns(&self) -> u64 {
        self.scatter_conversion_time_ns
    }

    pub fn unique_blocks(&self) -> usize {
        self.unique_blocks
    }

    pub const fn duplicate_blocks(&self) -> usize {
        self.duplicate_blocks
    }

    pub const fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub const fn stored_bytes(&self) -> u64 {
        self.stored_bytes
    }

    /// Deduplicated stored source bytes divided by requested logical output
    /// bytes. `None` means no request completed and therefore no denominator
    /// exists for this receipt.
    pub fn read_amplification(&self) -> Option<f64> {
        if self.requested_bytes == 0 {
            None
        } else {
            Some(self.stored_bytes as f64 / self.requested_bytes as f64)
        }
    }

    pub const fn decoded_bytes(&self) -> usize {
        self.decoded_bytes
    }

    pub const fn output_bytes(&self) -> usize {
        self.output_bytes
    }

    pub const fn conversion_bytes(&self) -> usize {
        self.conversion_bytes
    }

    pub const fn cache_hits(&self) -> usize {
        self.cache_hits
    }

    pub fn subbatch_count(&self) -> usize {
        self.subbatch_count
    }

    pub const fn peak_planned_live_bytes(&self) -> usize {
        self.peak_planned_live_bytes
    }

    /// Peak retained payload arena range activated by sub-batches that
    /// actually started. A pre-cancelled execution reports zero.
    pub const fn active_payload_high_water_bytes(&self) -> usize {
        self.active_payload_high_water_bytes
    }

    /// Peak execution-created transient host allocation. Successful host
    /// execution uses only plan-retained workspace and therefore reports zero.
    pub const fn transient_host_high_water_bytes(&self) -> usize {
        self.transient_host_high_water_bytes
    }

    pub const fn retained_plan_requested_bytes(&self) -> usize {
        self.retained_plan_requested_bytes
    }

    /// Execution-created heap allocations. Planning owns every reusable
    /// buffer and runtime diagnostics use inline fixed-capacity storage, so
    /// successful, cancelled, and failed executions all report zero.
    pub const fn execution_allocation_count(&self) -> usize {
        self.execution_allocation_count
    }

    pub const fn execution_allocation_bytes(&self) -> usize {
        self.execution_allocation_bytes
    }

    /// Coalesced physical file ranges submitted to positional I/O, including
    /// the attempted range containing a terminal storage failure.
    pub const fn physical_storage_range_count(&self) -> usize {
        self.physical_storage_range_count
    }

    pub const fn device_bytes(&self) -> usize {
        0
    }

    pub const fn pinned_host_bytes(&self) -> usize {
        0
    }

    pub const fn host_to_device_transfer_bytes(&self) -> usize {
        0
    }

    pub const fn device_to_host_transfer_bytes(&self) -> usize {
        0
    }

    pub const fn codec_scratch_bytes(&self) -> usize {
        self.codec_scratch_bytes
    }

    /// Runtime failure captured after preflight. A failed atomic sub-batch is
    /// not scattered; its requests are `Failed`, later requests stay
    /// `Pending`, and earlier completed sub-batches remain observable.
    pub fn failure_message(&self) -> Option<&str> {
        self.failure_message
            .as_ref()
            .map(FixedFailureMessage::as_str)
    }
}

/// Thread-safe cancellation flag. Execution observes it only before the first
/// sub-batch and between subsequent atomic sub-batches.
#[derive(Clone, Debug, Default)]
pub struct ReadCancellation {
    cancelled: Arc<AtomicBool>,
}

impl ReadCancellation {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}
