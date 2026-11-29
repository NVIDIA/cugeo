// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reusable persistent-worker host layout conversion.

use super::{
    checked_logical_bytes, choose_path, copy_blocked_band, copy_layout_host, BlockedBandCopy,
    LayoutCopyPath, LayoutCopyReceipt, TRANSPOSE_BLOCK_PIXELS,
};
use crate::memory::{required_extent_bytes, Layout, RasterView, RasterViewMut, Residency};
use crate::{DataType, Error, Result};
use std::mem::{align_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, TryLockError};
use std::thread::JoinHandle;
use std::time::Instant;

const DEFAULT_MAX_WORKERS: usize = 4;
const MAX_WORKERS: usize = 8;
const DEFAULT_PARALLEL_THRESHOLD_BYTES: usize = 4 * 1024 * 1024;
const DEFAULT_MEMORY_BUDGET_BYTES: usize = 64 * 1024 * 1024;
const WORKER_STACK_BYTES: usize = 128 * 1024;

/// Selection policy for a reusable host layout-copy plan.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreparedLayoutCopyPolicy {
    /// Use persistent workers only for recognized BIP/BSQ conversions at or
    /// above the configured threshold. Every other supported route is serial
    /// and remains visible in the receipt.
    #[default]
    Auto = 1,
    /// Always use the existing single-threaded operation.
    Serial = 2,
    /// Require persistent worker execution. Preparation rejects a direct or
    /// general-strided route and rejects an environment resolving to one worker.
    RequireThreaded = 3,
}

/// Actual route selected by a prepared host layout-copy execution.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedLayoutCopyRoute {
    Serial = 1,
    PersistentWorkers = 2,
}

impl PreparedLayoutCopyRoute {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Serial => "host-prepared-serial",
            Self::PersistentWorkers => "host-prepared-persistent-workers",
        }
    }
}

/// Immutable worker, threshold, and retained-memory policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedLayoutCopyOptions {
    policy: PreparedLayoutCopyPolicy,
    max_workers: usize,
    parallel_threshold_bytes: usize,
    memory_budget_bytes: usize,
}

impl PreparedLayoutCopyOptions {
    pub fn new(
        policy: PreparedLayoutCopyPolicy,
        max_workers: usize,
        parallel_threshold_bytes: usize,
        memory_budget_bytes: usize,
    ) -> Result<Self> {
        if max_workers > MAX_WORKERS {
            return Err(Error::InvalidArgument(format!(
                "prepared layout-copy max_workers must be zero or at most {MAX_WORKERS}"
            )));
        }
        if memory_budget_bytes == 0 {
            return Err(Error::InvalidArgument(
                "prepared layout-copy memory budget must be nonzero".into(),
            ));
        }
        Ok(Self {
            policy,
            max_workers,
            parallel_threshold_bytes,
            memory_budget_bytes,
        })
    }

    pub const fn policy(self) -> PreparedLayoutCopyPolicy {
        self.policy
    }

    /// Zero selects the measured conservative default of four, further capped
    /// by available host parallelism and image height.
    pub const fn max_workers(self) -> usize {
        self.max_workers
    }

    pub const fn parallel_threshold_bytes(self) -> usize {
        self.parallel_threshold_bytes
    }

    pub const fn memory_budget_bytes(self) -> usize {
        self.memory_budget_bytes
    }
}

impl Default for PreparedLayoutCopyOptions {
    fn default() -> Self {
        Self {
            policy: PreparedLayoutCopyPolicy::Auto,
            max_workers: 0,
            parallel_threshold_bytes: DEFAULT_PARALLEL_THRESHOLD_BYTES,
            memory_budget_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
        }
    }
}

/// Deterministic requested-capacity accounting for one prepared owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedLayoutCopyMemoryInfo {
    route: PreparedLayoutCopyRoute,
    worker_count: usize,
    worker_thread_count: usize,
    owner_control_requested_bytes: usize,
    worker_stack_count: usize,
    worker_stack_bytes: usize,
    worker_handle_requested_bytes: usize,
    shared_control_requested_bytes: usize,
    queue_requested_bytes: usize,
    retained_heap_allocation_count: usize,
    retained_heap_requested_bytes: usize,
    total_retained_host_requested_bytes: usize,
    required_alignment: usize,
}

impl PreparedLayoutCopyMemoryInfo {
    pub const fn route(self) -> PreparedLayoutCopyRoute {
        self.route
    }

    /// Total participating threads, including the synchronous caller.
    pub const fn worker_count(self) -> usize {
        self.worker_count
    }

    pub const fn worker_thread_count(self) -> usize {
        self.worker_thread_count
    }

    /// Inline owner/control storage. Rust callers provide this storage when
    /// they retain the plan; the C ABI allocates exactly this many bytes for
    /// its opaque owner.
    pub const fn owner_control_requested_bytes(self) -> usize {
        self.owner_control_requested_bytes
    }

    pub const fn worker_stack_count(self) -> usize {
        self.worker_stack_count
    }

    pub const fn worker_stack_bytes(self) -> usize {
        self.worker_stack_bytes
    }

    pub const fn worker_handle_requested_bytes(self) -> usize {
        self.worker_handle_requested_bytes
    }

    pub const fn shared_control_requested_bytes(self) -> usize {
        self.shared_control_requested_bytes
    }

    /// The generation-based controller embeds one work slot in shared control.
    /// It has no separately allocated queue.
    pub const fn queue_requested_bytes(self) -> usize {
        self.queue_requested_bytes
    }

    pub const fn retained_heap_allocation_count(self) -> usize {
        self.retained_heap_allocation_count
    }

    pub const fn retained_heap_requested_bytes(self) -> usize {
        self.retained_heap_requested_bytes
    }

    pub const fn total_retained_host_requested_bytes(self) -> usize {
        self.total_retained_host_requested_bytes
    }

    pub const fn minimum_memory_budget_bytes(self) -> usize {
        self.total_retained_host_requested_bytes
    }

    pub const fn required_alignment(self) -> usize {
        self.required_alignment
    }

    /// Requested Vec capacities are exact. Allocator size classes, allocator
    /// metadata, thread control blocks, guard pages, and committed stack pages
    /// are not exposed by the portable Rust APIs and are not claimed measured.
    pub const fn requested_byte_accounting_is_exact(self) -> bool {
        true
    }

    pub const fn allocator_bytes_are_measured(self) -> bool {
        false
    }

    pub const fn memory_resource(self) -> &'static str {
        "caller-owner-plus-rust-global-requested-capacity-plus-os-thread-stack-request"
    }
}

/// Observable result of one synchronous prepared execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparedLayoutCopyReceipt {
    copy: LayoutCopyReceipt,
    route: PreparedLayoutCopyRoute,
    worker_count: usize,
    retained_host_requested_bytes: usize,
    retained_host_high_water_bytes: usize,
    execution_allocation_count: usize,
    execution_allocated_bytes: usize,
}

impl PreparedLayoutCopyReceipt {
    pub const fn copy(self) -> LayoutCopyReceipt {
        self.copy
    }

    pub const fn route(self) -> PreparedLayoutCopyRoute {
        self.route
    }

    pub const fn worker_count(self) -> usize {
        self.worker_count
    }

    pub const fn retained_host_requested_bytes(self) -> usize {
        self.retained_host_requested_bytes
    }

    pub const fn retained_host_high_water_bytes(self) -> usize {
        self.retained_host_high_water_bytes
    }

    pub const fn execution_allocation_count(self) -> usize {
        self.execution_allocation_count
    }

    pub const fn execution_allocated_bytes(self) -> usize {
        self.execution_allocated_bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LayoutSignature {
    width: usize,
    height: usize,
    bands: usize,
    dtype: DataType,
    source_row_stride_bytes: usize,
    source_pixel_stride_bytes: usize,
    source_band_stride_bytes: usize,
    destination_row_stride_bytes: usize,
    destination_pixel_stride_bytes: usize,
    destination_band_stride_bytes: usize,
    source_layout: Layout,
    destination_layout: Layout,
    source_residency: Residency,
    destination_residency: Residency,
    source_required_extent_bytes: usize,
    destination_required_extent_bytes: usize,
    path: LayoutCopyPath,
    logical_bytes: usize,
}

impl LayoutSignature {
    fn new(source: &RasterView<'_>, destination: &RasterViewMut<'_>) -> Result<Self> {
        validate_common(source, destination)?;
        let source_required_extent_bytes = required_extent_bytes(
            source.width(),
            source.height(),
            source.bands(),
            source.row_stride_bytes(),
            source.pixel_stride_bytes(),
            source.band_stride_bytes(),
            source.dtype(),
        )?;
        let destination_required_extent_bytes = required_extent_bytes(
            destination.width(),
            destination.height(),
            destination.bands(),
            destination.row_stride_bytes(),
            destination.pixel_stride_bytes(),
            destination.band_stride_bytes(),
            destination.dtype(),
        )?;
        Ok(Self {
            width: source.width(),
            height: source.height(),
            bands: source.bands(),
            dtype: source.dtype(),
            source_row_stride_bytes: source.row_stride_bytes(),
            source_pixel_stride_bytes: source.pixel_stride_bytes(),
            source_band_stride_bytes: source.band_stride_bytes(),
            destination_row_stride_bytes: destination.row_stride_bytes(),
            destination_pixel_stride_bytes: destination.pixel_stride_bytes(),
            destination_band_stride_bytes: destination.band_stride_bytes(),
            source_layout: source.layout(),
            destination_layout: destination.layout(),
            source_residency: source.residency(),
            destination_residency: destination.residency(),
            source_required_extent_bytes,
            destination_required_extent_bytes,
            path: choose_path(source, destination),
            logical_bytes: checked_logical_bytes(source)?,
        })
    }

    fn validate_execution(
        self,
        source: &RasterView<'_>,
        destination: &RasterViewMut<'_>,
    ) -> Result<()> {
        validate_common(source, destination)?;
        let actual = Self::new(source, destination)?;
        if actual != self {
            return Err(Error::InvalidArgument(
                "prepared layout-copy execution differs from its shape, dtype, strides, residency, or route snapshot"
                    .into(),
            ));
        }
        if source.extent_bytes() < self.source_required_extent_bytes
            || destination.extent_bytes() < self.destination_required_extent_bytes
        {
            return Err(Error::Buffer(
                "prepared layout-copy execution has insufficient raster extent".into(),
            ));
        }
        Ok(())
    }

    const fn supports_threaded(self) -> bool {
        matches!(
            self.path,
            LayoutCopyPath::BipToBsq3
                | LayoutCopyPath::BipToBsq4
                | LayoutCopyPath::BipToBsq8
                | LayoutCopyPath::BipToBsqGeneric
                | LayoutCopyPath::BsqToBip3
                | LayoutCopyPath::BsqToBip4
                | LayoutCopyPath::BsqToBip8
                | LayoutCopyPath::BsqToBipGeneric
        )
    }
}

fn validate_common(source: &RasterView<'_>, destination: &RasterViewMut<'_>) -> Result<()> {
    if !source.residency().is_host_accessible() || !destination.residency().is_host_accessible() {
        return Err(Error::Unsupported(
            "prepared host layout copy requires host or pinned-host residency".into(),
        ));
    }
    if source.shape() != destination.shape() {
        return Err(Error::InvalidArgument(format!(
            "prepared layout-copy shape mismatch: source {:?}, destination {:?}",
            source.shape(),
            destination.shape()
        )));
    }
    if source.dtype() != destination.dtype() {
        return Err(Error::InvalidArgument(format!(
            "prepared layout-copy dtype mismatch: source {:?}, destination {:?}",
            source.dtype(),
            destination.dtype()
        )));
    }
    Ok(())
}

fn resolved_worker_count(options: PreparedLayoutCopyOptions, height: usize) -> usize {
    let requested = if options.max_workers == 0 {
        DEFAULT_MAX_WORKERS
    } else {
        options.max_workers
    };
    requested
        .min(
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
        )
        .min(height)
        .max(1)
}

fn selected_route(
    signature: LayoutSignature,
    options: PreparedLayoutCopyOptions,
) -> Result<(PreparedLayoutCopyRoute, usize)> {
    let resolved = resolved_worker_count(options, signature.height);
    match options.policy {
        PreparedLayoutCopyPolicy::Serial => Ok((PreparedLayoutCopyRoute::Serial, 1)),
        PreparedLayoutCopyPolicy::RequireThreaded => {
            if !signature.supports_threaded() {
                return Err(Error::Unsupported(
                    "explicit threaded layout copy requires a recognized BIP-to-BSQ or BSQ-to-BIP conversion"
                        .into(),
                ));
            }
            if resolved <= 1 {
                return Err(Error::Unsupported(
                    "explicit threaded layout copy resolved to fewer than two workers".into(),
                ));
            }
            Ok((PreparedLayoutCopyRoute::PersistentWorkers, resolved))
        }
        PreparedLayoutCopyPolicy::Auto => {
            if signature.supports_threaded()
                && signature.logical_bytes >= options.parallel_threshold_bytes
                && resolved >= DEFAULT_MAX_WORKERS
            {
                Ok((PreparedLayoutCopyRoute::PersistentWorkers, resolved))
            } else {
                Ok((PreparedLayoutCopyRoute::Serial, 1))
            }
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TestPrepareFailureStage {
    SharedControl,
    WorkerHandles,
    WorkerSpawn,
}

#[cfg(test)]
thread_local! {
    static TEST_PREPARE_FAILURE: std::cell::Cell<Option<(TestPrepareFailureStage, usize)>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn inject_prepare_failure(stage: TestPrepareFailureStage) -> Result<()> {
    let fail = TEST_PREPARE_FAILURE.with(|state| match state.get() {
        Some((configured, remaining)) if configured == stage && remaining == 0 => true,
        Some((configured, remaining)) if configured == stage => {
            state.set(Some((configured, remaining - 1)));
            false
        }
        _ => false,
    });
    if fail {
        Err(Error::ResourceLimit(format!(
            "test-injected prepared layout-copy failure at {stage:?}"
        )))
    } else {
        Ok(())
    }
}

fn memory_info(
    route: PreparedLayoutCopyRoute,
    worker_count: usize,
) -> Result<PreparedLayoutCopyMemoryInfo> {
    let worker_thread_count = if route == PreparedLayoutCopyRoute::PersistentWorkers {
        worker_count.saturating_sub(1)
    } else {
        0
    };
    let worker_handle_requested_bytes = worker_thread_count
        .checked_mul(size_of::<JoinHandle<()>>())
        .ok_or_else(|| Error::ResourceLimit("prepared worker handle bytes overflow".into()))?;
    let shared_control_requested_bytes = if worker_thread_count == 0 {
        0
    } else {
        size_of::<WorkerShared>()
    };
    let retained_heap_requested_bytes = worker_handle_requested_bytes
        .checked_add(shared_control_requested_bytes)
        .ok_or_else(|| Error::ResourceLimit("prepared retained heap bytes overflow".into()))?;
    let worker_stack_bytes = worker_thread_count
        .checked_mul(WORKER_STACK_BYTES)
        .ok_or_else(|| Error::ResourceLimit("prepared worker stack bytes overflow".into()))?;
    let owner_control_requested_bytes = size_of::<PreparedLayoutCopyHost>();
    let total_retained_host_requested_bytes = owner_control_requested_bytes
        .checked_add(retained_heap_requested_bytes)
        .ok_or_else(|| Error::ResourceLimit("prepared retained host bytes overflow".into()))?
        .checked_add(worker_stack_bytes)
        .ok_or_else(|| Error::ResourceLimit("prepared retained host bytes overflow".into()))?;
    Ok(PreparedLayoutCopyMemoryInfo {
        route,
        worker_count,
        worker_thread_count,
        owner_control_requested_bytes,
        worker_stack_count: worker_thread_count,
        worker_stack_bytes,
        worker_handle_requested_bytes,
        shared_control_requested_bytes,
        queue_requested_bytes: 0,
        retained_heap_allocation_count: usize::from(worker_thread_count > 0) * 2,
        retained_heap_requested_bytes,
        total_retained_host_requested_bytes,
        required_alignment: align_of::<PreparedLayoutCopyHost>()
            .max(align_of::<WorkerShared>())
            .max(align_of::<JoinHandle<()>>()),
    })
}

#[derive(Clone, Copy)]
struct WorkerWork {
    source_pointer: usize,
    destination_pointer: usize,
    width: usize,
    height: usize,
    bands: usize,
    source_row_stride_bytes: usize,
    source_pixel_stride_bytes: usize,
    source_band_stride_bytes: usize,
    destination_row_stride_bytes: usize,
    destination_pixel_stride_bytes: usize,
    destination_band_stride_bytes: usize,
    dtype: DataType,
    worker_count: usize,
}

impl WorkerWork {
    fn from_views(
        source: &RasterView<'_>,
        destination: &mut RasterViewMut<'_>,
        worker_count: usize,
    ) -> Self {
        Self {
            source_pointer: source.as_ptr() as usize,
            destination_pointer: destination.as_mut_ptr() as usize,
            width: source.width(),
            height: source.height(),
            bands: source.bands(),
            source_row_stride_bytes: source.row_stride_bytes(),
            source_pixel_stride_bytes: source.pixel_stride_bytes(),
            source_band_stride_bytes: source.band_stride_bytes(),
            destination_row_stride_bytes: destination.row_stride_bytes(),
            destination_pixel_stride_bytes: destination.pixel_stride_bytes(),
            destination_band_stride_bytes: destination.band_stride_bytes(),
            dtype: source.dtype(),
            worker_count,
        }
    }

    fn row_range(self, worker_index: usize) -> (usize, usize) {
        let rows_per_worker = self.height / self.worker_count;
        let remainder = self.height % self.worker_count;
        let start = rows_per_worker * worker_index + remainder.min(worker_index);
        let length = rows_per_worker + usize::from(worker_index < remainder);
        (start, start + length)
    }

    unsafe fn execute(self, worker_index: usize) {
        match self.dtype {
            DataType::U8 => unsafe { self.execute_typed::<u8>(worker_index) },
            DataType::U16 => unsafe { self.execute_typed::<u16>(worker_index) },
            DataType::F32 => unsafe { self.execute_typed::<f32>(worker_index) },
        }
    }

    unsafe fn execute_typed<T: Copy>(self, worker_index: usize) {
        let (row_start, row_end) = self.row_range(worker_index);
        let source_pointer = self.source_pointer as *const u8;
        let destination_pointer = self.destination_pointer as *mut u8;
        for row in row_start..row_end {
            let source_row = row * self.source_row_stride_bytes;
            let destination_row = row * self.destination_row_stride_bytes;
            for column_start in (0..self.width).step_by(TRANSPOSE_BLOCK_PIXELS) {
                let column_end = column_start
                    .saturating_add(TRANSPOSE_BLOCK_PIXELS)
                    .min(self.width);
                macro_rules! copy_band {
                    ($band:expr) => {
                        unsafe {
                            copy_blocked_band::<T>(
                                BlockedBandCopy {
                                    source_pointer,
                                    destination_pointer,
                                    source_row,
                                    destination_row,
                                    source_pixel_stride: self.source_pixel_stride_bytes,
                                    destination_pixel_stride: self.destination_pixel_stride_bytes,
                                    source_band_offset: $band * self.source_band_stride_bytes,
                                    destination_band_offset: $band
                                        * self.destination_band_stride_bytes,
                                },
                                column_start,
                                column_end,
                            );
                        }
                    };
                }
                match self.bands {
                    3 => {
                        copy_band!(0);
                        copy_band!(1);
                        copy_band!(2);
                    }
                    4 => {
                        copy_band!(0);
                        copy_band!(1);
                        copy_band!(2);
                        copy_band!(3);
                    }
                    8 => {
                        copy_band!(0);
                        copy_band!(1);
                        copy_band!(2);
                        copy_band!(3);
                        copy_band!(4);
                        copy_band!(5);
                        copy_band!(6);
                        copy_band!(7);
                    }
                    _ => {
                        for band in 0..self.bands {
                            copy_band!(band);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WorkerState {
    generation: u64,
    work: Option<WorkerWork>,
    completed: usize,
    started: usize,
    shutdown: bool,
}

struct WorkerShared {
    state: Mutex<WorkerState>,
    start: Condvar,
    complete: Condvar,
}

impl WorkerShared {
    fn new() -> Self {
        Self {
            state: Mutex::new(WorkerState {
                generation: 0,
                work: None,
                completed: 0,
                started: 0,
                shutdown: false,
            }),
            start: Condvar::new(),
            complete: Condvar::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct SendWorkerShared(*const WorkerShared);

// SAFETY: the pool owns the pointed-to value in a stable one-element Vec and
// joins all threads before that Vec is released. All shared mutation uses the
// embedded mutex; caller raster pointers are published only as integer-valued
// work metadata for one synchronous generation and are drained before return.
unsafe impl Send for SendWorkerShared {}

impl SendWorkerShared {
    unsafe fn run(self, worker_index: usize) {
        let shared = unsafe { &*self.0 };
        worker_loop(shared, worker_index);
    }
}

struct WorkerPool {
    threads: Vec<JoinHandle<()>>,
    // Field order is deliberate. Drop joins threads before clearing this
    // stable allocation, and ordinary teardown then drops threads first.
    shared: Vec<WorkerShared>,
}

impl WorkerPool {
    fn new(worker_count: usize) -> Result<Self> {
        debug_assert!(worker_count > 1);
        let thread_count = worker_count - 1;
        #[cfg(test)]
        inject_prepare_failure(TestPrepareFailureStage::SharedControl)?;
        let mut shared = Vec::new();
        shared.try_reserve_exact(1).map_err(|_| {
            Error::ResourceLimit("prepared shared control allocation failed".into())
        })?;
        shared.push(WorkerShared::new());
        #[cfg(test)]
        inject_prepare_failure(TestPrepareFailureStage::WorkerHandles)?;
        let mut threads = Vec::new();
        threads
            .try_reserve_exact(thread_count)
            .map_err(|_| Error::ResourceLimit("prepared worker handle allocation failed".into()))?;
        let mut pool = Self { threads, shared };
        for worker_index in 1..worker_count {
            #[cfg(test)]
            inject_prepare_failure(TestPrepareFailureStage::WorkerSpawn)?;
            let shared = SendWorkerShared(&pool.shared[0]);
            let thread = std::thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .spawn(move || unsafe { shared.run(worker_index) })
                .map_err(|error| {
                    Error::Io(format!(
                        "create prepared layout-copy worker {worker_index}: {error}"
                    ))
                })?;
            pool.threads.push(thread);
        }
        let shared = &pool.shared[0];
        let mut state = lock_recover(&shared.state);
        while state.started < thread_count {
            state = wait_recover(&shared.complete, state);
        }
        drop(state);
        Ok(pool)
    }

    fn execute(&self, work: WorkerWork) {
        let shared = &self.shared[0];
        {
            let mut state = lock_recover(&shared.state);
            state.completed = 0;
            state.work = Some(work);
            state.generation = state
                .generation
                .checked_add(1)
                .unwrap_or_else(|| std::process::abort());
            shared.start.notify_all();
        }
        if catch_unwind(AssertUnwindSafe(|| unsafe { work.execute(0) })).is_err() {
            // A panic after workers can mutate caller memory cannot be exposed
            // as a recoverable partial result.
            std::process::abort();
        }
        let mut state = lock_recover(&shared.state);
        while state.completed < self.threads.len() {
            state = wait_recover(&shared.complete, state);
        }
        // Do not retain even integer-valued caller addresses beyond the
        // synchronous generation that borrowed their views.
        state.work = None;
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.first() {
            let mut state = lock_recover(&shared.state);
            state.shutdown = true;
            state.generation = state
                .generation
                .checked_add(1)
                .unwrap_or_else(|| std::process::abort());
            shared.start.notify_all();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn worker_loop(shared: &WorkerShared, worker_index: usize) {
    let mut observed_generation = 0u64;
    {
        let mut state = lock_recover(&shared.state);
        state.started = state
            .started
            .checked_add(1)
            .unwrap_or_else(|| std::process::abort());
        shared.complete.notify_one();
    }
    loop {
        let work = {
            let mut state = lock_recover(&shared.state);
            while state.generation == observed_generation && !state.shutdown {
                state = wait_recover(&shared.start, state);
            }
            if state.shutdown {
                return;
            }
            observed_generation = state.generation;
            state.work.unwrap_or_else(|| std::process::abort())
        };
        if catch_unwind(AssertUnwindSafe(|| unsafe { work.execute(worker_index) })).is_err() {
            // Returning a typed error after a worker panic could expose a
            // partially converted destination as reusable success state.
            std::process::abort();
        }
        let mut state = lock_recover(&shared.state);
        if state.generation != observed_generation {
            std::process::abort();
        }
        state.completed = state
            .completed
            .checked_add(1)
            .unwrap_or_else(|| std::process::abort());
        shared.complete.notify_one();
    }
}

fn lock_recover<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn wait_recover<'a, T>(
    condition: &Condvar,
    guard: std::sync::MutexGuard<'a, T>,
) -> std::sync::MutexGuard<'a, T> {
    condition
        .wait(guard)
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Persistent, reusable host layout conversion prepared for one exact view
/// schema. Raster addresses and available extents may change per execution;
/// shape, dtype, strides, layout detail, and residency may not.
pub struct PreparedLayoutCopyHost {
    signature: LayoutSignature,
    options: PreparedLayoutCopyOptions,
    memory: PreparedLayoutCopyMemoryInfo,
    execution: Mutex<()>,
    pool: Option<WorkerPool>,
}

impl std::fmt::Debug for PreparedLayoutCopyHost {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedLayoutCopyHost")
            .field("signature", &self.signature)
            .field("options", &self.options)
            .field("memory", &self.memory)
            .finish_non_exhaustive()
    }
}

impl PreparedLayoutCopyHost {
    pub fn memory_info_for(
        source: &RasterView<'_>,
        destination: &RasterViewMut<'_>,
        options: PreparedLayoutCopyOptions,
    ) -> Result<PreparedLayoutCopyMemoryInfo> {
        let signature = LayoutSignature::new(source, destination)?;
        let (route, worker_count) = selected_route(signature, options)?;
        memory_info(route, worker_count)
    }

    pub fn new(
        source: &RasterView<'_>,
        destination: &RasterViewMut<'_>,
        options: PreparedLayoutCopyOptions,
    ) -> Result<Self> {
        let signature = LayoutSignature::new(source, destination)?;
        let (route, worker_count) = selected_route(signature, options)?;
        let memory = memory_info(route, worker_count)?;
        if options.memory_budget_bytes < memory.minimum_memory_budget_bytes() {
            return Err(Error::ResourceLimit(format!(
                "prepared layout-copy needs {} retained requested bytes but memory budget is {}",
                memory.minimum_memory_budget_bytes(),
                options.memory_budget_bytes
            )));
        }
        let pool = if route == PreparedLayoutCopyRoute::PersistentWorkers {
            Some(WorkerPool::new(worker_count)?)
        } else {
            None
        };
        Ok(Self {
            signature,
            options,
            memory,
            execution: Mutex::new(()),
            pool,
        })
    }

    pub const fn options(&self) -> PreparedLayoutCopyOptions {
        self.options
    }

    pub const fn memory_info(&self) -> PreparedLayoutCopyMemoryInfo {
        self.memory
    }

    #[cfg(test)]
    pub(crate) fn lock_execution_for_test(&self) -> std::sync::MutexGuard<'_, ()> {
        self.execution
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn execute(
        &self,
        source: RasterView<'_>,
        mut destination: RasterViewMut<'_>,
    ) -> Result<PreparedLayoutCopyReceipt> {
        let _execution = match self.execution.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return Err(Error::InvalidArgument(
                    "prepared layout-copy plan is busy with another execution".into(),
                ))
            }
        };
        self.signature.validate_execution(&source, &destination)?;
        let copy = match self.memory.route {
            PreparedLayoutCopyRoute::Serial => copy_layout_host(source, destination)?,
            PreparedLayoutCopyRoute::PersistentWorkers => {
                let started = Instant::now();
                let work =
                    WorkerWork::from_views(&source, &mut destination, self.memory.worker_count);
                self.pool
                    .as_ref()
                    .expect("threaded route owns a worker pool")
                    .execute(work);
                let execution_time_ns =
                    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
                LayoutCopyReceipt {
                    source_layout: self.signature.source_layout,
                    destination_layout: self.signature.destination_layout,
                    source_residency: self.signature.source_residency,
                    destination_residency: self.signature.destination_residency,
                    backend: super::LayoutCopyBackend::Host,
                    path: self.signature.path,
                    logical_bytes: self.signature.logical_bytes,
                    output_bytes: self.signature.logical_bytes,
                    conversion_bytes: self.signature.logical_bytes,
                    copy_bytes: self.signature.logical_bytes,
                    allocation_count: 0,
                    allocated_bytes: 0,
                    execution_time_ns,
                }
            }
        };
        Ok(PreparedLayoutCopyReceipt {
            copy,
            route: self.memory.route,
            worker_count: self.memory.worker_count,
            retained_host_requested_bytes: self.memory.total_retained_host_requested_bytes,
            retained_host_high_water_bytes: self.memory.total_retained_host_requested_bytes,
            execution_allocation_count: 0,
            execution_allocated_bytes: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FailureReset;

    impl Drop for FailureReset {
        fn drop(&mut self) {
            TEST_PREPARE_FAILURE.with(|state| state.set(None));
        }
    }

    fn inject(stage: TestPrepareFailureStage, successful_occurrences: usize) -> FailureReset {
        TEST_PREPARE_FAILURE.with(|state| state.set(Some((stage, successful_occurrences))));
        FailureReset
    }

    fn threaded_options() -> PreparedLayoutCopyOptions {
        PreparedLayoutCopyOptions::new(
            PreparedLayoutCopyPolicy::RequireThreaded,
            4,
            0,
            DEFAULT_MEMORY_BUDGET_BYTES,
        )
        .unwrap()
    }

    #[test]
    fn planning_failure_injection_is_before_destination_writes() {
        if std::thread::available_parallelism().map_or(true, |count| count.get() < 2) {
            return;
        }
        for (stage, successful_occurrences) in [
            (TestPrepareFailureStage::SharedControl, 0),
            (TestPrepareFailureStage::WorkerHandles, 0),
            (TestPrepareFailureStage::WorkerSpawn, 0),
            (TestPrepareFailureStage::WorkerSpawn, 1),
        ] {
            let source = vec![7_u8; 64 * 64 * 3];
            let mut destination = vec![0xa5_u8; source.len()];
            let before = destination.clone();
            let source_view = RasterView::bip(&source, 64, 64, 3).unwrap();
            let destination_view = RasterViewMut::bsq(&mut destination, 64, 64, 3).unwrap();
            let _reset = inject(stage, successful_occurrences);
            let error =
                PreparedLayoutCopyHost::new(&source_view, &destination_view, threaded_options())
                    .unwrap_err();
            assert!(error.to_string().contains("test-injected"));
            assert_eq!(destination, before);
        }
    }

    #[test]
    fn one_plan_reports_busy_without_touching_destination() {
        if std::thread::available_parallelism().map_or(true, |count| count.get() < 2) {
            return;
        }
        let source = vec![7_u8; 64 * 64 * 3];
        let mut initial_destination = vec![0_u8; source.len()];
        let plan = {
            let source_view = RasterView::bip(&source, 64, 64, 3).unwrap();
            let destination_view = RasterViewMut::bsq(&mut initial_destination, 64, 64, 3).unwrap();
            PreparedLayoutCopyHost::new(&source_view, &destination_view, threaded_options())
                .unwrap()
        };
        let execution = plan.execution.lock().unwrap();
        let mut destination = vec![0xa5_u8; source.len()];
        let before = destination.clone();
        let error = plan
            .execute(
                RasterView::bip(&source, 64, 64, 3).unwrap(),
                RasterViewMut::bsq(&mut destination, 64, 64, 3).unwrap(),
            )
            .unwrap_err();
        drop(execution);
        assert!(error.to_string().contains("busy"));
        assert_eq!(destination, before);
    }

    #[test]
    fn row_partitions_are_complete_disjoint_and_balanced() {
        let work = WorkerWork {
            source_pointer: 1,
            destination_pointer: 2,
            width: 7,
            height: 13,
            bands: 3,
            source_row_stride_bytes: 21,
            source_pixel_stride_bytes: 3,
            source_band_stride_bytes: 1,
            destination_row_stride_bytes: 7,
            destination_pixel_stride_bytes: 1,
            destination_band_stride_bytes: 91,
            dtype: DataType::U8,
            worker_count: 4,
        };
        let ranges: Vec<_> = (0..work.worker_count)
            .map(|worker| work.row_range(worker))
            .collect();
        assert_eq!(ranges, [(0, 4), (4, 7), (7, 10), (10, 13)]);
    }
}
