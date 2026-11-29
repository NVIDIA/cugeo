// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Debug)]
struct BatchIoGroup {
    file_offset: u64,
    arena: Range<usize>,
}

enum BatchWorkerWork {
    Warmup {
        job_index: usize,
    },
    Read {
        job_index: usize,
        file_offset: u64,
        destination: SendMutBytes,
        length: usize,
    },
    Scatter {
        job_index: usize,
        work: BatchScatterWork,
    },
    Shutdown,
}

// SAFETY: pointer-bearing jobs are submitted only from a serialized plan
// execution and synchronously drained before the borrowed plan, arena, or
// caller-destination table can move or be released. Read jobs own disjoint
// mutable arena ranges. Scatter shards contain disjoint chunk sets whose
// logical output regions were proven disjoint while the plan was built; the
// caller guarantees disjoint writable samples and destinations.
unsafe impl Send for BatchWorkerWork {}

struct BatchWorkerResult {
    job_index: usize,
    worker_index: usize,
    system_calls: u64,
    error: Option<BatchRuntimeFailure>,
}

struct BatchWorkerReadOutcome<'a> {
    worker_count: usize,
    submitted_ranges: usize,
    error: Option<BatchRuntimeFailure>,
    pending_scatter: Option<BatchPendingScatter<'a>>,
}

struct BatchScatterSubmission<'a> {
    plan_chunks: *const PlannedChunk,
    chunk_indices: *const usize,
    materialized: *const MaterializedChunk,
    arena: *const u8,
    destinations: *const RuntimeDestination,
    shards: &'a [Range<usize>],
}

/// Submitted scatter work whose destination gate is still closed.
///
/// The token never owns the raw-pointer inputs carried by the queued jobs. Its
/// caller must keep them alive and structurally stable until `finish`; `Drop`
/// is the failure rail that aborts and drains every shard before an early
/// return can release those inputs.
struct BatchPendingScatter<'a> {
    shared: &'a BatchWorkerShared,
    submitted: usize,
    active: bool,
}

impl BatchPendingScatter<'_> {
    fn finish(mut self) -> std::result::Result<usize, BatchRuntimeFailure> {
        let gate = &self.shared.scatter_gate;
        wait_for_scatter_workers(gate, self.submitted);
        gate.fetch_or(SCATTER_GATE_RUN, Ordering::Release);

        let mut first_error = None;
        let mut worker_mask = 0u16;
        for _ in 0..self.submitted {
            match receive_worker_result(&self.shared.results) {
                Ok(result) => {
                    worker_mask |= 1u16 << result.worker_index;
                    if let Some(error) = result.error {
                        if first_error
                            .as_ref()
                            .is_none_or(|(index, _)| result.job_index < *index)
                        {
                            first_error = Some((result.job_index, error));
                        }
                    }
                }
                Err(error) => {
                    first_error.get_or_insert((0, error));
                    break;
                }
            }
        }
        gate.store(SCATTER_GATE_WAIT, Ordering::Release);
        self.active = false;
        if let Some((_, error)) = first_error {
            Err(error)
        } else {
            Ok(worker_mask.count_ones() as usize)
        }
    }

    fn abort_and_drain(&mut self) {
        if !self.active {
            return;
        }
        self.shared
            .scatter_gate
            .fetch_or(SCATTER_GATE_ABORT, Ordering::Release);
        for _ in 0..self.submitted {
            if receive_worker_result(&self.shared.results).is_err() {
                break;
            }
        }
        self.shared
            .scatter_gate
            .store(SCATTER_GATE_WAIT, Ordering::Release);
        self.active = false;
    }
}

impl Drop for BatchPendingScatter<'_> {
    fn drop(&mut self) {
        self.abort_and_drain();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundedQueueSendError {
    Disconnected,
    Full,
}

enum BoundedQueueTryReceive<T> {
    Item(T),
    Empty,
    Disconnected,
}

struct BoundedQueueSlot<T> {
    sequence: AtomicUsize,
    value: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: a producer can write a slot only after exclusively claiming its
// enqueue position, and a consumer can read it only after exclusively claiming
// its dequeue position. The sequence Acquire/Release handoff orders the value.
unsafe impl<T: Send> Send for BoundedQueueSlot<T> {}
unsafe impl<T: Send> Sync for BoundedQueueSlot<T> {}

/// Fixed-capacity queue whose only element-storage request is made through
/// `try_reserve_exact` during plan construction. Producers never wait: every
/// batch phase submits at most the charged logical capacity, and the previous
/// phase is fully drained before the next begins.
struct FallibleBoundedQueue<T> {
    capacity: usize,
    slots: Vec<BoundedQueueSlot<T>>,
    enqueue_position: AtomicUsize,
    dequeue_position: AtomicUsize,
    wait_lock: Mutex<()>,
    available: Condvar,
    sender_count: AtomicUsize,
    receiver_count: AtomicUsize,
    blocking_receivers: bool,
}

// SAFETY: the bounded ring's per-slot sequence protocol provides exclusive
// mutable access to each `T`; endpoint counts and positions are atomic.
unsafe impl<T: Send> Send for FallibleBoundedQueue<T> {}
unsafe impl<T: Send> Sync for FallibleBoundedQueue<T> {}

impl<T> FallibleBoundedQueue<T> {
    fn new(
        capacity: usize,
        initial_senders: usize,
        initial_receivers: usize,
        blocking_receivers: bool,
        stage: PlanningAllocationStage,
        kind: &str,
    ) -> Result<Self> {
        debug_assert!(capacity > 0);
        planning_allocation_checkpoint(stage)?;
        let mut slots = Vec::new();
        slots.try_reserve_exact(capacity).map_err(|_| {
            Error::ResourceLimit(format!(
                "read-many {kind} cannot reserve {capacity} entries"
            ))
        })?;
        for sequence in 0..capacity {
            slots.push(BoundedQueueSlot {
                sequence: AtomicUsize::new(sequence),
                value: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        Ok(Self {
            capacity,
            slots,
            enqueue_position: AtomicUsize::new(0),
            dequeue_position: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            available: Condvar::new(),
            sender_count: AtomicUsize::new(initial_senders),
            receiver_count: AtomicUsize::new(initial_receivers),
            blocking_receivers,
        })
    }

    fn add_sender(&self) {
        self.sender_count
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                count.checked_add(1)
            })
            .expect("read-many bounded queue sender count is limited by MAX_BATCH_WORKERS");
    }

    fn remove_sender(&self) {
        if self.blocking_receivers {
            let wait = self
                .wait_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let previous = self.sender_count.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(previous > 0);
            drop(wait);
            self.available.notify_all();
        } else {
            let previous = self.sender_count.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(previous > 0);
        }
    }

    fn disconnect_senders(&self) {
        if self.blocking_receivers {
            let wait = self
                .wait_lock
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.sender_count.store(0, Ordering::Release);
            drop(wait);
            self.available.notify_all();
        } else {
            self.sender_count.store(0, Ordering::Release);
        }
    }

    fn add_receiver(&self) {
        self.receiver_count
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                count.checked_add(1)
            })
            .expect("read-many bounded queue receiver count is limited by MAX_BATCH_WORKERS");
    }

    fn remove_receiver(&self) {
        let previous = self.receiver_count.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0);
    }

    fn disconnect_receivers(&self) {
        self.receiver_count.store(0, Ordering::Release);
    }

    fn is_poisoned(&self) -> bool {
        self.wait_lock.is_poisoned()
    }

    fn try_send(&self, value: T) -> std::result::Result<(), BoundedQueueSendError> {
        let wait = if self.blocking_receivers {
            Some(
                self.wait_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            )
        } else {
            None
        };
        let result = self.try_send_locked(value);
        drop(wait);
        if result.is_ok() && self.blocking_receivers {
            self.available.notify_one();
        }
        result
    }

    fn try_send_batch<I>(
        &self,
        values: I,
    ) -> std::result::Result<usize, (usize, BoundedQueueSendError)>
    where
        I: IntoIterator<Item = T>,
    {
        #[cfg(test)]
        TEST_BATCH_JOB_PUBLICATIONS.with(|count| count.set(count.get().saturating_add(1)));
        let wait = if self.blocking_receivers {
            Some(
                self.wait_lock
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            )
        } else {
            None
        };
        let mut submitted = 0usize;
        let mut failure = None;
        for value in values {
            if let Err(error) = self.try_send_locked(value) {
                failure = Some((submitted, error));
                break;
            }
            submitted += 1;
        }
        drop(wait);
        if submitted != 0 && self.blocking_receivers {
            self.available.notify_all();
        }
        match failure {
            Some(failure) => Err(failure),
            None => Ok(submitted),
        }
    }

    fn try_send_locked(&self, value: T) -> std::result::Result<(), BoundedQueueSendError> {
        if self.receiver_count.load(Ordering::Acquire) == 0 {
            return Err(BoundedQueueSendError::Disconnected);
        }
        let mut position = self.enqueue_position.load(Ordering::Relaxed);
        loop {
            let Some(next_position) = position.checked_add(1) else {
                return Err(BoundedQueueSendError::Full);
            };
            let slot = &self.slots[position % self.capacity];
            let sequence = slot.sequence.load(Ordering::Acquire);
            match sequence.cmp(&position) {
                CmpOrdering::Equal => match self.enqueue_position.compare_exchange_weak(
                    position,
                    next_position,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: the successful position claim makes this
                        // producer the slot's sole writer until the Release
                        // sequence store publishes the initialized value.
                        unsafe { (*slot.value.get()).write(value) };
                        slot.sequence.store(next_position, Ordering::Release);
                        return Ok(());
                    }
                    Err(actual) => position = actual,
                },
                CmpOrdering::Less => return Err(BoundedQueueSendError::Full),
                CmpOrdering::Greater => {
                    position = self.enqueue_position.load(Ordering::Relaxed);
                }
            }
        }
    }

    fn receive(&self) -> Option<T> {
        debug_assert!(self.blocking_receivers);
        let mut wait = self
            .wait_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            match self.try_receive() {
                BoundedQueueTryReceive::Item(value) => return Some(value),
                BoundedQueueTryReceive::Disconnected => return None,
                BoundedQueueTryReceive::Empty => {
                    wait = self
                        .available
                        .wait(wait)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
            }
        }
    }

    fn try_receive(&self) -> BoundedQueueTryReceive<T> {
        let mut position = self.dequeue_position.load(Ordering::Relaxed);
        loop {
            let Some(expected_sequence) = position.checked_add(1) else {
                return BoundedQueueTryReceive::Disconnected;
            };
            let slot = &self.slots[position % self.capacity];
            let sequence = slot.sequence.load(Ordering::Acquire);
            match sequence.cmp(&expected_sequence) {
                CmpOrdering::Equal => match self.dequeue_position.compare_exchange_weak(
                    position,
                    expected_sequence,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: the successful position claim makes this
                        // consumer the slot's sole reader. The Acquire sequence
                        // load observes the producer's initialized value.
                        let value = unsafe { (*slot.value.get()).assume_init_read() };
                        let Some(next_sequence) = position.checked_add(self.capacity) else {
                            return BoundedQueueTryReceive::Disconnected;
                        };
                        slot.sequence.store(next_sequence, Ordering::Release);
                        return BoundedQueueTryReceive::Item(value);
                    }
                    Err(actual) => position = actual,
                },
                CmpOrdering::Less => {
                    if self.sender_count.load(Ordering::Acquire) == 0 {
                        // The sender disconnect is sequenced after its final
                        // slot publication. Re-read after acquiring that
                        // disconnect so a stale first sequence load cannot hide
                        // the final item.
                        let confirmed = slot.sequence.load(Ordering::Acquire);
                        if confirmed >= expected_sequence {
                            position = self.dequeue_position.load(Ordering::Relaxed);
                            continue;
                        }
                        return BoundedQueueTryReceive::Disconnected;
                    }
                    return BoundedQueueTryReceive::Empty;
                }
                CmpOrdering::Greater => {
                    position = self.dequeue_position.load(Ordering::Relaxed);
                }
            }
        }
    }
}

impl<T> Drop for FallibleBoundedQueue<T> {
    fn drop(&mut self) {
        while let BoundedQueueTryReceive::Item(value) = self.try_receive() {
            drop(value);
        }
    }
}

struct BatchWorkerShared {
    reader: BatchFileReader,
    jobs: FallibleBoundedQueue<BatchWorkerWork>,
    results: FallibleBoundedQueue<BatchWorkerResult>,
    scatter_gate: AtomicU64,
}

impl BatchWorkerShared {
    fn new(reader: BatchFileReader, capacity: usize) -> Result<Vec<Self>> {
        // Build every queue buffer before publishing a raw shared pointer to
        // any worker. The one-element Vec is the stable owning allocation: it
        // is never grown, shrunk, or otherwise structurally modified.
        let jobs = FallibleBoundedQueue::new(
            capacity,
            1,
            0,
            true,
            PlanningAllocationStage::WorkerJobs,
            "worker job queue",
        )?;
        let results = FallibleBoundedQueue::new(
            capacity,
            0,
            1,
            false,
            PlanningAllocationStage::WorkerResults,
            "worker result queue",
        )?;
        planning_allocation_checkpoint(PlanningAllocationStage::WorkerShared)?;
        let mut shared = Vec::new();
        shared.try_reserve_exact(1).map_err(|_| {
            Error::ResourceLimit("read-many worker shared-state allocation failed".into())
        })?;
        shared.push(Self {
            reader,
            jobs,
            results,
            scatter_gate: AtomicU64::new(SCATTER_GATE_WAIT),
        });
        Ok(shared)
    }
}

#[derive(Clone, Copy)]
struct SendBatchWorkerShared(*const BatchWorkerShared);

// SAFETY: the pointed-to `BatchWorkerShared` is fully initialized before the
// first spawn, contains only thread-safe shared state, and is kept at a stable
// address until `BatchWorkerPool::drop` has joined every spawned worker.
unsafe impl Send for SendBatchWorkerShared {}

impl SendBatchWorkerShared {
    unsafe fn run(self, worker_index: usize) {
        unsafe { batch_worker_loop(worker_index, &*self.0) };
    }

    unsafe fn unregister_unspawned_worker(self) {
        let shared = unsafe { &*self.0 };
        shared.jobs.remove_receiver();
        shared.results.remove_sender();
    }
}

struct BatchWorkerPool {
    worker_count: usize,
    threads: Mutex<Vec<JoinHandle<()>>>,
    // Kept after `threads` so ordinary field teardown also follows the raw
    // pointer dependency. `Drop` joins explicitly before this Vec is freed.
    shared: Option<Vec<BatchWorkerShared>>,
}

impl std::fmt::Debug for BatchWorkerPool {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BatchWorkerPool")
            .field("worker_count", &self.worker_count)
            .field("stack_bytes_per_worker", &BATCH_WORKER_STACK_BYTES)
            .finish()
    }
}

impl BatchWorkerPool {
    fn new(reader: BatchFileReader, worker_count: usize, job_capacity: usize) -> Result<Self> {
        if worker_count <= 1 {
            return Ok(Self {
                worker_count: 1,
                threads: Mutex::new(Vec::new()),
                shared: None,
            });
        }
        let capacity = job_capacity.max(1);
        let mut threads = Vec::<JoinHandle<()>>::new();
        planning_allocation_checkpoint(PlanningAllocationStage::WorkerHandles)?;
        threads.try_reserve_exact(worker_count).map_err(|_| {
            Error::ResourceLimit("read-many worker handle allocation failed".into())
        })?;
        let shared = BatchWorkerShared::new(reader, capacity)?;
        let mut pool = Self {
            worker_count,
            threads: Mutex::new(threads),
            shared: Some(shared),
        };
        for index in 0..worker_count {
            planning_allocation_checkpoint(PlanningAllocationStage::WorkerSpawn)?;
            let shared = pool
                .shared
                .as_ref()
                .and_then(|values| values.first())
                .ok_or_else(|| Error::Internal("read-many worker shared state is absent".into()))?;
            shared.jobs.add_receiver();
            shared.results.add_sender();
            let shared = SendBatchWorkerShared(shared as *const BatchWorkerShared);
            let thread = match std::thread::Builder::new()
                .stack_size(BATCH_WORKER_STACK_BYTES)
                .spawn(move || unsafe { shared.run(index) })
            {
                Ok(thread) => thread,
                Err(error) => {
                    unsafe { shared.unregister_unspawned_worker() };
                    return Err(Error::Io(format!(
                        "create read-many native worker {index}: {error}"
                    )));
                }
            };
            pool.threads
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(thread);
        }
        let shared = pool
            .shared
            .as_ref()
            .and_then(|values| values.first())
            .ok_or_else(|| Error::Internal("read-many worker shared state is absent".into()))?;
        // Every worker announces startup through its registered result
        // endpoint. This proves that all raw references are live and exercises
        // worker-side queue locking and notification before planning returns.
        for _ in 0..worker_count {
            receive_worker_result(&shared.results).map_err(|error| {
                Error::Internal(format!("read-many worker startup failed: {error}"))
            })?;
        }
        for job_index in 0..worker_count {
            shared
                .jobs
                .try_send(BatchWorkerWork::Warmup { job_index })
                .map_err(|error| {
                    Error::Internal(format!("read-many worker warmup queue failed: {error:?}"))
                })?;
        }
        for _ in 0..worker_count {
            receive_worker_result(&shared.results).map_err(|error| {
                Error::Internal(format!("read-many worker warmup failed: {error}"))
            })?;
        }
        Ok(pool)
    }

    fn read_groups<'a>(
        &'a self,
        arena: &mut [u8],
        groups: &[BatchIoGroup],
        system_calls: &mut u64,
        scatter: Option<BatchScatterSubmission<'_>>,
    ) -> BatchWorkerReadOutcome<'a> {
        if groups.is_empty() {
            return BatchWorkerReadOutcome {
                worker_count: 0,
                submitted_ranges: 0,
                error: None,
                pending_scatter: None,
            };
        }
        let Some(shared) = self.shared.as_ref().and_then(|values| values.first()) else {
            return BatchWorkerReadOutcome {
                worker_count: 0,
                submitted_ranges: 0,
                error: Some(BatchRuntimeFailure::WorkerQueueUnavailable),
                pending_scatter: None,
            };
        };
        // Acquire every fallible controller-side resource before publishing
        // arena pointers. Once the first job is sent, every submitted result
        // is drained before this method can return and release the workspace.
        if shared.results.is_poisoned() {
            return BatchWorkerReadOutcome {
                worker_count: 0,
                submitted_ranges: 0,
                error: Some(BatchRuntimeFailure::WorkerResultQueuePoisoned),
                pending_scatter: None,
            };
        }
        let arena_pointer = arena.as_mut_ptr();
        let scatter_count = scatter.as_ref().map_or(0, |value| value.shards.len());
        if scatter_count != 0 {
            shared
                .scatter_gate
                .store(SCATTER_GATE_WAIT, Ordering::Release);
        }
        let read_jobs = groups.iter().enumerate().map(|(job_index, group)| {
            let destination = unsafe { arena_pointer.add(group.arena.start) };
            BatchWorkerWork::Read {
                job_index,
                file_offset: group.file_offset,
                destination: SendMutBytes(destination),
                length: group.arena.len(),
            }
        });
        let submission = if let Some(scatter) = scatter {
            let common = BatchScatterWork {
                chunks: scatter.plan_chunks,
                chunk_indices: scatter.chunk_indices,
                materialized: scatter.materialized,
                arena: scatter.arena,
                destinations: scatter.destinations,
                start: 0,
                end: 0,
            };
            shared
                .jobs
                .try_send_batch(read_jobs.chain(scatter.shards.iter().enumerate().map(
                    |(job_index, shard)| {
                        let work = BatchScatterWork {
                            start: shard.start,
                            end: shard.end,
                            ..common
                        };
                        BatchWorkerWork::Scatter { job_index, work }
                    },
                )))
        } else {
            shared.jobs.try_send_batch(read_jobs)
        };
        let (submitted, queue_error) = match submission {
            Ok(submitted) => (submitted, None),
            Err((submitted, error)) => {
                let failure = match error {
                    BoundedQueueSendError::Disconnected => {
                        BatchRuntimeFailure::WorkerQueueDisconnected {
                            job_index: submitted,
                        }
                    }
                    BoundedQueueSendError::Full => BatchRuntimeFailure::WorkerQueueUnavailable,
                };
                (submitted, Some((submitted, failure)))
            }
        };
        let submitted_ranges = submitted.min(groups.len());
        if queue_error.is_some() && scatter_count != 0 {
            // A partial combined publication cannot commit any shard. Release
            // any submitted scatter waiters only into the abort path before
            // draining the complete published prefix.
            shared
                .scatter_gate
                .fetch_or(SCATTER_GATE_ABORT, Ordering::Release);
        }
        let submission_failed = queue_error.is_some();
        let results_to_drain = if submission_failed {
            submitted
        } else {
            groups.len()
        };
        let mut first_error = queue_error;
        let mut worker_calls = 0u64;
        let mut worker_mask = 0u16;
        for _ in 0..results_to_drain {
            match receive_worker_result(&shared.results) {
                Ok(result) => {
                    if let Some(total) = worker_calls.checked_add(result.system_calls) {
                        worker_calls = total;
                    } else {
                        first_error.get_or_insert((
                            result.job_index,
                            BatchRuntimeFailure::MetricOverflow(BatchMetric::SystemCalls),
                        ));
                    }
                    worker_mask |= 1u16 << result.worker_index;
                    if let Some(error) = result.error {
                        if first_error
                            .as_ref()
                            .is_none_or(|(index, _)| result.job_index < *index)
                        {
                            first_error = Some((result.job_index, error));
                        }
                    }
                }
                Err(error) => {
                    // A disconnected result channel proves that every worker
                    // sender was dropped; no job can still dereference an
                    // arena pointer. Keep draining logically by consuming the
                    // remaining expected count as terminal failures.
                    first_error.get_or_insert((0, error));
                    break;
                }
            }
        }
        let call_error = match system_calls.checked_add(worker_calls) {
            Some(total) => {
                *system_calls = total;
                None
            }
            None => Some(BatchRuntimeFailure::MetricOverflow(
                BatchMetric::SystemCalls,
            )),
        };
        let error = first_error.map(|(_, error)| error).or(call_error);
        if error.is_some() {
            if scatter_count != 0 {
                if !submission_failed {
                    shared
                        .scatter_gate
                        .fetch_or(SCATTER_GATE_ABORT, Ordering::Release);
                    for _ in 0..scatter_count {
                        if receive_worker_result(&shared.results).is_err() {
                            break;
                        }
                    }
                }
                shared
                    .scatter_gate
                    .store(SCATTER_GATE_WAIT, Ordering::Release);
            }
            return BatchWorkerReadOutcome {
                worker_count: worker_mask.count_ones() as usize,
                submitted_ranges,
                error,
                pending_scatter: None,
            };
        }
        BatchWorkerReadOutcome {
            worker_count: worker_mask.count_ones() as usize,
            submitted_ranges,
            error: None,
            pending_scatter: (scatter_count != 0).then_some(BatchPendingScatter {
                shared,
                submitted: scatter_count,
                active: true,
            }),
        }
    }

    fn scatter_shards(
        &self,
        plan_chunks: &[PlannedChunk],
        chunk_indices: &[usize],
        materialized: &[MaterializedChunk],
        arena: &[u8],
        destinations: &[RuntimeDestination],
        shards: &[Range<usize>],
    ) -> std::result::Result<usize, BatchRuntimeFailure> {
        if shards.is_empty() {
            return Ok(0);
        }
        let shared = self
            .shared
            .as_ref()
            .and_then(|values| values.first())
            .ok_or(BatchRuntimeFailure::WorkerResultQueueUnavailable)?;
        if shared.results.is_poisoned() {
            return Err(BatchRuntimeFailure::WorkerResultQueuePoisoned);
        }
        let gate = &shared.scatter_gate;
        gate.store(SCATTER_GATE_WAIT, Ordering::Release);

        let common = BatchScatterWork {
            chunks: plan_chunks.as_ptr(),
            chunk_indices: chunk_indices.as_ptr(),
            materialized: materialized.as_ptr(),
            arena: arena.as_ptr(),
            destinations: destinations.as_ptr(),
            start: 0,
            end: 0,
        };
        let submission =
            shared
                .jobs
                .try_send_batch(shards.iter().enumerate().map(|(job_index, shard)| {
                    let work = BatchScatterWork {
                        start: shard.start,
                        end: shard.end,
                        ..common
                    };
                    BatchWorkerWork::Scatter { job_index, work }
                }));
        let (submitted, submission_error) = match submission {
            Ok(submitted) => (submitted, None),
            Err((submitted, error)) => (
                submitted,
                Some(match error {
                    BoundedQueueSendError::Disconnected => {
                        BatchRuntimeFailure::WorkerQueueDisconnected {
                            job_index: submitted,
                        }
                    }
                    BoundedQueueSendError::Full => BatchRuntimeFailure::WorkerQueueUnavailable,
                }),
            ),
        };
        // Workers cannot touch destinations until every shard has been
        // accepted. A submission failure therefore aborts this whole atomic
        // commit without caller-visible pixel mutation.
        if submission_error.is_none() {
            wait_for_scatter_workers(gate, submitted);
            gate.fetch_or(SCATTER_GATE_RUN, Ordering::Release);
        } else {
            gate.fetch_or(SCATTER_GATE_ABORT, Ordering::Release);
        }

        let mut first_error = submission_error.map(|error| (submitted, error));
        let mut worker_mask = 0u16;
        for _ in 0..submitted {
            match receive_worker_result(&shared.results) {
                Ok(result) => {
                    worker_mask |= 1u16 << result.worker_index;
                    if let Some(error) = result.error {
                        if first_error
                            .as_ref()
                            .is_none_or(|(index, _)| result.job_index < *index)
                        {
                            first_error = Some((result.job_index, error));
                        }
                    }
                }
                Err(error) => {
                    first_error.get_or_insert((0, error));
                    break;
                }
            }
        }
        gate.store(SCATTER_GATE_WAIT, Ordering::Release);
        if let Some((_, error)) = first_error {
            Err(error)
        } else {
            Ok(worker_mask.count_ones() as usize)
        }
    }
}

fn receive_worker_result(
    results: &FallibleBoundedQueue<BatchWorkerResult>,
) -> std::result::Result<BatchWorkerResult, BatchRuntimeFailure> {
    let mut empty_polls = 0usize;
    loop {
        match results.try_receive() {
            BoundedQueueTryReceive::Item(result) => return Ok(result),
            BoundedQueueTryReceive::Disconnected => {
                return Err(BatchRuntimeFailure::WorkerResultQueueDisconnected)
            }
            BoundedQueueTryReceive::Empty => {
                empty_polls = empty_polls.saturating_add(1);
                if empty_polls <= 64 {
                    std::hint::spin_loop();
                } else if empty_polls <= 128 {
                    std::thread::yield_now();
                } else {
                    // The empty check above is atomic-only; sleeping avoids
                    // burning a controller core during slow storage without
                    // entering an allocator-backed channel parking path.
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
        }
    }
}

impl Drop for BatchWorkerPool {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.as_ref().and_then(|values| values.first()) {
            for _ in 0..self.worker_count {
                let _ = shared.jobs.try_send(BatchWorkerWork::Shutdown);
            }
            // A partially warmed pool can still have a full jobs queue. The
            // explicit disconnect wakes every worker once queued work drains;
            // disconnecting the result receiver also prevents an undrained
            // warmup result from keeping a worker blocked during teardown.
            shared.jobs.disconnect_senders();
            shared.results.disconnect_receivers();
        }
        let threads = self
            .threads
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for thread in threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn batch_worker_loop(worker_index: usize, shared: &BatchWorkerShared) {
    struct WorkerEndpoints<'a>(&'a BatchWorkerShared);

    impl Drop for WorkerEndpoints<'_> {
        fn drop(&mut self) {
            self.0.jobs.remove_receiver();
            self.0.results.remove_sender();
        }
    }

    let _endpoints = WorkerEndpoints(shared);
    #[cfg(test)]
    let _active_worker = TestActiveBatchWorker::enter();
    if shared
        .results
        .try_send(BatchWorkerResult {
            job_index: usize::MAX,
            worker_index,
            system_calls: 0,
            error: None,
        })
        .is_err()
    {
        return;
    }
    loop {
        let Some(work) = shared.jobs.receive() else {
            return;
        };
        match work {
            BatchWorkerWork::Shutdown => return,
            BatchWorkerWork::Warmup { job_index } => {
                if shared
                    .results
                    .try_send(BatchWorkerResult {
                        job_index,
                        worker_index,
                        system_calls: 0,
                        error: None,
                    })
                    .is_err()
                {
                    return;
                }
            }
            BatchWorkerWork::Read {
                job_index,
                file_offset,
                destination,
                length,
            } => {
                let mut system_calls = 0u64;
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    let destination = unsafe { destination.prefix(length) };
                    shared
                        .reader
                        .read_exact_at(file_offset, destination, &mut system_calls)
                }));
                let error = match outcome {
                    Ok(result) => result.err(),
                    Err(_) => Some(BatchRuntimeFailure::WorkerPanicked {
                        job_index,
                        worker_index,
                    }),
                };
                if shared
                    .results
                    .try_send(BatchWorkerResult {
                        job_index,
                        worker_index,
                        system_calls,
                        error,
                    })
                    .is_err()
                {
                    return;
                }
            }
            BatchWorkerWork::Scatter { job_index, work } => {
                shared
                    .scatter_gate
                    .fetch_add(SCATTER_GATE_READY_ONE, Ordering::AcqRel);
                let gate = wait_for_scatter_gate(&shared.scatter_gate);
                let error = if gate == SCATTER_GATE_RUN {
                    match catch_unwind(AssertUnwindSafe(|| unsafe { work.execute() })) {
                        Ok(()) => None,
                        Err(_) => Some(BatchRuntimeFailure::WorkerPanicked {
                            job_index,
                            worker_index,
                        }),
                    }
                } else {
                    None
                };
                if shared
                    .results
                    .try_send(BatchWorkerResult {
                        job_index,
                        worker_index,
                        system_calls: 0,
                        error,
                    })
                    .is_err()
                {
                    return;
                }
            }
        }
    }
}

fn wait_for_scatter_gate(gate: &AtomicU64) -> u64 {
    let mut empty_polls = 0usize;
    loop {
        let state = gate.load(Ordering::Acquire) & SCATTER_GATE_STATE_MASK;
        if state != SCATTER_GATE_WAIT {
            return state;
        }
        empty_polls = empty_polls.saturating_add(1);
        if empty_polls <= 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

fn wait_for_scatter_workers(gate: &AtomicU64, worker_count: usize) {
    let mut empty_polls = 0usize;
    while (gate.load(Ordering::Acquire) / SCATTER_GATE_READY_ONE) < worker_count as u64 {
        empty_polls = empty_polls.saturating_add(1);
        if empty_polls <= 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}
