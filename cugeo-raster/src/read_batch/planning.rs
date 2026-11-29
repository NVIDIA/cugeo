// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

include!("planning_chunks.rs");
include!("scatter_validation.rs");
include!("plan_reads.rs");

#[derive(Clone, Debug)]
struct PlannedRequest {
    spec: ReadRequestSpec,
    chunk_indices: Vec<usize>,
    requested_bytes: usize,
    stored_bytes: u64,
    decoded_bytes: usize,
    conversion_bytes: usize,
}

impl PlannedRequest {
    fn initial_result(&self, io_strategy: IoStrategy) -> ReadResult {
        ReadResult {
            request_id: self.spec.request_id,
            status: ReadStatus::Pending,
            backend: Backend::NativeTiff,
            io_strategy,
            selected_blocks: self.chunk_indices.len(),
            requested_bytes: self.requested_bytes,
            stored_bytes: self.stored_bytes,
            decoded_bytes: self.decoded_bytes,
            output_bytes: 0,
            conversion_bytes: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct PlannedSubBatch {
    request_indices: Vec<usize>,
    chunk_indices: Vec<usize>,
    live_bytes: usize,
    scatter_bytes: usize,
    scatter_shards: [Range<usize>; MAX_BATCH_WORKERS],
    scatter_shard_count: usize,
}

impl PlannedSubBatch {
    fn finalize_scatter_shards(
        &mut self,
        chunks: &[PlannedChunk],
        worker_count: usize,
    ) -> Result<()> {
        self.scatter_shards = std::array::from_fn(|_| 0..0);
        self.scatter_shard_count = 0;
        if self.chunk_indices.is_empty() {
            return Ok(());
        }
        let shard_count = worker_count.min(self.chunk_indices.len()).max(1);
        let mut start = 0usize;
        let mut remaining_bytes = self.scatter_bytes;
        for shard_index in 0..shard_count {
            let remaining_shards = shard_count - shard_index;
            let end = if remaining_shards == 1 {
                self.chunk_indices.len()
            } else {
                let maximum_end = self.chunk_indices.len() - (remaining_shards - 1);
                let target_bytes = remaining_bytes.div_ceil(remaining_shards);
                let mut end = start;
                let mut shard_bytes = 0usize;
                while end < maximum_end {
                    let next_bytes = chunks[self.chunk_indices[end]].scatter_bytes;
                    if end != start && shard_bytes + next_bytes > target_bytes {
                        break;
                    }
                    shard_bytes += next_bytes;
                    end += 1;
                }
                end.max(start + 1)
            };
            let shard_bytes = checked_sum_usize(
                self.chunk_indices[start..end]
                    .iter()
                    .map(|index| chunks[*index].scatter_bytes),
            )?;
            self.scatter_shards[shard_index] = start..end;
            self.scatter_shard_count += 1;
            remaining_bytes = remaining_bytes.checked_sub(shard_bytes).ok_or_else(|| {
                Error::Internal("read-many scatter shard byte count is inconsistent".into())
            })?;
            start = end;
        }
        if start != self.chunk_indices.len() || remaining_bytes != 0 {
            return Err(Error::Internal(
                "read-many scatter shards do not cover their subbatch exactly".into(),
            ));
        }
        Ok(())
    }

    fn parallel_scatter_shards(&self) -> &[Range<usize>] {
        if self.scatter_bytes >= PARALLEL_SCATTER_MIN_BYTES && self.scatter_shard_count > 1 {
            &self.scatter_shards[..self.scatter_shard_count]
        } else {
            &self.scatter_shards[..0]
        }
    }
}

/// Immutable, dataset-bound schedule for one same-dataset request array.
#[derive(Debug)]
pub struct ReadBatchPlan {
    plan_id: u64,
    dataset_id: u64,
    dataset_fingerprint: u64,
    policy: ReadPolicy,
    backend: Backend,
    io_strategy: IoStrategy,
    worker_count: usize,
    worker_selection: ReadWorkerSelection,
    worker_candidate_jobs: usize,
    requests: Vec<PlannedRequest>,
    chunks: Vec<PlannedChunk>,
    subbatches: Vec<PlannedSubBatch>,
    requested_bytes: usize,
    stored_bytes: u64,
    decoded_bytes: usize,
    output_bytes: usize,
    conversion_bytes: usize,
    duplicate_blocks: usize,
    minimum_required_bytes: usize,
    peak_planned_live_bytes: usize,
    payload_capacity_budget_bytes: usize,
    worker_queue_capacity: usize,
    memory_info: ReadBatchMemoryInfo,
    // Drop the worker pool before its pointer target workspace. Executions
    // synchronously drain jobs, but this order is an additional teardown rail.
    worker_pool: BatchWorkerPool,
    workspace: Mutex<BatchWorkspace>,
}

impl ReadBatchPlan {
    pub const fn plan_id(&self) -> u64 {
        self.plan_id
    }

    pub const fn dataset_fingerprint(&self) -> u64 {
        self.dataset_fingerprint
    }

    pub const fn policy(&self) -> ReadPolicy {
        self.policy
    }

    pub const fn backend(&self) -> Backend {
        self.backend
    }

    pub const fn io_strategy(&self) -> IoStrategy {
        self.io_strategy
    }

    /// Resolved native worker ceiling retained by this reusable plan.
    pub const fn worker_count(&self) -> usize {
        self.worker_count
    }

    /// Stable reason for the resolved worker ceiling.  This is a planning
    /// decision; the execution receipt separately reports how many workers
    /// actually participated in the largest submitted phase.
    pub const fn worker_selection(&self) -> ReadWorkerSelection {
        self.worker_selection
    }

    pub const fn automatic_worker_threshold_bytes(&self) -> usize {
        AUTOMATIC_PARALLEL_OUTPUT_THRESHOLD_BYTES
    }

    /// Upper bound on independently schedulable storage/scatter work used to
    /// cap the selected worker ceiling before resource allocation.
    pub const fn worker_candidate_jobs(&self) -> usize {
        self.worker_candidate_jobs
    }

    pub fn request_count(&self) -> usize {
        self.requests.len()
    }

    pub fn request_specs(&self) -> impl ExactSizeIterator<Item = &ReadRequestSpec> {
        self.requests.iter().map(|request| &request.spec)
    }

    pub fn unique_blocks(&self) -> usize {
        self.chunks.len()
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
    /// bytes. Valid plans always contain at least one nonempty request, so
    /// this is always `Some`.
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

    pub fn subbatch_count(&self) -> usize {
        self.subbatches.len()
    }

    /// Minimum budget that can contain the largest connected request/chunk
    /// component plus every other retained requested-capacity resource without
    /// repeating source work or splitting a request.
    pub const fn minimum_required_bytes(&self) -> usize {
        self.minimum_required_bytes
    }

    pub const fn peak_planned_live_bytes(&self) -> usize {
        self.peak_planned_live_bytes
    }

    /// Exact stack reservation requested for persistent native workers.
    pub const fn worker_stack_bytes(&self) -> usize {
        self.memory_info.worker_stack_bytes
    }

    /// Item capacity of each retained shared jobs/results queue. Controller-
    /// only plans retain no worker queues and report zero.
    pub const fn worker_queue_capacity(&self) -> usize {
        self.worker_queue_capacity
    }

    /// Portion of the total retained-host requested-byte budget available for
    /// deterministic sub-batch packing after fixed retained resources have
    /// been charged. The arena may require less than this limit.
    pub const fn payload_budget_bytes(&self) -> usize {
        self.payload_capacity_budget_bytes
    }

    pub const fn memory_info(&self) -> ReadBatchMemoryInfo {
        self.memory_info
    }

    pub const fn retained_host_requested_bytes_budget(&self) -> usize {
        self.policy.memory_budget_bytes
    }
}
