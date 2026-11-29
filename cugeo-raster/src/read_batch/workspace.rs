// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct BatchWorkspace {
    arena: Vec<u8>,
    cache_hit_by_chunk: Vec<u8>,
    raw: Vec<Range<usize>>,
    native: Vec<Option<Range<usize>>>,
    missing: Vec<usize>,
    io_ranges: Vec<Range<usize>>,
    io_groups: Vec<BatchIoGroup>,
    materialized: Vec<MaterializedChunk>,
    destinations: Vec<RuntimeDestination>,
    io: BatchReadScratch,
    codecs: Option<PortableTiffCodecs>,
}

impl std::fmt::Debug for BatchWorkspace {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BatchWorkspace")
            .field("arena_bytes", &self.arena.len())
            .field("bookkeeping_capacity", &self.raw.capacity())
            .finish()
    }
}

fn allocate_workspace(
    bytes: usize,
    max_subbatch_chunks: usize,
    total_slabs: usize,
    total_chunks: usize,
    request_count: usize,
    codec_requirements: PortableCodecRequirements,
) -> Result<BatchWorkspace> {
    planning_allocation_checkpoint(PlanningAllocationStage::PayloadArena)?;
    let mut arena = Vec::new();
    arena.try_reserve_exact(bytes).map_err(|_| {
        Error::ResourceLimit(format!(
            "read-many reusable workspace cannot reserve {bytes} bytes"
        ))
    })?;
    arena.resize(bytes, 0);
    let mut cache_hit_by_chunk = reserve_bookkeeping(
        total_chunks,
        PlanningAllocationStage::Workspace,
        "reusable cache-hit",
    )?;
    cache_hit_by_chunk.resize(total_chunks, 0);
    let raw = reserve_bookkeeping(
        max_subbatch_chunks,
        PlanningAllocationStage::Workspace,
        "reusable raw-range",
    )?;
    let native = reserve_bookkeeping(
        max_subbatch_chunks,
        PlanningAllocationStage::Workspace,
        "reusable decode-range",
    )?;
    let missing = reserve_bookkeeping(
        max_subbatch_chunks,
        PlanningAllocationStage::Workspace,
        "reusable missing-range",
    )?;
    let io_ranges = reserve_bookkeeping(
        total_slabs,
        PlanningAllocationStage::Workspace,
        "reusable I/O-range",
    )?;
    let io_groups = reserve_bookkeeping(
        total_slabs,
        PlanningAllocationStage::Workspace,
        "reusable I/O-group",
    )?;
    let materialized = reserve_bookkeeping(
        max_subbatch_chunks,
        PlanningAllocationStage::Workspace,
        "reusable materialized-range",
    )?;
    let destinations = reserve_bookkeeping(
        request_count,
        PlanningAllocationStage::Workspace,
        "reusable destination",
    )?;
    planning_allocation_checkpoint(PlanningAllocationStage::Workspace)?;
    let io = BatchReadScratch::new(total_slabs)?;
    let codecs = PortableTiffCodecs::new_if_needed(codec_requirements);
    Ok(BatchWorkspace {
        arena,
        cache_hit_by_chunk,
        raw,
        native,
        missing,
        io_ranges,
        io_groups,
        materialized,
        destinations,
        io,
        codecs,
    })
}

fn reserve_bookkeeping<T>(
    capacity: usize,
    stage: PlanningAllocationStage,
    kind: &str,
) -> Result<Vec<T>> {
    planning_allocation_checkpoint(stage)?;
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|_| {
        Error::ResourceLimit(format!(
            "read-many {kind} bookkeeping cannot reserve {capacity} entries"
        ))
    })?;
    Ok(values)
}

fn reserve_more<T>(
    values: &mut Vec<T>,
    additional: usize,
    stage: PlanningAllocationStage,
    kind: &str,
) -> Result<()> {
    if values.capacity().saturating_sub(values.len()) < additional {
        planning_allocation_checkpoint(stage)?;
    }
    values.try_reserve(additional).map_err(|_| {
        Error::ResourceLimit(format!(
            "read-many {kind} cannot reserve {additional} more entries"
        ))
    })
}

fn exact_requested_vec<T>(
    values: Vec<T>,
    stage: PlanningAllocationStage,
    kind: &str,
) -> Result<Vec<T>> {
    let mut exact = reserve_bookkeeping(values.len(), stage, kind)?;
    exact.extend(values);
    Ok(exact)
}

fn checked_product(count: usize, bytes: usize, kind: &str) -> Result<usize> {
    count
        .checked_mul(bytes)
        .ok_or_else(|| Error::ResourceLimit(format!("read-many {kind} overflows")))
}

fn retained_request_schedule_lower_bound(request_count: usize) -> Result<usize> {
    let per_request = checked_sum_usize(
        [
            size_of::<PlannedRequest>(),
            size_of::<PlannedSubBatch>(),
            2 * size_of::<usize>(),
            size_of::<ChunkConsumer>(),
            size_of::<PlannedScatterOp>(),
            size_of::<PlannedSlab>(),
            size_of::<RuntimeDestination>(),
        ]
        .into_iter(),
    )?;
    size_of::<ReadBatchPlan>()
        .checked_add(checked_product(
            request_count,
            per_request,
            "request schedule lower-bound bytes",
        )?)
        .ok_or_else(|| {
            Error::ResourceLimit("read-many request schedule lower bound overflows".into())
        })
}

fn retained_schedule_requested_bytes(
    requests: &[PlannedRequest],
    chunks: &[PlannedChunk],
    subbatch_capacity: usize,
    worker_count: usize,
) -> Result<usize> {
    let mut total = checked_sum_usize(
        [
            size_of::<ReadBatchPlan>(),
            checked_product(
                requests.len(),
                size_of::<PlannedRequest>(),
                "request schedule bytes",
            )?,
            checked_product(
                chunks.len(),
                size_of::<PlannedChunk>(),
                "chunk schedule bytes",
            )?,
            checked_product(
                subbatch_capacity,
                size_of::<PlannedSubBatch>(),
                "subbatch schedule bytes",
            )?,
            checked_product(
                requests.len(),
                size_of::<usize>(),
                "subbatch request-index bytes",
            )?,
            checked_product(
                chunks.len(),
                size_of::<usize>(),
                "subbatch chunk-index bytes",
            )?,
        ]
        .into_iter(),
    )?;
    for request in requests {
        total = total
            .checked_add(checked_product(
                request.chunk_indices.len(),
                size_of::<usize>(),
                "request chunk-index bytes",
            )?)
            .ok_or_else(|| {
                Error::ResourceLimit("read-many retained schedule bytes overflow".into())
            })?;
    }
    for chunk in chunks {
        total = checked_sum_usize(
            [
                total,
                checked_product(
                    chunk.consumers.len(),
                    size_of::<ChunkConsumer>(),
                    "chunk consumer bytes",
                )?,
                checked_product(
                    chunk.scatter_ops.len(),
                    size_of::<PlannedScatterOp>(),
                    "scatter schedule bytes",
                )?,
                checked_product(
                    chunk.slabs.len(),
                    size_of::<PlannedSlab>(),
                    "slab schedule bytes",
                )?,
            ]
            .into_iter(),
        )?;
    }
    if worker_count > 1 {
        total = checked_sum_usize(
            [
                total,
                checked_product(
                    worker_count,
                    size_of::<JoinHandle<()>>(),
                    "worker handle bytes",
                )?,
                size_of::<BatchWorkerShared>(),
            ]
            .into_iter(),
        )?;
    }
    Ok(total)
}

fn workspace_io_scratch_requested_bytes(
    total_chunks: usize,
    total_slabs: usize,
    request_count: usize,
) -> Result<usize> {
    let mut total = checked_sum_usize(
        [
            checked_product(total_chunks, size_of::<u8>(), "cache-hit workspace bytes")?,
            checked_product(
                total_chunks,
                size_of::<Range<usize>>(),
                "raw-range workspace bytes",
            )?,
            checked_product(
                total_chunks,
                size_of::<Option<Range<usize>>>(),
                "native-range workspace bytes",
            )?,
            checked_product(
                total_chunks,
                size_of::<usize>(),
                "missing-index workspace bytes",
            )?,
            checked_product(
                total_slabs,
                size_of::<Range<usize>>(),
                "I/O-range workspace bytes",
            )?,
            checked_product(
                total_slabs,
                size_of::<BatchIoGroup>(),
                "I/O-group workspace bytes",
            )?,
            checked_product(
                total_chunks,
                size_of::<MaterializedChunk>(),
                "materialized workspace bytes",
            )?,
            checked_product(
                request_count,
                size_of::<RuntimeDestination>(),
                "destination workspace bytes",
            )?,
        ]
        .into_iter(),
    )?;
    #[cfg(target_os = "linux")]
    {
        total = total
            .checked_add(checked_product(
                total_slabs,
                2 * size_of::<usize>(),
                "I/O-vector scratch bytes",
            )?)
            .ok_or_else(|| Error::ResourceLimit("read-many workspace bytes overflow".into()))?;
    }
    Ok(total)
}

fn peak_payload_parts(
    subbatches: &[PlannedSubBatch],
    chunks: &[PlannedChunk],
) -> Result<(usize, usize, usize)> {
    let mut peak_encoded = 0usize;
    let mut peak_endian = 0usize;
    let mut peak_codec = 0usize;
    for subbatch in subbatches {
        let encoded = checked_sum_usize(
            subbatch
                .chunk_indices
                .iter()
                .map(|index| chunks[*index].staging_bytes),
        )?;
        let endian = checked_sum_usize(
            subbatch
                .chunk_indices
                .iter()
                .filter(|index| {
                    let chunk = &chunks[**index];
                    chunk.compression == 1 && chunk.endian_conversion
                })
                .map(|index| chunks[*index].staging_bytes),
        )?;
        let codec = subbatch
            .chunk_indices
            .iter()
            .filter(|index| chunks[**index].compression != 1)
            .try_fold(0usize, |total, index| {
                total
                    .checked_add(chunks[*index].codec_payload_bytes()?)
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many codec scratch bytes overflow".into())
                    })
            })?;
        debug_assert_eq!(
            encoded
                .checked_add(endian)
                .and_then(|value| value.checked_add(codec)),
            Some(subbatch.live_bytes)
        );
        peak_encoded = peak_encoded.max(encoded);
        peak_endian = peak_endian.max(endian);
        peak_codec = peak_codec.max(codec);
    }
    Ok((peak_encoded, peak_endian, peak_codec))
}

fn retained_requested_resource_count(
    requests: &[PlannedRequest],
    chunks: &[PlannedChunk],
    subbatches: &[PlannedSubBatch],
    worker_count: usize,
    has_payload_arena: bool,
    codec_owner_allocation_count: usize,
) -> Result<usize> {
    let mut count = usize::from(!requests.is_empty())
        .checked_add(usize::from(!chunks.is_empty()))
        .and_then(|value| value.checked_add(usize::from(!subbatches.is_empty())))
        .ok_or_else(|| {
            Error::ResourceLimit("read-many retained resource count overflows".into())
        })?;
    count = count
        .checked_add(
            requests
                .iter()
                .filter(|request| !request.chunk_indices.is_empty())
                .count(),
        )
        .and_then(|value| {
            value.checked_add(
                chunks
                    .iter()
                    .filter(|chunk| !chunk.consumers.is_empty())
                    .count(),
            )
        })
        .and_then(|value| {
            value.checked_add(
                chunks
                    .iter()
                    .filter(|chunk| !chunk.scatter_ops.is_empty())
                    .count(),
            )
        })
        .and_then(|value| {
            value.checked_add(
                chunks
                    .iter()
                    .filter(|chunk| !chunk.slabs.is_empty())
                    .count(),
            )
        })
        .and_then(|value| value.checked_add(subbatches.len().checked_mul(2)?))
        .ok_or_else(|| {
            Error::ResourceLimit("read-many retained resource count overflows".into())
        })?;
    // Workspace buffers: cache hits, six per-chunk/slab work vectors, two
    // destination vectors, and Linux's positional-I/O vector scratch.
    let workspace_resources = usize::from(has_payload_arena)
        + usize::from(!chunks.is_empty()) * 7
        + usize::from(!requests.is_empty()) * 2
        + if cfg!(target_os = "linux") && !chunks.is_empty() {
            1
        } else {
            0
        };
    count = count
        .checked_add(workspace_resources)
        .and_then(|value| value.checked_add(codec_owner_allocation_count))
        .ok_or_else(|| {
            Error::ResourceLimit("read-many retained resource count overflows".into())
        })?;
    if worker_count > 1 {
        // Thread-handle Vec, one stable shared-state allocation, and the two
        // fallibly reserved bounded queue payload buffers. Thread stacks are
        // counted separately.
        count = count.checked_add(4).ok_or_else(|| {
            Error::ResourceLimit("read-many retained resource count overflows".into())
        })?;
    }
    Ok(count)
}
