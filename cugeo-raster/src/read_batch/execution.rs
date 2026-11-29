// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) fn read_many_into(
    source: &RasterSource,
    plan: &ReadBatchPlan,
    requests: &mut [ReadRequest<'_>],
    results: &mut [ReadResult],
    cancellation: Option<&ReadCancellation>,
) -> Result<ReadBatchReceipt> {
    // One reusable plan owns one bounded arena. Locking serializes concurrent
    // executions of the same plan; callers use distinct plans for concurrency.
    let mut workspace = plan
        .workspace
        .lock()
        .map_err(|_| Error::Internal("read-many reusable workspace is poisoned".into()))?;
    // Refill plan-retained vectors during full preflight so a successful
    // execution performs no Rust heap allocation and no allocator failure can
    // occur after an earlier atomic subbatch has committed.
    preflight(source, plan, requests, results.len(), &mut workspace)?;
    let mut metrics = ExecutionMetrics::default();
    for (result, request) in results.iter_mut().zip(&plan.requests) {
        *result = request.initial_result(plan.io_strategy);
    }

    for subbatch in &plan.subbatches {
        if cancellation.is_some_and(ReadCancellation::is_cancelled) {
            for result in results
                .iter_mut()
                .filter(|value| value.status == ReadStatus::Pending)
            {
                result.status = ReadStatus::Cancelled;
            }
            return Ok(make_receipt(
                plan,
                results,
                ReadBatchCompletion::Cancelled,
                metrics,
                None,
            ));
        }

        // The controller performs cache probes and/or scatter for every
        // started subbatch. A pre-cancelled execution reports zero; once a
        // subbatch starts, both success and failure receipts report at least
        // this one participating native execution thread.
        metrics.worker_count = metrics.worker_count.max(1);
        metrics.active_payload_high_water_bytes = metrics
            .active_payload_high_water_bytes
            .max(subbatch.live_bytes);

        let (materialized_metrics, pending_scatter) =
            match materialize_subbatch(source, plan, subbatch, &mut workspace, &mut metrics) {
                Ok(metrics) => metrics,
                Err(error) => {
                    for index in &subbatch.request_indices {
                        results[*index].status = ReadStatus::Failed;
                    }
                    return Ok(make_receipt(
                        plan,
                        results,
                        ReadBatchCompletion::Failed,
                        metrics,
                        Some(error),
                    ));
                }
            };
        // Every potentially failing metric calculation happens before this
        // subbatch enters its infallible scatter/commit phase.
        let mut committed_metrics =
            match prepare_committed_metrics(metrics, plan, subbatch, materialized_metrics) {
                Ok(metrics) => metrics,
                Err(failure) => {
                    for index in &subbatch.request_indices {
                        results[*index].status = ReadStatus::Failed;
                    }
                    return Ok(make_receipt(
                        plan,
                        results,
                        ReadBatchCompletion::Failed,
                        metrics,
                        Some(failure),
                    ));
                }
            };
        let scatter_started = Instant::now();
        let scatter_shards = subbatch.parallel_scatter_shards();
        if scatter_shards.is_empty() {
            for (position, chunk_index) in subbatch.chunk_indices.iter().copied().enumerate() {
                scatter_chunk(
                    &plan.chunks[chunk_index],
                    &workspace.materialized[position],
                    &workspace.arena,
                    &workspace.destinations,
                );
            }
        } else {
            let scatter_result = if let Some(pending_scatter) = pending_scatter {
                pending_scatter.finish()
            } else {
                plan.worker_pool.scatter_shards(
                    &plan.chunks,
                    &subbatch.chunk_indices,
                    &workspace.materialized,
                    &workspace.arena,
                    &workspace.destinations,
                    scatter_shards,
                )
            };
            match scatter_result {
                Ok(worker_count) => {
                    committed_metrics.worker_count =
                        committed_metrics.worker_count.max(worker_count);
                }
                Err(failure) => {
                    metrics.scatter_conversion_time_ns = metrics
                        .scatter_conversion_time_ns
                        .saturating_add(elapsed_ns(scatter_started));
                    for index in &subbatch.request_indices {
                        results[*index].status = ReadStatus::Failed;
                    }
                    return Ok(make_receipt(
                        plan,
                        results,
                        ReadBatchCompletion::Failed,
                        metrics,
                        Some(failure),
                    ));
                }
            }
        }
        committed_metrics.scatter_conversion_time_ns = committed_metrics
            .scatter_conversion_time_ns
            .saturating_add(elapsed_ns(scatter_started));
        metrics = committed_metrics;
        for request_index in &subbatch.request_indices {
            let planned = &plan.requests[*request_index];
            let result = &mut results[*request_index];
            result.status = ReadStatus::Completed;
            result.io_strategy = if planned
                .chunk_indices
                .iter()
                .all(|chunk_index| workspace.cache_hit_by_chunk[*chunk_index] != 0)
            {
                IoStrategy::BoundedChunkCache
            } else {
                plan.io_strategy
            };
            result.output_bytes = planned.requested_bytes;
            result.conversion_bytes = planned.conversion_bytes;
        }
        #[cfg(test)]
        wait_at_test_subbatch_barrier(plan.plan_id);
    }

    Ok(make_receipt(
        plan,
        results,
        ReadBatchCompletion::Complete,
        metrics,
        None,
    ))
}

#[cfg(test)]
fn wait_at_test_subbatch_barrier(plan_id: u64) {
    let barrier = TEST_SUBBATCH_BARRIER
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .filter(|(target_plan_id, _)| *target_plan_id == plan_id)
        .map(|(_, barrier)| Arc::clone(barrier));
    if let Some(barrier) = barrier {
        // First rendezvous publishes completion to the test controller. The
        // second prevents execution from racing the controller's cancel.
        barrier.wait();
        barrier.wait();
    }
}

#[derive(Clone, Copy)]
struct RuntimeDestination {
    data: usize,
}

#[derive(Clone, Copy, Default)]
struct ExecutionMetrics {
    completed_requests: usize,
    worker_count: usize,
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
    active_payload_high_water_bytes: usize,
    physical_storage_range_count: usize,
}

fn prepare_committed_metrics(
    current: ExecutionMetrics,
    plan: &ReadBatchPlan,
    subbatch: &PlannedSubBatch,
    materialized: MaterializedMetrics,
) -> std::result::Result<ExecutionMetrics, BatchRuntimeFailure> {
    fn add_usize(
        left: usize,
        right: usize,
        metric: BatchMetric,
    ) -> std::result::Result<usize, BatchRuntimeFailure> {
        left.checked_add(right)
            .ok_or(BatchRuntimeFailure::MetricOverflow(metric))
    }

    let requested = subbatch
        .request_indices
        .iter()
        .try_fold(0usize, |total, index| {
            add_usize(
                total,
                plan.requests[*index].requested_bytes,
                BatchMetric::RequestedBytes,
            )
        })?;
    let conversion = subbatch
        .request_indices
        .iter()
        .try_fold(0usize, |total, index| {
            add_usize(
                total,
                plan.requests[*index].conversion_bytes,
                BatchMetric::ConversionBytes,
            )
        })?;
    let references = subbatch
        .request_indices
        .iter()
        .try_fold(0usize, |total, index| {
            add_usize(
                total,
                plan.requests[*index].chunk_indices.len(),
                BatchMetric::BlockReferences,
            )
        })?;
    let duplicates = references.checked_sub(subbatch.chunk_indices.len()).ok_or(
        BatchRuntimeFailure::MetricOverflow(BatchMetric::DuplicateBlocks),
    )?;

    Ok(ExecutionMetrics {
        completed_requests: add_usize(
            current.completed_requests,
            subbatch.request_indices.len(),
            BatchMetric::CompletedRequests,
        )?,
        worker_count: current.worker_count.max(materialized.worker_count),
        system_calls: current.system_calls,
        storage_read_time_ns: current.storage_read_time_ns,
        decode_endian_predictor_time_ns: current.decode_endian_predictor_time_ns,
        scatter_conversion_time_ns: current.scatter_conversion_time_ns,
        unique_blocks: add_usize(
            current.unique_blocks,
            subbatch.chunk_indices.len(),
            BatchMetric::UniqueBlocks,
        )?,
        duplicate_blocks: add_usize(
            current.duplicate_blocks,
            duplicates,
            BatchMetric::DuplicateBlocks,
        )?,
        requested_bytes: add_usize(
            current.requested_bytes,
            requested,
            BatchMetric::RequestedBytes,
        )?,
        stored_bytes: current
            .stored_bytes
            .checked_add(materialized.stored_bytes)
            .ok_or(BatchRuntimeFailure::MetricOverflow(
                BatchMetric::StoredBytes,
            ))?,
        decoded_bytes: add_usize(
            current.decoded_bytes,
            materialized.decoded_bytes,
            BatchMetric::DecodedBytes,
        )?,
        output_bytes: add_usize(current.output_bytes, requested, BatchMetric::OutputBytes)?,
        conversion_bytes: add_usize(
            current.conversion_bytes,
            conversion,
            BatchMetric::ConversionBytes,
        )?,
        cache_hits: add_usize(
            current.cache_hits,
            materialized.cache_hits,
            BatchMetric::CacheHits,
        )?,
        subbatch_count: add_usize(current.subbatch_count, 1, BatchMetric::Subbatches)?,
        active_payload_high_water_bytes: current.active_payload_high_water_bytes,
        physical_storage_range_count: current.physical_storage_range_count,
    })
}

fn make_receipt(
    plan: &ReadBatchPlan,
    results: &[ReadResult],
    completion: ReadBatchCompletion,
    metrics: ExecutionMetrics,
    failure: Option<BatchRuntimeFailure>,
) -> ReadBatchReceipt {
    let completed_prefix_count = results
        .iter()
        .take_while(|result| result.status == ReadStatus::Completed)
        .count();
    let cancelled_requests = results
        .iter()
        .filter(|result| result.status == ReadStatus::Cancelled)
        .count();
    let failed_requests = results
        .iter()
        .filter(|result| result.status == ReadStatus::Failed)
        .count();
    let io_strategy = if metrics.unique_blocks != 0 && metrics.cache_hits == metrics.unique_blocks {
        IoStrategy::BoundedChunkCache
    } else {
        plan.io_strategy
    };
    ReadBatchReceipt {
        plan_id: plan.plan_id,
        completion,
        backend: plan.backend,
        io_strategy,
        worker_count: metrics.worker_count,
        request_count: plan.requests.len(),
        completed_requests: metrics.completed_requests,
        completed_prefix_count,
        cancelled_requests,
        failed_requests,
        system_calls: metrics.system_calls,
        storage_read_time_ns: metrics.storage_read_time_ns,
        decode_endian_predictor_time_ns: metrics.decode_endian_predictor_time_ns,
        scatter_conversion_time_ns: metrics.scatter_conversion_time_ns,
        unique_blocks: metrics.unique_blocks,
        duplicate_blocks: metrics.duplicate_blocks,
        requested_bytes: metrics.requested_bytes,
        stored_bytes: metrics.stored_bytes,
        decoded_bytes: metrics.decoded_bytes,
        output_bytes: metrics.output_bytes,
        conversion_bytes: metrics.conversion_bytes,
        cache_hits: metrics.cache_hits,
        subbatch_count: metrics.subbatch_count,
        peak_planned_live_bytes: plan.peak_planned_live_bytes,
        active_payload_high_water_bytes: metrics.active_payload_high_water_bytes,
        transient_host_high_water_bytes: 0,
        retained_plan_requested_bytes: plan.memory_info.total_retained_host_requested_bytes,
        retained_allocation_count: plan.memory_info.retained_allocation_count,
        execution_allocation_count: 0,
        execution_allocation_bytes: 0,
        physical_storage_range_count: metrics.physical_storage_range_count,
        codec_scratch_bytes: plan.memory_info.codec_scratch_bytes,
        failure_message: failure.map(FixedFailureMessage::from_failure),
    }
}

fn preflight(
    source: &RasterSource,
    plan: &ReadBatchPlan,
    requests: &[ReadRequest<'_>],
    result_count: usize,
    workspace: &mut BatchWorkspace,
) -> Result<()> {
    if source.batch_dataset_id() != plan.dataset_id
        || source.batch_dataset_fingerprint() != plan.dataset_fingerprint
    {
        return Err(Error::InvalidArgument(
            "read-many plan belongs to a different dataset instance or image family".into(),
        ));
    }
    if requests.len() != plan.requests.len() || result_count != plan.requests.len() {
        return Err(Error::InvalidArgument(format!(
            "read-many execution requires exactly {} requests and results",
            plan.requests.len()
        )));
    }
    workspace.destinations.clear();
    for (index, (request, planned)) in requests.iter().zip(&plan.requests).enumerate() {
        let destination = planned.spec.destination;
        if request.request_id != planned.spec.request_id
            || request.image_index != planned.spec.image_index
            || request.window != planned.spec.window
            || request.destination.width() != destination.width
            || request.destination.height() != destination.height
            || request.destination.bands() != destination.bands
            || request.destination.sample_type() != destination.sample_type
            || request.destination.row_stride() != destination.row_stride_bytes
            || request.destination.pixel_stride() != destination.pixel_stride_bytes
            || request.destination.band_stride() != destination.band_stride_bytes
        {
            return Err(Error::InvalidArgument(format!(
                "read-many execution request {index} does not match plan identity/schema"
            )));
        }
        let start = request.destination.as_ptr() as usize;
        if start == 0 {
            return Err(Error::Buffer(format!(
                "read-many execution request {index} has a null destination"
            )));
        }
        if request.destination.extent_bytes() < destination.required_extent_bytes {
            return Err(Error::Buffer(format!(
                "read-many execution request {index} destination extent is smaller than the planned minimum"
            )));
        }
        let _ = start
            .checked_add(destination.required_extent_bytes)
            .ok_or_else(|| {
                Error::Buffer(format!(
                    "read-many execution request {index} destination address range overflows"
                ))
            })?;
        workspace
            .destinations
            .push(RuntimeDestination { data: start });
    }
    Ok(())
}
