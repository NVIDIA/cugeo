// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) fn plan_reads(
    source: &RasterSource,
    specs: &[ReadRequestSpec],
    policy: ReadPolicy,
) -> Result<ReadBatchPlan> {
    plan_reads_impl(
        source,
        specs,
        policy,
        #[cfg(test)]
        ScatterValidationMode::Pairwise,
    )
}

#[cfg(test)]
fn plan_reads_with_scatter_validation(
    source: &RasterSource,
    specs: &[ReadRequestSpec],
    policy: ReadPolicy,
    scatter_validation: ScatterValidationMode,
) -> Result<ReadBatchPlan> {
    plan_reads_impl(source, specs, policy, scatter_validation)
}

fn plan_reads_impl(
    source: &RasterSource,
    specs: &[ReadRequestSpec],
    policy: ReadPolicy,
    #[cfg(test)] scatter_validation: ScatterValidationMode,
) -> Result<ReadBatchPlan> {
    if specs.is_empty() {
        return Err(Error::InvalidArgument(
            "read-many request array must be non-empty".into(),
        ));
    }
    if policy.memory_budget_bytes == 0 {
        return Err(Error::InvalidArgument(
            "read-many memory budget must be nonzero".into(),
        ));
    }
    let request_schedule_lower_bound = retained_request_schedule_lower_bound(specs.len())?;
    if request_schedule_lower_bound > policy.memory_budget_bytes {
        return Err(Error::ResourceLimit(format!(
            "read-many retained request schedule needs at least {request_schedule_lower_bound} requested bytes but budget is {}",
            policy.memory_budget_bytes
        )));
    }

    planning_allocation_checkpoint(PlanningAllocationStage::RequestIds)?;
    let mut request_ids = HashSet::new();
    request_ids
        .try_reserve(specs.len())
        .map_err(|_| Error::ResourceLimit("read-many request-id schedule is too large".into()))?;
    planning_allocation_checkpoint(PlanningAllocationStage::Requests)?;
    let mut requests = Vec::new();
    requests
        .try_reserve_exact(specs.len())
        .map_err(|_| Error::ResourceLimit("read-many request count is too large".into()))?;
    let mut chunks = Vec::<PlannedChunk>::new();
    let mut chunk_lookup = HashMap::<ChunkKey, usize>::new();
    let byte_order = source.dataset_info().byte_order();

    for (request_index, spec) in specs.iter().enumerate() {
        if !request_ids.insert(spec.request_id) {
            return Err(Error::InvalidArgument(format!(
                "duplicate read-many request id {}",
                spec.request_id
            )));
        }
        let image = source.batch_image(spec.image_index)?;
        if let Some(reason) = host_read_unsupported_reason(image) {
            return Err(Error::Unsupported(reason));
        }
        let sample_type = image.sample_type.ok_or_else(|| {
            Error::Unsupported("native TIFF batch image has no supported sample type".into())
        })?;
        let destination = spec.destination;
        if (destination.width, destination.height, destination.bands)
            != (spec.window.width(), spec.window.height(), image.bands)
        {
            return Err(Error::InvalidArgument(format!(
                "read-many request {} destination shape or bands do not match its TIFF window",
                spec.request_id
            )));
        }
        validate_window(image.width, image.height, spec.window)?;

        let block_width = image.tile_width.unwrap_or(image.width);
        let block_height = image.tile_height.unwrap_or_else(|| {
            image
                .rows_per_strip
                .unwrap_or(image.height)
                .min(image.height)
        });
        if block_width == 0 || block_height == 0 {
            return Err(Error::Io("TIFF batch chunk dimensions are zero".into()));
        }
        let blocks_across = image.width.div_ceil(block_width);
        let blocks_down = image.height.div_ceil(block_height);
        let blocks_per_plane = blocks_across
            .checked_mul(blocks_down)
            .ok_or_else(|| Error::Io("TIFF batch chunk grid overflows size_t".into()))?;
        let planes = if image.planar_configuration == 2 {
            image.bands
        } else {
            1
        };
        let expected_chunks = blocks_per_plane
            .checked_mul(planes)
            .ok_or_else(|| Error::Io("TIFF batch chunk count overflows size_t".into()))?;
        if image.chunk_offsets.len() != expected_chunks
            || image.chunk_byte_counts.len() != expected_chunks
        {
            return Err(Error::Io(format!(
                "TIFF declares {} offsets and {} byte counts; expected {expected_chunks}",
                image.chunk_offsets.len(),
                image.chunk_byte_counts.len()
            )));
        }

        let x0 = spec.window.x() / block_width;
        let x1 = (spec.window.x() + spec.window.width() - 1) / block_width;
        let y0 = spec.window.y() / block_height;
        let y1 = (spec.window.y() + spec.window.height() - 1) / block_height;
        let request_chunk_count = (x1 - x0 + 1)
            .checked_mul(y1 - y0 + 1)
            .and_then(|value| value.checked_mul(planes))
            .ok_or_else(|| {
                Error::ResourceLimit("read-many request chunk count overflows".into())
            })?;
        let mut request_chunk_indices = reserve_bookkeeping(
            request_chunk_count,
            PlanningAllocationStage::RequestChunks,
            "request chunk schedule",
        )?;
        let mut request_stored_bytes = 0u64;
        let mut request_decoded_bytes = 0usize;
        for plane in 0..planes {
            for block_y in y0..=y1 {
                for block_x in x0..=x1 {
                    let chunk_index = plane * blocks_per_plane + block_y * blocks_across + block_x;
                    let key = ChunkKey {
                        image_index: spec.image_index,
                        chunk_index,
                    };
                    let source_x = block_x * block_width;
                    let source_y = block_y * block_height;
                    let actual_width = block_width.min(image.width - source_x);
                    let actual_height = block_height.min(image.height - source_y);
                    let stored_width = if image.is_tiled() {
                        block_width
                    } else {
                        image.width
                    };
                    let stored_height = if image.is_tiled() {
                        block_height
                    } else {
                        actual_height
                    };
                    let samples_per_pixel = if image.planar_configuration == 2 {
                        1
                    } else {
                        image.bands
                    };
                    let decoded_bytes = stored_width
                        .checked_mul(stored_height)
                        .and_then(|value| value.checked_mul(samples_per_pixel))
                        .and_then(|value| value.checked_mul(sample_type.size()))
                        .ok_or_else(|| {
                            Error::Io("TIFF batch decoded chunk size overflows".into())
                        })?;
                    let stored_bytes = usize::try_from(image.chunk_byte_counts[chunk_index])
                        .map_err(|_| Error::Io("TIFF batch chunk size exceeds size_t".into()))?;
                    if stored_bytes > MAX_BATCH_CHUNK_BYTES {
                        return Err(Error::Unsupported(format!(
                            "TIFF batch chunk is {stored_bytes} bytes; limit is {MAX_BATCH_CHUNK_BYTES}"
                        )));
                    }
                    if image.compression == 1 && stored_bytes < decoded_bytes {
                        return Err(Error::Io(format!(
                            "TIFF chunk {chunk_index} declares {stored_bytes} bytes but its decoded row layout requires {decoded_bytes}"
                        )));
                    }
                    if image.compression != 1 && stored_bytes == 0 {
                        return Err(Error::Io(format!(
                            "TIFF compressed chunk {chunk_index} has zero stored bytes"
                        )));
                    }
                    let predictor_row_bytes = floating_predictor_row_bytes(
                        image.predictor,
                        sample_type,
                        image.planar_configuration == 2,
                        image.bands,
                        stored_width,
                    )?;
                    if decoded_bytes > MAX_BATCH_CHUNK_BYTES
                        || decoded_bytes
                            .checked_add(1)
                            .and_then(|value| value.checked_add(predictor_row_bytes))
                            .is_none()
                    {
                        return Err(Error::Unsupported(format!(
                            "TIFF batch decoded chunk is {decoded_bytes} bytes; limit is {MAX_BATCH_CHUNK_BYTES}"
                        )));
                    }
                    let file_offset = image.chunk_offsets[chunk_index];
                    let file_end = file_offset
                        .checked_add(stored_bytes as u64)
                        .ok_or_else(|| Error::Io("TIFF batch chunk range overflows".into()))?;
                    if file_end > source.dataset_info().file_size() {
                        return Err(Error::Io(format!(
                            "TIFF chunk {chunk_index} range {file_offset}..{file_end} exceeds file length {}",
                            source.dataset_info().file_size()
                        )));
                    }
                    let consumer = ChunkConsumer {
                        request_index,
                        plane,
                        source_x,
                        source_y,
                        intersect_x0: source_x.max(spec.window.x()),
                        intersect_x1: (source_x + actual_width)
                            .min(spec.window.x() + spec.window.width()),
                        intersect_y0: source_y.max(spec.window.y()),
                        intersect_y1: (source_y + actual_height)
                            .min(spec.window.y() + spec.window.height()),
                    };
                    let planned_index = if let Some(index) = chunk_lookup.get(&key).copied() {
                        reserve_more(
                            &mut chunks[index].consumers,
                            1,
                            PlanningAllocationStage::ChunkConsumers,
                            "chunk consumer schedule",
                        )?;
                        chunks[index].consumers.push(consumer);
                        index
                    } else {
                        let index = chunks.len();
                        reserve_more(
                            &mut chunks,
                            1,
                            PlanningAllocationStage::UniqueChunks,
                            "unique chunk schedule",
                        )?;
                        if chunk_lookup.capacity().saturating_sub(chunk_lookup.len()) < 1 {
                            planning_allocation_checkpoint(PlanningAllocationStage::ChunkLookup)?;
                        }
                        chunk_lookup.try_reserve(1).map_err(|_| {
                            Error::ResourceLimit("read-many chunk lookup is too large".into())
                        })?;
                        let mut consumers = reserve_bookkeeping(
                            1,
                            PlanningAllocationStage::ChunkConsumers,
                            "initial chunk consumer schedule",
                        )?;
                        consumers.push(consumer);
                        chunks.push(PlannedChunk {
                            key,
                            file_offset,
                            stored_bytes,
                            decoded_bytes,
                            compression: image.compression,
                            endian: source.batch_endian(),
                            staging_offset: 0,
                            staging_bytes: 0,
                            physical_staging_offset: 0,
                            stored_width,
                            stored_height,
                            sample_type,
                            bands: image.bands,
                            planar_separate: image.planar_configuration == 2,
                            endian_conversion: needs_endian_conversion(byte_order, sample_type),
                            predictor: image.predictor,
                            consumers,
                            scatter_ops: Vec::new(),
                            scatter_bytes: 0,
                            slabs: Vec::new(),
                            selected_bytes: 0,
                        });
                        chunk_lookup.insert(key, index);
                        index
                    };
                    request_chunk_indices.push(planned_index);
                    let request_selected_bytes = consumer_selected_bytes(
                        chunks[planned_index]
                            .consumers
                            .last()
                            .expect("consumer was added"),
                        stored_width,
                        image.bands,
                        image.planar_configuration == 2,
                        sample_type.size(),
                    )?;
                    let request_stored_charge = if image.compression == 1 {
                        request_selected_bytes as u64
                    } else {
                        stored_bytes as u64
                    };
                    let request_decoded_charge = if image.compression == 1 {
                        request_selected_bytes
                    } else {
                        decoded_bytes
                    };
                    request_stored_bytes = request_stored_bytes
                        .checked_add(request_stored_charge)
                        .ok_or_else(|| {
                            Error::Io("read-many request stored bytes overflow".into())
                        })?;
                    request_decoded_bytes = request_decoded_bytes
                        .checked_add(request_decoded_charge)
                        .ok_or_else(|| {
                            Error::Io("read-many request decoded bytes overflow".into())
                        })?;
                }
            }
        }
        let requested_bytes = spec
            .window
            .width()
            .checked_mul(spec.window.height())
            .and_then(|value| value.checked_mul(image.bands))
            .and_then(|value| value.checked_mul(destination.sample_type.size()))
            .ok_or_else(|| {
                Error::ResourceLimit("read-many requested output bytes overflow".into())
            })?;
        let source_layout = if image.planar_configuration == 2 {
            LayoutClass::Bsq
        } else {
            LayoutClass::Bip
        };
        let conversion_bytes = if destination.sample_type != sample_type
            || needs_endian_conversion(byte_order, sample_type)
            || (image.bands > 1 && destination.layout != source_layout)
        {
            requested_bytes
        } else {
            0
        };
        requests.push(PlannedRequest {
            spec: spec.clone(),
            chunk_indices: request_chunk_indices,
            requested_bytes,
            stored_bytes: request_stored_bytes,
            decoded_bytes: request_decoded_bytes,
            conversion_bytes,
        });
    }

    chunks = exact_requested_vec(
        chunks,
        PlanningAllocationStage::UniqueChunks,
        "unique chunk schedule",
    )?;
    let transient_slab_count = chunks.iter().try_fold(0usize, |chunk_total, chunk| {
        chunk
            .consumers
            .iter()
            .try_fold(chunk_total, |consumer_total, consumer| {
                consumer_total
                    .checked_add(consumer_planned_slab_count(
                        consumer,
                        chunk.stored_width,
                        chunk.bands,
                        chunk.planar_separate,
                        chunk.sample_type.size(),
                    )?)
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many transient slab count overflows".into())
                    })
            })
    })?;
    let transient_slab_bytes = checked_product(
        transient_slab_count,
        size_of::<Range<usize>>() + 2 * size_of::<PlannedSlab>(),
        "transient slab planning bytes",
    )?;
    if transient_slab_bytes > policy.memory_budget_bytes {
        return Err(Error::ResourceLimit(format!(
            "read-many transient slab planning needs {transient_slab_bytes} requested bytes but budget is {}",
            policy.memory_budget_bytes
        )));
    }
    for chunk in &mut chunks {
        chunk.consumers = exact_requested_vec(
            std::mem::take(&mut chunk.consumers),
            PlanningAllocationStage::ChunkConsumers,
            "chunk consumer schedule",
        )?;
        chunk.finalize_staging_slabs()?;
        chunk.finalize_scatter_ops(&requests)?;
    }
    #[cfg(test)]
    validate_disjoint_scatter_chunks(&chunks, requests.len(), scatter_validation)?;
    #[cfg(not(test))]
    validate_disjoint_scatter_chunks_pairwise(&chunks)?;

    let total_slabs = chunks.iter().try_fold(0usize, |total, chunk| {
        total
            .checked_add(chunk.slabs.len())
            .ok_or_else(|| Error::ResourceLimit("read-many slab schedule count overflows".into()))
    })?;
    let requested_bytes = checked_sum_usize(requests.iter().map(|value| value.requested_bytes))?;
    let output_bytes = requested_bytes;
    let maximum_jobs = chunks.len().max(total_slabs);
    let (worker_ceiling, worker_selection) = resolved_worker_count(policy, output_bytes);
    let worker_count = worker_ceiling.min(maximum_jobs.max(1));
    // Parallel reads and their destination-atomic scatter shards are published
    // together. Keeping both phases in one bounded FIFO lets workers advance
    // directly to the already queued gate wait instead of parking and needing
    // a second scheduler wakeup for every subbatch.
    let worker_queue_capacity = if worker_count > 1 {
        maximum_jobs.checked_add(worker_count).ok_or_else(|| {
            Error::ResourceLimit("read-many worker queue capacity overflows".into())
        })?
    } else {
        0
    };
    let schedule_bytes =
        retained_schedule_requested_bytes(&requests, &chunks, specs.len(), worker_count)?;
    let codec_requirements = chunks.iter().fold(
        PortableCodecRequirements::default(),
        |mut requirements, chunk| {
            requirements.include(chunk.compression);
            requirements
        },
    );
    let codec_owner_state_bytes = codec_requirements.owner_state_requested_bytes();
    let codec_owner_allocation_count = codec_requirements.owner_state_allocation_count();
    let workspace_io_scratch_bytes =
        workspace_io_scratch_requested_bytes(chunks.len(), total_slabs, requests.len())?
            .checked_add(codec_owner_state_bytes)
            .ok_or_else(|| {
                Error::ResourceLimit("read-many codec owner state bytes overflow".into())
            })?;
    let worker_stack_bytes = if worker_count > 1 {
        checked_product(worker_count, BATCH_WORKER_STACK_BYTES, "worker stack bytes")?
    } else {
        0
    };
    let worker_queue_requested_bytes = if worker_count > 1 {
        checked_product(
            worker_queue_capacity,
            size_of::<BoundedQueueSlot<BatchWorkerWork>>()
                .checked_add(size_of::<BoundedQueueSlot<BatchWorkerResult>>())
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many worker queue item size overflows".into())
                })?,
            "worker queue requested bytes",
        )?
    } else {
        0
    };
    let fixed_retained_requested_bytes = checked_sum_usize(
        [
            schedule_bytes,
            workspace_io_scratch_bytes,
            worker_stack_bytes,
            worker_queue_requested_bytes,
        ]
        .into_iter(),
    )?;
    let components = connected_components(&requests, &chunks)?;
    let minimum_payload_bytes = components
        .iter()
        .map(|component| component.live_bytes)
        .max()
        .unwrap_or(0);
    let full_payload_bytes = chunks.iter().try_fold(0usize, |total, chunk| {
        total
            .checked_add(chunk.live_bytes()?)
            .ok_or_else(|| Error::ResourceLimit("read-many full payload bytes overflow".into()))
    })?;
    let required_payload_bytes = if policy.allow_sub_batches {
        minimum_payload_bytes
    } else {
        full_payload_bytes
    };
    let minimum_required_bytes = fixed_retained_requested_bytes
        .checked_add(required_payload_bytes)
        .ok_or_else(|| Error::ResourceLimit("read-many minimum retained bytes overflow".into()))?;
    if policy.memory_budget_bytes < minimum_required_bytes {
        return Err(Error::ResourceLimit(format!(
            "read-many retained plan needs at least {minimum_required_bytes} requested bytes (fixed {fixed_retained_requested_bytes}, payload {required_payload_bytes}) but budget is {}",
            policy.memory_budget_bytes
        )));
    }
    let payload_capacity_budget_bytes = policy
        .memory_budget_bytes
        .checked_sub(fixed_retained_requested_bytes)
        .ok_or_else(|| {
            Error::ResourceLimit("read-many retained fixed-byte charge exceeds budget".into())
        })?;
    let subbatches = build_subbatches(
        components,
        &chunks,
        requests.len(),
        payload_capacity_budget_bytes,
        policy.allow_sub_batches,
        worker_count,
    )?;
    let peak_planned_live_bytes = subbatches
        .iter()
        .map(|batch| batch.live_bytes)
        .max()
        .unwrap_or(0);
    let total_references = requests.iter().try_fold(0usize, |total, request| {
        total
            .checked_add(request.chunk_indices.len())
            .ok_or_else(|| Error::Io("read-many block reference count overflows".into()))
    })?;
    let conversion_bytes = checked_sum_usize(requests.iter().map(|value| value.conversion_bytes))?;
    let stored_bytes = chunks.iter().try_fold(0u64, |total, chunk| {
        total
            .checked_add(chunk.selected_bytes as u64)
            .ok_or_else(|| Error::Io("read-many stored bytes overflow".into()))
    })?;
    let decoded_bytes = checked_sum_usize(chunks.iter().map(|value| {
        if value.compression == 1 {
            value.selected_bytes
        } else {
            value.decoded_bytes
        }
    }))?;

    let workspace = allocate_workspace(
        peak_planned_live_bytes,
        chunks.len(),
        total_slabs,
        chunks.len(),
        requests.len(),
        codec_requirements,
    )?;
    let worker_pool = BatchWorkerPool::new(
        source.batch_file_reader()?,
        worker_count,
        worker_queue_capacity,
    )?;
    let (
        peak_encoded_staging_bytes,
        peak_endian_conversion_scratch_bytes,
        payload_codec_scratch_bytes,
    ) = peak_payload_parts(&subbatches, &chunks)?;
    let codec_scratch_bytes = payload_codec_scratch_bytes
        .checked_add(codec_owner_state_bytes)
        .ok_or_else(|| Error::ResourceLimit("read-many codec scratch bytes overflow".into()))?;
    let total_retained_host_requested_bytes = fixed_retained_requested_bytes
        .checked_add(peak_planned_live_bytes)
        .ok_or_else(|| {
            Error::ResourceLimit("read-many retained requested bytes overflow".into())
        })?;
    debug_assert!(total_retained_host_requested_bytes <= policy.memory_budget_bytes);
    let (chunk_cache_capacity_bytes, chunk_cache_resident_bytes) =
        source.batch_cache_memory_bytes();
    let retained_allocation_count = retained_requested_resource_count(
        &requests,
        &chunks,
        &subbatches,
        worker_count,
        !workspace.arena.is_empty(),
        codec_owner_allocation_count,
    )?;
    let memory_info = ReadBatchMemoryInfo {
        payload_arena_required_bytes: peak_planned_live_bytes,
        payload_arena_alignment_bytes: align_of::<u8>(),
        peak_encoded_staging_bytes,
        peak_endian_conversion_scratch_bytes,
        codec_scratch_bytes,
        schedule_bytes,
        workspace_io_scratch_bytes,
        worker_stack_bytes,
        worker_queue_requested_bytes,
        total_retained_host_requested_bytes,
        retained_allocation_count,
        worker_stack_count: if worker_count > 1 { worker_count } else { 0 },
        chunk_cache_capacity_bytes,
        chunk_cache_resident_bytes,
        chunk_cache_high_water_bytes: chunk_cache_resident_bytes,
    };
    Ok(ReadBatchPlan {
        plan_id: NEXT_PLAN_ID.fetch_add(1, Ordering::Relaxed),
        dataset_id: source.batch_dataset_id(),
        dataset_fingerprint: source.batch_dataset_fingerprint(),
        policy,
        backend: Backend::NativeTiff,
        io_strategy: IoStrategy::BoundedChunkStaging,
        worker_count,
        worker_selection,
        worker_candidate_jobs: maximum_jobs,
        requests,
        chunks,
        subbatches,
        requested_bytes,
        stored_bytes,
        decoded_bytes,
        output_bytes,
        conversion_bytes,
        duplicate_blocks: total_references - chunk_lookup.len(),
        minimum_required_bytes,
        peak_planned_live_bytes,
        payload_capacity_budget_bytes,
        worker_queue_capacity,
        memory_info,
        worker_pool,
        workspace: Mutex::new(workspace),
    })
}
