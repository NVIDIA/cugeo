// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Debug)]
struct MaterializedChunk {
    bytes: Range<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
struct MaterializedMetrics {
    cache_hits: usize,
    stored_bytes: u64,
    decoded_bytes: usize,
    worker_count: usize,
}

#[derive(Clone, Copy)]
struct SendMutBytes(*mut u8);

// SAFETY: the only parallel use constructs mutable slices from disjoint
// planner-owned arena ranges while the plan workspace mutex is held.
unsafe impl Send for SendMutBytes {}
unsafe impl Sync for SendMutBytes {}

impl SendMutBytes {
    unsafe fn prefix(self, length: usize) -> &'static mut [u8] {
        std::slice::from_raw_parts_mut(self.0, length)
    }
}

#[derive(Clone, Copy)]
struct BatchScatterWork {
    chunks: *const PlannedChunk,
    chunk_indices: *const usize,
    materialized: *const MaterializedChunk,
    arena: *const u8,
    destinations: *const RuntimeDestination,
    start: usize,
    end: usize,
}

impl BatchScatterWork {
    unsafe fn execute(self) {
        // The shard bounds, chunk indices, materialized ranges, raw source
        // extents, and destination extents are immutable plan/workspace data
        // validated before the scatter gate can enter RUN. This loop contains
        // no fallible operation and each worker receives one disjoint shard.
        for position in self.start..self.end {
            let chunk_index = *self.chunk_indices.add(position);
            let chunk = &*self.chunks.add(chunk_index);
            let materialized = &*self.materialized.add(position);
            scatter_chunk_raw(
                chunk,
                self.arena.add(materialized.bytes.start),
                self.destinations,
            );
        }
    }
}

fn materialize_subbatch<'a>(
    source: &RasterSource,
    plan: &'a ReadBatchPlan,
    subbatch: &PlannedSubBatch,
    workspace: &mut BatchWorkspace,
    metrics: &mut ExecutionMetrics,
) -> std::result::Result<(MaterializedMetrics, Option<BatchPendingScatter<'a>>), BatchRuntimeFailure>
{
    debug_assert!(subbatch.live_bytes <= workspace.arena.len());
    workspace.raw.clear();
    let mut cursor = 0usize;
    for chunk_index in &subbatch.chunk_indices {
        let chunk = &plan.chunks[*chunk_index];
        let end = cursor + chunk.staging_bytes;
        workspace.raw.push(cursor..end);
        cursor = end;
    }
    workspace.native.clear();
    workspace.native.resize(subbatch.chunk_indices.len(), None);
    for (position, chunk_index) in subbatch.chunk_indices.iter().copied().enumerate() {
        let chunk = &plan.chunks[chunk_index];
        if chunk.compression != 1 || chunk.endian_conversion {
            let scratch_bytes = if chunk.compression != 1 {
                chunk
                    .codec_payload_bytes()
                    .expect("compressed chunk scratch was validated by the plan")
            } else {
                chunk.staging_bytes
            };
            let end = cursor + scratch_bytes;
            workspace.native[position] = Some(cursor..end);
            cursor = end;
        }
    }
    debug_assert_eq!(cursor, subbatch.live_bytes);
    // Materialized ranges depend only on the immutable schedule. Establish
    // their final values before publishing raw pointers in the combined
    // read/scatter wave; workers cannot dereference them until the scatter
    // gate is released after decode and metric validation.
    workspace.materialized.clear();
    for (position, chunk_index) in subbatch.chunk_indices.iter().copied().enumerate() {
        let chunk = &plan.chunks[chunk_index];
        let mut bytes = workspace.native[position].clone().unwrap_or_else(|| {
            workspace.raw[position].start..workspace.raw[position].start + chunk.staging_bytes
        });
        if chunk.compression != 1 {
            bytes.end = bytes.start + chunk.decoded_bytes;
        }
        workspace.materialized.push(MaterializedChunk { bytes });
    }
    workspace.missing.clear();
    let mut pending_scatter = None;
    let mut materialized_metrics = MaterializedMetrics {
        worker_count: 1,
        ..MaterializedMetrics::default()
    };
    let storage_started = Instant::now();
    let storage_result: std::result::Result<(), BatchRuntimeFailure> = (|| {
        if source.batch_cache_capacity_bytes() == 0 {
            for (position, chunk_index) in subbatch.chunk_indices.iter().copied().enumerate() {
                workspace.cache_hit_by_chunk[chunk_index] = 0;
                workspace.missing.push(position);
            }
        } else {
            for (position, chunk_index) in subbatch.chunk_indices.iter().copied().enumerate() {
                let chunk = &plan.chunks[chunk_index];
                workspace.cache_hit_by_chunk[chunk_index] = 0;
                if let Some(bytes) =
                    source.batch_cache_get(chunk.file_offset, chunk.stored_bytes as u64)
                {
                    let cache_end = chunk.staging_offset + chunk.staging_bytes;
                    if cache_end > bytes.len() {
                        return Err(BatchRuntimeFailure::CachedChunkShort {
                            chunk_index: chunk.key.chunk_index,
                            required_end: cache_end,
                            actual_length: bytes.len(),
                        });
                    }
                    materialized_metrics.cache_hits += 1;
                    workspace.cache_hit_by_chunk[chunk_index] = 1;
                    for slab in &chunk.slabs {
                        let arena = chunk.slab_arena_range(&workspace.raw[position], slab);
                        workspace.arena[arena].copy_from_slice(&bytes[slab.source.clone()]);
                    }
                } else {
                    workspace.missing.push(position);
                }
            }
        }

        let missing_bytes =
            workspace
                .missing
                .iter()
                .try_fold(0usize, |total, position| {
                    let chunk = &plan.chunks[subbatch.chunk_indices[*position]];
                    total.checked_add(chunk.selected_bytes).ok_or(
                        BatchRuntimeFailure::MetricOverflow(BatchMetric::MissingBytes),
                    )
                })?;
        workspace.io_groups.clear();
        for position in workspace.missing.iter().copied() {
            let chunk = &plan.chunks[subbatch.chunk_indices[position]];
            for slab in &chunk.slabs {
                let arena = chunk.slab_arena_range(&workspace.raw[position], slab);
                let file_offset = chunk.slab_file_offset(slab);
                if let Some(previous) = workspace.io_groups.last_mut() {
                    if previous.file_offset + previous.arena.len() as u64 == file_offset
                        && previous.arena.end == arena.start
                    {
                        previous.arena.end = arena.end;
                        continue;
                    }
                }
                workspace
                    .io_groups
                    .push(BatchIoGroup { file_offset, arena });
            }
        }
        if plan.worker_count > 1 && missing_bytes >= PARALLEL_BATCH_MIN_BYTES {
            let scatter_shards = subbatch.parallel_scatter_shards();
            let scatter = (!scatter_shards.is_empty()).then_some(BatchScatterSubmission {
                plan_chunks: plan.chunks.as_ptr(),
                chunk_indices: subbatch.chunk_indices.as_ptr(),
                materialized: workspace.materialized.as_ptr(),
                arena: workspace.arena.as_ptr(),
                destinations: workspace.destinations.as_ptr(),
                shards: scatter_shards,
            });
            let outcome = plan.worker_pool.read_groups(
                &mut workspace.arena,
                &workspace.io_groups,
                &mut metrics.system_calls,
                scatter,
            );
            pending_scatter = outcome.pending_scatter;
            materialized_metrics.worker_count = outcome.worker_count;
            metrics.worker_count = metrics.worker_count.max(materialized_metrics.worker_count);
            metrics.physical_storage_range_count = metrics
                .physical_storage_range_count
                .checked_add(outcome.submitted_ranges)
                .ok_or(BatchRuntimeFailure::MetricOverflow(
                    BatchMetric::PhysicalStorageRanges,
                ))?;
            if let Some(error) = outcome.error {
                return Err(error);
            }
        } else {
            materialized_metrics.worker_count = usize::from(!workspace.missing.is_empty());
            metrics.worker_count = metrics.worker_count.max(materialized_metrics.worker_count);
            for group in &workspace.io_groups {
                workspace.io_ranges.clear();
                workspace.io_ranges.push(group.arena.clone());
                metrics.physical_storage_range_count =
                    metrics.physical_storage_range_count.checked_add(1).ok_or(
                        BatchRuntimeFailure::MetricOverflow(BatchMetric::PhysicalStorageRanges),
                    )?;
                source.batch_read_contiguous(
                    group.file_offset,
                    &mut workspace.arena,
                    &workspace.io_ranges,
                    &mut workspace.io,
                    &mut metrics.system_calls,
                )?;
            }
        }
        Ok(())
    })();
    metrics.storage_read_time_ns = metrics
        .storage_read_time_ns
        .saturating_add(elapsed_ns(storage_started));
    storage_result?;

    let decode_started = Instant::now();
    for (position, chunk_index) in subbatch.chunk_indices.iter().copied().enumerate() {
        let chunk = &plan.chunks[chunk_index];
        if workspace.raw[position].len() < chunk.staging_bytes {
            return Err(BatchRuntimeFailure::PlannedChunkShort {
                chunk_index: chunk.key.chunk_index,
                required_length: chunk.staging_bytes,
                actual_length: workspace.raw[position].len(),
            });
        }
        if chunk.compression != 1 {
            let raw_range = workspace.raw[position].clone();
            let native_range = workspace.native[position]
                .clone()
                .expect("compressed TIFF chunk has planned codec scratch");
            let image = source.batch_image(chunk.key.image_index).map_err(|_| {
                BatchRuntimeFailure::Codec {
                    chunk_index: chunk.key.chunk_index,
                    compression: chunk.compression,
                }
            })?;
            let BatchWorkspace { arena, codecs, .. } = &mut *workspace;
            let (raw_prefix, native_and_after) = arena.split_at_mut(native_range.start);
            let compressed = &raw_prefix[raw_range];
            let decoded = &mut native_and_after[..native_range.len()];
            codecs
                .as_mut()
                .expect("compressed plan retained its required codec owners")
                .decode_chunk_into(
                    image,
                    compressed,
                    decoded,
                    chunk.decoded_bytes,
                    chunk.stored_width,
                    chunk.stored_height,
                    chunk.endian,
                )
                .map_err(|_| BatchRuntimeFailure::Codec {
                    chunk_index: chunk.key.chunk_index,
                    compression: chunk.compression,
                })?;
            if chunk.endian_conversion {
                for sample in
                    decoded[..chunk.decoded_bytes].chunks_exact_mut(chunk.sample_type.size())
                {
                    sample.reverse();
                }
            }
        } else if let Some(native_range) = workspace.native[position].clone() {
            for slab in &chunk.slabs {
                let source_range = chunk.slab_arena_range(&workspace.raw[position], slab);
                let relative_start = source_range.start - workspace.raw[position].start;
                let destination_start = native_range.start + relative_start;
                workspace.arena.copy_within(source_range, destination_start);
                let destination_end = destination_start + slab.source.len();
                for sample in workspace.arena[destination_start..destination_end]
                    .chunks_exact_mut(chunk.sample_type.size())
                {
                    sample.reverse();
                }
            }
        }
        materialized_metrics.stored_bytes = materialized_metrics
            .stored_bytes
            .checked_add(chunk.selected_bytes as u64)
            .ok_or(BatchRuntimeFailure::MetricOverflow(
                BatchMetric::StoredBytes,
            ))?;
        materialized_metrics.decoded_bytes = materialized_metrics
            .decoded_bytes
            .checked_add(if chunk.compression == 1 {
                chunk.selected_bytes
            } else {
                chunk.decoded_bytes
            })
            .ok_or(BatchRuntimeFailure::MetricOverflow(
                BatchMetric::DecodedBytes,
            ))?;
    }
    metrics.decode_endian_predictor_time_ns = metrics
        .decode_endian_predictor_time_ns
        .saturating_add(elapsed_ns(decode_started));
    Ok((materialized_metrics, pending_scatter))
}

fn scatter_chunk(
    chunk: &PlannedChunk,
    materialized: &MaterializedChunk,
    arena: &[u8],
    destinations: &[RuntimeDestination],
) {
    // All source/destination bounds and arithmetic were checked while the
    // immutable plan was built. Execution therefore performs only infallible
    // raw copies after a subbatch has entered its atomic commit phase.
    unsafe {
        scatter_chunk_raw(
            chunk,
            arena.as_ptr().add(materialized.bytes.start),
            destinations.as_ptr(),
        );
    }
}

unsafe fn scatter_chunk_raw(
    chunk: &PlannedChunk,
    source: *const u8,
    destinations: *const RuntimeDestination,
) {
    for operation in &chunk.scatter_ops {
        match *operation {
            PlannedScatterOp::RowCopy {
                request_index,
                source_offset,
                destination_offset,
                row_count,
                source_row_stride,
                destination_row_stride,
                copy_bytes,
            } => {
                let destination = (*destinations.add(request_index)).data as *mut u8;
                let mut source_row = source.add(source_offset);
                let mut destination_row = destination.add(destination_offset);
                for _ in 0..row_count {
                    std::ptr::copy_nonoverlapping(source_row, destination_row, copy_bytes);
                    source_row = source_row.add(source_row_stride);
                    destination_row = destination_row.add(destination_row_stride);
                }
            }
            PlannedScatterOp::Samples {
                request_index,
                source_offset,
                destination_offset,
                row_count,
                column_count,
                band_count,
                source_row_stride,
                source_pixel_stride,
                source_band_stride,
                destination_row_stride,
                destination_pixel_stride,
                destination_band_stride,
                source_type,
                destination_type,
            } => {
                let destination = (*destinations.add(request_index)).data as *mut u8;
                let source_first = source.add(source_offset);
                let destination_first = destination.add(destination_offset);
                for row in 0..row_count {
                    let source_row = source_first.add(row * source_row_stride);
                    let destination_row = destination_first.add(row * destination_row_stride);
                    for column in 0..column_count {
                        let source_pixel = source_row.add(column * source_pixel_stride);
                        let destination_pixel =
                            destination_row.add(column * destination_pixel_stride);
                        for band in 0..band_count {
                            source_type.convert_sample(
                                source_pixel.add(band * source_band_stride),
                                destination_type,
                                destination_pixel.add(band * destination_band_stride),
                            );
                        }
                    }
                }
            }
        }
    }
}
