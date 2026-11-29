// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn build_subbatches(
    components: Vec<PlannedSubBatch>,
    chunks: &[PlannedChunk],
    request_count: usize,
    payload_capacity_bytes: usize,
    allow_sub_batches: bool,
    worker_count: usize,
) -> Result<Vec<PlannedSubBatch>> {
    let minimum = components
        .iter()
        .map(|component| component.live_bytes)
        .max()
        .unwrap_or(0);
    if minimum > payload_capacity_bytes {
        return Err(Error::ResourceLimit(format!(
            "read-many minimum connected component needs {minimum} payload bytes but retained-host budget leaves {payload_capacity_bytes}"
        )));
    }
    let total = components.iter().try_fold(0usize, |sum, component| {
        sum.checked_add(component.live_bytes)
            .ok_or_else(|| Error::ResourceLimit("read-many total live bytes overflow".into()))
    })?;
    if !allow_sub_batches && total > payload_capacity_bytes {
        return Err(Error::ResourceLimit(format!(
            "read-many full batch needs {total} payload bytes but splitting is disabled and retained-host budget leaves {payload_capacity_bytes}"
        )));
    }

    let mut batches: Vec<PlannedSubBatch> = reserve_bookkeeping(
        request_count,
        PlanningAllocationStage::Subbatches,
        "subbatch schedule",
    )?;
    for component in components {
        let append = batches.last().is_some_and(|batch| {
            !allow_sub_batches
                || batch
                    .live_bytes
                    .checked_add(component.live_bytes)
                    .is_some_and(|bytes| bytes <= payload_capacity_bytes)
        });
        if append {
            let batch = batches.last_mut().expect("append requires a batch");
            batch.live_bytes = batch
                .live_bytes
                .checked_add(component.live_bytes)
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many subbatch live bytes overflow".into())
                })?;
            batch.scatter_bytes = batch
                .scatter_bytes
                .checked_add(component.scatter_bytes)
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many scatter byte count overflows".into())
                })?;
            reserve_more(
                &mut batch.request_indices,
                component.request_indices.len(),
                PlanningAllocationStage::SubbatchRequests,
                "subbatch request schedule",
            )?;
            reserve_more(
                &mut batch.chunk_indices,
                component.chunk_indices.len(),
                PlanningAllocationStage::SubbatchChunks,
                "subbatch chunk schedule",
            )?;
            batch.request_indices.extend(component.request_indices);
            batch.chunk_indices.extend(component.chunk_indices);
        } else {
            batches.push(component);
        }
    }
    for batch in &mut batches {
        batch.request_indices.sort_unstable();
        batch.chunk_indices.sort_unstable_by_key(|index| {
            let chunk = &chunks[*index];
            (
                chunk.file_offset + chunk.staging_offset as u64,
                chunk.key.image_index,
                chunk.key.chunk_index,
            )
        });
        batch.request_indices = exact_requested_vec(
            std::mem::take(&mut batch.request_indices),
            PlanningAllocationStage::SubbatchRequests,
            "subbatch request schedule",
        )?;
        batch.chunk_indices = exact_requested_vec(
            std::mem::take(&mut batch.chunk_indices),
            PlanningAllocationStage::SubbatchChunks,
            "subbatch chunk schedule",
        )?;
        batch.finalize_scatter_shards(chunks, worker_count)?;
    }
    Ok(batches)
}

fn connected_components(
    requests: &[PlannedRequest],
    chunks: &[PlannedChunk],
) -> Result<Vec<PlannedSubBatch>> {
    let mut union = UnionFind::new(requests.len())?;
    for chunk in chunks {
        if let Some(first) = chunk.consumers.first() {
            for consumer in &chunk.consumers[1..] {
                union.join(first.request_index, consumer.request_index);
            }
        }
    }
    let mut roots = reserve_bookkeeping(
        requests.len(),
        PlanningAllocationStage::ComponentRoots,
        "component root",
    )?;
    roots.resize(requests.len(), 0usize);
    let mut request_counts = reserve_bookkeeping(
        requests.len(),
        PlanningAllocationStage::ComponentCounts,
        "component request-count",
    )?;
    request_counts.resize(requests.len(), 0usize);
    for (request_index, root_slot) in roots.iter_mut().enumerate() {
        let root = union.root(request_index);
        *root_slot = root;
        request_counts[root] = request_counts[root].checked_add(1).ok_or_else(|| {
            Error::ResourceLimit("read-many component request count overflows".into())
        })?;
    }
    let mut chunk_counts = reserve_bookkeeping(
        requests.len(),
        PlanningAllocationStage::ComponentCounts,
        "component chunk-count",
    )?;
    chunk_counts.resize(requests.len(), 0usize);
    for chunk in chunks {
        let consumer = chunk
            .consumers
            .first()
            .ok_or_else(|| Error::Internal("read-many planned chunk has no consumer".into()))?;
        let root = roots[consumer.request_index];
        chunk_counts[root] = chunk_counts[root].checked_add(1).ok_or_else(|| {
            Error::ResourceLimit("read-many component chunk count overflows".into())
        })?;
    }

    let component_count = request_counts.iter().filter(|count| **count != 0).count();
    let mut root_components = reserve_bookkeeping(
        requests.len(),
        PlanningAllocationStage::ComponentRoots,
        "component lookup",
    )?;
    root_components.resize(requests.len(), usize::MAX);
    let mut components = reserve_bookkeeping(
        component_count,
        PlanningAllocationStage::Components,
        "connected component schedule",
    )?;
    for root in 0..requests.len() {
        if request_counts[root] == 0 {
            continue;
        }
        let request_indices = reserve_bookkeeping(
            request_counts[root],
            PlanningAllocationStage::ComponentRequests,
            "component request schedule",
        )?;
        let chunk_indices = reserve_bookkeeping(
            chunk_counts[root],
            PlanningAllocationStage::ComponentChunks,
            "component chunk schedule",
        )?;
        root_components[root] = components.len();
        components.push(PlannedSubBatch {
            request_indices,
            chunk_indices,
            live_bytes: 0,
            scatter_bytes: 0,
            scatter_shards: std::array::from_fn(|_| 0..0),
            scatter_shard_count: 0,
        });
    }

    for (request_index, root) in roots.iter().copied().enumerate() {
        let component_index = root_components[root];
        components[component_index]
            .request_indices
            .push(request_index);
    }
    for (chunk_index, chunk) in chunks.iter().enumerate() {
        let consumer = chunk
            .consumers
            .first()
            .expect("planned chunks were validated to have consumers");
        let component_index = root_components[roots[consumer.request_index]];
        let component = &mut components[component_index];
        component.chunk_indices.push(chunk_index);
        component.live_bytes = component
            .live_bytes
            .checked_add(chunk.live_bytes()?)
            .ok_or_else(|| {
                Error::ResourceLimit("read-many component live bytes overflow".into())
            })?;
        component.scatter_bytes = component
            .scatter_bytes
            .checked_add(chunk.scatter_bytes)
            .ok_or_else(|| {
                Error::ResourceLimit("read-many component scatter bytes overflow".into())
            })?;
    }
    Ok(components)
}

struct UnionFind {
    parents: Vec<usize>,
}

impl UnionFind {
    fn new(count: usize) -> Result<Self> {
        let mut parents = reserve_bookkeeping(
            count,
            PlanningAllocationStage::UnionFind,
            "union-find parent",
        )?;
        parents.extend(0..count);
        Ok(Self { parents })
    }

    fn root(&mut self, mut value: usize) -> usize {
        while self.parents[value] != value {
            self.parents[value] = self.parents[self.parents[value]];
            value = self.parents[value];
        }
        value
    }

    fn join(&mut self, left: usize, right: usize) {
        let left = self.root(left);
        let right = self.root(right);
        if left != right {
            let (small, large) = if left < right {
                (left, right)
            } else {
                (right, left)
            };
            self.parents[large] = small;
        }
    }
}

fn checked_sum_usize(mut values: impl Iterator<Item = usize>) -> Result<usize> {
    values.try_fold(0usize, |sum, value| {
        sum.checked_add(value)
            .ok_or_else(|| Error::ResourceLimit("read-many byte sum overflows".into()))
    })
}

fn validate_window(image_width: usize, image_height: usize, window: Window) -> Result<()> {
    if window.x() + window.width() > image_width || window.y() + window.height() > image_height {
        return Err(Error::InvalidArgument(
            "read-many source window exceeds the image".into(),
        ));
    }
    Ok(())
}

fn needs_endian_conversion(byte_order: ByteOrder, sample_type: NativeSampleType) -> bool {
    sample_type != NativeSampleType::U8 && !byte_order.is_native()
}

#[allow(clippy::too_many_arguments)]
fn classify_layout(
    width: usize,
    height: usize,
    bands: usize,
    row: usize,
    pixel: usize,
    band: usize,
    element: usize,
) -> Result<LayoutClass> {
    if bands == 1 {
        return Ok(LayoutClass::Bip);
    }
    let packed_row = width
        .checked_mul(element)
        .ok_or_else(|| Error::ResourceLimit("read-many packed row overflows".into()))?;
    let bip_pixel = bands
        .checked_mul(element)
        .ok_or_else(|| Error::ResourceLimit("read-many BIP pixel overflows".into()))?;
    let bip_row = width
        .checked_mul(bip_pixel)
        .ok_or_else(|| Error::ResourceLimit("read-many BIP row overflows".into()))?;
    if band == element && pixel == bip_pixel && row >= bip_row {
        return Ok(LayoutClass::Bip);
    }
    let bil_row = bands
        .checked_mul(band)
        .ok_or_else(|| Error::ResourceLimit("read-many BIL row overflows".into()))?;
    if pixel == element && band >= packed_row && row >= bil_row {
        return Ok(LayoutClass::Bil);
    }
    let bsq_plane = height
        .checked_mul(row)
        .ok_or_else(|| Error::ResourceLimit("read-many BSQ plane overflows".into()))?;
    if pixel == element && row >= packed_row && band >= bsq_plane {
        return Ok(LayoutClass::Bsq);
    }
    Ok(LayoutClass::GeneralStrided)
}
