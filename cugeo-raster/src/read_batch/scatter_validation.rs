// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ScatterValidationMode {
    #[default]
    Pairwise,
    Constructive,
    SortedRectangles,
}

fn validate_disjoint_scatter_chunks_pairwise(chunks: &[PlannedChunk]) -> Result<()> {
    for (left_index, left) in chunks.iter().enumerate() {
        for right in &chunks[left_index + 1..] {
            for left_consumer in &left.consumers {
                for right_consumer in &right.consumers {
                    if left_consumer.request_index != right_consumer.request_index {
                        continue;
                    }
                    if left.planar_separate != right.planar_separate {
                        return Err(Error::Internal(
                            "read-many request mixes planar scatter layouts".into(),
                        ));
                    }
                    if left.planar_separate && left_consumer.plane != right_consumer.plane {
                        // Caller-guaranteed disjoint samples let distinct
                        // logical bands execute independently.
                        continue;
                    }
                    let x_overlap = left_consumer.intersect_x0 < right_consumer.intersect_x1
                        && right_consumer.intersect_x0 < left_consumer.intersect_x1;
                    let y_overlap = left_consumer.intersect_y0 < right_consumer.intersect_y1
                        && right_consumer.intersect_y0 < left_consumer.intersect_y1;
                    if x_overlap && y_overlap {
                        return Err(Error::Internal(format!(
                            "read-many chunks {} and {} have overlapping scatter regions for request {}",
                            left.key.chunk_index,
                            right.key.chunk_index,
                            left_consumer.request_index
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn scatter_consumer_count(chunks: &[PlannedChunk]) -> Result<usize> {
    chunks.iter().try_fold(0usize, |total, chunk| {
        total.checked_add(chunk.consumers.len()).ok_or_else(|| {
            Error::ResourceLimit("read-many scatter consumer count overflows".into())
        })
    })
}

#[cfg(test)]
fn scatter_plane(
    chunk: &PlannedChunk,
    consumer: &ChunkConsumer,
    request_planar: &mut [Option<bool>],
) -> Result<usize> {
    let Some(planar) = request_planar.get_mut(consumer.request_index) else {
        return Err(Error::Internal(format!(
            "read-many chunk {} references unavailable request {}",
            chunk.key.chunk_index, consumer.request_index
        )));
    };
    if let Some(previous) = *planar {
        if previous != chunk.planar_separate {
            return Err(Error::Internal(
                "read-many request mixes planar scatter layouts".into(),
            ));
        }
    } else {
        *planar = Some(chunk.planar_separate);
    }
    if !chunk.planar_separate && consumer.plane != 0 {
        return Err(Error::Internal(format!(
            "read-many contiguous chunk {} has nonzero plane {}",
            chunk.key.chunk_index, consumer.plane
        )));
    }
    if chunk.planar_separate && consumer.plane >= chunk.bands {
        return Err(Error::Internal(format!(
            "read-many planar chunk {} has unavailable plane {}",
            chunk.key.chunk_index, consumer.plane
        )));
    }
    Ok(if chunk.planar_separate {
        consumer.plane
    } else {
        0
    })
}

#[cfg(test)]
fn validate_scatter_rectangle(chunk: &PlannedChunk, consumer: &ChunkConsumer) -> Result<()> {
    let samples_per_pixel = if chunk.planar_separate {
        1
    } else {
        chunk.bands
    };
    let row_bytes = chunk
        .stored_width
        .checked_mul(samples_per_pixel)
        .and_then(|value| value.checked_mul(chunk.sample_type.size()))
        .ok_or_else(|| Error::Internal("read-many chunk row geometry overflows".into()))?;
    if row_bytes == 0 || chunk.decoded_bytes % row_bytes != 0 {
        return Err(Error::Internal(format!(
            "read-many chunk {} has inconsistent decoded geometry",
            chunk.key.chunk_index
        )));
    }
    let stored_height = chunk.decoded_bytes / row_bytes;
    let source_x1 = consumer
        .source_x
        .checked_add(chunk.stored_width)
        .ok_or_else(|| Error::Internal("read-many chunk x extent overflows".into()))?;
    let source_y1 = consumer
        .source_y
        .checked_add(stored_height)
        .ok_or_else(|| Error::Internal("read-many chunk y extent overflows".into()))?;
    if consumer.intersect_x0 >= consumer.intersect_x1
        || consumer.intersect_y0 >= consumer.intersect_y1
        || consumer.intersect_x0 < consumer.source_x
        || consumer.intersect_x1 > source_x1
        || consumer.intersect_y0 < consumer.source_y
        || consumer.intersect_y1 > source_y1
    {
        return Err(Error::Internal(format!(
            "read-many chunk {} has an invalid scatter intersection for request {}",
            chunk.key.chunk_index, consumer.request_index
        )));
    }
    Ok(())
}

/// Validate the invariant established by the TIFF block-enumeration loops.
///
/// Each unique physical chunk key is materialized once. Within one request,
/// each `(plane, block origin)` is enumerated at most once, and intersections
/// stay inside that block's decoded rectangle. TIFF tiles/strips at distinct
/// enumerated origins are disjoint half-open rectangles, so their intersections
/// with the same request remain disjoint without a pairwise rectangle scan.
#[cfg(test)]
fn validate_disjoint_scatter_chunks_constructive(
    chunks: &[PlannedChunk],
    request_count: usize,
) -> Result<()> {
    let consumer_count = scatter_consumer_count(chunks)?;
    let mut chunk_keys = HashSet::new();
    chunk_keys.try_reserve(chunks.len()).map_err(|_| {
        Error::ResourceLimit("read-many constructive chunk set is too large".into())
    })?;
    let mut enumerated_blocks = HashSet::new();
    enumerated_blocks.try_reserve(consumer_count).map_err(|_| {
        Error::ResourceLimit("read-many constructive block set is too large".into())
    })?;
    let mut request_planar = Vec::new();
    request_planar
        .try_reserve_exact(request_count)
        .map_err(|_| {
            Error::ResourceLimit("read-many constructive request layout table is too large".into())
        })?;
    request_planar.resize(request_count, None);

    for chunk in chunks {
        if !chunk_keys.insert(chunk.key) {
            return Err(Error::Internal(format!(
                "read-many physical chunk {} is scheduled more than once for image {}",
                chunk.key.chunk_index, chunk.key.image_index
            )));
        }
        for consumer in &chunk.consumers {
            validate_scatter_rectangle(chunk, consumer)?;
            let plane = scatter_plane(chunk, consumer, &mut request_planar)?;
            if !enumerated_blocks.insert((
                consumer.request_index,
                plane,
                consumer.source_x,
                consumer.source_y,
            )) {
                return Err(Error::Internal(format!(
                    "read-many chunk {} repeats a TIFF block intersection for request {}",
                    chunk.key.chunk_index, consumer.request_index
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct ScatterRectangle {
    request_index: usize,
    plane: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    chunk_index: usize,
    serial: usize,
}

/// Independently validate rectangles with an x sweep and a y-ordered active
/// set. This is an audit implementation rather than a restatement of TIFF
/// enumeration and is O(n log n) in the number of chunk consumers.
#[cfg(test)]
fn validate_disjoint_scatter_chunks_sorted(
    chunks: &[PlannedChunk],
    request_count: usize,
) -> Result<()> {
    let consumer_count = scatter_consumer_count(chunks)?;
    let mut request_planar = Vec::new();
    request_planar
        .try_reserve_exact(request_count)
        .map_err(|_| {
            Error::ResourceLimit(
                "read-many sorted-validator request layout table is too large".into(),
            )
        })?;
    request_planar.resize(request_count, None);
    let mut rectangles = Vec::new();
    rectangles.try_reserve_exact(consumer_count).map_err(|_| {
        Error::ResourceLimit("read-many sorted scatter rectangle table is too large".into())
    })?;
    for chunk in chunks {
        for consumer in &chunk.consumers {
            validate_scatter_rectangle(chunk, consumer)?;
            let plane = scatter_plane(chunk, consumer, &mut request_planar)?;
            rectangles.push(ScatterRectangle {
                request_index: consumer.request_index,
                plane,
                x0: consumer.intersect_x0,
                x1: consumer.intersect_x1,
                y0: consumer.intersect_y0,
                y1: consumer.intersect_y1,
                chunk_index: chunk.key.chunk_index,
                serial: rectangles.len(),
            });
        }
    }
    rectangles.sort_unstable_by_key(|rectangle| {
        (
            rectangle.request_index,
            rectangle.plane,
            rectangle.x0,
            rectangle.x1,
            rectangle.y0,
            rectangle.y1,
            rectangle.chunk_index,
        )
    });

    let mut active = BTreeSet::<(usize, usize, usize)>::new();
    let mut expiry = BinaryHeap::<Reverse<(usize, usize)>>::new();
    let mut coordinates = Vec::new();
    coordinates.try_reserve_exact(consumer_count).map_err(|_| {
        Error::ResourceLimit("read-many sorted scatter coordinate table is too large".into())
    })?;
    coordinates.resize(consumer_count, (0usize, 0usize, 0usize));
    let mut group = None;
    for rectangle in rectangles {
        let next_group = (rectangle.request_index, rectangle.plane);
        if group != Some(next_group) {
            active.clear();
            expiry.clear();
            group = Some(next_group);
        }
        while let Some(Reverse((x1, serial))) = expiry.peek().copied() {
            if x1 > rectangle.x0 {
                break;
            }
            expiry.pop();
            active.remove(&coordinates[serial]);
        }

        let predecessor = active
            .range(..(rectangle.y0, 0usize, 0usize))
            .next_back()
            .copied();
        let successor = active
            .range((rectangle.y0, 0usize, 0usize)..)
            .next()
            .copied();
        if predecessor.is_some_and(|(_, _, y1)| y1 > rectangle.y0)
            || successor.is_some_and(|(y0, _, _)| y0 < rectangle.y1)
        {
            return Err(Error::Internal(format!(
                "read-many sorted validator found overlapping scatter regions at chunk {} for request {}",
                rectangle.chunk_index, rectangle.request_index
            )));
        }
        let active_key = (rectangle.y0, rectangle.serial, rectangle.y1);
        coordinates[rectangle.serial] = active_key;
        active.insert(active_key);
        expiry.push(Reverse((rectangle.x1, rectangle.serial)));
    }
    Ok(())
}

#[cfg(test)]
fn validate_disjoint_scatter_chunks(
    chunks: &[PlannedChunk],
    request_count: usize,
    mode: ScatterValidationMode,
) -> Result<()> {
    match mode {
        ScatterValidationMode::Pairwise => validate_disjoint_scatter_chunks_pairwise(chunks),
        ScatterValidationMode::Constructive => {
            validate_disjoint_scatter_chunks_constructive(chunks, request_count)
        }
        ScatterValidationMode::SortedRectangles => {
            validate_disjoint_scatter_chunks_sorted(chunks, request_count)
        }
    }
}
