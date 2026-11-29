// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct ChunkKey {
    image_index: usize,
    chunk_index: usize,
}

#[derive(Clone, Debug)]
struct ChunkConsumer {
    request_index: usize,
    plane: usize,
    source_x: usize,
    source_y: usize,
    intersect_x0: usize,
    intersect_x1: usize,
    intersect_y0: usize,
    intersect_y1: usize,
}

#[derive(Clone, Debug)]
enum PlannedScatterOp {
    RowCopy {
        request_index: usize,
        source_offset: usize,
        destination_offset: usize,
        row_count: usize,
        source_row_stride: usize,
        destination_row_stride: usize,
        copy_bytes: usize,
    },
    Samples {
        request_index: usize,
        source_offset: usize,
        destination_offset: usize,
        row_count: usize,
        column_count: usize,
        band_count: usize,
        source_row_stride: usize,
        source_pixel_stride: usize,
        source_band_stride: usize,
        destination_row_stride: usize,
        destination_pixel_stride: usize,
        destination_band_stride: usize,
        source_type: NativeSampleType,
        destination_type: NativeSampleType,
    },
}

#[derive(Clone, Debug)]
struct PlannedSlab {
    source: Range<usize>,
}

#[derive(Clone, Debug)]
struct PlannedChunk {
    key: ChunkKey,
    file_offset: u64,
    stored_bytes: usize,
    decoded_bytes: usize,
    compression: u16,
    endian: Endian,
    staging_offset: usize,
    staging_bytes: usize,
    physical_staging_offset: u64,
    stored_width: usize,
    stored_height: usize,
    sample_type: NativeSampleType,
    bands: usize,
    planar_separate: bool,
    endian_conversion: bool,
    predictor: u16,
    consumers: Vec<ChunkConsumer>,
    scatter_ops: Vec<PlannedScatterOp>,
    scatter_bytes: usize,
    slabs: Vec<PlannedSlab>,
    selected_bytes: usize,
}

impl PlannedChunk {
    fn codec_payload_bytes(&self) -> Result<usize> {
        let predictor_row_bytes = floating_predictor_row_bytes(
            self.predictor,
            self.sample_type,
            self.planar_separate,
            self.bands,
            self.stored_width,
        )?;
        self.decoded_bytes
            .checked_add(1)
            .and_then(|value| value.checked_add(predictor_row_bytes))
            .ok_or_else(|| Error::ResourceLimit("read-many codec scratch bytes overflow".into()))
    }

    fn live_bytes(&self) -> Result<usize> {
        self.staging_bytes
            .checked_add(if self.compression != 1 {
                self.codec_payload_bytes()?
            } else if self.endian_conversion {
                self.staging_bytes
            } else {
                0
            })
            .ok_or_else(|| Error::ResourceLimit("read-many chunk live bytes overflow".into()))
    }

    fn finalize_staging_slabs(&mut self) -> Result<()> {
        if self.compression != 1 {
            self.staging_offset = 0;
            self.staging_bytes = self.stored_bytes;
            self.physical_staging_offset = self.file_offset;
            self.selected_bytes = self.stored_bytes;
            self.slabs = exact_requested_vec(
                vec![PlannedSlab {
                    source: 0..self.stored_bytes,
                }],
                PlanningAllocationStage::SlabSchedule,
                "compressed chunk slab schedule",
            )?;
            return Ok(());
        }
        let slab_capacity = self.consumers.iter().try_fold(0usize, |total, consumer| {
            total
                .checked_add(consumer_planned_slab_count(
                    consumer,
                    self.stored_width,
                    self.bands,
                    self.planar_separate,
                    self.sample_type.size(),
                )?)
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many slab schedule count overflows".into())
                })
        })?;
        let mut rows = reserve_bookkeeping(
            slab_capacity,
            PlanningAllocationStage::SlabRows,
            "chunk slab row",
        )?;
        for consumer in &self.consumers {
            append_consumer_source_rows(
                &mut rows,
                consumer,
                self.stored_width,
                self.bands,
                self.planar_separate,
                self.sample_type.size(),
            )?;
        }
        rows.sort_unstable_by_key(|range| (range.start, range.end));
        let mut slabs: Vec<PlannedSlab> = reserve_bookkeeping(
            rows.len(),
            PlanningAllocationStage::SlabSchedule,
            "chunk slab schedule",
        )?;
        for row in rows {
            if let Some(previous) = slabs.last_mut() {
                let gap = row.start.saturating_sub(previous.source.end);
                if row.start <= previous.source.end || gap < SLAB_SPLIT_MIN_GAP_BYTES {
                    previous.source.end = previous.source.end.max(row.end);
                    continue;
                }
            }
            slabs.push(PlannedSlab { source: row });
        }
        let start = slabs
            .first()
            .map(|slab| slab.source.start)
            .unwrap_or(usize::MAX);
        let end = slabs.last().map(|slab| slab.source.end).unwrap_or(0);
        if start == usize::MAX
            || start >= end
            || end > self.decoded_bytes
            || end > self.stored_bytes
        {
            return Err(Error::Internal(
                "read-many chunk has an invalid staging intersection".into(),
            ));
        }
        self.staging_offset = start;
        self.staging_bytes = end - start;
        self.physical_staging_offset =
            self.file_offset
                .checked_add(u64::try_from(start).map_err(|_| {
                    Error::Io("read-many physical staging offset exceeds u64".into())
                })?)
                .ok_or_else(|| Error::Io("read-many physical staging offset overflows".into()))?;
        let physical_end = self
            .file_offset
            .checked_add(
                u64::try_from(end)
                    .map_err(|_| Error::Io("read-many physical staging end exceeds u64".into()))?,
            )
            .ok_or_else(|| Error::Io("read-many physical staging end overflows".into()))?;
        debug_assert!(physical_end > self.physical_staging_offset);
        self.selected_bytes = checked_sum_usize(slabs.iter().map(|slab| slab.source.len()))?;
        self.slabs = exact_requested_vec(
            slabs,
            PlanningAllocationStage::SlabSchedule,
            "chunk slab schedule",
        )?;
        Ok(())
    }

    fn slab_arena_range(&self, raw: &Range<usize>, slab: &PlannedSlab) -> Range<usize> {
        let start = raw.start + (slab.source.start - self.staging_offset);
        start..start + slab.source.len()
    }

    fn slab_file_offset(&self, slab: &PlannedSlab) -> u64 {
        self.file_offset + slab.source.start as u64
    }

    fn finalize_scatter_ops(&mut self, requests: &[PlannedRequest]) -> Result<()> {
        planning_allocation_checkpoint(PlanningAllocationStage::ScatterSchedule)?;
        self.scatter_ops
            .try_reserve_exact(self.consumers.len())
            .map_err(|_| {
                Error::ResourceLimit("read-many scatter schedule allocation failed".into())
            })?;
        let element = self.sample_type.size();
        let source_pixel_stride = if self.planar_separate {
            element
        } else {
            self.bands.checked_mul(element).ok_or_else(|| {
                Error::ResourceLimit("read-many source pixel stride overflows".into())
            })?
        };
        let source_row_stride = self
            .stored_width
            .checked_mul(source_pixel_stride)
            .ok_or_else(|| Error::ResourceLimit("read-many source row stride overflows".into()))?;
        for consumer in &self.consumers {
            let request = requests.get(consumer.request_index).ok_or_else(|| {
                Error::Internal("read-many scatter request index is invalid".into())
            })?;
            let destination = request.spec.destination;
            let row_count = consumer.intersect_y1 - consumer.intersect_y0;
            let column_count = consumer.intersect_x1 - consumer.intersect_x0;
            let source_offset = (consumer.intersect_y0 - consumer.source_y)
                .checked_mul(source_row_stride)
                .and_then(|value| {
                    (consumer.intersect_x0 - consumer.source_x)
                        .checked_mul(source_pixel_stride)
                        .and_then(|column| value.checked_add(column))
                })
                .and_then(|value| value.checked_sub(self.staging_offset))
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many scatter source offset overflows".into())
                })?;
            let destination_band = if self.planar_separate {
                consumer.plane
            } else {
                0
            };
            let destination_offset = (consumer.intersect_y0 - request.spec.window.y())
                .checked_mul(destination.row_stride_bytes)
                .and_then(|value| {
                    (consumer.intersect_x0 - request.spec.window.x())
                        .checked_mul(destination.pixel_stride_bytes)
                        .and_then(|column| value.checked_add(column))
                })
                .and_then(|value| {
                    destination_band
                        .checked_mul(destination.band_stride_bytes)
                        .and_then(|band| value.checked_add(band))
                })
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many scatter destination offset overflows".into())
                })?;
            let contiguous_row = if destination.sample_type != self.sample_type {
                None
            } else if self.planar_separate {
                (destination.pixel_stride_bytes == element).then_some(element)
            } else {
                self.bands.checked_mul(element).filter(|pixel_bytes| {
                    destination.band_stride_bytes == element
                        && destination.pixel_stride_bytes == *pixel_bytes
                })
            };
            if let Some(packed_pixel_bytes) = contiguous_row {
                let copy_bytes = column_count
                    .checked_mul(packed_pixel_bytes)
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many scatter row byte count overflows".into())
                    })?;
                let source_end = source_offset
                    .checked_add((row_count - 1).checked_mul(source_row_stride).ok_or_else(
                        || {
                            Error::ResourceLimit(
                                "read-many scatter source row offset overflows".into(),
                            )
                        },
                    )?)
                    .and_then(|value| value.checked_add(copy_bytes))
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many scatter source end overflows".into())
                    })?;
                let destination_end = destination_offset
                    .checked_add(
                        (row_count - 1)
                            .checked_mul(destination.row_stride_bytes)
                            .ok_or_else(|| {
                                Error::ResourceLimit(
                                    "read-many scatter destination row offset overflows".into(),
                                )
                            })?,
                    )
                    .and_then(|value| value.checked_add(copy_bytes))
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many scatter destination end overflows".into())
                    })?;
                if source_end > self.materialized_bytes()
                    || destination_end > destination.required_extent_bytes
                {
                    return Err(Error::Internal(
                        "read-many planned row scatter exceeds a validated extent".into(),
                    ));
                }
                self.scatter_ops.push(PlannedScatterOp::RowCopy {
                    request_index: consumer.request_index,
                    source_offset,
                    destination_offset,
                    row_count,
                    source_row_stride,
                    destination_row_stride: destination.row_stride_bytes,
                    copy_bytes,
                });
            } else {
                let band_count = if self.planar_separate { 1 } else { self.bands };
                let source_band_stride = if self.planar_separate { 0 } else { element };
                let source_end = source_offset
                    .checked_add((row_count - 1).checked_mul(source_row_stride).ok_or_else(
                        || {
                            Error::ResourceLimit(
                                "read-many sample source row offset overflows".into(),
                            )
                        },
                    )?)
                    .and_then(|value| {
                        (column_count - 1)
                            .checked_mul(source_pixel_stride)
                            .and_then(|column| value.checked_add(column))
                    })
                    .and_then(|value| {
                        (band_count - 1)
                            .checked_mul(source_band_stride)
                            .and_then(|band| value.checked_add(band))
                    })
                    .and_then(|value| value.checked_add(element))
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many sample source end overflows".into())
                    })?;
                let destination_end = destination_offset
                    .checked_add(
                        (row_count - 1)
                            .checked_mul(destination.row_stride_bytes)
                            .ok_or_else(|| {
                                Error::ResourceLimit(
                                    "read-many sample destination row offset overflows".into(),
                                )
                            })?,
                    )
                    .and_then(|value| {
                        (column_count - 1)
                            .checked_mul(destination.pixel_stride_bytes)
                            .and_then(|column| value.checked_add(column))
                    })
                    .and_then(|value| {
                        (band_count - 1)
                            .checked_mul(destination.band_stride_bytes)
                            .and_then(|band| value.checked_add(band))
                    })
                    .and_then(|value| value.checked_add(destination.sample_type.size()))
                    .ok_or_else(|| {
                        Error::ResourceLimit("read-many sample destination end overflows".into())
                    })?;
                if source_end > self.materialized_bytes()
                    || destination_end > destination.required_extent_bytes
                {
                    return Err(Error::Internal(
                        "read-many planned sample scatter exceeds a validated extent".into(),
                    ));
                }
                self.scatter_ops.push(PlannedScatterOp::Samples {
                    request_index: consumer.request_index,
                    source_offset,
                    destination_offset,
                    row_count,
                    column_count,
                    band_count,
                    source_row_stride,
                    source_pixel_stride,
                    source_band_stride,
                    destination_row_stride: destination.row_stride_bytes,
                    destination_pixel_stride: destination.pixel_stride_bytes,
                    destination_band_stride: destination.band_stride_bytes,
                    source_type: self.sample_type,
                    destination_type: destination.sample_type,
                });
            }
        }
        self.scatter_bytes = self
            .scatter_ops
            .iter()
            .try_fold(0usize, |total, operation| {
                total.checked_add(operation.output_bytes()?).ok_or_else(|| {
                    Error::ResourceLimit("read-many scatter byte count overflows".into())
                })
            })?;
        Ok(())
    }

    const fn materialized_bytes(&self) -> usize {
        if self.compression == 1 {
            self.staging_bytes
        } else {
            self.decoded_bytes
        }
    }
}

impl PlannedScatterOp {
    fn output_bytes(&self) -> Result<usize> {
        match *self {
            Self::RowCopy {
                row_count,
                copy_bytes,
                ..
            } => row_count.checked_mul(copy_bytes).ok_or_else(|| {
                Error::ResourceLimit("read-many row scatter byte count overflows".into())
            }),
            Self::Samples {
                row_count,
                column_count,
                band_count,
                destination_type,
                ..
            } => row_count
                .checked_mul(column_count)
                .and_then(|value| value.checked_mul(band_count))
                .and_then(|value| value.checked_mul(destination_type.size()))
                .ok_or_else(|| {
                    Error::ResourceLimit("read-many sample scatter byte count overflows".into())
                }),
        }
    }
}

fn append_consumer_source_rows(
    rows: &mut Vec<Range<usize>>,
    consumer: &ChunkConsumer,
    stored_width: usize,
    bands: usize,
    planar_separate: bool,
    element: usize,
) -> Result<()> {
    let source_pixel_bytes = if planar_separate {
        element
    } else {
        bands
            .checked_mul(element)
            .ok_or_else(|| Error::Io("read-many source pixel size overflows".into()))?
    };
    let source_row_bytes = stored_width
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many source row size overflows".into()))?;
    let column_start = (consumer.intersect_x0 - consumer.source_x)
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many source slab column start overflows".into()))?;
    let column_end = (consumer.intersect_x1 - consumer.source_x)
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many source slab column end overflows".into()))?;
    let first_source_y = consumer.intersect_y0 - consumer.source_y;
    let last_source_y = consumer.intersect_y1 - consumer.source_y - 1;
    let selected_row_bytes = column_end - column_start;
    let gap_bytes = source_row_bytes - selected_row_bytes;
    if first_source_y < last_source_y && gap_bytes < SLAB_SPLIT_MIN_GAP_BYTES {
        let start = first_source_y
            .checked_mul(source_row_bytes)
            .and_then(|value| value.checked_add(column_start))
            .ok_or_else(|| Error::Io("read-many source slab start overflows".into()))?;
        let end = last_source_y
            .checked_mul(source_row_bytes)
            .and_then(|value| value.checked_add(column_end))
            .ok_or_else(|| Error::Io("read-many source slab end overflows".into()))?;
        rows.push(start..end);
        return Ok(());
    }
    for source_y in first_source_y..=last_source_y {
        let row_start = source_y
            .checked_mul(source_row_bytes)
            .and_then(|value| value.checked_add(column_start))
            .ok_or_else(|| Error::Io("read-many source slab start overflows".into()))?;
        let row_end = source_y
            .checked_mul(source_row_bytes)
            .and_then(|value| value.checked_add(column_end))
            .ok_or_else(|| Error::Io("read-many source slab end overflows".into()))?;
        rows.push(row_start..row_end);
    }
    Ok(())
}

fn consumer_planned_slab_count(
    consumer: &ChunkConsumer,
    stored_width: usize,
    bands: usize,
    planar_separate: bool,
    element: usize,
) -> Result<usize> {
    let source_pixel_bytes = if planar_separate {
        element
    } else {
        bands
            .checked_mul(element)
            .ok_or_else(|| Error::Io("read-many source pixel size overflows".into()))?
    };
    let source_row_bytes = stored_width
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many source row size overflows".into()))?;
    let row_count = consumer.intersect_y1 - consumer.intersect_y0;
    let selected_row_bytes = (consumer.intersect_x1 - consumer.intersect_x0)
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many selected row bytes overflow".into()))?;
    Ok(
        if row_count <= 1 || source_row_bytes - selected_row_bytes >= SLAB_SPLIT_MIN_GAP_BYTES {
            row_count
        } else {
            1
        },
    )
}

fn consumer_selected_bytes(
    consumer: &ChunkConsumer,
    stored_width: usize,
    bands: usize,
    planar_separate: bool,
    element: usize,
) -> Result<usize> {
    let source_pixel_bytes = if planar_separate {
        element
    } else {
        bands
            .checked_mul(element)
            .ok_or_else(|| Error::Io("read-many source pixel size overflows".into()))?
    };
    let source_row_bytes = stored_width
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many source row size overflows".into()))?;
    let row_count = consumer.intersect_y1 - consumer.intersect_y0;
    let selected_row_bytes = (consumer.intersect_x1 - consumer.intersect_x0)
        .checked_mul(source_pixel_bytes)
        .ok_or_else(|| Error::Io("read-many selected row bytes overflow".into()))?;
    let gap_bytes = source_row_bytes
        .checked_sub(selected_row_bytes)
        .ok_or_else(|| Error::Internal("read-many selected row exceeds stored row".into()))?;
    if row_count <= 1 || gap_bytes >= SLAB_SPLIT_MIN_GAP_BYTES {
        row_count
            .checked_mul(selected_row_bytes)
            .ok_or_else(|| Error::Io("read-many selected slab bytes overflow".into()))
    } else {
        (row_count - 1)
            .checked_mul(source_row_bytes)
            .and_then(|value| value.checked_add(selected_row_bytes))
            .ok_or_else(|| Error::Io("read-many selected slab envelope overflows".into()))
    }
}
