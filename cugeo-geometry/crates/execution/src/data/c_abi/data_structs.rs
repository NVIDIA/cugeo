// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

impl CugeoGeometryCudfParquetRowRange {
    /// The dataset row range `[first_row, first_row + row_count)`.
    pub const fn span(first_row: u64, row_count: u64) -> Self {
        Self {
            first_row,
            row_count,
            ..Self::new()
        }
    }
}

/// How a streamed input can be scanned: once, or again from its first chunk.
#[derive(Clone, Copy, Debug)]
pub enum CugeoGeometryCudfChunkReplay {
    /// The producer cannot repeat its chunks; consumers stay single-pass.
    ForwardOnly,
    /// The producer repeats its chunks from the first after `rewind`.
    Rewindable(CugeoGeometryCudfTableChunkRewind),
}

impl CugeoGeometryCudfTableChunkStream {
    /// A stream header whose `replay` declaration and `rewind` callback agree
    /// by construction.
    pub fn from_producer(
        input_ordinal: u64,
        total_rows: u64,
        first_source_row: u64,
        state: *mut c_void,
        next: CugeoGeometryCudfTableChunkNext,
        replay: CugeoGeometryCudfChunkReplay,
    ) -> Self {
        let (replay, rewind) = match replay {
            CugeoGeometryCudfChunkReplay::ForwardOnly => {
                (CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_FORWARD_ONLY, None)
            }
            CugeoGeometryCudfChunkReplay::Rewindable(rewind) => {
                (CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE, Some(rewind))
            }
        };
        Self {
            replay,
            input_ordinal,
            total_rows,
            first_source_row,
            state,
            next: Some(next),
            rewind,
            ..Self::new()
        }
    }
}

impl CugeoGeometryCudfTablePartitionStream {
    /// A partition stream over `state`, scanned with `next` and restarted with `rewind`.
    pub fn from_producer(
        input_ordinal: u64,
        total_rows: u64,
        state: *mut c_void,
        next: CugeoGeometryCudfTableChunkNext,
        rewind: CugeoGeometryCudfTableChunkRewind,
    ) -> Self {
        Self {
            input_ordinal,
            total_rows,
            state,
            next: Some(next),
            rewind: Some(rewind),
            ..Self::new()
        }
    }
}
