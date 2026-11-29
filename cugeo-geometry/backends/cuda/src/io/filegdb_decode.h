// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <stdint.h>
#include "cugeo/geometry/cuda/cuda_interop/file_decode.h"

namespace cugeo_geometry_cuda::filegdb {
enum class RowStatus : uint8_t {
    ok = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_DECODED,
    bounds = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_BOUNDS,
    truncated = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED,
    varint_overflow = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_VARINT_OVERFLOW,
    overlong = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_OVERLONG,
    counts = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_COUNTS,
    type = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TYPE,
    axes = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_AXES,
    coordinate_overflow = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_COORDINATE_OVERFLOW,
    nonfinite = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_NONFINITE,
    point_empty = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_POINT_EMPTY,
    cardinality = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CARDINALITY,
    trailing = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRAILING,
    closure = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_CLOSURE,
    unsupported_type = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE,
    unsupported_encoding = CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_ENCODING,
};
struct Span { uint64_t offset, bytes; uint32_t present, reserved; };
struct Column {
    const uint8_t* data;
    uint64_t bytes;
    const Span* spans;
    uint64_t rows;
    double origin[4], scale[4];
    uint32_t family, axes;
};
struct Counts { uint64_t parts, rings, vertices, overflow; };
struct Source {
    uint64_t lengths, xy, z, m, points, parts, rings;
    uint32_t dimension, family, state, reserved;
};
struct Output {
    double* coordinates;
    uint8_t *states, *dimensions, *families;
    uint64_t *row_parts, *part_rings, *ring_coordinates;
};
constexpr uint64_t scan_count_limit = uint64_t{2147483647} * 32;

// Device pointers belong to the current context. Each call enqueues on stream
// and borrows every buffer until stream completion. No allocation or fence.
// scan_rows writes all statuses, sources and counts[rows+1], ending in zero.
int scan_rows(const Column&, Counts*, Source*, RowStatus*, void* stream);
int scan_scratch(uint64_t count, uint64_t* bytes, void* stream);
// In-place checked sum; callers reject a nonzero endpoint overflow word.
int exclusive_scan(Counts*, uint64_t count, void* scratch, uint64_t bytes, void* stream);
// Requires a successful scan and exact output capacities from counts[rows].
// Polygon ring assembly is a separate pass over the decoded ring sequences.
int emit(const Column&, const Counts*, const Source*, const RowStatus*, Output, void* stream);
}
