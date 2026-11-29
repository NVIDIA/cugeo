// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the records and launchers of the snap-rounding passes of the region
// union (engine layer L3): each row's frame (geometry/grid_predicates.cuh),
// the row's curves rounded to its units, its hot pixels (the pixel of every
// vertex and of every proper crossing of two of its segments), and for
// every segment the hot pixels it passes through, in the order it meets
// them.
// Does not own: the sequence of the passes and the snapped curves
// (region_union_snap.cu), the noding of the snapped curves
// (region_union_noder.cuh) or the segment index (region_union_index.cuh).

#include "region_union_index.cuh"

#include "../geometry/grid_predicates.cuh"

#include <stdint.h>

namespace cugeo_geometry_cuda::region_union::detail {

inline int decimal_grid(uint64_t count, const Options& options) {
    return std::min(grid(count), int(options.decimal_grid_blocks));
}

// A hot pixel of a row (pixel indices on its frame's grid); row kNone64 for
// a vertex of a row without a frame, which sorts last and is no pixel.
struct SnapPixel {
    uint64_t row;
    int64_t x, y;
};
#ifdef __CUDACC__
__host__ __device__ inline bool operator==(const SnapPixel& a, const SnapPixel& b) {
    return a.row == b.row && a.x == b.x && a.y == b.y;
}
#endif

// A segment (by its first vertex) passing through a hot pixel; sx and sy
// are the signs (+1 or -1) of the segment's direction, so the pixels a
// segment meets come in the order it meets them when sorted by
// (vertex, sx * x, sy * y).
struct Incidence {
    uint64_t vertex;
    int64_t x, y;
    int32_t sx, sy;
};

// Each row's frame unit (geometry::grid::kNoFrame for a row with a non-finite
// ordinate), from the largest |ordinate| of its curves.
int row_frames(const Lines& curves, int32_t* unit, Workspace& ws);
// The curves with every point rounded to its row's units and written in
// units (integers below 2^53; a row without a frame keeps its points), into
// xy (curves.points entries).
int round_points(const Lines& curves, const int32_t* unit, Point* xy, cudaStream_t stream,
                 uint64_t* launches);

// The hot pixels of the rounded curves (`index` over them), sorted by
// (row, x, y) and unique, allocated in `scope`; *count their number,
// including at most one trailing kNone64 entry.
int hot_pixels(const Lines& rounded, const SegmentIndex& index, const int32_t* unit,
               uint64_t chunk_pairs, Scope& scope, SnapPixel*& pixels, uint64_t& count);
// The segments of the rounded curves meeting each hot pixel, sorted by
// segment and along it, allocated in `scope`; per_vertex (rounded.points + 1
// entries, allocated by the caller) the number of hot pixels each segment
// meets, scanned into each segment's first incidence.
int pixel_incidences(const Lines& rounded, const SegmentIndex& index, const SnapPixel* pixels, uint64_t pixel_count, Scope& scope,
                     uint64_t* per_vertex, Incidence*& incidences, uint64_t& count);

// Decimal preparation keeps original normalized positions separate from rounded
// pixel centres. Owned scale/nearness have one entry per input row; empty rows
// demand neither an input scale nor numeric coordinates.
int decimal_frames(const Lines& curves, const double* scale, double* owned_scale,
                   double* nearness, Workspace& ws, const Options& options);
int decimal_points(const Lines& curves, const double* scale, Failures failures,
                   Scope& keep, Lines& original_units, Lines& rounded, const Options& options);
// Active exact-key pixels and original-segment events become normalized nodes,
// with room for the common splitter's two endpoint nodes per input curve.
int decimal_snap(const Lines& world, const double* scale, const double* nearness,
                 Failures failures, Scope& keep, Lines& rounded, Node*& nodes, uint64_t& count, const Options& options);

}  // namespace cugeo_geometry_cuda::region_union::detail
