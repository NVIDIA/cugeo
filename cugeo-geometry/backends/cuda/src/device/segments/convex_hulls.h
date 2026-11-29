// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the exact convex hull of each segment of sorted points, parallel
// within a segment, for the grouped Point hull (device/grouped_point_hull.cu)
// and the CONVEX_HULL derivation (device/geometry_hull.cu): each chunk of a
// segment's positions is chained by one thread, and consecutive chunk chains
// merge pairwise, level by level, until one chain spans the segment
// (geometry/monotone_hull.cuh); a scatter then writes the ring.
// Does not own: the order of the points, what callers derive from a hull,
// or device memory (the caller supplies the scratch).

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::segments {

// A segment's hull: its vertex count (0 for an empty segment, 1 for one
// distinct point, 2 for two or for collinear points, else at least 3), the
// number of its distinct points and the ring slot of its first point in the
// sort order.
struct HullCounts {
    uint64_t vertices;
    uint64_t distinct;
    uint64_t first;
};

// The positions one thread chains on the current device: its warp size.
// Returns a cudaError_t.
int hull_chunk(uint64_t* chunk);

// The scratch bytes of convex_hulls over `items` positions in `segments`
// segments with chunks of `chunk` positions: 32 bytes per position, 72 per
// chunk, 66 per segment and CUB's sort and scan storage. Returns a
// cudaError_t, or -1 when a byte total overflows uint64_t.
int convex_hulls_scratch(uint64_t items, uint64_t segments, uint64_t chunk, uint64_t* bytes);

// The hull of each segment s, positions [begins[s], ends[s]) of
// [0, items) (device; begins ascending, ends[s] <= begins[s + 1], ends[s] <=
// items; positions outside every segment are never read), whose points x[i],
// y[i] (device, finite) are sorted by X, then Y (-0 equals +0). Each
// distinct point is its first position. ring[begins[s] + s ...] (items +
// segments slots) receives the positions of the hull's vertices in
// PostGIS's order: one point; two, the lowest (least Y, then least X)
// first; or the ring of the strict extreme points clockwise from the lowest
// and closed on it (vertices + 1 slots). counts[s] receives its counts.
// `longest` bounds ends[s] - begins[s]. Queued on `stream`; launches and
// primitive_calls count the kernels and CUB calls. Returns a cudaError_t.
// O(items) orientations to chain the chunks, then ceil(log2(longest /
// chunk)) merge levels of a warp per merge, O(log^2 longest) orientations
// each; a level visits the items and chunks of the segments still merging
// at it only.
int convex_hulls(const double* x, const double* y, const uint64_t* begins, const uint64_t* ends,
                 uint64_t segments, uint64_t items, uint64_t longest, uint64_t chunk,
                 uint64_t* ring, HullCounts* counts, void* scratch, uint64_t scratch_bytes,
                 cudaStream_t stream, uint64_t* launches, uint64_t* primitive_calls);

}  // namespace cugeo_geometry_cuda::segments
