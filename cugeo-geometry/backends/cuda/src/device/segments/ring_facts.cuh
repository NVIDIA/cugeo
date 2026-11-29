// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: RingFacts, the pair-independent facts of a column's rings, computed
// once per column by segment-parallel reductions (a warp per 32-point chunk,
// then a warp per ring): each ring's XY box, its peak (`Peak`),
// planar::counterclockwise of the stored ring, and
// how many stored points differ from their predecessor (repeated point
// removal); and the ring-aligned chunks behind them (box, NaN flag,
// distinct points before) with boxes of groups of 32 chunks, which per-pair
// passes use to skip the parts of a ring that are far from a box. Also the
// segmented copy of rings with repeated points removed.
// Every box is an fmin/fmax fold, which ignores NaN and orders -0 below +0,
// so a box is the same bits in any reduction order; the peak fold
// (higher_peak) is order-free too. No sum is involved.
// Does not own: which rings a caller wants (it marks them), what a box or
// orientation means to an operation, or device memory (a Workspace).

#include "workspace.h"

#ifdef __CUDACC__
#include "../../geometry/planar_numerics.cuh"
#endif

#include <cmath>
#include <stdint.h>

namespace cugeo_geometry_cuda::segments {

// A closed XY box; min > max on an axis is an empty box.
struct Box {
    double min_x, min_y, max_x, max_y;
};

// The identity of box folds over binary64 points.
__host__ __device__ inline Box empty_box() { return {INFINITY, INFINITY, -INFINITY, -INFINITY}; }

#ifdef __CUDACC__
__device__ __forceinline__ Box merge(const Box& a, const Box& b) {
    return {fmin(a.min_x, b.min_x), fmin(a.min_y, b.min_y), fmax(a.max_x, b.max_x),
            fmax(a.max_y, b.max_y)};
}
__device__ __forceinline__ Box point_box(double x, double y) { return {x, y, x, y}; }
#endif

// A ring's peak candidate (planar::peak_outranks): stored vertex v with its
// point; y NaN for no candidate (no_peak), which a vertex whose y is NaN
// also is.
struct Peak {
    double y, x;
    uint64_t v;
};

__host__ __device__ inline Peak no_peak() { return {NAN, NAN, 0}; }

#ifdef __CUDACC__

// Stored vertex v at point p as a candidate.
__device__ __forceinline__ Peak peak_of(geometry::planar::Point p, uint64_t v) {
    return isnan(p.y) ? no_peak() : Peak{p.y, p.x, v};
}

// The higher candidate, so a fold of a ring's candidates in any order and
// grouping gives its peak, the same bits every time.
__device__ __forceinline__ Peak higher_peak(const Peak& a, const Peak& b) {
    return geometry::planar::peak_outranks({b.x, b.y}, b.v, {a.x, a.y}, a.v) ? b : a;
}

// planar::counterclockwise of a ring of n points (ring[i] its point i,
// stored as vertex begin + i) from the fold of its candidates.
template <class In>
__device__ bool counterclockwise_from(const In& ring, uint64_t n, const Peak& peak,
                                      uint64_t begin) {
    return !isnan(peak.y) && geometry::planar::counterclockwise_at(ring, n, peak.v - begin);
}
#endif

// A ring is split into chunks of kChunkPoints stored points; chunk c owns
// the ring's points [32 c, 32 c + 32). Its box covers those points and the
// next chunk's first point, so it holds every segment that starts in it.
constexpr uint64_t kChunkPoints = 32;
// The chunks of a ring of n stored points.
__host__ __device__ inline uint64_t chunks_of(uint64_t n) {
    return (n + kChunkPoints - 1) / kChunkPoints;
}
// Chunks are grouped by kGroupChunks consecutive chunks of the column (a
// group may span rings; its box covers all of them).
constexpr uint64_t kGroupChunks = 32;

// Rings of a column: `stride` doubles per vertex (X and Y first) and ring
// r's vertices [ring_vertices[r], ring_vertices[r + 1]); with ring_vertices
// null, ring r is vertex r (a point column). ring_chunks and ring_chunk_facts
// return cudaErrorInvalidValue for a stride below 2.
struct RingColumn {
    const double* coordinates;
    const uint64_t* ring_vertices;
    uint64_t rings;
    uint64_t stride;
};

#ifdef __CUDACC__
// Device access to a RingColumn's rings and points.
struct RingView {
    const double* xy;
    const uint64_t* ring_vertices;
    uint64_t stride;
    __device__ uint64_t begin(uint64_t r) const { return ring_vertices ? ring_vertices[r] : r; }
    __device__ uint64_t end(uint64_t r) const { return ring_vertices ? ring_vertices[r + 1] : r + 1; }
    __device__ geometry::planar::Point point(uint64_t v) const {
        return {xy[stride * v], xy[stride * v + 1]};
    }
};
__host__ __device__ inline RingView view_of(const RingColumn& c) {
    return {c.coordinates, c.ring_vertices, c.stride};
}
#endif

// The facts of a column's wanted rings. A ring that is not wanted has the
// identity box, no_peak, ccw 0, distinct 0 and no chunks.
struct RingFacts {
    uint64_t rings = 0;
    Box* box = nullptr;           // per ring: the fold of its stored points
    Peak* peak = nullptr;         // per ring: its peak
    uint8_t* ccw = nullptr;       // per ring: counterclockwise (4+ points), else 0
    uint64_t* distinct = nullptr; // per ring: stored points unequal to their predecessor
    uint64_t* ring_chunks = nullptr;  // rings + 1: ring r's chunks
    uint64_t chunks = 0;
    Box* chunk_box = nullptr;            // per chunk
    uint8_t* chunk_nan = nullptr;        // per chunk: a covered coordinate is NaN
    uint64_t* chunk_distinct = nullptr;  // chunks + 1: distinct points of earlier chunks
    uint64_t groups = 0;
    Box* group_box = nullptr;      // per group of kGroupChunks chunks
    uint8_t* group_nan = nullptr;  // per group
};

// Which facts a caller reads: all of them, or (kBoxes) each ring's box and
// peak only, every other array of RingFacts left null (chunks
// and ring_chunks still count the chunks the boxes were folded from).
enum class Extent : uint8_t { kAll, kBoxes };

// The facts of the rings r with wanted[r] != 0 (every ring when wanted is
// null), allocated from the workspace, in two steps, so that a caller
// reads several columns' chunk totals in one download: ring_chunks counts
// and scans the wanted rings' chunks (the total left in
// facts.ring_chunks[rings], on the device) and, when `longest` is not
// null, raises the device word *longest to the most stored points of a
// wanted ring; the caller sets facts.chunks to the total and
// ring_chunk_facts computes the rest. `identity` starts every box fold:
// empty_box(), or NaN boxes for a caller that tells an all-NaN ring apart.
// With Extent::kBoxes, facts.chunks may exceed the total: it sizes the
// chunk arrays and the passes read the total from facts.ring_chunks. Each
// returns a cudaError_t.
int ring_chunks(const RingColumn& column, const uint8_t* wanted, RingFacts& facts,
                Workspace& workspace, uint64_t* launches, uint64_t* longest = nullptr);
int ring_chunk_facts(const RingColumn& column, const Box& identity, RingFacts& facts,
                     Workspace& workspace, uint64_t* launches, Extent extent = Extent::kAll);
void release(RingFacts& facts, Workspace& workspace);

// The (at most two) columns a batch of ring items reads, with their facts;
// an item names its column by index.
struct ColumnPair {
    RingColumn column[2];
    RingFacts facts[2];
};

// A ring written with its repeated points removed (the first of each run of
// equal points kept): points [out, out + distinct) of the output. An item
// whose ring is kNoRing writes nothing, so a caller may lay items out by
// its own index.
constexpr uint64_t kNoRing = UINT64_MAX;
struct CopyItem {
    uint64_t ring;
    uint64_t out;
    uint32_t column;
    uint32_t reserved;
};

// Writes every item's ring, 2 doubles per point, into xy (a warp per
// 32-point chunk; the chunk total stays on the device). Returns a
// cudaError_t.
int copy_distinct(const ColumnPair& columns, const CopyItem* items, uint64_t count, double* xy,
                  Workspace& workspace, uint64_t* launches);

}  // namespace cugeo_geometry_cuda::segments
