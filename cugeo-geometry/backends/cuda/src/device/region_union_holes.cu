// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Candidate shells retain shell order. Skipped boxes/chunks contain no
// point or segment counted by containment, preserving the full-scan result.
#include "region_union_index.cuh"

#include <cub/device/device_radix_sort.cuh>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using segments::thread_count;
using segments::thread_index;
constexpr unsigned kFull = 0xffffffffu;
constexpr uint64_t kChunk = 32;  // ring points per chunk box

// A box over binary64 points; a chunk with a NaN coordinate gets the whole
// plane, so no test skips it.
struct PointBox {
    double min_x, min_y, max_x, max_y;
};

__device__ bool box_contains(const Ring& outer, const Ring& inner) {
    return inner.min_x >= outer.min_x && inner.max_x <= outer.max_x &&
           inner.min_y >= outer.min_y && inner.max_y <= outer.max_y;
}

__device__ bool same_box(const Ring& a, const Ring& b) {
    return a.min_x == b.min_x && a.max_x == b.max_x && a.min_y == b.min_y && a.max_y == b.max_y;
}

// A tree box that may hold a shell box containing the hole's box (both
// relative_box of the same origin).
__device__ bool may_contain(const Box& node, const Box& hole) {
    return node.min_x <= hole.min_x && node.min_y <= hole.min_y && node.max_x >= hole.max_x &&
           node.max_y >= hole.max_y;
}

// Shell slot i as the segment (2i, 2i + 1): its box's diagonal, so the
// segment index over these lines is a box tree of the row's shells.
__global__ void diagonals_kernel(const Ring* rings, const uint64_t* shells, uint64_t count,
                                 Point* xy, uint64_t* line_points, uint64_t* line_of,
                                 uint32_t* starts) {
    for (uint64_t i = thread_index(); i <= count; i += thread_count()) {
        line_points[i] = 2 * i;
        if (i == count) continue;
        const Ring& s = rings[shells[i]];
        xy[2 * i] = {s.min_x, s.min_y};
        xy[2 * i + 1] = {s.max_x, s.max_y};
        line_of[2 * i] = line_of[2 * i + 1] = i;
        starts[i] = uint32_t(2 * i);
    }
}

// Chunk c: the box of points [32 c, 32 c + 32] (the segments starting in it).
__global__ void chunk_boxes_kernel(const Point* points, uint64_t count, uint64_t chunks,
                                   PointBox* boxes) {
    for (uint64_t c = thread_index(); c < chunks; c += thread_count()) {
        PointBox b{INFINITY, INFINITY, -INFINITY, -INFINITY};
        bool nan = false;
        const uint64_t end = min(count, kChunk * c + kChunk + 1);
        for (uint64_t v = kChunk * c; v < end; ++v) {
            const Point p = points[v];
            nan |= isnan(p.x) || isnan(p.y);
            b = {fmin(b.min_x, p.x), fmin(b.min_y, p.y), fmax(b.max_x, p.x), fmax(b.max_y, p.y)};
        }
        boxes[c] = nan ? PointBox{-INFINITY, -INFINITY, INFINITY, INFINITY} : b;
    }
}

// visit(slot) for every candidate shell of the hole, in tree order.
template <class Visit>
__device__ void candidates(const SegmentIndex& index, const Ring* rings, const uint64_t* shells,
                           const Ring& hole, Visit visit) {
    const Box box = relative_box(index.row_origin[hole.row], hole.min_x, hole.min_y, hole.max_x,
                                 hole.max_y);
    for_each_segment(
        index, hole.row, [&](const Box& node) { return may_contain(node, box); },
        [&](uint32_t, uint32_t vertex) {
            const uint32_t slot = vertex / 2;
            const Ring& shell = rings[shells[slot]];
            if (!same_box(shell, hole) && box_contains(shell, hole)) visit(slot);
        });
}

__global__ void count_kernel(SegmentIndex index, const Ring* rings, const uint64_t* shells,
                             const uint64_t* holes, uint64_t count, uint64_t* counts) {
    for (uint64_t i = thread_index(); i <= count; i += thread_count()) {
        uint64_t n = 0;
        if (i < count) candidates(index, rings, shells, rings[holes[i]], [&](uint32_t) { ++n; });
        counts[i] = n;
    }
}

__global__ void write_kernel(SegmentIndex index, const Ring* rings, const uint64_t* shells,
                             const uint64_t* holes, const uint64_t* offsets, uint32_t begin,
                             uint32_t end, uint64_t* pairs) {
    const uint64_t base = offsets[begin];
    for (uint64_t i = begin + thread_index(); i < end; i += thread_count()) {
        uint64_t at = offsets[i] - base;
        const uint64_t hole = (i - begin) << 32;
        candidates(index, rings, shells, rings[holes[i]],
                   [&](uint32_t slot) { pairs[at++] = hole | slot; });
    }
}

// The chunks of points [begin, end) of the ring points, a lane per chunk
// (warp-uniform bounds): visit(v) for every point v of a chunk whose box
// passes `keep`.
template <class Keep, class Visit>
__device__ void for_each_kept_point(const PointBox* boxes, uint64_t begin, uint64_t end,
                                    unsigned lane, Keep keep, Visit visit) {
    if (end <= begin) return;
    for (uint64_t c = begin / kChunk + lane; c <= (end - 1) / kChunk; c += 32) {
        if (!keep(boxes[c])) continue;
        const uint64_t last = min(end, kChunk * c + kChunk);
        for (uint64_t v = max(begin, kChunk * c); v < last; ++v) visit(v);
    }
}

// The crossing number of p against the shell's segments (v, v + 1)
// (planar::RayCrossings over the warp's lanes): boundary when any lane
// finds the point on a segment, else the crossing parity. A chunk whose box
// lies left of p, or above or below it, holds no
// segment that counts (a NaN coordinate of p skips nothing by its axis: a
// segment may still count by the other).
__device__ bool inside_or_on(const Point* points, const PointBox* boxes, const Ring& shell,
                             Point p, unsigned lane) {
    planar::RayCrossings counter;
    const uint64_t segments_end = shell.begin + (shell.count ? shell.count - 1 : 0);
    for_each_kept_point(
        boxes, shell.begin, segments_end, lane,
        [&](const PointBox& b) { return !(b.max_x < p.x || b.min_y > p.y || b.max_y < p.y); },
        [&](uint64_t v) {
            counter.add(points[v], points[v + 1], p);
        });
    const bool any_on = __any_sync(kFull, counter.on);
    unsigned crossings = counter.crossings;
    for (unsigned offset = 16; offset; offset >>= 1)
        crossings += __shfl_xor_sync(kFull, crossings, offset);
    return any_on || (crossings & 1u);
}

// The hole's test point: its first point that is not a shell point.
__device__ bool point_not_in(const Point* points, const PointBox* boxes, const Ring& hole,
                             const Ring& shell, unsigned lane, Point& out) {
    for (uint64_t i = 0; i < hole.count; ++i) {
        const Point p = points[hole.begin + i];
        bool found = false;
        for_each_kept_point(
            boxes, shell.begin, shell.begin + shell.count, lane,
            [&](const PointBox& b) {
                return !found && p.x >= b.min_x && p.x <= b.max_x && p.y >= b.min_y &&
                       p.y <= b.max_y;
            },
            [&](uint64_t v) { found |= planar::same(p, points[v]); });
        if (!__any_sync(kFull, found)) {
            out = p;
            return true;
        }
    }
    return false;
}

// A warp per pair of the chunk: contained[k] = the hole's first point that
// is no shell point (point_not_in) lies inside or on the shell (inside_or_on).
__global__ void test_kernel(const Ring* rings, const Point* points, const PointBox* boxes,
                            const uint64_t* shells, const uint64_t* holes, uint32_t begin,
                            const uint64_t* pairs, uint64_t count, uint8_t* contained) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t k = thread_index() >> 5; k < count; k += warps) {
        const uint64_t pair = pairs[k];
        const Ring hole = rings[holes[begin + (pair >> 32)]];
        const Ring shell = rings[shells[uint32_t(pair)]];
        Point test{};
        const bool inside = point_not_in(points, boxes, hole, shell, lane, test) &&
                            inside_or_on(points, boxes, shell, test, lane);
        if (lane == 0) contained[k] = inside;
    }
}

__global__ void fold_kernel(const Ring* rings, const uint64_t* shells, const uint64_t* holes,
                            const uint64_t* offsets, uint32_t begin, uint32_t end,
                            const uint64_t* pairs, const uint8_t* contained,
                            uint64_t free_key, uint64_t* key, Failures failure) {
    const uint64_t base = offsets[begin];
    for (uint64_t i = begin + thread_index(); i < end; i += thread_count()) {
        uint64_t best = kNone64;
        for (uint64_t k = offsets[i] - base; k < offsets[i + 1] - base; ++k) {
            if (!contained[k]) continue;
            const uint64_t shell = shells[uint32_t(pairs[k])];
            if (best == kNone64 || box_contains(rings[best], rings[shell])) best = shell;
        }
        const uint64_t r = holes[i];
        if (best == kNone64) {
            fail(failure, rings[r].row, kUnassignedHole);
            key[r] = 4 * r + free_key;
        } else {
            key[r] = 4 * best + free_key;
        }
    }
}

}  // namespace

int place_free_holes(const Ring* rings, const Point* points, uint64_t point_count,
                     const uint64_t* shells, uint64_t shell_count, const uint64_t* row_shells,
                     uint64_t rows, const uint64_t* holes, uint64_t hole_count,
                     uint64_t chunk_pairs, uint64_t free_key, uint64_t* key, Failures failure,
                     Workspace& ws) {
    if (!hole_count) return 0;
    const auto stream = ws.stream;
    Scope scope(ws);
    // Shells and holes fit in 31 bits: rings are fewer than noded edges.
    auto* xy = scope.get<Point>(2 * shell_count);
    auto* line_points = scope.get<uint64_t>(shell_count + 1);
    auto* line_of = scope.get<uint64_t>(2 * shell_count);
    SegmentIndex index;
    {
        Scope diagonal(ws);
        auto* starts = diagonal.get<uint32_t>(shell_count);
        diagonals_kernel<<<grid(shell_count + 1, kThreads), kThreads, 0, stream>>>(
            rings, shells, shell_count, xy, line_points, line_of, starts);
        ++ws.launches;
        const Lines diagonals{xy, line_points, row_shells, line_of, rows, shell_count,
                              2 * shell_count};
        if (int s = build_segment_index(diagonals, starts, uint32_t(shell_count), scope, index))
            return s;
        if (!index.usable) return int(cudaErrorInvalidValue);
    }
    const uint64_t chunks = (point_count + kChunk - 1) / kChunk;
    auto* boxes = scope.get<PointBox>(chunks);
    if (chunks) {
        chunk_boxes_kernel<<<grid(chunks, kThreads), kThreads, 0, stream>>>(points, point_count,
                                                                           chunks, boxes);
        ++ws.launches;
    }
    auto* offsets = scope.get<uint64_t>(hole_count + 1);
    count_kernel<<<grid(hole_count + 1, kThreads), kThreads, 0, stream>>>(
        index, rings, shells, holes, hole_count, offsets);
    ++ws.launches;
    uint64_t total = 0;
    if (int s = exclusive_sum(offsets, hole_count + 1, ws, total)) return s;
    if (chunk_pairs == 0) chunk_pairs = 1;
    const uint32_t n = uint32_t(hole_count);
    for (uint32_t begin = 0; begin < n;) {
        uint32_t end = n;
        uint64_t count = total;
        if (total > chunk_pairs) {
            if (int s = pair_chunk(offsets, n, begin, chunk_pairs, ws, end, count)) return s;
        }
        Scope chunk(ws);
        uint64_t* pairs = nullptr;
        uint8_t* contained = nullptr;
        if (count) {
            auto* unsorted = chunk.get<uint64_t>(count);
            pairs = chunk.get<uint64_t>(count);
            contained = chunk.get<uint8_t>(count);
            write_kernel<<<grid(end - begin, kThreads), kThreads, 0, stream>>>(
                index, rings, shells, holes, offsets, begin, end, unsorted);
            ++ws.launches;
            // Keys (hole of the chunk, shell slot): each hole's shells in
            // shell order.
            int end_bit = 33;
            while (end_bit < 64 && (uint64_t(1) << (end_bit - 32)) < end - begin) ++end_bit;
            if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                    return cub::DeviceRadixSort::SortKeys(temp, bytes, unsorted, pairs,
                                                          int64_t(count), 0, end_bit, stream);
                }))
                return s;
            test_kernel<<<grid(count, kThreads / 32), kThreads, 0, stream>>>(
                rings, points, boxes, shells, holes, begin, pairs, count, contained);
            ++ws.launches;
        }
        fold_kernel<<<grid(end - begin, kThreads), kThreads, 0, stream>>>(
            rings, shells, holes, offsets, begin, end, pairs, contained, free_key, key, failure);
        ++ws.launches;
        if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
        begin = end;
    }
    return 0;
}

}  // namespace cugeo_geometry_cuda::region_union::detail
