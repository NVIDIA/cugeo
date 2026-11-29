// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the many-query walk over the implicit tree without a directory:
// per-query quantized grids, the suspended QtWalk and its thread and warp
// forms.
// Does not own: the directory walks (quadtree_directory_walk.cuh), the
// kernels and paging host code (quadtree_batch.cu).

#include "quadtree_internal.cuh"
#include "candidate_batch.cuh"

#include "../geometry/morton_code.h"

#include <cstdint>

namespace cugeo_geometry_cuda::index::quadtree {

// ------------------------------------------------------------------------
// Many-query batch (candidate_batch.cuh paging). Without a directory each
// query's walk (one thread, or one warp for small chunks) replays the
// single-query cursor's ascending-Morton depth-first order and narrows every
// child's code search to its parent's range; with a directory the walks
// below read node ranges from it.

// A query's clamped, quantized grid (make_cursor), computed once per page
// before the walks (quantize_queries), so no lane group repeats the
// bisection. xmin > xmax marks a query with no candidates.
struct QueryGrid {
    uint32_t xmin;
    uint32_t ymin;
    uint32_t xmax;
    uint32_t ymax;

    __device__ bool active() const { return xmin <= xmax; }
    __device__ GridBounds bounds() const { return {xmin, ymin, xmax, ymax}; }
};

// value * 0.5 exactly: for a normal value whose half is normal it is an
// exponent decrement; every other value takes the FP64 multiply.
__device__ inline double exact_half(double value) {
    const long long bits = __double_as_longlong(value);
    const long long exponent = (bits >> 52) & 0x7ff;
    return exponent > 1 && exponent < 0x7ff
               ? __longlong_as_double(bits - (1ll << 52))
               : value * 0.5;
}

// coordinate_code (quadtree.cuh) with identical results: the same midpoints
// (safe_midpoint's two halvings are exact) and comparisons through ordered
// integer keys, so each level issues one FP64 add instead of four FP64 ops.
__device__ inline uint64_t batch_coordinate_code(double value, double minimum,
                                                 double maximum, uint32_t depth) {
    const auto key = batch::ordered(value);
    uint64_t code = 0;
    for (uint32_t level = 0; level < depth; ++level) {
        const double middle = exact_half(minimum) + exact_half(maximum);
        const uint64_t high = key >= batch::ordered(middle);
        code = (code << 1) | high;
        if (high)
            minimum = middle;
        else
            maximum = middle;
    }
    return code;
}

// Suspended single-query walk over the implicit tree, positioned just after
// the last candidate the query published.
struct QtWalk {
    // Code range of the node at each depth of the current path.
    uint64_t path_begin[32];
    uint64_t path_end[32];
    GridBounds query;
    uint64_t prefix;
    // Unpublished rows of the leaf being emitted when `leaf` is set.
    uint64_t position;
    uint64_t end;
    uint64_t emitted;
    uint32_t depth;
    uint32_t leaf;
    uint32_t done;
    uint32_t reserved;

    __device__ void start(const QueryGrid& grid) {
        query = grid.bounds();
        prefix = 0;
        position = end = 0;
        depth = 0;
        leaf = 0;
        done = !grid.active();
    }

    // Moves to the next subtree in Morton order; false when none remains.
    __device__ bool next_subtree() {
        for (;;) {
            if (!depth) return false;
            if ((prefix & 3u) != 3u) {
                ++prefix;
                return true;
            }
            prefix = geometry::morton_code::parent(prefix);
            --depth;
        }
    }

    // The single-query order (ascending Morton DFS, whole leaves). Returns
    // false when the sink stops; the walk then resumes after that row.
    template <bool Counting, class Sink>
    __device__ bool run(const DeviceView& view, Sink& sink) {
        while (!done) {
            if (leaf) {
                if constexpr (Counting) {
                    const auto rows = end - position;
                    if (!sink.add(rows)) return false;
                    position = end;
                } else {
                    while (position < end)
                        if (!sink(view.rows[position++])) return false;
                }
                leaf = 0;
                if (!next_subtree()) done = 1;
                continue;
            }
            if (overlaps(node_grid_bounds(prefix, depth, view.max_depth),
                         query)) {
                const auto window_begin = depth ? path_begin[depth - 1] : 0;
                const auto window_end =
                    depth ? path_end[depth - 1] : view.active_rows;
                const auto codes = geometry::morton_code::prefix_range(
                    prefix, depth, view.max_depth);
                const auto begin = first_at_least(view.codes, window_begin,
                                                  window_end, codes.first);
                const auto stop = first_at_least(view.codes, begin,
                                                 window_end, codes.last + 1);
                if (begin != stop) {
                    if (stop - begin <= view.leaf_capacity ||
                        depth == view.max_depth) {
                        leaf = 1;
                        position = begin;
                        end = stop;
                        continue;
                    }
                    path_begin[depth] = begin;
                    path_end[depth] = stop;
                    prefix = geometry::morton_code::child(prefix, 0);
                    ++depth;
                    continue;
                }
            }
            if (!next_subtree()) done = 1;
        }
        return true;
    }
};

// Warp-cooperative lower bound (candidate_batch.cuh warp walk contract):
// each step probes 32 evenly spaced keys, so a range of n keys takes about
// log32(n) dependent loads instead of log2(n).
__device__ inline uint64_t warp_first_at_least(const uint64_t* codes, uint64_t begin,
                                               uint64_t end, uint64_t needle,
                                               unsigned lane) {
    while (end - begin > 32) {
        const uint64_t span = end - begin;
        const uint64_t step = (span + 31) / 32;
        const uint64_t probe = begin + lane * step;
        const bool below = probe < end && codes[probe] < needle;
        const unsigned count =
            __popc(__ballot_sync(batch::full_mask, below));
        if (!count) return begin;  // codes[begin] >= needle.
        // The answer follows the last probe below the needle and is at most
        // the next probe (or end).
        const uint64_t next = begin + count * step;
        begin = begin + (count - 1) * step + 1;
        end = next < end ? next : end;
    }
    const bool below = begin + lane < end && codes[begin + lane] < needle;
    return begin + __popc(__ballot_sync(batch::full_mask, below));
}

// Warp form of QtWalk::run: identical state in every lane; code searches
// and leaf publication are split across lanes.
template <bool Counting, class Sink>
__device__ bool run_warp(QtWalk& walk, const DeviceView& view, Sink& sink,
                         unsigned lane) {
    while (!walk.done) {
        if (walk.leaf) {
            const auto taken =
                sink.warp_run(view.rows, walk.position, walk.end, lane);
            walk.position += taken;
            if (sink.full()) return false;
            walk.leaf = 0;
            if (!walk.next_subtree()) walk.done = 1;
            continue;
        }
        if (overlaps(node_grid_bounds(walk.prefix, walk.depth,
                                      view.max_depth),
                     walk.query)) {
            const auto window_begin =
                walk.depth ? walk.path_begin[walk.depth - 1] : 0;
            const auto window_end =
                walk.depth ? walk.path_end[walk.depth - 1] : view.active_rows;
            const auto codes = geometry::morton_code::prefix_range(
                walk.prefix, walk.depth, view.max_depth);
            const auto begin = warp_first_at_least(
                view.codes, window_begin, window_end, codes.first, lane);
            const auto stop = warp_first_at_least(
                view.codes, begin, window_end, codes.last + 1, lane);
            if (begin != stop) {
                if (stop - begin <= view.leaf_capacity ||
                    walk.depth == view.max_depth) {
                    walk.leaf = 1;
                    walk.position = begin;
                    walk.end = stop;
                    continue;
                }
                walk.path_begin[walk.depth] = begin;
                walk.path_end[walk.depth] = stop;
                walk.prefix = geometry::morton_code::child(walk.prefix, 0);
                ++walk.depth;
                continue;
            }
        }
        if (!walk.next_subtree()) walk.done = 1;
    }
    return true;
}

// A query whose earlier pages published `skip` > 0 of its candidates resumes
// the suspended walk.
__device__ inline bool begin_walk(const DeviceView& view, const QueryGrid& grid,
                                  uint64_t skip, const QtWalk* resume, QtWalk& walk) {
    if (!skip) {
        walk.start(grid);
        return true;
    }
    if (resume->emitted != skip) return false;
    walk = *resume;
    return true;
}

}  // namespace cugeo_geometry_cuda::index::quadtree
