// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the directory walks (Payload::directory installed): DirWalk, its
// thread and warp forms, and the cover form's per-lane cells.
// Does not own: the plain walk (quadtree_batch_walk.cuh), the kernels and
// paging host code (quadtree_batch.cu).

#include "quadtree_batch_walk.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::index::quadtree {

// ------------------------------------------------------------------------
// Directory walks (Payload::directory installed). Every walk is the same
// ascending-Morton depth-first traversal of the implicit tree; the directory
// gives any node at depth <= its level an O(1) sorted range, and a search
// inside the node's directory cell below it, so a walk's state is only its
// current node and, while emitting or testing, a sorted-range position.
//
// Candidates mode makes exactly QtWalk's decisions (so it publishes the
// single-query cursor sequence), reading each visited node's range.
//
// ExactPoints and CellSuperset decompose the query into aligned blocks, in
// ascending Morton order, without reading memory above the directory level:
//  * CellSuperset emits every block inside the query's directory-cell window
//    (and every touched cell) whole.
//  * ExactPoints emits blocks strictly inside the query grid whole (by
//    monotone quantization all their points lie in the closed query box)
//    and tests each point of the touched boundary cells. A boundary cell
//    holding more than `heavy_cell` points is refined below the directory
//    level (strictly inside: whole; at most leaf capacity or max depth:
//    test) instead, so skewed data does not test whole dense cells.
// Both start at the deepest node containing the query window (its corners'
// common Morton prefix): every node outside it is disjoint from the query.
// The warp form collects up to 32 blocks per round, loads their ranges in
// one parallel step, then publishes them in order.

struct DirectoryView {
    DeviceView view;
    const uint64_t* offsets;
    const double* points;
    uint32_t level;
    uint32_t mode;  // CandidateBatchResult
};

enum : uint32_t { dir_visit = 0, dir_emit = 1, dir_test = 2, dir_done = 3 };

// Boundary cells with more points than this are refined below the level.
constexpr uint64_t heavy_cell = 256;

struct DirWalk {
    GridBounds query;
    uint64_t prefix;
    uint64_t position;
    uint64_t end;
    uint64_t emitted;
    uint32_t depth;
    uint32_t phase;
    // The walk ends when it would leave the subtree at this depth (0: the
    // whole tree; a cover-form lane walks one cover cell's subtree).
    uint32_t top;
    uint32_t reserved;

    __device__ void start(const DirectoryView& dir, const QueryGrid& grid) {
        query = grid.bounds();
        prefix = 0;
        position = end = 0;
        emitted = 0;
        depth = 0;
        top = 0;
        reserved = 0;
        phase = grid.active() ? dir_visit : dir_done;
        if (phase == dir_done ||
            dir.mode == uint32_t(CandidateBatchResult::Candidates))
            return;
        // Deepest node (no deeper than the directory level) containing both
        // window corners, hence the whole window.
        const uint32_t max_depth = dir.view.max_depth;
        const auto low = geometry::morton_code::encode(uint32_t(query.xmin),
                                                       uint32_t(query.ymin));
        const auto high = geometry::morton_code::encode(uint32_t(query.xmax),
                                                        uint32_t(query.ymax));
        uint32_t common = max_depth;
        if (low != high)
            common = (__clzll(low ^ high) - (64 - 2 * max_depth)) / 2;
        depth = common < dir.level ? common : dir.level;
        prefix = low >> (2 * (max_depth - depth));
    }

    __device__ void next_subtree() {
        for (;;) {
            if (depth <= top) {
                phase = dir_done;
                return;
            }
            if ((prefix & 3u) != 3u) {
                ++prefix;
                phase = dir_visit;
                return;
            }
            prefix = geometry::morton_code::parent(prefix);
            --depth;
        }
    }

    __device__ void descend() {
        prefix = geometry::morton_code::child(prefix, 0);
        ++depth;
    }
};

__device__ inline bool strictly_inside(GridBounds node, GridBounds query) {
    return query.xmin < node.xmin && node.xmax < query.xmax &&
           query.ymin < node.ymin && node.ymax < query.ymax;
}

// Exact closed point-in-box through ordered keys (batch::ordered).
__device__ inline bool point_in_box(const double* points, uint64_t position,
                                    const batch::OrderedBox& box) {
    const auto point = __ldg(reinterpret_cast<const double2*>(points) +
                             position);
    const auto x = batch::ordered(point.x);
    const auto y = batch::ordered(point.y);
    return x >= box.xmin && x <= box.xmax && y >= box.ymin && y <= box.ymax;
}

// Sorted range of node (prefix, depth). The warp form searches with the
// whole warp; every lane calls with identical arguments.
template <bool Warp>
__device__ void dir_range(const DirectoryView& dir, uint64_t prefix,
                          uint32_t depth, unsigned lane, uint64_t* begin,
                          uint64_t* end) {
    if (depth <= dir.level) {
        const uint32_t shift = 2 * (dir.level - depth);
        *begin = dir.offsets[prefix << shift];
        *end = dir.offsets[(prefix + 1) << shift];
        return;
    }
    const auto cell = prefix >> (2 * (depth - dir.level));
    const auto window_begin = dir.offsets[cell];
    const auto window_end = dir.offsets[cell + 1];
    const auto codes = geometry::morton_code::prefix_range(
        prefix, depth, dir.view.max_depth);
    if constexpr (Warp) {
        *begin = warp_first_at_least(dir.view.codes, window_begin, window_end,
                                     codes.first, lane);
        *end = warp_first_at_least(dir.view.codes, *begin, window_end,
                                   codes.last + 1, lane);
    } else {
        *begin = first_at_least(dir.view.codes, window_begin, window_end,
                                codes.first);
        *end = first_at_least(dir.view.codes, *begin, window_end,
                              codes.last + 1);
    }
}

// Decision at an overlapping node that needs its range: Candidates mode
// everywhere, ExactPoints below the directory level.
__device__ inline uint32_t ranged_action(const DirectoryView& dir,
                                         const DirWalk& walk, GridBounds node,
                                         uint64_t count) {
    const bool leaf =
        count <= dir.view.leaf_capacity || walk.depth == dir.view.max_depth;
    if (dir.mode == uint32_t(CandidateBatchResult::Candidates))
        return leaf ? dir_emit : dir_visit;
    if (strictly_inside(node, walk.query)) return dir_emit;
    return leaf ? dir_test : dir_visit;
}

// Block decision at an overlapping node at depth <= level (no memory).
__device__ inline uint32_t block_action(const DirectoryView& dir,
                                        const DirWalk& walk, GridBounds node) {
    if (dir.mode == uint32_t(CandidateBatchResult::CellSuperset)) {
        if (walk.depth >= dir.level) return dir_emit;
        const uint32_t shift = dir.view.max_depth - dir.level;
        return (walk.query.xmin >> shift) <= (node.xmin >> shift) &&
                       (node.xmax >> shift) <= (walk.query.xmax >> shift) &&
                       (walk.query.ymin >> shift) <= (node.ymin >> shift) &&
                       (node.ymax >> shift) <= (walk.query.ymax >> shift)
                   ? dir_emit
                   : dir_visit;
    }
    if (strictly_inside(node, walk.query)) return dir_emit;
    return walk.depth >= dir.level ? dir_test : dir_visit;
}

__device__ inline bool ranged(const DirectoryView& dir, const DirWalk& walk) {
    return dir.mode == uint32_t(CandidateBatchResult::Candidates) ||
           walk.depth > dir.level;
}

// Advances a dir_visit walk to its next node to publish (dir_emit/dir_test
// with its range loaded) or dir_done. Block-mode nodes at depth <= level
// need no load until they publish; a heavy boundary cell is refined.
template <bool Warp>
__device__ void dir_seek(const DirectoryView& dir, DirWalk& walk,
                         unsigned lane) {
    while (walk.phase == dir_visit) {
        const auto node =
            node_grid_bounds(walk.prefix, walk.depth, dir.view.max_depth);
        if (!overlaps(node, walk.query)) {
            walk.next_subtree();
            continue;
        }
        uint64_t begin = 0;
        uint64_t end = 0;
        uint32_t action = dir_visit;
        if (ranged(dir, walk)) {
            dir_range<Warp>(dir, walk.prefix, walk.depth, lane, &begin, &end);
            if (begin == end) {
                walk.next_subtree();
                continue;
            }
            action = ranged_action(dir, walk, node, end - begin);
        } else {
            action = block_action(dir, walk, node);
            if (action != dir_visit) {
                dir_range<Warp>(dir, walk.prefix, walk.depth, lane, &begin,
                                &end);
                if (begin == end) {
                    walk.next_subtree();
                    continue;
                }
                if (action == dir_test && end - begin > heavy_cell &&
                    walk.depth < dir.view.max_depth)
                    action = dir_visit;  // Refine a heavy boundary cell.
            }
        }
        if (action == dir_visit) {
            walk.descend();
            continue;
        }
        walk.phase = action;
        walk.position = begin;
        walk.end = end;
    }
}

// Thread form. Returns false when the sink stops; the walk then resumes
// after the candidate that stopped it.
template <bool Counting, class Sink>
__device__ bool dir_run(const DirectoryView& dir, DirWalk& walk,
                        const batch::OrderedBox& box, Sink& sink) {
    for (;;) {
        dir_seek<false>(dir, walk, 0);
        if (walk.phase == dir_done) return true;
        if (walk.phase == dir_emit) {
            if constexpr (Counting) {
                if (!sink.add(walk.end - walk.position)) return false;
                walk.position = walk.end;
            } else {
                while (walk.position < walk.end)
                    if (!sink(dir.view.rows[walk.position++])) return false;
            }
        } else {
            while (walk.position < walk.end) {
                const auto position = walk.position++;
                if (point_in_box(dir.points, position, box) &&
                    !sink(dir.view.rows[position]))
                    return false;
            }
        }
        walk.next_subtree();
    }
}

// Publishes the current dir_emit/dir_test range with the whole warp.
// Returns false when the sink fills (the walk then resumes after the
// candidate that filled it).
template <class Sink>
__device__ bool warp_publish(const DirectoryView& dir, DirWalk& walk,
                             const batch::OrderedBox& box, Sink& sink,
                             unsigned lane) {
    if (walk.phase == dir_emit) {
        walk.position +=
            sink.warp_run(dir.view.rows, walk.position, walk.end, lane);
        return !sink.full();
    }
    while (walk.position < walk.end) {
        const auto position = walk.position + lane;
        const bool hit =
            position < walk.end && point_in_box(dir.points, position, box);
        const auto mask = __ballot_sync(batch::full_mask, hit);
        const auto row = hit ? dir.view.rows[position] : 0;
        const auto taken = sink.warp_mask(mask, lane, row);
        if (sink.full()) {
            // Resume after the last taken candidate (taken >= 1).
            auto bits = mask;
            for (unsigned k = 1; k < taken; ++k) bits &= bits - 1;
            walk.position += __ffs(bits);
            return false;
        }
        walk.position =
            walk.end - walk.position > 32 ? walk.position + 32 : walk.end;
    }
    return true;
}

// Warp form (candidate_batch.cuh lane group contract: the whole warp walks
// one query with identical state; every loop below is warp uniform).
template <class Sink>
__device__ bool dir_run_warp(const DirectoryView& dir, DirWalk& walk,
                             const batch::OrderedBox& box, Sink& sink,
                             unsigned lane) {
    for (;;) {
        if (walk.phase == dir_emit || walk.phase == dir_test) {
            if (!warp_publish(dir, walk, box, sink, lane)) return false;
            walk.next_subtree();
        }
        if (walk.phase == dir_done) return true;
        if (ranged(dir, walk)) {
            dir_seek<true>(dir, walk, lane);
            continue;
        }
        // One round: collect up to 32 blocks (lane k keeps block k's node
        // and action), load their ranges in parallel, publish in order.
        uint64_t my_prefix = 0;
        uint32_t my_depth = 0;
        uint32_t my_action = dir_done;
        unsigned blocks = 0;
        while (blocks < 32 && walk.phase == dir_visit &&
               walk.depth <= dir.level) {
            const auto node = node_grid_bounds(walk.prefix, walk.depth,
                                               dir.view.max_depth);
            if (!overlaps(node, walk.query)) {
                walk.next_subtree();
                continue;
            }
            const auto action = block_action(dir, walk, node);
            if (action == dir_visit) {
                walk.descend();
                continue;
            }
            if (lane == blocks) {
                my_prefix = walk.prefix;
                my_depth = walk.depth;
                my_action = action;
            }
            ++blocks;
            walk.next_subtree();
        }
        uint64_t my_begin = 0;
        uint64_t my_end = 0;
        if (lane < blocks)
            dir_range<false>(dir, my_prefix, my_depth, lane, &my_begin,
                             &my_end);
        for (unsigned k = 0; k < blocks; ++k) {
            const auto begin = __shfl_sync(batch::full_mask, my_begin, k);
            const auto end = __shfl_sync(batch::full_mask, my_end, k);
            if (begin == end) continue;
            DirWalk block = walk;
            block.prefix = __shfl_sync(batch::full_mask, my_prefix, k);
            block.depth = __shfl_sync(batch::full_mask, my_depth, k);
            block.phase = __shfl_sync(batch::full_mask, my_action, k);
            block.position = begin;
            block.end = end;
            if (block.phase == dir_test && end - begin > heavy_cell &&
                block.depth < dir.view.max_depth) {
                // Refine this cell below the level; the blocks after it are
                // collected again once its subtree is done.
                walk = block;
                walk.phase = dir_visit;
                walk.descend();
                break;
            }
            if (!warp_publish(dir, block, box, sink, lane)) {
                walk = block;
                return false;
            }
        }
    }
}

// Cover form (block modes, fresh queries). The deepest level whose cells
// overlapping the query window number at most 32 gives one cover cell per
// lane; each lane walks its cell's subtree as a thread-form walk, so the
// query's work runs 32-wide with no redundant traversal. Cover cells are
// disjoint and their subtrees are consecutive parts of the depth-first
// order, so a lane's Morton-order output offset is the count of the lanes
// whose cell code is smaller, and a lane's suspended walk (with `top`
// reset) is an ordinary whole-tree walk position.
struct Cover {
    DirWalk walk;     // this lane's cell subtree (phase dir_done if none)
    uint64_t code;    // the cell's Morton code at the cover level
};

__device__ inline Cover cover_cell(const DirectoryView& dir, const QueryGrid& grid,
                                   unsigned lane) {
    Cover cover{};
    cover.walk.start(dir, grid);
    cover.code = UINT64_MAX;
    if (cover.walk.phase == dir_done) return cover;
    const uint32_t shift = dir.view.max_depth - dir.level;
    const auto x0 = cover.walk.query.xmin >> shift;
    const auto y0 = cover.walk.query.ymin >> shift;
    const auto x1 = cover.walk.query.xmax >> shift;
    const auto y1 = cover.walk.query.ymax >> shift;
    uint32_t level = dir.level;
    uint64_t width = 0;
    uint64_t cells = 0;
    for (;; --level) {
        const uint32_t coarse = dir.level - level;
        width = (x1 >> coarse) - (x0 >> coarse) + 1;
        cells = width * ((y1 >> coarse) - (y0 >> coarse) + 1);
        if (cells <= 32 || !level) break;
    }
    if (lane >= cells) {
        cover.walk.phase = dir_done;
        return cover;
    }
    const uint32_t coarse = dir.level - level;
    const auto x = (x0 >> coarse) + lane % width;
    const auto y = (y0 >> coarse) + lane / width;
    cover.code = geometry::morton_code::encode(uint32_t(x), uint32_t(y));
    cover.walk.prefix = cover.code;
    cover.walk.depth = level;
    cover.walk.top = level;
    cover.walk.phase = dir_visit;
    return cover;
}

// Sum over the warp's lanes whose cover code precedes `code` (warp uniform).
__device__ inline uint64_t cover_offset(uint64_t code, uint64_t count) {
    uint64_t before = 0;
    for (unsigned other = 0; other < 32; ++other) {
        const auto other_code = __shfl_sync(batch::full_mask, code, other);
        const auto other_count = __shfl_sync(batch::full_mask, count, other);
        if (other_code < code) before += other_count;
    }
    return before;
}

__device__ inline uint64_t cover_total(uint64_t count, uint64_t limit) {
    for (unsigned offset = 16; offset; offset >>= 1)
        count += __shfl_xor_sync(batch::full_mask, count, offset);
    return count < limit ? count : limit;
}

__device__ inline bool dir_begin(const DirectoryView& dir, const QueryGrid& grid,
                                 uint64_t skip, const DirWalk* resume, DirWalk& walk) {
    if (!skip) {
        walk.start(dir, grid);
        return true;
    }
    if (resume->emitted != skip) return false;
    walk = *resume;
    return true;
}

}  // namespace cugeo_geometry_cuda::index::quadtree
