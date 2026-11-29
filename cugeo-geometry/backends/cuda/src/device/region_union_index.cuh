// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the segment index of the region union passes: one bounding volume
// hierarchy per row over the row's segments (a Karras radix tree on Morton
// codes of the segment boxes' centres, the row in the key's high bits so
// one sort builds every row's tree), its single-precision boxes relative
// to the row's origin and rounded outward (a superset of every segment's
// binary64 box less that origin, so a box test never drops a segment that
// meets a query shifted by the same origin), and the traversals the passes
// run on it: segments of the row whose boxes meet a box, or meet a query's
// own box among the segments sorted after it (each pair once).
// Does not own: what a pass does with a candidate segment (exact tests in
// region_union_{noding,depth,certify}.cu) or the segment view (Lines).

#include "region_union_internal.cuh"

#include <cuda_runtime.h>
#include <stdint.h>

namespace cugeo_geometry_cuda::region_union::detail {

// A node reference: a leaf (a sorted segment position) when kLeaf is set,
// else an internal node.
constexpr uint32_t kLeaf = 0x80000000u;
constexpr uint32_t kNoNode = 0xffffffffu;
// Stack depth of a traversal: Morton bits (32) plus the index bits that
// split equal codes (31), with a margin.
constexpr int kStackDepth = 72;

struct Box {
    float min_x, min_y, max_x, max_y;
};

#ifdef __CUDACC__
// The binary64 box [min, max] less `origin`, rounded outward to single
// precision. Each bound is rounded twice in one direction, so for any
// finite origin a lower bound never exceeds the exact difference and an
// upper bound is never below it, overflow to the largest finite value or to
// an infinity included; and each is monotone in its input. A leaf box is
// this box of its segment's binary64 box, so with a query box made the same
// way from the same origin, a segment box that meets the query gives a leaf
// box that meets the query's (by the first property), and one that contains
// the query gives a leaf box that contains the query's (by the second).
__device__ __forceinline__ Box relative_box(Point origin, double min_x, double min_y,
                                            double max_x, double max_y) {
    return {__double2float_rd(__dsub_rd(min_x, origin.x)),
            __double2float_rd(__dsub_rd(min_y, origin.y)),
            __double2float_ru(__dsub_ru(max_x, origin.x)),
            __double2float_ru(__dsub_ru(max_y, origin.y))};
}
#endif

// usable: built (a lines view of 2^32 points, 2^31 segments or 2^32 rows or
// more is not indexed; a run keeps within Options::max_points, so the
// passes never meet one).
struct SegmentIndex {
    bool usable = false;
    uint64_t rows = 0;
    uint32_t segments = 0;
    const Box* leaf_box = nullptr;        // per sorted position
    const uint32_t* leaf_vertex = nullptr;  // the segment's first point
    const Box* node_box = nullptr;        // per internal node; a NaN leaf bound is infinite
    const uint2* node_child = nullptr;    // left, right references
    const uint32_t* node_last = nullptr;  // last sorted position below the node
    const uint32_t* row_root = nullptr;   // per row; kNoNode for no segment
    // Per row: the first point of its first indexed segment, each ordinate
    // 0 where that is not finite, or (0, 0) for a row without one. Boxes
    // are relative to it, so their precision follows the row's extent, not
    // its distance from (0, 0).
    const Point* row_origin = nullptr;
};

#ifdef __CUDACC__
__device__ __forceinline__ bool box_meets(const Box& a, const Box& b) {
    return !(a.min_x > b.max_x || b.min_x > a.max_x || a.min_y > b.max_y || b.min_y > a.max_y);
}

// Every leaf below `start` whose box passes `keep(box)`: visit(position,
// vertex). Internal nodes are entered when their box passes. Boxes are
// relative to the row's origin; `keep` compares them with its query's
// relative_box.
template <class Keep, class Visit>
__device__ void for_each_segment_below(const SegmentIndex& index, uint32_t start, Keep keep,
                                       Visit visit) {
    uint32_t stack[kStackDepth];
    int top = 0;
    stack[top++] = start;
    while (top > 0) {
        const uint32_t node = stack[--top];
        if (node & kLeaf) {
            const uint32_t position = node & ~kLeaf;
            if (keep(index.leaf_box[position])) visit(position, index.leaf_vertex[position]);
            continue;
        }
        if (!keep(index.node_box[node])) continue;
        const uint2 child = index.node_child[node];
        stack[top++] = child.y;
        stack[top++] = child.x;
    }
}

// for_each_segment_below over the row's tree, by one thread.
template <class Keep, class Visit>
__device__ void for_each_segment(const SegmentIndex& index, uint64_t row, Keep keep,
                                 Visit visit) {
    const uint32_t root = index.row_root[row];
    if (root != kNoNode) for_each_segment_below(index, root, keep, visit);
}

// The same leaves visited by the 32 lanes of a warp, each leaf by one lane:
// breadth first from the root, a node per lane, while fewer nodes are open
// than there are lanes (a passing internal node opens its two children),
// then each lane below its open nodes with a stack of its own. `open` is
// the warp's own shared array of 64 entries; every lane calls with the same
// row and every lane's `keep` and `visit` see the same ray.
template <class Keep, class Visit>
__device__ void for_each_segment_warp(const SegmentIndex& index, uint64_t row, Keep keep,
                                      Visit visit, uint32_t* open, unsigned lane) {
    const uint32_t root = index.row_root[row];
    if (root == kNoNode) return;
    if (lane == 0) open[0] = root;
    __syncwarp();
    uint32_t size = 1;
    while (size > 0 && size < 32) {
        const uint32_t node = lane < size ? open[lane] : kNoNode;
        __syncwarp();
        bool opens = false;
        uint2 child{};
        if (lane < size) {
            if (node & kLeaf) {
                const uint32_t position = node & ~kLeaf;
                if (keep(index.leaf_box[position])) visit(position, index.leaf_vertex[position]);
            } else if (keep(index.node_box[node])) {
                opens = true;
                child = index.node_child[node];
            }
        }
        const unsigned opening = __ballot_sync(0xffffffffu, opens);
        if (opens) {
            const uint32_t at = 2 * __popc(opening & ((1u << lane) - 1u));
            open[at] = child.x;
            open[at + 1] = child.y;
        }
        size = 2 * __popc(opening);
        __syncwarp();
    }
    for (uint32_t j = lane; j < size; j += 32) for_each_segment_below(index, open[j], keep, visit);
    __syncwarp();
}

// for_each_segment_warp spread over a group of `width` consecutive warps of
// the block (a power of two up to kThreads / 32), each leaf by one lane:
// the group's first warp opens the tree breadth first, 32 nodes a step,
// while fewer nodes are open than the group has lanes; then every lane of
// the group walks below the open nodes of its own rank. Every thread of the
// block calls it together, as it holds a block barrier (a group without a
// row passes kNoRow); `open` is the group's own shared array of
// 128 * width + 2 entries, free again after the block's next barrier.
constexpr uint64_t kNoRow = UINT64_MAX;
template <class Keep, class Visit>
__device__ void for_each_segment_group(const SegmentIndex& index, uint64_t row, unsigned width,
                                       Keep keep, Visit visit, uint32_t* open) {
    const unsigned lane = threadIdx.x & 31, rank = (threadIdx.x >> 5) & (width - 1);
    const uint32_t lanes = 32 * width;
    if (rank == 0) {
        uint32_t *current = open, *next = open + 2 * lanes;
        const uint32_t root = row == kNoRow ? kNoNode : index.row_root[row];
        uint32_t size = root == kNoNode ? 0 : 1;
        if (lane == 0) current[0] = root;
        __syncwarp();
        while (size > 0 && size < lanes) {
            uint32_t made = 0;
            for (uint32_t base = 0; base < size; base += 32) {
                bool opens = false;
                uint2 child{};
                if (base + lane < size) {
                    const uint32_t node = current[base + lane];
                    if (node & kLeaf) {
                        const uint32_t position = node & ~kLeaf;
                        if (keep(index.leaf_box[position]))
                            visit(position, index.leaf_vertex[position]);
                    } else if (keep(index.node_box[node])) {
                        opens = true;
                        child = index.node_child[node];
                    }
                }
                const unsigned opening = __ballot_sync(0xffffffffu, opens);
                if (opens) {
                    const uint32_t at = made + 2 * __popc(opening & ((1u << lane) - 1u));
                    next[at] = child.x;
                    next[at + 1] = child.y;
                }
                made += 2 * __popc(opening);
            }
            __syncwarp();
            uint32_t* const done = current;
            current = next;
            next = done;
            size = made;
        }
        if (lane == 0) {
            open[4 * lanes] = size;
            open[4 * lanes + 1] = current == open ? 0 : 2 * lanes;
        }
    }
    __syncthreads();
    const uint32_t size = open[4 * lanes], *frontier = open + open[4 * lanes + 1];
    for (uint32_t j = 32 * rank + lane; j < size; j += lanes)
        for_each_segment_below(index, frontier[j], keep, visit);
}

// Every leaf after sorted position `position` in the row's tree whose box
// meets `box` (relative to the row's origin, as leaf_box[position] is):
// each unordered pair of segments is reported by exactly one of its two
// members.
template <class Visit>
__device__ void for_each_later_overlap(const SegmentIndex& index, uint64_t row, uint32_t position,
                                       const Box& box, Visit visit) {
    uint32_t stack[kStackDepth];
    int top = 0;
    const uint32_t root = index.row_root[row];
    if (root == kNoNode || (root & kLeaf)) return;
    stack[top++] = root;
    while (top > 0) {
        const uint32_t node = stack[--top];
        if (node & kLeaf) {
            const uint32_t other = node & ~kLeaf;
            if (other > position && box_meets(box, index.leaf_box[other]))
                visit(other, index.leaf_vertex[other]);
            continue;
        }
        if (index.node_last[node] <= position || !box_meets(box, index.node_box[node])) continue;
        const uint2 child = index.node_child[node];
        stack[top++] = child.y;
        stack[top++] = child.x;
    }
}
#endif

// Builds the per-row trees over every segment of `lines` (a present row's
// point v whose successor is in its line), or leaves the index unusable when
// it is too large. Allocations come from `scope`; they live as long as it does.
int build_segment_index(const Lines& lines, Scope& scope, SegmentIndex& index);
// The same over the given segments (their first points, ascending, every
// one starting a segment of `lines`), which spares the selection and its
// host read.
int build_segment_index(const Lines& lines, const uint32_t* segments, uint32_t count,
                        Scope& scope, SegmentIndex& index);

// --- candidate pairs (region_union_pairs.cu) --------------------------------

// The pairs for_each_later_overlap visits, as (sorted position, vertex of
// the other segment), position-major and in traversal order, over the
// positions of rows with row_ok[row] (row_ok null: every row). A pass tests
// them a thread per pair: walking the tree costs little next to the exact
// tests, which would otherwise run inside each walk, a thread per segment,
// as unevenly as the segments' candidate counts. The pairs come in chunks
// of consecutive positions of at most chunk_pairs pairs (a position with
// more is a chunk of its own), each in workspace memory released after its
// visit.
int count_pairs(const Lines& lines, const SegmentIndex& index, const uint8_t* row_ok,
                uint64_t* counts, cudaStream_t stream, uint64_t* launches);
int write_pairs(const Lines& lines, const SegmentIndex& index, const uint8_t* row_ok,
                const uint64_t* offsets, uint32_t begin, uint32_t end, uint2* pairs,
                cudaStream_t stream, uint64_t* launches);
// The end of the chunk starting at position `begin` and its pair count.
int pair_chunk(const uint64_t* offsets, uint32_t positions, uint32_t begin,
               uint64_t chunk_pairs, Workspace& ws, uint32_t& end, uint64_t& count);

// visit(pairs, count) per chunk, in position order; returns a cudaError_t
// (nonzero stops the walk).
template <class Visit>
int for_each_pair_chunk(const Lines& lines, const SegmentIndex& index, const uint8_t* row_ok,
                        uint64_t chunk_pairs, Workspace& ws, Visit&& visit) {
    const uint32_t n = index.segments;
    if (!n) return 0;
    Scope scope(ws);
    auto* offsets = scope.get<uint64_t>(uint64_t(n) + 1);
    uint64_t total = 0;
    if (int s = count_pairs(lines, index, row_ok, offsets, ws.stream, &ws.launches)) return s;
    if (int s = exclusive_sum(offsets, uint64_t(n) + 1, ws, total)) return s;
    if (chunk_pairs == 0) chunk_pairs = 1;
    for (uint32_t begin = 0; begin < n;) {
        uint32_t end = n;
        uint64_t count = total;
        if (total > chunk_pairs) {
            if (int s = pair_chunk(offsets, n, begin, chunk_pairs, ws, end, count)) return s;
        }
        if (count) {
            Scope chunk(ws);
            auto* pairs = chunk.get<uint2>(count);
            if (int s = write_pairs(lines, index, row_ok, offsets, begin, end, pairs, ws.stream,
                                    &ws.launches))
                return s;
            if (int s = visit(static_cast<const uint2*>(pairs), count)) return s;
        }
        begin = end;
    }
    return 0;
}

// --- noding pass that reads the index ---------------------------------------

// Intersections of every pair of segments of a row whose boxes overlap (the
// candidate pairs, the lower segment first): the pairs that meet other than
// trivially, then their nodes in the order of their (lower, upper)
// segments, which is the block pass's order, in nodes[0, crossings) of a
// `crossings + extra` array allocated in `scope`; the pairs that meet mark
// mode.proper.
int tree_intersections(const Lines& curves, const SegmentIndex& index, uint64_t chunk_pairs,
                       Crossings mode, uint64_t extra, Scope& scope, Node*& nodes,
                       uint64_t& crossings);

// --- depth passes that read the index ---------------------------------------

// The noder's certification (region_union_noder.cuh): bad[k] = 1 for every
// run of an ok row with a segment touching another segment of the row
// anywhere but at a run end both share (an identical copy only when both
// are whole one-segment runs); 0 otherwise.
int certify_runs(const Lines& runs, const SegmentIndex& index, const uint8_t* row_ok,
                 uint64_t chunk_pairs, uint8_t* bad, Workspace& ws);
// Rays of runs list[at[i]] (i < count) through the index: each run settled
// (direction[k], what is observed of it, its row's failure) and the depth
// right of its first segment in right_depth[i]. A ray takes `warps` warps
// (1, 2, 4 or 8), or with 0 one warp, or up to kThreads / 32 while count
// times that stays within 32 warps per SM of the device; the parts of a ray
// add up in any order, so every width gives the same bits.
int cast_runs(const Lines& runs, const SegmentIndex& index, const uint64_t* list,
              const uint64_t* at, uint64_t count, unsigned warps, const uint64_t* run_curve,
              const int8_t* weights, const Rule& rule, int8_t* direction,
              const Observed& observed, long long* right_depth, Failures failure,
              cudaStream_t stream, uint64_t* launches);
// The runs of at least 2 points in ok rows, in run order, into `list`
// (runs.lines entries); their number into *count (device), which the
// caller reads with its next batch.
int list_propagating(const Lines& runs, const uint8_t* row_ok, uint64_t* list, uint64_t* count,
                     Workspace& ws);
// The sectors around every node of the listed runs (out.list, out.count
// from list_propagating): per run, the depth change from the sector at
// angle 0 to either side of its OUT end and counterclockwise of its IN end,
// and its lowest coincident copy. Needs no index; rows and runs must fit in
// 32 and 31 bits (an index of them is usable). Allocated in `scope`. Rows
// share no node, so the ends are sorted in chunks of whole rows of about
// chunk_runs runs (a larger row is one chunk), bounding the sort's memory.
struct Sectors {
    uint64_t* list = nullptr;
    uint64_t count = 0;
    long long *out_before = nullptr, *out_after = nullptr, *in_after = nullptr;
    uint64_t* copy_of = nullptr;
};
int sector_depths(const Lines& runs, const uint64_t* run_curve, const int8_t* weights,
                  uint64_t chunk_runs, Scope& scope, Sectors& out);
// Every listed run settled (direction[k], what is observed of it, its row's
// failure): depths propagated along good runs, from rays at chain seeds and
// bad runs (cast_runs with `ray_warps`).
int propagate_depths(const Lines& runs, const SegmentIndex& index, const Sectors& sectors,
                     unsigned ray_warps, const uint64_t* run_curve, const int8_t* weights,
                     const Rule& rule, const uint8_t* bad, int8_t* direction,
                     const Observed& observed, Failures failure, Workspace& ws,
                     DepthStats& stats);

}  // namespace cugeo_geometry_cuda::region_union::detail
