// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the decomposition of one row pair refined by relation (Covers and
// Contains, region_relate_warp.cuh; Touches, region_touches_warp.cuh) into
// work items and the map from an item number to its vertex blocks: the plan
// of a pair (which items it has), and the k-th block of a row whose box
// meets a window, counted over the block / superblock / hyperblock box
// hierarchy.
// Does not own: what an item computes (region_relate_warp.cuh), item
// scheduling (device/region_pair_relate.cu) or the topology it reads.
//
// Items of a pair, in order:
//   - under a LineString holder, one item locating the held line's first
//     vertex;
//   - one item per run of successive holder blocks among those whose boxes
//     meet the window (the intersection of the row boxes, which is the
//     held row's box, since the holder's box holds it);
//   - one item per block of the held row: every one of them meets the
//     window, since it holds a vertex of the held row, so item k is the
//     held row's k-th block without a search.
// Under Touches neither row holds the other: the holder is the row of the
// higher dimension (the left one on a tie), and the held row's items are
// runs of its blocks meeting the window too, found as the holder's are.
// Pairs with a Point row, or a zero-length LineString (the point it
// repeats), are one whole item.
// A run is one block, or more on a row of more than `limit` item blocks:
// a pair has at most `limit` searched items per row, so that the searches,
// each of which may open every node before its run's first block, stay
// linear in the row.
// A block item locates the first vertices of the rings that start in its
// block (a ring of the holder only when it starts inside the window: one
// that starts outside it is not interior to the held row), then walks the
// block's touching segment pairs. The k-th meeting holder block is found by
// descending the box hierarchy with warp prefix sums: a node whose box lies
// inside the window has all of its blocks meeting it and is counted without
// a descent, so only nodes crossing the window's border are opened.

#include "region_region_warp.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_relate_plan {

using region_region_warp::kFullMask;
using region_region_warp::Side;
using region_region_warp::Span;
using region_region_warp::Topology;
using region_region_warp::kBlock;

// Item blocks of a row: every block holding one of its vertices, so the
// block of every ring start (the segments of a row end in blocks up to
// (end - 2) / 32; the last one may hold only a one-vertex ring).
__device__ __forceinline__ uint64_t first_item_block(Span span) { return span.begin / kBlock; }
__device__ __forceinline__ uint64_t last_item_block(Span span) { return (span.end - 1) / kBlock; }

__device__ __forceinline__ uint64_t inclusive_sum(uint64_t value, unsigned lane) {
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
        const uint64_t other = __shfl_up_sync(kFullMask, value, offset);
        if (lane >= offset) value += other;
    }
    return value;
}

template <int kLevel>
__device__ __forceinline__ const Box* level_boxes(const Topology& topology) {
    if constexpr (kLevel == 0) return topology.blocks;
    else if constexpr (kLevel == 1) return topology.superblocks;
    else return topology.hyperblocks;
}

// Blocks [first, last] of a row, and the window they are tested against.
struct Meeting {
    const Topology& topology;
    uint64_t first, last;
    Box window;
};

// Walks nodes [from, to] of level kLevel (0 blocks, 1 superblocks, 2
// hyperblocks) in block order, consuming `k` by the number of blocks of
// [first, last] meeting the window under each node; returns true with
// `found` = the block where k reaches zero. Warp-uniform.
template <int kLevel>
__device__ bool seek(const Meeting& m, uint64_t from, uint64_t to, uint64_t& k, uint64_t& found,
                     unsigned lane) {
    constexpr uint64_t kSpan = kLevel == 0 ? 1 : kLevel == 1 ? 32 : 1024;  // blocks per node
    for (uint64_t group = from; group <= to; group += 32) {
        const uint64_t node = group + lane;
        const bool in = node <= to;
        const Box box = in ? level_boxes<kLevel>(m.topology)[node] : empty_box();
        const bool meets = in && overlaps(box, m.window);
        const bool whole = meets && (kLevel == 0 || contains(m.window, box));
        const uint64_t low = max(node * kSpan, m.first);
        const uint64_t high = min(node * kSpan + kSpan - 1, m.last);
        const uint64_t blocks = whole && high >= low ? high - low + 1 : 0;
        const uint64_t prefix = inclusive_sum(blocks, lane);
        const unsigned open = __ballot_sync(kFullMask, meets && !whole);
        unsigned start = 0;  // lanes below start are consumed
        for (;;) {
            const unsigned rest = start < 32 ? open & (kFullMask << start) : 0u;
            const unsigned stop = rest ? __ffs(rest) - 1 : 32;
            const uint64_t before = start ? __shfl_sync(kFullMask, prefix, start - 1) : 0;
            const uint64_t upto = stop ? __shfl_sync(kFullMask, prefix, stop - 1) : 0;
            if (k < upto - before) {
                const unsigned target = __ffs(__ballot_sync(
                                            kFullMask, lane >= start && lane < stop &&
                                                           prefix - before > k)) -
                                        1;
                const uint64_t target_prefix = __shfl_sync(kFullMask, prefix, target);
                const uint64_t target_blocks = __shfl_sync(kFullMask, blocks, target);
                const uint64_t target_low = __shfl_sync(kFullMask, low, target);
                found = target_low + (k - (target_prefix - target_blocks - before));
                return true;
            }
            k -= upto - before;
            if (stop == 32) break;
            if constexpr (kLevel > 0) {
                const uint64_t child = (group + stop) * 32;
                const uint64_t child_first = m.first / (kSpan / 32);
                const uint64_t child_last = m.last / (kSpan / 32);
                if (seek<kLevel - 1>(m, max(child, child_first), min(child + 31, child_last), k,
                                     found, lane))
                    return true;
            }
            start = stop + 1;
        }
    }
    return false;
}

// Seeks over the blocks [first, last] from the coarsest level worth it.
__device__ inline bool seek_blocks(const Meeting& m, uint64_t& k, uint64_t& found,
                                   unsigned lane) {
    const uint64_t first_super = m.first / 32, last_super = m.last / 32;
    if (last_super - first_super < 32)
        return seek<1>(m, first_super, last_super, k, found, lane);
    return seek<2>(m, first_super / 32, last_super / 32, k, found, lane);
}

// How many item blocks of the row with vertices `span` meet `window`.
__device__ inline uint64_t count_meeting(const Topology& topology, Span span, Box window,
                                         unsigned lane) {
    if (span.end <= span.begin) return 0;
    const Meeting m{topology, first_item_block(span), last_item_block(span), window};
    uint64_t k = UINT64_MAX, found = 0;
    seek_blocks(m, k, found, lane);
    return UINT64_MAX - k;
}

// The blocks of a run of the row with vertices `span` searched under at
// most `limit` items.
__device__ __forceinline__ uint64_t run_length(Span span, uint64_t limit) {
    return (last_item_block(span) - first_item_block(span) + limit) / limit;
}

// The first item block of the row with vertices `span`, from block `from`
// on, whose box meets `window`; UINT64_MAX if there is none. Warp-uniform.
__device__ inline uint64_t next_meeting(const Topology& topology, Span span, Box window,
                                        uint64_t from, unsigned lane) {
    uint64_t found = UINT64_MAX;
    if (from <= last_item_block(span))
        region_region_warp::each_block(
            topology, from, last_item_block(span), lane,
            [&](Box box) { return overlaps(box, window); },
            [&](uint64_t block, Box) {
                found = block;
                return true;
            });
    return found;
}

// The k-th (from 0) item block of the row meeting `window`; UINT64_MAX if
// there are at most k.
__device__ inline uint64_t kth_meeting(const Topology& topology, Span span, Box window,
                                       uint64_t k, unsigned lane) {
    if (span.end <= span.begin) return UINT64_MAX;
    const Meeting m{topology, first_item_block(span), last_item_block(span), window};
    uint64_t found = UINT64_MAX;
    return seek_blocks(m, k, found, lane) ? found : UINT64_MAX;
}

// The relation a pair is refined under.
enum class Mode : uint8_t { covers, contains, touches };

// A zero-length LineString is logically a Point (contracts/region-pair-predicates.md).
// All 32 lanes must be active with the same row for a warp-uniform result.
__device__ inline bool repeats_one_point(const RegionView& regions, uint64_t row, unsigned lane) {
    const auto span = region_region_warp::row_span(regions, row);
    if (span.end <= span.begin) return false;
    const double x = xy(regions, span.begin, 0), y = xy(regions, span.begin, 1);
    for (uint64_t base = span.begin; base < span.end; base += 32) {
        const uint64_t v = base + lane;
        if (__any_sync(kFullMask, v < span.end && !(xy(regions, v, 0) == x && xy(regions, v, 1) == y)))
            return false;
    }
    return true;
}

// Holder row `ia` of side `a` (ring orientations `a_sides`) and held row
// `ib` of side `b` (`b_sides`).
struct Pair {
    const Side& a;
    uint64_t ia;
    const uint8_t* a_sides;
    const Side& b;
    uint64_t ib;
    const uint8_t* b_sides;
};

// The window of a pair: the intersection of the row boxes.
__device__ __forceinline__ Box window(const Pair& pair) {
    return region_region_warp::intersection(pair.a.bounds[pair.ia], pair.b.bounds[pair.ib]);
}

// `whole`: one item answers the pair alone (the box test, Point rows,
// family pairs that never cover, and rows out of band, which refuse).
// `limit` bounds the searched items of each row.
struct Plan {
    bool whole = true;
    bool in_band = true;
    bool line_first = false;
    uint64_t limit = 1;
    uint64_t holder_items = 0, held_items = 0;
    __device__ uint64_t items() const {
        return whole ? 1 : uint64_t(line_first) + holder_items + held_items;
    }
};

// The plan without the holder's item count (scalar, O(1)). Under Touches
// it lacks the held row's item count too, and a zero-length LineString is
// found by `plan` only.
__device__ inline Plan plan_shape(const Pair& pair, bool in_band, Mode mode, uint64_t limit) {
    Plan p;
    p.in_band = in_band;
    p.limit = limit;
    const auto fa = pair.a.regions.families[pair.a.regions.operand_rows.slot(pair.ia)];
    const auto fb = pair.b.regions.families[pair.b.regions.operand_rows.slot(pair.ib)];
    if (mode == Mode::touches) {
        p.whole = !in_band || !overlaps(pair.a.bounds[pair.ia], pair.b.bounds[pair.ib]) ||
                  fa == 1 || fb == 1;
        return p;
    }
    if (!in_band || !contains(pair.a.bounds[pair.ia], pair.b.bounds[pair.ib])) return p;
    if (fa == 1 || fb == 1) return p;
    const bool a_areal = region_region::is_areal(fa);
    if (!a_areal && fb != 2) return p;
    p.whole = false;
    p.line_first = !a_areal;
    const auto held = region_region_warp::row_span(pair.b.regions, pair.ib);
    if (held.end > held.begin) p.held_items = last_item_block(held) - first_item_block(held) + 1;
    return p;
}

// The searched items of the row with vertices `span`: its runs of blocks
// meeting `window`.
__device__ inline uint64_t searched_items(const Topology& topology, Span span, Box window,
                                          uint64_t limit, unsigned lane) {
    if (span.end <= span.begin) return 0;
    const uint64_t run = run_length(span, limit);
    return (count_meeting(topology, span, window, lane) + run - 1) / run;
}

// The complete plan. Warp-uniform.
__device__ inline Plan plan(const Pair& pair, bool in_band, Mode mode, uint64_t limit,
                            unsigned lane) {
    auto p = plan_shape(pair, in_band, mode, limit);
    if (p.whole) return p;
    if (mode == Mode::touches) {
        if ((pair.a.regions.families[pair.a.regions.operand_rows.slot(pair.ia)] == 2 &&
             repeats_one_point(pair.a.regions, pair.ia, lane)) ||
            (pair.b.regions.families[pair.b.regions.operand_rows.slot(pair.ib)] == 2 &&
             repeats_one_point(pair.b.regions, pair.ib, lane))) {
            p.whole = true;
            return p;
        }
        p.held_items = searched_items(pair.b.topology,
                                      region_region_warp::row_span(pair.b.regions, pair.ib),
                                      window(pair), limit, lane);
    }
    p.holder_items = searched_items(pair.a.topology,
                                    region_region_warp::row_span(pair.a.regions, pair.ia),
                                    window(pair), limit, lane);
    p.whole = p.items() == 0;
    return p;
}

// Contains of an areal holder and a LineString held row needs a witness, and
// so does Touches (a contact) unless one item answers the pair.
__device__ __forceinline__ bool needs_witness(const Pair& pair, const Plan& p, Mode mode) {
    if (mode == Mode::touches) return !p.whole;
    return mode == Mode::contains && !p.whole &&
           region_region::is_areal(pair.a.regions.families[pair.a.regions.operand_rows.slot(pair.ia)]) &&
           pair.b.regions.families[pair.b.regions.operand_rows.slot(pair.ib)] == 2;
}

// The dimension of a region-layout family: 0 Point, 1 LineString, 2 areal.
__device__ __forceinline__ int dimension(uint8_t family) {
    return family == 1 ? 0 : family == 2 ? 1 : 2;
}

}  // namespace cugeo_geometry_cuda::geometry::region_relate_plan
