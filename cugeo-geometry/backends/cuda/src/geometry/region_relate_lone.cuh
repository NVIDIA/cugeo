// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Within each in-band row, a lone segment and its existing ring neighbours
// have nonzero length; it meets no non-neighbour and touches each neighbour
// only at their shared endpoint. Its incident rays are determined by itself
// and one neighbour vertex, so local classification equals a full-row ray query.

#include "region_relate_rays.cuh"
#include "region_region_warp.cuh"
#include "warp_pair_waves.cuh"

#include <cuda/atomic>

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_relate_lone {

namespace rw = region_region_warp;
namespace rays = region_relate_rays;
using region_region::OrientationSupport;
using region_relate_rays::Loc;
using region_relate_rays::owner;
using region_region_warp::kBlock;
using region_region_warp::kFullMask;

constexpr uint64_t kNone = UINT64_MAX;

// Bit v - 1 of `bits`: segment (v - 1, v) is lone. Block k's segments end
// at vertices 32k + 1 .. 32k + 32, so word k holds them.
__device__ __forceinline__ bool lone(const uint32_t* bits, uint64_t v) {
    return bits && ((bits[(v - 1) >> 5] >> ((v - 1) & 31)) & 1u);
}

// The end vertices of the segments before and after segment (v - 1, v) of
// ring [begin, end): kNone where a line has no such segment.
struct Neighbours {
    uint64_t before, after;
};

__device__ __forceinline__ Neighbours neighbours(uint64_t begin, uint64_t end, uint64_t v,
                                                 bool areal) {
    const uint64_t before = v - 1 > begin ? v - 1 : areal ? end - 1 : kNone;
    const uint64_t after = v + 1 < end ? v + 1 : areal ? begin + 1 : kNone;
    return {before, after};
}

__device__ __forceinline__ double x_of(const RegionView& regions, uint64_t v) {
    return xy(regions, v, 0);
}
__device__ __forceinline__ double y_of(const RegionView& regions, uint64_t v) {
    return xy(regions, v, 1);
}

__device__ __forceinline__ bool has_length(const RegionView& regions, uint64_t v) {
    return x_of(regions, v - 1) != x_of(regions, v) || y_of(regions, v - 1) != y_of(regions, v);
}

// Whether neighbour (c, d) of segment (a, b), sharing a vertex x with it
// (x = b with c = x, or x = a with d = x), runs back along it: collinear
// and heading the same way from x. `far` is the neighbour's other end and
// `other` the segment's. Unsupported signs count as overlapping.
__device__ __forceinline__ bool folds_back(double ax, double ay, double bx, double by,
                                           double xx, double xy_, double ox, double oy,
                                           double fx, double fy) {
    const auto side = region_region::orient(ax, ay, bx, by, fx, fy);
    if (side.support != OrientationSupport::supported) return true;
    if (side.sign != 0) return false;
    const auto heading = region_relate::sum_of_products(ox, xx, fx, xx, oy, xy_, fy, xy_);
    return heading.support != OrientationSupport::supported || heading.sign > 0;
}

// Clears, in the lone bits of `regions` (every word preset to all ones),
// those of block `block`'s segments that are not lone, and those of other
// blocks' segments that touch them in a block pair this block owns; rows
// out of band (`in_band`, whose pairs are refused before any item runs)
// have none. One warp. Each lane tests its segment against its ring
// neighbours itself; lanes whose segments belong to one row then test them
// together against the other segments of the row's blocks whose boxes meet
// this block's box, one pair of segments with overlapping outward boxes per
// lane (warp_pair_waves.cuh). A pair of distinct blocks belongs to the one
// with the smaller box extent (ties: the higher block, so a walk, in block
// order, meets the equals it owns first), which tests it once for both, so
// a block with a long segment, whose box meets every block of its row,
// leaves those pairs to them and prunes their superblocks. A block with no
// lone segment of a row left stops its walk there and marks the row in
// `stopped` (one byte per row, then one for any row; zeroed before the
// first pass), leaving the pairs it owns undone. The retry pass (`Retry`),
// after the first, tests each lone segment of a marked row against the blocks
// that own a pair with its block and whose segments of the row are all not
// lone. A walk thus ends once its block's segments are all not lone, even
// in a row whose blocks all meet.
template <bool Retry>
__device__ inline void derive(const RegionView& regions, const rw::Topology& topology,
                              const uint8_t* in_band, uint64_t block, unsigned lane,
                              uint32_t* bits, uint8_t* stopped) {
    namespace waves = warp_pair_waves;
    const auto word_of = [&](uint64_t k) {
        uint32_t word = 0;
        if (lane == 0)
            word = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>(bits[k]).load(
                cuda::memory_order_relaxed);
        return __shfl_sync(kFullMask, word, 0);
    };
    uint32_t started = ~0u;
    if constexpr (Retry) {
        if (!stopped[regions.rows]) return;
        started = word_of(block);
        if (!started) return;
    }
    const uint64_t v = block * kBlock + 1 + lane;
    const bool exists = v < regions.vertices && !rw::opens_ring(topology, v);
    uint64_t row = kNone;
    bool alone = false, banded = false;
    double ax = 0, ay = 0, bx = 0, by = 0;
    Box mine_box = empty_box();
    Neighbours near{kNone, kNone};
    // Neighbours sharing their vertex with v's segment, tested here.
    bool after_here = false, before_here = false;
    if (exists) {
        const auto ring = owner(regions.ring_coordinates, 0, regions.rings, v - 1);
        const auto part = owner(regions.part_rings, 0, regions.parts, ring);
        row = owner(regions.row_parts, 0, regions.rows, part);
        near = neighbours(regions.ring_coordinates[ring], regions.ring_coordinates[ring + 1], v,
                          region_region::is_areal(regions.families[regions.operand_rows.slot(row)]));
        ax = x_of(regions, v - 1), ay = y_of(regions, v - 1);
        bx = x_of(regions, v), by = y_of(regions, v);
        mine_box = rw::segment_box(ax, ay, bx, by);
        banded = in_band[row];
        alone = banded && has_length(regions, v) &&
                (near.before == kNone || has_length(regions, near.before)) &&
                (near.after == kNone || has_length(regions, near.after));
        // The neighbour after v starts at v (or, past the closing vertex,
        // at the ring's first vertex); the one before ends at v - 1. A
        // two-segment ring has one neighbour, tested as the one after. A
        // neighbour sharing its vertex with the segment touches it there
        // and elsewhere only when it folds back along it; in band every sign
        // is supported, so that is the pair test's answer. A neighbour that
        // does not share it (an unclosed ring) is tested with the others.
        after_here = near.after != kNone && near.after != v &&
                     x_of(regions, near.after - 1) == bx && y_of(regions, near.after - 1) == by;
        before_here = near.before != kNone && near.before != v && near.before != near.after &&
                      x_of(regions, near.before) == ax && y_of(regions, near.before) == ay;
        if (alone && after_here)
            alone = !folds_back(ax, ay, bx, by, bx, by, ax, ay, x_of(regions, near.after),
                                y_of(regions, near.after));
        if (alone && before_here)
            alone = !folds_back(ax, ay, bx, by, ax, ay, bx, by, x_of(regions, near.before - 1),
                                y_of(regions, near.before - 1));
        if constexpr (Retry) alone = alone && stopped[row] && ((started >> lane) & 1u);
    }
    const bool asked = alone;
    const Box box = topology.blocks[block];
    const float extent = rw::extent(box);
    auto pending = __ballot_sync(kFullMask, exists);
    while (pending) {
        const unsigned leader = __ffs(pending) - 1;
        const uint64_t group_row = __shfl_sync(kFullMask, row, leader);
        const bool mine = exists && row == group_row;
        pending &= ~__ballot_sync(kFullMask, mine);
        const auto span = rw::row_span(regions, group_row);
        rw::each_block(
            topology, span.begin / kBlock, (span.end - 2) / kBlock, lane,
            [&](Box other) {
                return overlaps(other, box) && (Retry || rw::extent(other) >= extent);
            },
            [&](uint64_t other, Box other_box) {
                if (!__any_sync(kFullMask, mine && alone)) {
                    if (!Retry && lane == 0 && in_band[group_row])
                        stopped[group_row] = stopped[regions.rows] = 1;
                    return true;
                }
                const bool here = other == block;
                const float their_extent = rw::extent(other_box);
                const bool owned_there =
                    !here && (their_extent < extent || (their_extent == extent && other > block));
                if (owned_there != Retry) return false;
                const uint64_t first = other * kBlock + 1;
                // An owner with a segment of the row still lone after the
                // first pass never stopped there, so it tested the pair; bits
                // only clear, so a set bit was also set at that read.
                if constexpr (Retry)
                    if (word_of(other) &
                        __ballot_sync(kFullMask, rw::segment_in(topology, span, first + lane)))
                        return false;
                // Within the block, and in the retry, each lane tests its own
                // segment; a pair with another block clears both segments'
                // bits.
                const bool testing = mine && (here || Retry ? alone : banded);
                rw::Segment theirs{};
                const bool loaded =
                    rw::load_segment(regions, topology, span, other, lane, box, theirs);
                const Box their_box =
                    loaded ? rw::segment_box(theirs.ax, theirs.ay, theirs.bx, theirs.by)
                           : empty_box();
                unsigned cleared = 0;  // segments of block `other` that are not lone
                waves::overlapping_pairs(
                    mine_box, testing, their_box, loaded, lane,
                    [&](unsigned, unsigned source) {
                        const uint64_t t = first + source;
                        return t != v && !(after_here && t == near.after) &&
                               !(before_here && t == near.before);
                    },
                    [&](bool active, unsigned holder, unsigned source) {
                        // Segment (a, b) of lane `holder` against (c, d).
                        const double sax = __shfl_sync(kFullMask, ax, holder);
                        const double say = __shfl_sync(kFullMask, ay, holder);
                        const double sbx = __shfl_sync(kFullMask, bx, holder);
                        const double sby = __shfl_sync(kFullMask, by, holder);
                        const uint64_t before = __shfl_sync(kFullMask, near.before, holder);
                        const uint64_t after = __shfl_sync(kFullMask, near.after, holder);
                        const double cx = __shfl_sync(kFullMask, theirs.ax, source);
                        const double cy = __shfl_sync(kFullMask, theirs.ay, source);
                        const double dx = __shfl_sync(kFullMask, theirs.bx, source);
                        const double dy = __shfl_sync(kFullMask, theirs.by, source);
                        const uint64_t t = first + source;
                        bool ends = false;  // the pair makes the holder's segment not lone
                        if (active) {
                            auto support = OrientationSupport::supported;
                            const bool touch = region_region::segments_intersect_or_touch(
                                sax, say, sbx, sby, cx, cy, dx, dy, support);
                            if (support != OrientationSupport::supported) ends = true;
                            else if (!touch) ends = false;
                            else if (t == after)
                                ends = folds_back(sax, say, sbx, sby, sbx, sby, sax, say, dx, dy);
                            else if (t == before)
                                ends = folds_back(sax, say, sbx, sby, sax, say, sbx, sby, cx, cy);
                            else ends = true;
                        }
                        if ((__reduce_or_sync(kFullMask, ends ? 1u << holder : 0u) >> lane) & 1u)
                            alone = false;
                        cleared |= __reduce_or_sync(kFullMask, ends ? 1u << source : 0u);
                        return false;
                    });
                if (!here && cleared && lane == 0) atomicAnd(bits + other, ~cleared);
                return false;
            });
    }
    const unsigned word = Retry ? ~__ballot_sync(kFullMask, asked && !alone)
                                : __ballot_sync(kFullMask, exists && alone);
    if (lane == 0) atomicAnd(bits + block, word);
}

// Locations of `count` probes leaving x against row `row` of `side` (areal
// with its ring orientations `ring_sides`, or linear: null), when segment
// (through - 1, through) of that row passes through x and is lone. One
// lane; region_relate_rays::locate_near's answer. False, with no location
// set, when `check_holes` and that segment's ring is a kUncheckedHole (the
// warp locates).
__device__ inline bool locate(const rw::Side& side, uint64_t row, const uint8_t* ring_sides,
                              uint64_t through, double x, double y, const rays::Probe* probes,
                              int count, bool check_holes, Loc* located) {
    const auto& regions = side.regions;
    const uint64_t ring = rays::ring_of(regions, row, through);
    bool left = false;
    if (ring_sides) {
        const auto ring_side = ring_sides[ring];
        if (check_holes && (ring_side & rays::kUncheckedHole)) return false;
        if (rays::side_of(ring_side) == rays::kRingSideUnknown) {
            for (int i = 0; i < count; ++i) located[i] = Loc::refused;
            return true;
        }
        left = rays::side_of(ring_side) == rays::kInteriorLeft;
    }
    const double px = x_of(regions, through - 1), py = y_of(regions, through - 1);
    const double qx = x_of(regions, through), qy = y_of(regions, through);
    rays::Ray found[3];
    int n = 0;
    if (qx != x || qy != y) found[n++] = {qx, qy, through, left};
    if (px != x || py != y) found[n++] = {px, py, through, !left};
    const bool at_end = qx == x && qy == y, at_start = px == x && py == y;
    if (at_end || at_start) {
        const auto near = neighbours(regions.ring_coordinates[ring],
                                     regions.ring_coordinates[ring + 1], through,
                                     ring_sides != nullptr);
        // The neighbour at x leaves it toward its far end only.
        if (at_end && near.after != kNone)
            found[n++] = {x_of(regions, near.after), y_of(regions, near.after), near.after, left};
        if (at_start && near.before != kNone)
            found[n++] = {x_of(regions, near.before - 1), y_of(regions, near.before - 1),
                          near.before, !left};
    }
    auto support = OrientationSupport::supported;
    rays::Nearest nearest[rays::kMaxProbes];
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < count; ++i) rays::consider(probes[i], found[k], nearest[i], support);
    for (int i = 0; i < count; ++i) {
        const auto& m = nearest[i];
        if (support != OrientationSupport::supported) located[i] = Loc::refused;
        else if (m.quadrant == 0 && probes[i].side == 0) located[i] = Loc::boundary;
        else if (!ring_sides) located[i] = Loc::exterior;
        else located[i] = m.ray.interior_left ? Loc::exterior : Loc::interior;
    }
    return true;
}

}  // namespace cugeo_geometry_cuda::geometry::region_relate_lone
