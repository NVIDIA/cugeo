// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the walk of one relate work item (region_relate_plan.cuh) over the
// touching segment pairs of its vertex block with the other row inside the
// row boxes' intersection, and how two segments meet (none, a proper
// crossing, or up to four contacts). The block pairs an item owns are found
// over the block hierarchy; inside a block pair the pairs of segments whose
// outward boxes overlap are handed out one per lane (warp_pair_waves.cuh),
// each lane meets its pair exactly and visits it alone when it touches, and
// the warp then visits together the pairs a lane deferred.
// Does not own: what a visit computes (region_relate_warp.cuh,
// region_touches_warp.cuh), the item plan, or the prepared topology.
//
// Visit order is not an item's sequential order: a wave visits up to 32
// pairs at once. Item answers do not depend on the order, because only a
// visit that settles the pair (false for Covers, interiors met for
// Touches) stops an item; a refusal records itself and the walk goes on
// (see region_relate_warp.cuh's Verdict).

#include "region_relate_plan.cuh"
#include "region_region_warp.cuh"
#include "warp_pair_waves.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_relate_walk {

using region_region::OrientationSupport;
using region_region_warp::Side;
using region_region_warp::Span;
using region_region_warp::kBlock;
using region_region_warp::kFullMask;
using region_relate_plan::Pair;
namespace rw = region_region_warp;

struct Seg {
    double ax, ay, bx, by;
    uint64_t end;  // the segment is (end - 1, end)
};

struct Vertex {
    double x, y;
};

__device__ __forceinline__ bool same(Vertex p, double x, double y) { return p.x == x && p.y == y; }

// The points where touching segments meet when they do not cross properly.
// At most four, without repeats.
struct Contacts {
    Vertex at[4];
    int count;
};

enum class Meet : uint8_t { none, crossing, contacts, refused };

// How segments f and e meet: not at all, by a proper crossing (interiors
// only), at contacts (`out`: ends of one on the other), or an orientation
// was out of envelope. region_region::segments_intersect_or_touch holds
// exactly for crossing and contacts.
__device__ inline Meet meet(const Seg& f, const Seg& e, Contacts& out) {
    using region_region::orient;
    out.count = 0;
    if (fmax(f.ax, f.bx) < fmin(e.ax, e.bx) || fmax(e.ax, e.bx) < fmin(f.ax, f.bx) ||
        fmax(f.ay, f.by) < fmin(e.ay, e.by) || fmax(e.ay, e.by) < fmin(f.ay, f.by))
        return Meet::none;
    const auto o1 = orient(f.ax, f.ay, f.bx, f.by, e.ax, e.ay);
    const auto o2 = orient(f.ax, f.ay, f.bx, f.by, e.bx, e.by);
    const auto o3 = orient(e.ax, e.ay, e.bx, e.by, f.ax, f.ay);
    const auto o4 = orient(e.ax, e.ay, e.bx, e.by, f.bx, f.by);
    if (o1.support != OrientationSupport::supported ||
        o2.support != OrientationSupport::supported ||
        o3.support != OrientationSupport::supported || o4.support != OrientationSupport::supported)
        return Meet::refused;
    if (o1.sign * o2.sign < 0 && o3.sign * o4.sign < 0) return Meet::crossing;
    auto add = [&](int sign, double x, double y, const double* s) {
        if (sign != 0 || x < fmin(s[0], s[2]) || x > fmax(s[0], s[2]) ||
            y < fmin(s[1], s[3]) || y > fmax(s[1], s[3]))
            return;
        for (int i = 0; i < out.count; ++i)
            if (same(out.at[i], x, y)) return;
        out.at[out.count++] = {x, y};
    };
    const double fs[4] = {f.ax, f.ay, f.bx, f.by};
    const double es[4] = {e.ax, e.ay, e.bx, e.by};
    add(o1.sign, e.ax, e.ay, fs);
    add(o2.sign, e.bx, e.by, fs);
    add(o3.sign, f.ax, f.ay, es);
    add(o4.sign, f.bx, f.by, es);
    return out.count ? Meet::contacts : Meet::none;
}

// What a visit to one touching pair asks of its walk: go on, stop the item
// (its pair is settled), or run the visit again with the whole warp (one
// lane could not finish it alone).
enum class Next : uint8_t { go, stop, defer };

__device__ __forceinline__ Next stop_if(bool stop) { return stop ? Next::stop : Next::go; }

__device__ __forceinline__ bool any(bool value) { return __any_sync(kFullMask, value); }

// Segment (end - 1, end), end = block * 32 + 1 + lane, of row span `span`
// of `side` and its outward box, when it exists and the box meets `focus`.
__device__ __forceinline__ bool load(const Side& side, Span span, uint64_t block, unsigned lane,
                                     Box focus, Seg& seg, Box& box) {
    const uint64_t v = block * kBlock + 1 + lane;
    seg.end = v;
    box = empty_box();
    if (!rw::segment_in(side.topology, span, v)) return false;
    seg.ax = xy(side.regions, v - 1, 0), seg.ay = xy(side.regions, v - 1, 1);
    seg.bx = xy(side.regions, v, 0), seg.by = xy(side.regions, v, 1);
    box = rw::segment_box(seg.ax, seg.ay, seg.bx, seg.by);
    return overlaps(box, focus);
}

__device__ __forceinline__ Seg shuffle(const Seg& s, uint64_t end, unsigned source) {
    return {__shfl_sync(kFullMask, s.ax, source), __shfl_sync(kFullMask, s.ay, source),
            __shfl_sync(kFullMask, s.bx, source), __shfl_sync(kFullMask, s.by, source), end};
}

// Every touching pair of a segment of block `drive` (of the holder when
// `kDriveHolder`, else of the held row) and a segment of block `other` of
// the other row inside `focus`, with f the holder's segment, visited as
// visit.alone(f, e, meet, contacts) by one lane, then, for the pairs a lane
// deferred, visit(f, e, meet, contacts) by the whole warp. Returns true when
// a visit stopped the item. Visit is the contract of region_relate_warp.cuh's
// ArealTouch.
template <bool kDriveHolder, class Visit>
__device__ inline bool block_pair(const Pair& pair, Span holder, Span held, uint64_t drive,
                                  uint64_t other, Box focus, unsigned lane, Visit& visit) {
    const Side& d_side = kDriveHolder ? pair.a : pair.b;
    const Side& o_side = kDriveHolder ? pair.b : pair.a;
    Seg mine{}, theirs{};
    Box mine_box, their_box;
    const bool mine_ok =
        load(d_side, kDriveHolder ? holder : held, drive, lane, focus, mine, mine_box);
    if (!any(mine_ok)) return false;
    const bool their_ok =
        load(o_side, kDriveHolder ? held : holder, other, lane, focus, theirs, their_box);
    return warp_pair_waves::overlapping_pairs(
        mine_box, mine_ok, their_box, their_ok, lane, [](unsigned, unsigned) { return true; },
        [&](bool active, unsigned owner, unsigned source) {
            const Seg d = shuffle(mine, drive * kBlock + 1 + owner, owner);
            const Seg o = shuffle(theirs, other * kBlock + 1 + source, source);
            const Seg& f = kDriveHolder ? d : o;
            const Seg& e = kDriveHolder ? o : d;
            Contacts found;
            const Meet how = active ? meet(f, e, found) : Meet::none;
            const Next next = how == Meet::none ? Next::go : visit.alone(f, e, how, found);
            if (any(next == Next::stop)) return true;
            auto deferred = __ballot_sync(kFullMask, next == Next::defer);
            while (deferred) {
                const unsigned at = __ffs(deferred) - 1;
                deferred &= deferred - 1;
                const Seg wf = shuffle(f, __shfl_sync(kFullMask, f.end, at), at);
                const Seg we = shuffle(e, __shfl_sync(kFullMask, e.end, at), at);
                Contacts again;
                const Meet warp_how = meet(wf, we, again);
                if (visit(wf, we, warp_how, again)) return true;
            }
            return false;
        });
}

__device__ __forceinline__ uint64_t first_block(Span span) { return span.begin / kBlock; }
__device__ __forceinline__ uint64_t last_block(Span span) { return (span.end - 2) / kBlock; }

// The touching pairs of block `mine` (of the holder when `kHolderItem`,
// else of the held row) with the blocks of the other row, inside the row
// boxes' intersection. A pair of overlapping blocks belongs to the one with
// the smaller box (ties: the holder's), so every block pair is walked by
// exactly one item and a block with a long segment, which meets many
// blocks of the other row, leaves them to theirs. `settled()`
// (warp-uniform) is polled per block of the other row so that an item stops
// once another item settled its pair false. Returns true when stopped.
template <bool kHolderItem, class Visit, class Settled>
__device__ inline bool touch_block(const Pair& pair, uint64_t mine, unsigned lane, Visit& visit,
                                   Settled&& settled) {
    const Span holder = rw::row_span(pair.a.regions, pair.ia);
    const Span held = rw::row_span(pair.b.regions, pair.ib);
    const Side& m_side = kHolderItem ? pair.a : pair.b;
    const Side& o_side = kHolderItem ? pair.b : pair.a;
    const Span o_span = kHolderItem ? held : holder;
    const Box window = rw::intersection(pair.a.bounds[pair.ia], pair.b.bounds[pair.ib]);
    const Box mine_box = m_side.topology.blocks[mine];
    const Box focus = rw::intersection(mine_box, window);
    const float mine_extent = rw::extent(mine_box);
    if (o_span.end - o_span.begin < 2) return false;
    bool stopped = false;
    rw::each_block(
        o_side.topology, first_block(o_span), last_block(o_span), lane,
        [&](Box box) { return overlaps(box, focus); },
        [&](uint64_t other, Box box) {
            const bool owned =
                kHolderItem ? mine_extent <= rw::extent(box) : mine_extent < rw::extent(box);
            if (!owned) return false;
            stopped = settled() || block_pair<kHolderItem>(pair, holder, held, mine, other,
                                                           rw::intersection(box, focus), lane,
                                                           visit);
            return stopped;
        });
    return stopped;
}

}  // namespace cugeo_geometry_cuda::geometry::region_relate_walk
