// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All 32 lanes evaluate one item over in-band rows. Every contact/crossing
// witnesses intersection; full containment already settles Touches false.
// Interior tests are complete because every overlay face touches a boundary
// or contains a whole ring of the other operand.

#include "region_relate_warp.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_touches_warp {

namespace rw = region_region_warp;
namespace rel = region_relate;
namespace relate = region_relate_warp;
namespace plans = region_relate_plan;
using region_region::OrientationSupport;
using region_region_warp::Span;
using region_relate_plan::Pair;
using region_relate_plan::Plan;
using region_relate_rays::kInteriorLeft;
using region_relate_rays::kRingSideUnknown;
using region_relate_rays::Loc;
using region_relate_warp::Seg;
using region_relate_warp::Vertex;

struct Verdict {
    uint32_t bits = 0;
    __device__ bool meet() {
        bits |= relate::kSettledFalse;
        return true;
    }
    // Does not stop the item (region_relate_warp.cuh's Verdict).
    __device__ bool refuse() {
        bits |= relate::kRefused;
        return false;
    }
    __device__ void witness() { bits |= relate::kWitness; }
    // A location of a point of the held row's (or holder's) linework that
    // is not on the other row's boundary only by a contact; returns true to
    // stop.
    __device__ bool located(Loc loc) {
        if (loc == Loc::refused) return refuse();
        if (loc == Loc::interior) return meet();
        if (loc == Loc::boundary) witness();
        return false;
    }
};

// The two ends of row `row` when it is an unclosed LineString (its
// boundary); `open` is false otherwise.
struct Ends {
    bool open;
    Vertex first, last;
};

__device__ inline Ends ends(const rw::Side& side, uint64_t row) {
    const auto& regions = side.regions;
    if (regions.families[regions.operand_rows.slot(row)] != 2) return {false, {0, 0}, {0, 0}};
    const auto span = rw::row_span(regions, row);
    const Vertex f{xy(regions, span.begin, 0), xy(regions, span.begin, 1)};
    const Vertex l{xy(regions, span.end - 1, 0), xy(regions, span.end - 1, 1)};
    return {!(f.x == l.x && f.y == l.y), f, l};
}

__device__ __forceinline__ bool is_end(const Ends& e, Vertex x) {
    return e.open && (relate::same(e.first, x.x, x.y) || relate::same(e.last, x.x, x.y));
}

// Whether an end of `e` lies where segments f and g cross properly (on both
// lines, which meet only there). Sets `refused` when an orientation was out
// of envelope.
__device__ inline bool end_at_crossing(const Ends& e, const Seg& f, const Seg& g, bool& refused) {
    if (!e.open) return false;
    for (const Vertex v : {e.first, e.last}) {
        const auto on_f = region_region::orient(f.ax, f.ay, f.bx, f.by, v.x, v.y);
        const auto on_g = region_region::orient(g.ax, g.ay, g.bx, g.by, v.x, v.y);
        if (on_f.support != OrientationSupport::supported ||
            on_g.support != OrientationSupport::supported) {
            refused = true;
            return false;
        }
        if (on_f.sign == 0 && on_g.sign == 0) return true;
    }
    return false;
}

using relate::Contacts;
using relate::Meet;
using relate::Next;
using relate::stop_if;

// One touching pair (f of areal a, e of areal or linear b), visited by its
// own lane (`alone`) or by the whole warp (call), as region_relate_warp's
// ArealTouch.
struct ArealTouches {
    const Pair& pair;
    Verdict& verdict;
    unsigned lane;
    template <class Locate>
    __device__ Next visit(const Seg& f, const Seg& e, Meet how, const Contacts& found,
                          const Locate& locate) {
        const bool b_areal = region_region::is_areal(pair.b.regions.families[pair.b.regions.operand_rows.slot(pair.ib)]);
        if (how == Meet::refused) return stop_if(verdict.refuse());
        if (how == Meet::crossing) {
            verdict.witness();
            if (b_areal) return stop_if(verdict.meet());
            const auto& ar = pair.a.regions;
            if (!cugeo_geometry_cuda::geometry::two_ringed_parts(ar.part_rings, ar.row_parts[ar.operand_rows.offset(pair.ia, false)],
                                                   ar.row_parts[ar.operand_rows.offset(pair.ia, true)]))
                return stop_if(verdict.meet());
            if constexpr (!Locate::kWarp) return Next::defer;
            bool refused = false;
            const bool vertex = relate::vertex_at_crossing(pair.a, pair.ia, f, e, lane, refused);
            if (refused) return stop_if(verdict.refuse());
            return vertex ? Next::go : stop_if(verdict.meet());
        }
        verdict.witness();
        int forward = 0;  // b's interior side when moving along e toward its end
        if (b_areal) {
            const auto ring_side = region_relate_rays::side_of(
                pair.b_sides[region_relate_rays::ring_of(pair.b.regions, pair.ib, e.end - 1)]);
            if (ring_side == kRingSideUnknown) return stop_if(verdict.refuse());
            forward = ring_side == kInteriorLeft ? 1 : -1;
        }
        for (int i = 0; i < found.count; ++i) {
            const auto x = found.at[i];
            region_relate_rays::Probe probes[region_relate_rays::kMaxProbes];
            Loc located[region_relate_rays::kMaxProbes];
            if (relate::canonical(pair.a, f, x)) {
                const int n = relate::pieces(e, x, forward, probes);
                if (n && !locate(pair.a, pair.ia, pair.a_sides, f.end, x, probes, n, located))
                    return Next::defer;
                for (int k = 0; k < n; ++k)
                    if (verdict.located(located[k])) return Next::stop;
            }
            if (b_areal && relate::canonical(pair.b, e, x)) {
                const int n = relate::pieces(f, x, 0, probes);
                if (n && !locate(pair.b, pair.ib, pair.b_sides, e.end, x, probes, n, located))
                    return Next::defer;
                for (int k = 0; k < n; ++k)
                    if (verdict.located(located[k])) return Next::stop;
            }
        }
        return Next::go;
    }
    __device__ Next alone(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return visit(f, e, how, found, relate::LaneLocate{false});
    }
    __device__ bool operator()(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return visit(f, e, how, found, relate::WarpLocate{lane, false}) == Next::stop;
    }
};

// One touching pair of two LineStrings (f of a, e of b). It locates nothing,
// so one lane always finishes it.
struct LinearTouches {
    const Ends& a_ends;
    const Ends& b_ends;
    Verdict& verdict;
    __device__ Next alone(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        if (how == Meet::refused) return stop_if(verdict.refuse());
        verdict.witness();
        if (how == Meet::crossing) {
            bool refused = false;
            const bool end = end_at_crossing(a_ends, f, e, refused) ||
                             end_at_crossing(b_ends, f, e, refused);
            if (refused) return stop_if(verdict.refuse());
            return end ? Next::go : stop_if(verdict.meet());
        }
        // Two distinct contacts: a collinear run of positive length.
        if (found.count > 1) return stop_if(verdict.meet());
        const auto x = found.at[0];
        return is_end(a_ends, x) || is_end(b_ends, x) ? Next::go : stop_if(verdict.meet());
    }
    __device__ bool operator()(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return alone(f, e, how, found) == Next::stop;
    }
};

// The pairs one warp answers alone (a Point or a zero-length LineString on
// either side, or rows whose boxes do not meet); every lane returns the same
// answer.
__device__ inline bool touches_whole(const Pair& pair, unsigned lane, OrientationSupport& support) {
    const auto& a = pair.a;
    const auto& b = pair.b;
    const auto ia = pair.ia, ib = pair.ib;
    if (!overlaps(a.bounds[ia], b.bounds[ib])) return false;
    const auto fa = a.regions.families[a.regions.operand_rows.slot(ia)];
    const auto fb = b.regions.families[b.regions.operand_rows.slot(ib)];
    const bool a_point = fa == 1 || (fa == 2 && plans::repeats_one_point(a.regions, ia, lane));
    const bool b_point = fb == 1 || (fb == 2 && plans::repeats_one_point(b.regions, ib, lane));
    if (a_point == b_point) return false;  // two points, or no point (no whole plan)
    // The point and the other row (a holds the higher dimension, so a
    // zero-length line holder pairs with a LineString).
    const auto& other = a_point ? b : a;
    const auto io = a_point ? ib : ia;
    const auto& point = a_point ? a : b;
    const auto v = rw::row_span(point.regions, a_point ? ia : ib).begin;
    const double x = xy(point.regions, v, 0), y = xy(point.regions, v, 1);
    if (!region_region::is_areal(other.regions.families[other.regions.operand_rows.slot(io)]))
        return relate::line_end(other.regions, io, x, y);
    if (fa == 1 || fb == 1)
        return rw::locate_point(other.regions, other.topology, io, x, y, lane, support) ==
                   region_region::PointLocation::boundary &&
               support == OrientationSupport::supported;
    const auto loc = relate::locate_areal(other, io, rel::at(x, y), lane);
    if (loc == Loc::refused) {
        support = OrientationSupport::unsupported_numeric;
        return false;
    }
    return loc == Loc::boundary;
}

// One block `mine` of an item, a holder block or (`holder_item` false) a
// held block: the first vertices of the rings that start in it, then its
// touching segment pairs. Returns whether the item stops. Warp-uniform.
template <class Settled>
__device__ __forceinline__ bool block_item(const Pair& pair, bool holder_item, uint64_t mine,
                                           Verdict& verdict, unsigned lane, Settled& settled) {
    const Span holder = rw::row_span(pair.a.regions, pair.ia);
    const Span held = rw::row_span(pair.b.regions, pair.ib);
    const bool a_areal = region_region::is_areal(pair.a.regions.families[pair.a.regions.operand_rows.slot(pair.ia)]);
    if (a_areal) {
        // First vertices of rings (and of a LineString b) against the other
        // row; a ring of a only against an areal b.
        auto check = [&](Loc loc) { return verdict.located(loc); };
        const bool stopped =
            holder_item
                ? region_region::is_areal(pair.b.regions.families[pair.b.regions.operand_rows.slot(pair.ib)]) &&
                      relate::block_starts(pair.a, holder, mine, pair.b, pair.ib, lane, check)
                : relate::block_starts(pair.b, held, mine, pair.a, pair.ia, lane, check);
        if (stopped) return true;
    }
    const Span& searched = holder_item ? holder : held;
    if (searched.end - searched.begin < 2 || mine > relate::last_block(searched)) return false;
    if (a_areal) {
        ArealTouches visit{pair, verdict, lane};
        return holder_item ? relate::touch_block<true>(pair, mine, lane, visit, settled)
                           : relate::touch_block<false>(pair, mine, lane, visit, settled);
    }
    const Ends a_ends = ends(pair.a, pair.ia);
    const Ends b_ends = ends(pair.b, pair.ib);
    LinearTouches visit{a_ends, b_ends, verdict};
    return holder_item ? relate::touch_block<true>(pair, mine, lane, visit, settled)
                       : relate::touch_block<false>(pair, mine, lane, visit, settled);
}

// The blocks of a run of `run` > 1 item blocks of the holder or the held row
// meeting the window, from block `first`, until one stops the item or the
// pair settles. Out of line, so that items of one block do not carry the
// run's state. Warp-uniform.
template <class Settled>
__device__ __noinline__ void block_run(const Pair& pair, bool holder_item, uint64_t first,
                                       uint64_t run, Verdict& verdict, unsigned lane,
                                       Settled& settled) {
    const auto& side = holder_item ? pair.a : pair.b;
    const Span searched = rw::row_span(side.regions, holder_item ? pair.ia : pair.ib);
    const auto window = plans::window(pair);
    for (uint64_t mine = first;;) {
        if (block_item(pair, holder_item, mine, verdict, lane, settled) || !--run || settled())
            return;
        mine = plans::next_meeting(side.topology, searched, window, mine + 1, lane);
        if (mine == UINT64_MAX) return;
    }
}

// Runs item `k` of the pair's Touches plan `p` (complete:
// region_relate_plan::plan): its run of blocks of the holder or the held
// row; returns its Verdict bits. Warp-uniform.
template <class Settled>
__device__ inline uint32_t item(const Pair& pair, const Plan& p, uint64_t k, unsigned lane,
                                Settled&& settled) {
    if (p.whole) {
        if (!p.in_band) return relate::kRefused;
        auto support = OrientationSupport::supported;
        const bool hit = touches_whole(pair, lane, support);
        if (support != OrientationSupport::supported) return relate::kRefused;
        return hit ? 0u : relate::kSettledFalse;
    }
    Verdict verdict;
    const bool holder_item = k < p.holder_items;
    const auto& side = holder_item ? pair.a : pair.b;
    const Span searched = rw::row_span(side.regions, holder_item ? pair.ia : pair.ib);
    const uint64_t run = plans::run_length(searched, p.limit);
    const auto first = plans::kth_meeting(side.topology, searched, plans::window(pair),
                                          (holder_item ? k : k - p.holder_items) * run, lane);
    if (first == UINT64_MAX) return verdict.bits;
    if (run == 1) block_item(pair, holder_item, first, verdict, lane, settled);
    else block_run(pair, holder_item, first, run, verdict, lane, settled);
    // Lanes that visited touching pairs alone hold their own bits.
    return __reduce_or_sync(rw::kFullMask, verdict.bits);
}

}  // namespace cugeo_geometry_cuda::geometry::region_touches_warp
