// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All 32 lanes evaluate one item; callers must refuse out-of-band rows.
// Between boundary contacts each piece has constant location. Coverage needs
// every piece of b outside a's exterior and no boundary of a inside b.
// Every face inside b touches its boundary or contains a whole ring of a,
// so these tests cover the interior as well as the boundary. Invalid-polygon
// exceptions follow contracts/validity.md.

#include "region_layout.h"
#include "region_relate.cuh"
#include "region_relate_lone.cuh"
#include "region_relate_plan.cuh"
#include "region_relate_rays.cuh"
#include "region_relate_walk.cuh"
#include "region_region_warp.cuh"
#include "region_row_measure.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::region_relate_warp {

using region_region::OrientationSupport;
using region_region_warp::Side;
using region_region_warp::Span;
using region_region_warp::Topology;
using region_region_warp::kBlock;
using region_region_warp::kFullMask;
using region_relate_plan::Pair;
using region_relate_plan::Plan;
using region_relate_rays::kInteriorLeft;
using region_relate_rays::kInteriorRight;
using region_relate_rays::kRingSideUnknown;
using region_relate_rays::kUncheckedHole;
using region_relate_rays::Loc;
using region_relate_rays::ring_of;
using region_relate_walk::Contacts;
using region_relate_walk::Meet;
using region_relate_walk::Next;
using region_relate_walk::Seg;
using region_relate_walk::Vertex;
using region_relate_walk::last_block;
using region_relate_walk::same;
using region_relate_walk::stop_if;
using region_relate_walk::touch_block;
namespace rw = region_region_warp;
namespace rel = region_relate;
namespace rays = region_relate_rays;

__device__ __forceinline__ bool any(bool value) { return __any_sync(kFullMask, value); }

__device__ __forceinline__ rel::Edge edge_at(const RegionView& regions, uint64_t a, uint64_t b,
                                             const rel::Probe& p) {
    return rel::edge(p, xy(regions, a, 0), xy(regions, a, 1), xy(regions, b, 0),
                     xy(regions, b, 1));
}

// region_region_warp::locate_in_part with a probe and three locations, in
// one walk of the part's blocks instead of one per ring, so that its cost
// follows the blocks the eastward ray meets, not the part's ring count.
// Rings are closed (api.h), so every edge is a segment (v - 1, v) of the
// walk. Each toggle is charged to its ring; blocks come in vertex order, so
// a ring's toggles arrive together and its parity is final once a later
// ring's arrive. The probe is interior when the shell's parity is odd and
// no hole's is.
__device__ inline Loc locate_part(const RegionView& regions, const Topology& topology,
                                  uint64_t part, const rel::Probe& p, unsigned lane) {
    const auto shell = regions.part_rings[part];
    const auto last = regions.part_rings[part + 1];
    const Span span{regions.ring_coordinates[shell], regions.ring_coordinates[last]};
    if (span.end - span.begin < 2) return Loc::exterior;
    const Box point = point_box(p.x, p.y);
    auto located = Loc::exterior;
    uint64_t ring = shell;  // the ring `odd` counts
    bool odd = false, shell_odd = false, hole_odd = false;
    const auto close = [&] {
        shell_odd |= odd && ring == shell;
        hole_odd |= odd && ring != shell;
    };
    rw::each_block(
        topology, span.begin / kBlock, (span.end - 2) / kBlock, lane,
        [&](Box box) {
            return !(point.ymax < box.ymin || point.ymin > box.ymax || point.xmin > box.xmax);
        },
        [&](uint64_t block, Box) {
            const uint64_t v = block * kBlock + 1 + lane;
            const auto e = rw::segment_in(topology, span, v) ? edge_at(regions, v - 1, v, p)
                                                             : rel::Edge::none;
            if (any(e == rel::Edge::refused)) located = Loc::refused;
            else if (any(e == rel::Edge::boundary)) located = Loc::boundary;
            if (located != Loc::exterior) return true;
            const bool toggle = e == rel::Edge::toggle;
            const uint64_t mine =
                toggle ? rays::owner(regions.ring_coordinates, shell, last, v - 1) : 0;
            auto toggles = __ballot_sync(kFullMask, toggle);
            while (toggles) {
                const uint64_t r = __shfl_sync(kFullMask, mine, __ffs(toggles) - 1);
                const unsigned same = __ballot_sync(kFullMask, toggle && mine == r);
                toggles &= ~same;
                if (r != ring) {
                    close();
                    ring = r;
                    odd = false;
                }
                odd ^= __popc(same) & 1u;
            }
            return false;
        });
    if (located != Loc::exterior) return located;
    close();
    return shell_odd && !hole_odd ? Loc::interior : Loc::exterior;
}

// Location of a probe against areal row `row`. Valid parts meet only at
// points, so the first part the probe is not Exterior to decides (on an
// invalid row too, as in region_region::classify_row).
__device__ inline Loc locate_areal(const Side& side, uint64_t row, const rel::Probe& p,
                                   unsigned lane) {
    const auto& regions = side.regions;
    auto located = Loc::exterior;
    rw::each_part(side.topology, regions.row_parts[regions.operand_rows.offset(row, false)], regions.row_parts[regions.operand_rows.offset(row, true)],
                  rw::At{p.x, p.y}, lane, [&](uint64_t part) {
                      located = locate_part(regions, side.topology, part, p, lane);
                      return located != Loc::exterior;
                  });
    return located;
}

// Whether a probe lies on LineString row `row` (boundary), off it
// (exterior), or the test was out of envelope.
__device__ inline Loc locate_linear(const Side& side, uint64_t row, const rel::Probe& p,
                                    unsigned lane) {
    const auto span = rw::row_span(side.regions, row);
    if (span.end - span.begin == 1)
        return rel::compare_x(p, xy(side.regions, span.begin, 0)) == 0 &&
                       rel::compare_y(p, xy(side.regions, span.begin, 1)) == 0
                   ? Loc::boundary : Loc::exterior;
    if (span.end - span.begin < 2) return Loc::exterior;
    const Box point = point_box(p.x, p.y);
    bool found = false, refused = false;
    rw::each_block(
        side.topology, span.begin / kBlock, (span.end - 2) / kBlock, lane,
        [&](Box box) { return overlaps(box, point); },
        [&](uint64_t block, Box) {
            const uint64_t v = block * kBlock + 1 + lane;
            auto support = OrientationSupport::supported;
            const bool on =
                rw::segment_in(side.topology, span, v) &&
                rel::on_segment(p, xy(side.regions, v - 1, 0), xy(side.regions, v - 1, 1),
                                xy(side.regions, v, 0), xy(side.regions, v, 1), support);
            refused = any(support != OrientationSupport::supported);
            found = any(on);
            return found || refused;
        });
    if (refused) return Loc::refused;
    return found ? Loc::boundary : Loc::exterior;
}

// (x, y) is an end of unclosed LineString row `row` (its boundary).
__device__ inline bool line_end(const RegionView& regions, uint64_t row, double x, double y) {
    const auto span = rw::row_span(regions, row);
    const double fx = xy(regions, span.begin, 0), fy = xy(regions, span.begin, 1);
    const double lx = xy(regions, span.end - 1, 0), ly = xy(regions, span.end - 1, 1);
    if (fx == lx && fy == ly) return false;
    return (x == fx && y == fy) || (x == lx && y == ly);
}

// A zero-length line has its repeated point's containment semantics.
// All 32 lanes must be active with identical row and point arguments.
__device__ inline bool all_at(const RegionView& regions, uint64_t row, double x, double y,
                              unsigned lane) {
    const auto span = rw::row_span(regions, row);
    for (uint64_t base = span.begin; base < span.end; base += 32) {
        const uint64_t v = base + lane;
        if (any(v < span.end && !(xy(regions, v, 0) == x && xy(regions, v, 1) == y)))
            return false;
    }
    return span.end > span.begin;
}

// Verdict bits of a pair, ORed over its items. A pair holds when no item
// settled it false or refused it and, for Contains of a LineString in an
// areal row, some item saw an interior witness.
enum : uint32_t {
    kSettledFalse = 1u,
    kWitness = 2u,
    kRefused = 4u,
    kNeedsWitness = 8u,  // set by the scheduler, never by an item
};

struct Verdict {
    uint32_t bits = 0;
    __device__ bool settle_false() {
        bits |= kSettledFalse;
        return true;
    }
    // A refusal does not stop the item, so that whether some visit settles
    // the pair false does not depend on the order of visits
    // (region_relate_walk.cuh).
    __device__ bool refuse() {
        bits |= kRefused;
        return false;
    }
    // Returns true (stop) when `loc` settles the item.
    __device__ bool not_exterior(Loc loc) {
        if (loc == Loc::refused) return refuse();
        if (loc == Loc::exterior) return settle_false();
        if (loc == Loc::interior) bits |= kWitness;
        return false;
    }
    __device__ bool not_interior(Loc loc) {
        if (loc == Loc::refused) return refuse();
        if (loc == Loc::interior) return settle_false();
        return false;
    }
};

// The first vertex of every ring of row `span` of `from` that starts in
// block `block`, located against areal row `into` of `to` by
// `check(location)`, which returns true to stop. A first vertex outside
// `into`'s box is Exterior without a walk. Returns true when stopped.
template <class Check>
__device__ inline bool block_starts(const Side& from, Span span, uint64_t block, const Side& to,
                                    uint64_t into, unsigned lane, Check&& check) {
    const uint64_t v = block * kBlock + lane;
    const bool start = v >= span.begin && v < span.end && rw::opens_ring(from.topology, v);
    const double x = start ? xy(from.regions, v, 0) : 0.0;
    const double y = start ? xy(from.regions, v, 1) : 0.0;
    const bool outside = start && rw::outside(to.bounds[into], x, y);
    if (any(outside) && check(Loc::exterior)) return true;
    auto mask = __ballot_sync(kFullMask, start && !outside);
    while (mask) {
        const unsigned owner = __ffs(mask) - 1;
        mask &= mask - 1;
        const double px = __shfl_sync(kFullMask, x, owner);
        const double py = __shfl_sync(kFullMask, y, owner);
        if (check(locate_areal(to, into, rel::at(px, py), lane))) return true;
    }
    return false;
}

// A touching pair asks for the pieces leaving a contact x along its segment
// s of one row only when its segment of the other row is canonical at x:
// x is not where that segment starts, or the start opens its ring (a
// LineString's first vertex). Otherwise the segment ending at x passes
// through x too, touches s there and asks instead.
__device__ __forceinline__ bool canonical(const Side& side, const Seg& s, Vertex x) {
    return !(s.ax == x.x && s.ay == x.y) || rw::opens_ring(side.topology, s.end - 1);
}

// Locations of `count` probes leaving x against row `row` of `side`, from
// the rays there, else (no ray, or with `check_holes` an unchecked hole's:
// region_relate_rays) by crossing number (areal) or segment membership. The
// whole warp.
__device__ inline void locate_pieces(const Side& side, uint64_t row, const uint8_t* ring_sides,
                                     Vertex x, const rays::Probe* probes, int count,
                                     bool check_holes, Loc* located, unsigned lane) {
    unsigned undecided = 0;
    if (!rays::locate_near(side, row, ring_sides, x.x, x.y, probes, count, check_holes, located,
                           undecided, lane))
        undecided = (1u << count) - 1;
    for (int k = 0; k < count; ++k) {
        if (!(undecided >> k & 1u)) continue;
        const auto p = rel::toward(probes[k].x, probes[k].y, probes[k].tx, probes[k].ty,
                                   probes[k].side);
        located[k] = ring_sides ? locate_areal(side, row, p, lane) : locate_linear(side, row, p, lane);
    }
}

// The pieces of segment `s` leaving contact x (toward each end of s that is
// not x), turned to `side_toward_end` when moving toward s's end and the
// other way toward its start.
__device__ __forceinline__ int pieces(const Seg& s, Vertex x, int side_toward_end,
                                      rays::Probe* out) {
    int n = 0;
    if (!same(x, s.ax, s.ay)) out[n++] = {x.x, x.y, s.ax, s.ay, -side_toward_end};
    if (!same(x, s.bx, s.by)) out[n++] = {x.x, x.y, s.bx, s.by, side_toward_end};
    return n;
}

// Whether a vertex of areal row `row` lies where segments f (of that row)
// and e cross properly: on both lines, which meet only there. Valid parts of
// a MultiPolygon may touch at such a point, so e can pass from one part
// into the other there; that vertex is a contact of e with the touching
// part's segments, which locate e's pieces leaving it. Sets `refused` when
// an orientation was out of envelope. Warp-uniform.
__device__ inline bool vertex_at_crossing(const Side& side, uint64_t row, const Seg& f,
                                          const Seg& e, unsigned lane, bool& refused) {
    const auto span = rw::row_span(side.regions, row);
    refused = false;
    if (span.end - span.begin < 2) return false;
    const Box focus = rw::intersection(merge(point_box(f.ax, f.ay), point_box(f.bx, f.by)),
                                       merge(point_box(e.ax, e.ay), point_box(e.bx, e.by)));
    bool found = false;
    rw::each_block(
        side.topology, span.begin / kBlock, (span.end - 2) / kBlock, lane,
        [&](Box box) { return overlaps(box, focus); },
        [&](uint64_t block, Box) {
            const uint64_t v = block * kBlock + 1 + lane;
            bool hit = false, bad = false;
            if (rw::segment_in(side.topology, span, v))
                for (const uint64_t w : {v - 1, v}) {
                    const double x = xy(side.regions, w, 0), y = xy(side.regions, w, 1);
                    const auto on_f = region_region::orient(f.ax, f.ay, f.bx, f.by, x, y);
                    const auto on_e = region_region::orient(e.ax, e.ay, e.bx, e.by, x, y);
                    bad |= on_f.support != OrientationSupport::supported ||
                           on_e.support != OrientationSupport::supported;
                    hit |= !bad && on_f.sign == 0 && on_e.sign == 0;
                }
            refused = any(bad);
            found = any(hit);
            return found || refused;
        });
    return found;
}

// How a visit locates the pieces leaving a contact x, which segment
// `through` of the row passes: the whole warp by a point query
// (locate_pieces), or one lane from `through` when it is lone
// (region_relate_lone.cuh; false otherwise, or when its ring is an
// unchecked hole, and the visit defers). Both give the same locations.
struct WarpLocate {
    unsigned lane;
    bool check_holes;  // locate_pieces
    static constexpr bool kWarp = true;
    __device__ bool operator()(const Side& side, uint64_t row, const uint8_t* ring_sides,
                               uint64_t, Vertex x, const rays::Probe* probes, int count,
                               Loc* located) const {
        locate_pieces(side, row, ring_sides, x, probes, count, check_holes, located, lane);
        return true;
    }
};

struct LaneLocate {
    bool check_holes;  // region_relate_lone::locate
    static constexpr bool kWarp = false;
    __device__ bool operator()(const Side& side, uint64_t row, const uint8_t* ring_sides,
                               uint64_t through, Vertex x, const rays::Probe* probes, int count,
                               Loc* located) const {
        return region_relate_lone::lone(side.topology.lone, through) &&
               region_relate_lone::locate(side, row, ring_sides, through, x.x, x.y, probes,
                                          count, check_holes, located);
    }
};

// Visits one touching pair (f of the holder, e of the held row) of an
// areal holder: by its own lane (`alone`) or by the whole warp (call).
struct ArealTouch {
    const Pair& pair;
    Verdict& verdict;
    unsigned lane;
    template <class Locate>
    __device__ Next visit(const Seg& f, const Seg& e, Meet how, const Contacts& found,
                          const Locate& locate) {
        const bool b_areal = region_region::is_areal(pair.b.regions.families[pair.b.regions.operand_rows.slot(pair.ib)]);
        if (how == Meet::refused) return stop_if(verdict.refuse());
        if (how == Meet::crossing) {
            // A proper crossing leaves a, unless another part of a touches
            // the crossing point (see vertex_at_crossing).
            const auto& ar = pair.a.regions;
            if (!cugeo_geometry_cuda::geometry::two_ringed_parts(ar.part_rings, ar.row_parts[ar.operand_rows.offset(pair.ia, false)],
                                                   ar.row_parts[ar.operand_rows.offset(pair.ia, true)]))
                return stop_if(verdict.settle_false());
            if constexpr (!Locate::kWarp) return Next::defer;
            bool refused = false;
            const bool vertex = vertex_at_crossing(pair.a, pair.ia, f, e, lane, refused);
            if (refused) return stop_if(verdict.refuse());
            return vertex ? Next::go : stop_if(verdict.settle_false());
        }
        int forward = 0;  // b's interior side when moving along e toward its end
        if (b_areal) {
            const auto ring_side =
                rays::side_of(pair.b_sides[ring_of(pair.b.regions, pair.ib, e.end - 1)]);
            if (ring_side == kRingSideUnknown) return stop_if(verdict.refuse());
            forward = ring_side == kInteriorLeft ? 1 : -1;
        }
        for (int i = 0; i < found.count; ++i) {
            const auto x = found.at[i];
            rays::Probe probes[rays::kMaxProbes];
            Loc located[rays::kMaxProbes];
            if (canonical(pair.a, f, x)) {
                const int n = pieces(e, x, forward, probes);
                if (n && !locate(pair.a, pair.ia, pair.a_sides, f.end, x, probes, n, located))
                    return Next::defer;
                for (int k = 0; k < n; ++k)
                    if (verdict.not_exterior(located[k])) return Next::stop;
            }
            if (b_areal && canonical(pair.b, e, x)) {
                const int n = pieces(f, x, 0, probes);
                if (n && !locate(pair.b, pair.ib, pair.b_sides, e.end, x, probes, n, located))
                    return Next::defer;
                for (int k = 0; k < n; ++k)
                    if (verdict.not_interior(located[k])) return Next::stop;
            }
        }
        return Next::go;
    }
    __device__ Next alone(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return visit(f, e, how, found, LaneLocate{true});
    }
    __device__ bool operator()(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return visit(f, e, how, found, WarpLocate{lane, true}) == Next::stop;
    }
};

// Visits one touching pair of a LineString holder and a LineString held row.
struct LinearTouch {
    const Pair& pair;
    Verdict& verdict;
    unsigned lane;
    template <class Locate>
    __device__ Next visit(const Seg& f, const Seg& e, Meet how, const Contacts& found,
                          const Locate& locate) {
        if (how == Meet::refused) return stop_if(verdict.refuse());
        // A proper crossing does not settle anything here: a LineString may
        // cross itself, so another segment of a can carry e through the
        // crossing. A run of e along a ends only at e's ends or at a vertex
        // of a on e, which is a contact.
        if (how != Meet::contacts) return Next::go;
        for (int i = 0; i < found.count; ++i) {
            const auto x = found.at[i];
            if (!canonical(pair.a, f, x)) continue;
            rays::Probe probes[rays::kMaxProbes];
            Loc located[rays::kMaxProbes];
            const int n = pieces(e, x, 0, probes);
            if (n && !locate(pair.a, pair.ia, nullptr, f.end, x, probes, n, located))
                return Next::defer;
            for (int k = 0; k < n; ++k) {
                if (located[k] == Loc::refused) verdict.refuse();
                else if (located[k] != Loc::boundary) return stop_if(verdict.settle_false());
            }
        }
        return Next::go;
    }
    __device__ Next alone(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return visit(f, e, how, found, LaneLocate{true});
    }
    __device__ bool operator()(const Seg& f, const Seg& e, Meet how, const Contacts& found) {
        return visit(f, e, how, found, WarpLocate{lane, true}) == Next::stop;
    }
};

enum class Rectangle : uint8_t { other, holds, fails };

// The reference's rectangle rule, which its Contains and Covers apply before
// relate: when holder a is a rectangle
// (one Polygon ring of five vertices, each a corner of the ring's box, each
// edge axis-parallel), a covers b
// when b's bounds (region_row_measure.cuh: the shells of an areal b) lie in
// a's box, and contains it unless b also lies in a's boundary: a Point on
// it, or a LineString each of whose segments lies along a side (a repeated
// point: on it); an areal b never does. On a valid b this is the relate
// answer. `other` when a is no rectangle or b has no vertex. Warp-uniform.
__device__ inline Rectangle rectangle_rule(const Pair& pair, bool strict, unsigned lane) {
    const auto& ar = pair.a.regions;
    const auto& br = pair.b.regions;
    const auto ia = pair.ia, ib = pair.ib;
    if (ar.families[ar.operand_rows.slot(ia)] != 3 || ar.row_parts[ar.operand_rows.offset(ia, true)] - ar.row_parts[ar.operand_rows.offset(ia, false)] != 1) return Rectangle::other;
    const auto part = ar.row_parts[ar.operand_rows.offset(ia, false)];
    if (ar.part_rings[part + 1] - ar.part_rings[part] != 1) return Rectangle::other;
    const auto begin = ar.ring_coordinates[ar.part_rings[part]];
    if (ar.ring_coordinates[ar.part_rings[part] + 1] - begin != 5) return Rectangle::other;
    double x0 = xy(ar, begin, 0), y0 = xy(ar, begin, 1), x1 = x0, y1 = y0;
    for (uint64_t v = begin + 1; v < begin + 5; ++v) {
        x0 = fmin(x0, xy(ar, v, 0));
        y0 = fmin(y0, xy(ar, v, 1));
        x1 = fmax(x1, xy(ar, v, 0));
        y1 = fmax(y1, xy(ar, v, 1));
    }
    for (uint64_t v = begin; v < begin + 5; ++v) {
        const double x = xy(ar, v, 0), y = xy(ar, v, 1);
        if (!(x == x0 || x == x1) || !(y == y0 || y == y1)) return Rectangle::other;
        if (v > begin && (x != xy(ar, v - 1, 0)) == (y != xy(ar, v - 1, 1)))
            return Rectangle::other;
    }
    const auto b = warp_row_bounds(br, ib, lane);
    if (!(b.min_x <= b.max_x)) return Rectangle::other;
    if (!(x0 <= b.min_x && b.max_x <= x1 && y0 <= b.min_y && b.max_y <= y1))
        return Rectangle::fails;
    if (!strict || region_region::is_areal(br.families[br.operand_rows.slot(ib)])) return Rectangle::holds;
    const auto on_side = [&](double x, double y) { return x == x0 || x == x1 || y == y0 || y == y1; };
    const auto span = rw::row_span(br, ib);
    bool inside = false;
    if (span.end - span.begin == 1) {
        inside = !on_side(xy(br, span.begin, 0), xy(br, span.begin, 1));
    } else {
        for (uint64_t base = span.begin + 1; base < span.end && !inside; base += 32) {
            const uint64_t v = base + lane;
            bool off = false;
            if (v < span.end) {
                const double px = xy(br, v - 1, 0), py = xy(br, v - 1, 1);
                const double qx = xy(br, v, 0), qy = xy(br, v, 1);
                off = px == qx && py == qy ? !on_side(px, py)
                      : px == qx           ? !(px == x0 || px == x1)
                      : py == qy           ? !(py == y0 || py == y1)
                                           : true;
            }
            inside = __any_sync(kFullMask, off);
        }
    }
    return inside ? Rectangle::holds : Rectangle::fails;
}

// The pairs one warp answers alone; every lane returns the same answer.
__device__ inline bool covers_whole(const Pair& pair, bool strict, unsigned lane,
                                    OrientationSupport& support) {
    const Side& a = pair.a;
    const Side& b = pair.b;
    const auto ia = pair.ia, ib = pair.ib;
    if (!contains(a.bounds[ia], b.bounds[ib])) return false;
    const auto fa = a.regions.families[a.regions.operand_rows.slot(ia)];
    const auto fb = b.regions.families[b.regions.operand_rows.slot(ib)];
    if (fa == 1 && fb == 2) {
        // A Point covers and contains a zero-length LineString at it.
        const auto w = rw::row_span(a.regions, ia).begin;
        return all_at(b.regions, ib, xy(a.regions, w, 0), xy(a.regions, w, 1), lane);
    }
    if (fb != 1) return false;
    const auto v = rw::row_span(b.regions, ib).begin;
    const double x = xy(b.regions, v, 0), y = xy(b.regions, v, 1);
    if (fa == 1) {
        const auto w = rw::row_span(a.regions, ia).begin;
        return xy(a.regions, w, 0) == x && xy(a.regions, w, 1) == y;
    }
    if (region_region::is_areal(fa)) {
        const auto loc = rw::locate_point(a.regions, a.topology, ia, x, y, lane, support);
        if (support != OrientationSupport::supported) return false;
        return strict ? loc == region_region::PointLocation::interior
                      : loc != region_region::PointLocation::outside;
    }
    const auto loc = locate_linear(a, ia, rel::at(x, y), lane);
    if (loc == Loc::refused) {
        support = OrientationSupport::unsupported_numeric;
        return false;
    }
    return loc == Loc::boundary && !(strict && line_end(a.regions, ia, x, y));
}

// One block `mine` of an item, a holder block or (`holder_item` false) a
// held block: the first vertices of the rings that start in it, then its
// touching segment pairs. Returns whether the item stops. Warp-uniform.
template <class Settled>
__device__ __forceinline__ bool block_item(const Pair& pair, bool a_areal, bool holder_item,
                                           uint64_t mine, Verdict& verdict, unsigned lane,
                                           Settled& settled) {
    const auto& br = pair.b.regions;
    const Span holder = rw::row_span(pair.a.regions, pair.ia);
    const Span held = rw::row_span(br, pair.ib);
    if (a_areal) {
        // First vertices: every ring of b is not Exterior to a, and no ring
        // of an areal b's holder is Interior to b.
        const bool stopped =
            holder_item
                ? region_region::is_areal(br.families[br.operand_rows.slot(pair.ib)]) &&
                      block_starts(pair.a, holder, mine, pair.b, pair.ib, lane,
                                   [&](Loc loc) { return verdict.not_interior(loc); })
                : block_starts(pair.b, held, mine, pair.a, pair.ia, lane,
                               [&](Loc loc) { return verdict.not_exterior(loc); });
        if (stopped) return true;
    }
    const auto& segments = holder_item ? holder : held;
    if (segments.end - segments.begin < 2 || mine > last_block(segments)) return false;
    if (a_areal) {
        ArealTouch visit{pair, verdict, lane};
        return holder_item ? touch_block<true>(pair, mine, lane, visit, settled)
                           : touch_block<false>(pair, mine, lane, visit, settled);
    }
    LinearTouch visit{pair, verdict, lane};
    return holder_item ? touch_block<true>(pair, mine, lane, visit, settled)
                       : touch_block<false>(pair, mine, lane, visit, settled);
}

// The holder blocks of a run of `run` > 1 item blocks meeting the window,
// from block `first`, until one stops the item or the pair settles.
// Out of line, so that items of one block do not carry the run's state.
// Warp-uniform.
template <class Settled>
__device__ __noinline__ void holder_run(const Pair& pair, bool a_areal, uint64_t first,
                                        uint64_t run, Verdict& verdict, unsigned lane,
                                        Settled& settled) {
    const Span holder = rw::row_span(pair.a.regions, pair.ia);
    const auto window = region_relate_plan::window(pair);
    for (uint64_t mine = first;;) {
        if (block_item(pair, a_areal, true, mine, verdict, lane, settled) || !--run ||
            settled())
            return;
        mine = region_relate_plan::next_meeting(pair.a.topology, holder, window, mine + 1, lane);
        if (mine == UINT64_MAX) return;
    }
}

// Runs item `k` of the pair's plan `p` (complete: region_relate_plan::plan):
// its run of holder blocks, or one held block; returns its Verdict bits.
// Warp-uniform.
template <class Settled>
__device__ inline uint32_t item(const Pair& pair, const Plan& p, uint64_t k, bool strict,
                                unsigned lane, Settled&& settled) {
    namespace plan = region_relate_plan;
    Verdict verdict;
    if (p.whole) {
        if (!p.in_band) return kRefused;
        auto support = OrientationSupport::supported;
        const bool hit = covers_whole(pair, strict, lane, support);
        if (support != OrientationSupport::supported) return kRefused;
        return hit ? 0u : kSettledFalse;
    }
    const auto& ar = pair.a.regions;
    const auto& br = pair.b.regions;
    const Span holder = rw::row_span(ar, pair.ia);
    const Span held = rw::row_span(br, pair.ib);
    if (p.line_first) {
        if (k == 0) {
            if (held.end <= held.begin) return kSettledFalse;
            const double x = xy(br, held.begin, 0), y = xy(br, held.begin, 1);
            const auto first = locate_linear(pair.a, pair.ia, rel::at(x, y), lane);
            if (first == Loc::refused) return kRefused;
            if (first != Loc::boundary) return kSettledFalse;
            // A zero-length held line is its point, which an unclosed line
            // does not contain at an end.
            return strict && line_end(ar, pair.ia, x, y) && all_at(br, pair.ib, x, y, lane)
                       ? kSettledFalse
                       : 0u;
        }
        --k;
    }
    const bool holder_item = k < p.holder_items;
    const uint64_t run = holder_item ? plan::run_length(holder, p.limit) : 1;
    const auto first =
        holder_item ? plan::kth_meeting(pair.a.topology, holder, plan::window(pair), k * run, lane)
                    : plan::first_item_block(held) + (k - p.holder_items);
    if (first == UINT64_MAX) return verdict.bits;
    const bool a_areal = !p.line_first;
    if (run == 1) block_item(pair, a_areal, holder_item, first, verdict, lane, settled);
    else holder_run(pair, a_areal, first, run, verdict, lane, settled);
    // Lanes that visited touching pairs alone hold their own bits.
    return __reduce_or_sync(kFullMask, verdict.bits);
}

}  // namespace cugeo_geometry_cuda::geometry::region_relate_warp
