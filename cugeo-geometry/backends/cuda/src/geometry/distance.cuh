// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the warp-cooperative distance between two rows of any family
// (contracts/distance-pairs.md, "The value"): part pairs in stored order,
// the separating ring of a polygon part, the segment-pair candidate, the
// sequence-pair tiles and their pruning, and the closure demand of the
// distance-pairs call.
// Does not own: the point/point and point/segment candidates and ring-edge
// membership (proximity.cuh), or how callers form the row pairs.

#include "../runtime/runtime.h"

#include "proximity.cuh"
#include "region_view.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <cfloat>
#include <cstdint>

namespace cugeo_geometry_cuda::distance {

constexpr unsigned kFullMask = 0xffffffffu;

// One operand: a Point-layout or a region-layout geometry.
struct Side {
    cugeo_geometry_cuda_rt_points points{};
    cugeo_geometry_cuda::geometry::RegionView regions{};
    bool region = false;
    bool* evaluation_failure = nullptr;
};

enum PartKind : uint8_t { kPoint = 0, kLine = 1, kPolygon = 2 };

// One part of a row. A point part carries its coordinates; a line part one
// ring (its vertex sequence); a polygon part its rings [ring, ring_end), the
// shell first.
struct Part {
    PartKind kind;
    uint64_t ring, ring_end;
    double x, y;
};

__device__ __forceinline__ uint8_t state(const Side& s, uint64_t row) {
    return s.region ? s.regions.states[s.regions.operand_rows.slot(row)] : s.points.states[s.points.operand_rows.slot(row)];
}

__device__ __forceinline__ uint64_t part_begin(const Side& s, uint64_t row) {
    return s.region ? s.regions.row_parts[s.regions.operand_rows.offset(row, false)] : 0;
}

__device__ __forceinline__ uint64_t part_end(const Side& s, uint64_t row) {
    return s.region ? s.regions.row_parts[s.regions.operand_rows.offset(row, true)] : 1;
}

__device__ __forceinline__ double vx(const Side& s, uint64_t vertex) {
    return cugeo_geometry_cuda::geometry::xy(s.regions, vertex, 0);
}

__device__ __forceinline__ double vy(const Side& s, uint64_t vertex) {
    return cugeo_geometry_cuda::geometry::xy(s.regions, vertex, 1);
}

__device__ __forceinline__ uint64_t ring_begin(const Side& s, uint64_t ring) {
    return s.regions.ring_coordinates[ring];
}

__device__ __forceinline__ uint64_t ring_end(const Side& s, uint64_t ring) {
    return s.regions.ring_coordinates[ring + 1];
}

// Part `part` of region row `row`, or the single point of a Point-layout row.
// A part's sequences are [ring, ring_end): one for a Point or LineString
// member, the rings of a Polygon member, none (ring == ring_end) for an EMPTY
// member of a Multi row (cugeo_geometry_cuda_geometry_desc), whatever its family.
__device__ __forceinline__ Part part_of(const Side& s, uint64_t row, uint64_t part) {
    if (!s.region) {
        return {kPoint, 0, 0, s.points.coordinates[4 * s.points.operand_rows.slot(row)], s.points.coordinates[4 * s.points.operand_rows.slot(row) + 1]};
    }
    const auto family = s.regions.families[s.regions.operand_rows.slot(row)];
    const auto ring = s.regions.part_rings[part];
    const auto end = s.regions.part_rings[part + 1];
    if (family == 1 || family == 4) {
        if (ring == end) return {kPoint, ring, ring, 0, 0};
        const auto vertex = ring_begin(s, ring);
        return {kPoint, ring, end, vx(s, vertex), vy(s, vertex)};
    }
    return {family == 2 || family == 5 ? kLine : kPolygon, ring, end, 0, 0};
}

__device__ __forceinline__ double warp_min(double value) {
    for (unsigned offset = 16; offset; offset >>= 1) {
        const double other = __shfl_xor_sync(kFullMask, value, offset);
        if (other < value) value = other;
    }
    return value;
}

// When to stop and what may be skipped. `stop`: the evaluation ends once
// `best` reaches it (a DWithin radius; 0 for a distance, where stopping at
// zero changes nothing). `prune`: work whose every candidate provably exceeds
// min(best, prune) is skipped (a DWithin radius, the k-th distance a nearest
// search already holds, or +infinity), which leaves unchanged both every
// result at or below `prune` and whether the result reaches `stop`.
struct Goal {
    double stop, prune;
};

__device__ __forceinline__ Goal distance_goal() { return {0., INFINITY}; }
__device__ __forceinline__ Goal dwithin_goal(double radius) { return {radius, radius}; }

struct Bounds {
    double xmin, ymin, xmax, ymax;
};

// A segment's box; a non-finite coordinate gives the unbounded box, which
// proves nothing.
__device__ __forceinline__ Bounds segment_bounds(double ax, double ay, double bx, double by) {
    if (!(isfinite(ax) && isfinite(ay) && isfinite(bx) && isfinite(by)))
        return {-INFINITY, -INFINITY, INFINITY, INFINITY};
    return {fmin(ax, bx), fmin(ay, by), fmax(ax, bx), fmax(ay, by)};
}

__device__ __forceinline__ Bounds warp_bounds(Bounds b) {
    for (unsigned offset = 16; offset; offset >>= 1) {
        b.xmin = fmin(b.xmin, __shfl_xor_sync(kFullMask, b.xmin, offset));
        b.ymin = fmin(b.ymin, __shfl_xor_sync(kFullMask, b.ymin, offset));
        b.xmax = fmax(b.xmax, __shfl_xor_sync(kFullMask, b.xmax, offset));
        b.ymax = fmax(b.ymax, __shfl_xor_sync(kFullMask, b.ymax, offset));
    }
    return b;
}

// The largest coordinate magnitude of a box.
__device__ __forceinline__ double box_magnitude(Bounds b) {
    return fmax(fmax(fabs(b.xmin), fabs(b.xmax)), fmax(fabs(b.ymin), fabs(b.ymax)));
}

// A value every metric candidate between a vertex or segment in `a` and one in
// `b` provably reaches: the directed-down Euclidean gap of the two boxes less a
// translation-scale guard (the general finite-bounds policy of
// contracts/proximity-index-proof.md, generalized from a point to a box: every
// candidate is a point-to-segment or point-to-point metric between a vertex in
// one box and a segment or vertex in the other). Zero when nothing is proved,
// including any non-finite or out-of-profile coordinate.
__device__ __forceinline__ double lower_bound(Bounds a, Bounds b) {
    const double magnitude = fmax(1., fmax(box_magnitude(a), box_magnitude(b)));
    if (!(magnitude <= double(FLT_MAX))) return 0.;
    const double gx = fmax(0., fmax(__dsub_rd(a.xmin, b.xmax), __dsub_rd(b.xmin, a.xmax)));
    const double gy = fmax(0., fmax(__dsub_rd(a.ymin, b.ymax), __dsub_rd(b.ymin, a.ymax)));
    double gap = fmax(gx, gy);
    if (gx != 0. && gy != 0.)
        gap = fmax(gap, __dsqrt_rd(__dadd_rd(__dmul_rd(gx, gx), __dmul_rd(gy, gy))));
    const double lower = __dsub_rd(gap, proximity::gap_guard(magnitude));
    return lower > 0. ? lower : 0.;
}

constexpr Bounds kUnbounded{-INFINITY, -INFINITY, INFINITY, INFINITY};
constexpr Bounds kNoBounds{INFINITY, INFINITY, -INFINITY, -INFINITY};

// Boxes that share no point, compared exactly. The unbounded box (a NaN
// coordinate) meets every box.
__device__ __forceinline__ bool apart(Bounds a, Bounds b) {
    return a.xmax < b.xmin || b.xmax < a.xmin || a.ymax < b.ymin || b.ymax < a.ymin;
}

namespace detail {

namespace cg = cooperative_groups;

__device__ __forceinline__ long long warp_sum(long long value) {
    return cg::reduce(cg::tiled_partition<32>(cg::this_thread_block()), value,
                      cg::plus<long long>());
}

// The four endpoint-to-segment candidates of [A, B] and [C, D] (C and D
// against A->B, A and B against C->D) from their coordinate differences,
// every component below 2^510; the orientation of A and B against C->D is
// that of C - A and C - B, negated: (A - C) = -(C - A).
__device__ __forceinline__ double endpoint_candidates(double ex, double ey, double fx,
                                                      double fy, double cax, double cay,
                                                      double dax, double day, double cbx,
                                                      double cby, double dbx, double dby,
                                                      double oc, double od, double oa,
                                                      double ob) {
    using proximity::candidate::offset_distance;
    return fmin(fmin(offset_distance(cax, cay, cbx, cby, ex, ey, oc),
                     offset_distance(dax, day, dbx, dby, ex, ey, od)),
                fmin(offset_distance(-cax, -cay, -dax, -day, fx, fy, oa),
                     offset_distance(-cbx, -cby, -dbx, -dby, fx, fy, ob)));
}

// segment_pair for inputs the inline filter does not settle: a non-finite
// coordinate, a coordinate difference of 2^510 or more (measured on the
// coordinates scaled by kDownscale), or an endpoint within rounding of the
// other segment's line. Non-finite input: +0 when an endpoint of one segment
// equals one of the other and no coordinate is NaN, else no candidate.
static __device__ __noinline__ double segment_pair_exact(double ax, double ay, double bx,
                                                         double by, double cx, double cy,
                                                         double dx, double dy) {
    using namespace proximity::candidate;
    if (!(finite(ax, ay, bx, by) && finite(cx, cy, dx, dy)))
        return !any_nan(ax, ay, bx, by) && !any_nan(cx, cy, dx, dy) &&
                       ((ax == cx && ay == cy) || (ax == dx && ay == dy) ||
                        (bx == cx && by == cy) || (bx == dx && by == dy))
                   ? 0.
                   : kNoCandidate;
    using geometry::region_region::orient_finite_inline;
    const int c = orient_finite_inline(ax, ay, bx, by, cx, cy);
    const int d = orient_finite_inline(ax, ay, bx, by, dx, dy);
    const int a = orient_finite_inline(cx, cy, dx, dy, ax, ay);
    const int b = orient_finite_inline(cx, cy, dx, dy, bx, by);
    const bool touch = (c == 0 && within(cx, ax, bx) && within(cy, ay, by)) ||
                       (d == 0 && within(dx, ax, bx) && within(dy, ay, by)) ||
                       (a == 0 && within(ax, cx, dx) && within(ay, cy, dy)) ||
                       (b == 0 && within(bx, cx, dx) && within(by, cy, dy));
    if (touch || (c * d < 0 && a * b < 0)) return 0.;
    const bool scaled = !(moderate(bx - ax, by - ay, dx - cx, dy - cy) &&
                          moderate(cx - ax, cy - ay, dx - ax, dy - ay) &&
                          moderate(cx - bx, cy - by, dx - bx, dy - by));
    const double k = scaled ? kDownscale : 1.;
    ax *= k, ay *= k, bx *= k, by *= k, cx *= k, cy *= k, dx *= k, dy *= k;
    const double ex = bx - ax, ey = by - ay, fx = dx - cx, fy = dy - cy;
    const double cax = cx - ax, cay = cy - ay, dax = dx - ax, day = dy - ay;
    const double cbx = cx - bx, cby = cy - by, dbx = dx - bx, dby = dy - by;
    return endpoint_candidates(ex, ey, fx, fy, cax, cay, dax, day, cbx, cby, dbx, dby,
                               __fma_rn(ex, cay, -(ey * cax)), __fma_rn(ex, day, -(ey * dax)),
                               __fma_rn(fx, cay, -(fy * cax)), __fma_rn(fx, cby, -(fy * cbx))) *
           (scaled ? kUpscale : 1.);
}

// Distance between the closed segments [A, B] and [C, D]: +0 exactly when
// they intersect, else the least of the four endpoint-to-segment candidates
// (C and D against A->B, A and B against C->D), so the two argument orders
// agree. Each is the value proximity::segment_metric gives it unless one of
// the twelve coordinate differences reaches 2^510: segment_pair_exact then
// takes all four on the coordinates scaled by 2^-600, within the distance
// band at the pair's S but not always segment_metric's value. The four
// candidates share the coordinate differences, and their orientation signs
// decide the intersection once every filter certifies them.
__device__ __forceinline__ double segment_pair(double ax, double ay, double bx, double by,
                                               double cx, double cy, double dx, double dy) {
    using namespace proximity::candidate;
    const double ex = bx - ax, ey = by - ay, fx = dx - cx, fy = dy - cy;
    const double cax = cx - ax, cay = cy - ay, dax = dx - ax, day = dy - ay;
    const double cbx = cx - bx, cby = cy - by, dbx = dx - bx, dby = dy - by;
    const double bc = ey * cax, oc = __fma_rn(ex, cay, -bc);
    const double bd = ey * dax, od = __fma_rn(ex, day, -bd);
    const double ba = fy * cax, oa = __fma_rn(fx, cay, -ba);
    const double bb = fy * cbx, ob = __fma_rn(fx, cby, -bb);
    if (!(moderate(ex, ey, fx, fy) && moderate(cax, cay, dax, day) &&
          moderate(cbx, cby, dbx, dby) && geometry::region_region::certain(oc, bc) &&
          geometry::region_region::certain(od, bd) && geometry::region_region::certain(oa, ba) &&
          geometry::region_region::certain(ob, bb)))
        return segment_pair_exact(ax, ay, bx, by, cx, cy, dx, dy);
    if (sign_bit(oc) != sign_bit(od) && sign_bit(oa) != sign_bit(ob)) return 0.;
    return endpoint_candidates(ex, ey, fx, fy, cax, cay, dax, day, cbx, cby, dbx, dby, oc, od, oa,
                               ob);
}

// A vertex sequence, passed by value: `count` vertices, vertex i at xy[stride
// * i] and xy[stride * i + 1].
struct Sequence {
    const double* xy;
    uint64_t stride, count;
};

__device__ __forceinline__ double sx(const Sequence& q, uint64_t i) { return q.xy[q.stride * i]; }
__device__ __forceinline__ double sy(const Sequence& q, uint64_t i) {
    return q.xy[q.stride * i + 1];
}

// The rings [first, end) of a line or polygon part, the shell first.
struct Rings {
    const double* coordinates;
    const uint64_t* offsets;
    uint64_t stride, first, end;
};

__device__ __forceinline__ Rings rings_of(const Side& s, const Part& p) {
    return {s.regions.coordinates, s.regions.ring_coordinates, s.regions.coordinate_stride, p.ring,
            p.ring_end};
}

__device__ __forceinline__ Sequence ring(const Rings& g, uint64_t r) {
    const auto begin = g.offsets[r];
    return {g.coordinates + g.stride * begin, g.stride, g.offsets[r + 1] - begin};
}

// Whether a ring's first and last vertices differ (IEEE); such a ring has no
// region, only its curve.
__device__ __forceinline__ bool unclosed(const Sequence& q) {
    return q.count != 0 && !(sx(q, 0) == sx(q, q.count - 1) && sy(q, 0) == sy(q, q.count - 1));
}

enum Location : int { kOutside = 0, kBoundary = 1, kInside = 2 };

// Where P lies against a ring (warp-collective): Boundary on an edge, Inside
// at a nonzero winding number of a closed ring, else Outside. Exact; lanes
// take every 32nd edge and the crossings add as integers.
__device__ inline Location locate(const Sequence& q, double px, double py, unsigned lane) {
    long long crossings = 0;
    bool boundary = false;
    for (uint64_t v = lane; v + 1 < q.count; v += 32) {
        const auto edge =
            proximity::membership_edge(px, py, sx(q, v), sy(q, v), sx(q, v + 1), sy(q, v + 1));
        crossings += edge.crossing;
        boundary = boundary || edge.boundary;
    }
    if (__any_sync(kFullMask, boundary)) return kBoundary;
    return q.count != 0 && !unclosed(q) && warp_sum(crossings) != 0 ? kInside : kOutside;
}

// min(best, distance from P to a vertex sequence): its first vertex and every
// edge, the candidates the Point/Region traversal measures.
__device__ inline double point_sequence(double px, double py, const Sequence& q, double best,
                                        unsigned lane) {
    if (q.count == 0) return best;
    proximity::point_metric(best, px, py, sx(q, 0), sy(q, 0));
    for (uint64_t v = lane; v + 1 < q.count; v += 32)
        proximity::segment_metric(best, px, py, sx(q, v), sy(q, v), sx(q, v + 1), sy(q, v + 1));
    return warp_min(best);
}

// min(best, distance between the point sets of two vertex sequences); a
// one-vertex sequence is its vertex. Lanes hold 32 consecutive edges of the
// sequence with more edges, and the other sequence's edges pass by shuffle 32
// at a time. A tile, or one lane's edge against a tile, is skipped when
// lower_bound of their boxes exceeds min(best, goal.prune); the work ends
// once best <= goal.stop. Every branch is warp-uniform except the per-lane
// skip, which holds no collective.
__device__ inline double sequence_pair(const Sequence& a, const Sequence& b, Goal goal,
                                       double best, unsigned lane) {
    if (a.count == 0 || b.count == 0) return best;
    if (a.count == 1) return point_sequence(sx(a, 0), sy(a, 0), b, best, lane);
    if (b.count == 1) return point_sequence(sx(b, 0), sy(b, 0), a, best, lane);
    const bool swap = b.count > a.count;
    const Sequence outer = swap ? b : a, inner = swap ? a : b;
    for (uint64_t base = 0; base + 1 < outer.count; base += 32) {
        const auto v = base + lane;
        const bool mine = v + 1 < outer.count;
        double x0 = 0., y0 = 0., x1 = 0., y1 = 0.;
        Bounds own = kNoBounds;
        if (mine) {
            x0 = sx(outer, v), y0 = sy(outer, v), x1 = sx(outer, v + 1), y1 = sy(outer, v + 1);
            own = segment_bounds(x0, y0, x1, y1);
        }
        const Bounds chunk = warp_bounds(own);
        for (uint64_t tile = 0; tile + 1 < inner.count; tile += 32) {
            const auto w = tile + lane;
            double u0 = 0., w0 = 0., u1 = 0., w1 = 0.;
            Bounds theirs = kNoBounds;
            if (w + 1 < inner.count) {
                u0 = sx(inner, w), w0 = sy(inner, w), u1 = sx(inner, w + 1), w1 = sy(inner, w + 1);
                theirs = segment_bounds(u0, w0, u1, w1);
            }
            const Bounds group = warp_bounds(theirs);
            const double limit = fmin(best, goal.prune);
            if (lower_bound(chunk, group) > limit) continue;
            const bool skip = !mine || lower_bound(own, group) > limit;
            const uint64_t left = inner.count - 1 - tile;
            const unsigned count = left < 32 ? unsigned(left) : 32u;
            double local = best;
            for (unsigned k = 0; k < count; ++k) {
                const double cx = __shfl_sync(kFullMask, u0, k), cy = __shfl_sync(kFullMask, w0, k);
                const double dx = __shfl_sync(kFullMask, u1, k), dy = __shfl_sync(kFullMask, w1, k);
                if (skip) continue;
                const double d = segment_pair(x0, y0, x1, y1, cx, cy, dx, dy);
                if (d < local) local = d;
            }
            best = warp_min(local);
            if (best <= goal.stop) return best;
        }
    }
    return best;
}

// The exact box of a part's first sequence (a point part: its point); a NaN
// coordinate gives the unbounded box. Warp-collective.
__device__ inline Bounds part_bounds(const Side& s, const Part& p, unsigned lane) {
    if (p.kind == kPoint)
        return isnan(p.x) || isnan(p.y) ? kUnbounded : Bounds{p.x, p.y, p.x, p.y};
    const Sequence q = ring(rings_of(s, p), p.ring);
    Bounds box = kNoBounds;
    bool nan = false;
    for (uint64_t v = lane; v < q.count; v += 32) {
        const double x = sx(q, v), y = sy(q, v);
        nan = nan || isnan(x) || isnan(y);
        box = {fmin(box.xmin, x), fmin(box.ymin, y), fmax(box.xmax, x), fmax(box.ymax, y)};
    }
    return __any_sync(kFullMask, nan) ? kUnbounded : warp_bounds(box);
}

// A part with no sequence, or whose first sequence has no vertex (EMPTY).
__device__ __forceinline__ bool empty_member(const Side& s, uint64_t part) {
    if (!s.region) return false;
    const auto ring = s.regions.part_rings[part];
    return ring == s.regions.part_rings[part + 1] || ring_begin(s, ring) == ring_end(s, ring);
}

// What a part pair measures once its separating ring is chosen.
struct Measure {
    enum Kind : uint8_t { kZero, kPoints, kPointSequence, kSequences } kind;
    double x, y, qx, qy;
    Sequence s, t;
};

// The ring of polygon `g` that separates it from point (x, y): the shell when
// the point is outside its closed region, else the first hole (stored order)
// whose closed region holds the point; none (`g.end`) when the point lies in
// the polygon. `consulted` records an unclosed ring whose region the choice
// read.
__device__ inline uint64_t separating_ring(const Rings& g, double x, double y, bool& consulted,
                                           unsigned lane) {
    const Sequence shell = ring(g, g.first);
    consulted = consulted || unclosed(shell);
    if (locate(shell, x, y, lane) == kOutside) return g.first;
    for (auto h = g.first + 1; h < g.end; ++h) {
        const Sequence hole = ring(g, h);
        consulted = consulted || unclosed(hole);
        if (locate(hole, x, y, lane) != kOutside) return h;
    }
    return g.end;
}

// The holes of `g` with a line whose first vertex lies in the shell's closed
// region are consulted only when the line is farther than goal.stop from
// every hole curve; nearer, the answer is decided without them.
__device__ inline bool holes_decide(const Sequence& line, const Rings& g, Goal goal,
                                    unsigned lane) {
    double nearest = proximity::initial_distance;
    for (auto h = g.first + 1; h < g.end && !(nearest <= goal.stop); ++h)
        nearest = sequence_pair(line, ring(g, h), {goal.stop, goal.stop}, nearest, lane);
    return !(nearest <= goal.stop);
}

// A line part against a polygon part: the line's distance to the polygon's
// separating ring from its first vertex, or 0 inside the polygon. Boxes
// apart: the shell, consulting nothing.
__device__ inline Measure line_polygon(const Sequence& line, const Rings& g, bool boxes_apart,
                                       Goal goal, bool& consulted, unsigned lane) {
    const Sequence shell = ring(g, g.first);
    if (boxes_apart) return {Measure::kSequences, 0., 0., 0., 0., line, shell};
    const double x = sx(line, 0), y = sy(line, 0);
    consulted = consulted || unclosed(shell);
    if (locate(shell, x, y, lane) == kOutside)
        return {Measure::kSequences, 0., 0., 0., 0., line, shell};
    bool holes = false;
    for (auto h = g.first + 1; h < g.end; ++h) {
        const Sequence hole = ring(g, h);
        holes = holes || unclosed(hole);
        if (locate(hole, x, y, lane) != kOutside) {
            consulted = consulted || (holes && holes_decide(line, g, goal, lane));
            return {Measure::kSequences, 0., 0., 0., 0., line, hole};
        }
    }
    consulted = consulted || (holes && holes_decide(line, g, goal, lane));
    return {Measure::kZero};
}

// Two polygon parts, p SQL-left: shells when mutually exterior (first
// vertex of each outside the other's shell), else a hole of p holding q's
// first vertex against q's shell, else p's shell against a hole of q holding
// p's first vertex, else 0. Boxes apart: the shells, consulting nothing.
__device__ inline Measure polygon_polygon(const Rings& p, const Rings& q, bool boxes_apart,
                                          bool& consulted, unsigned lane) {
    const Sequence ps = ring(p, p.first), qs = ring(q, q.first);
    if (boxes_apart) return {Measure::kSequences, 0., 0., 0., 0., ps, qs};
    const double x1 = sx(ps, 0), y1 = sy(ps, 0), x2 = sx(qs, 0), y2 = sy(qs, 0);
    consulted = consulted || unclosed(qs);
    if (locate(qs, x1, y1, lane) == kOutside) {
        consulted = consulted || unclosed(ps);
        if (locate(ps, x2, y2, lane) == kOutside)
            return {Measure::kSequences, 0., 0., 0., 0., ps, qs};
    }
    for (auto h = p.first + 1; h < p.end; ++h) {
        const Sequence hole = ring(p, h);
        consulted = consulted || unclosed(hole);
        if (locate(hole, x2, y2, lane) != kOutside)
            return {Measure::kSequences, 0., 0., 0., 0., hole, qs};
    }
    for (auto h = q.first + 1; h < q.end; ++h) {
        const Sequence hole = ring(q, h);
        consulted = consulted || unclosed(hole);
        if (locate(hole, x1, y1, lane) != kOutside)
            return {Measure::kSequences, 0., 0., 0., 0., ps, hole};
    }
    return {Measure::kZero};
}

// The measure of part p of `a` against part q of `b` (contracts/
// distance-pairs.md, "The value").
__device__ inline Measure select(const Side& a, const Part& p, const Side& b, const Part& q,
                                 bool boxes_apart, Goal goal, bool& consulted, unsigned lane) {
    if (p.kind == kPoint && q.kind == kPoint) return {Measure::kPoints, p.x, p.y, q.x, q.y};
    const Rings pr = rings_of(a, p), qr = rings_of(b, q);
    if (p.kind == kPoint || q.kind == kPoint) {
        const bool left = p.kind == kPoint;
        const Rings g = left ? qr : pr;
        const double x = left ? p.x : q.x, y = left ? p.y : q.y;
        auto r = g.first;
        if ((left ? q.kind : p.kind) == kPolygon) r = separating_ring(g, x, y, consulted, lane);
        if (r == g.end) return {Measure::kZero};
        return {Measure::kPointSequence, x, y, 0., 0., ring(g, r)};
    }
    if (p.kind == kLine && q.kind == kLine)
        return {Measure::kSequences, 0., 0., 0., 0., ring(pr, pr.first), ring(qr, qr.first)};
    if (p.kind == kLine || q.kind == kLine) {
        const bool left = p.kind == kLine;
        const Rings line = left ? pr : qr;
        return line_polygon(ring(line, line.first), left ? qr : pr, boxes_apart, goal, consulted,
                            lane);
    }
    return polygon_polygon(pr, qr, boxes_apart, consulted, lane);
}

}  // namespace detail

// min(best, distance between row `left` of `a` and row `right` of `b`):
// every pair of their non-EMPTY parts, SQL-left parts outer, in stored
// order, each measured to its separating ring. Warp-collective: all 32 lanes
// call with identical arguments under a full mask and return the same value
// in [+0, best], never NaN or -0. The work may end once the value reaches
// goal.stop. With an evaluation_failure sink (the distance-pairs call), a
// consulted ring region without closure fails the pair unless part pairs
// that consult none bring the value to goal.stop.
__device__ inline double rows(const Side& a, uint64_t left, const Side& b, uint64_t right,
                              Goal goal, unsigned lane, double best = proximity::initial_distance) {
    const bool demand = a.evaluation_failure != nullptr || b.evaluation_failure != nullptr;
    double clean = best, failing = best;
    bool failed = false;
    const auto b0 = part_begin(b, right), b1 = part_end(b, right);
    for (auto i = part_begin(a, left), i1 = part_end(a, left); i < i1 && !(clean <= goal.stop);
         ++i) {
        if (detail::empty_member(a, i)) continue;
        const Part p = part_of(a, left, i);
        Bounds pb = kUnbounded;
        bool bounded = false;
        for (auto j = b0; j < b1 && !(clean <= goal.stop); ++j) {
            if (detail::empty_member(b, j)) continue;
            const Part q = part_of(b, right, j);
            const bool regions = p.kind != kPoint && q.kind != kPoint &&
                                 (p.kind == kPolygon || q.kind == kPolygon);
            const double limit = fmin(clean, goal.prune);
            Bounds qb = kUnbounded;
            if (regions || limit < proximity::initial_distance) {
                if (!bounded) pb = detail::part_bounds(a, p, lane), bounded = true;
                qb = detail::part_bounds(b, q, lane);
                if (lower_bound(pb, qb) > limit) {
                    // A pruned Point/Polygon pair still consults the shell.
                    if (demand && (p.kind == kPolygon) != (q.kind == kPolygon) &&
                        (p.kind == kPoint || q.kind == kPoint)) {
                        const auto g = p.kind == kPolygon ? detail::rings_of(a, p)
                                                          : detail::rings_of(b, q);
                        failed = failed || detail::unclosed(detail::ring(g, g.first));
                    }
                    continue;
                }
            }
            bool consulted = false;
            const auto m = detail::select(a, p, b, q, apart(pb, qb), goal, consulted, lane);
            double value = clean;
            if (m.kind == detail::Measure::kZero) value = 0.;
            else if (m.kind == detail::Measure::kPoints)
                proximity::point_metric(value, m.x, m.y, m.qx, m.qy);
            else if (m.kind == detail::Measure::kPointSequence)
                value = detail::point_sequence(m.x, m.y, m.s, value, lane);
            else
                value = detail::sequence_pair(m.s, m.t, goal, value, lane);
            if (demand && consulted) {
                failed = true;
                failing = fmin(failing, value);
            } else {
                clean = value;
            }
        }
    }
    if (failed && !(clean <= goal.stop)) {
        if (a.evaluation_failure) *a.evaluation_failure = true;
        if (b.evaluation_failure) *b.evaluation_failure = true;
    }
    return fmin(clean, failing);
}

}  // namespace cugeo_geometry_cuda::distance
