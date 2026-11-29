// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the per-item units of the buffer's offset curves
// (contracts/region-union.md, "Buffer curves"): a join's, a line end's, a
// circle's and a copied vertex's candidates as a Piece (counted in closed
// form, its arc points evaluated one by one), the simplifier's deletable
// middle, ring erosion, ring orientation from the area sum, and the
// inversion test of a short ring curve. Distances are planar, in the
// input's units; r = |d| > 0 unless stated. Every function is pure: the
// same inputs give the same bits on every launch.
// Does not own: which curves a part has, the order of the items, the vertex
// filter's placement or the union (device/buffer_*.cu).

#include "../device/segments/ring_facts.cuh"
#include "planar_numerics.cuh"

#include <cmath>
#include <cstdint>

namespace cugeo_geometry_cuda::geometry::buffer_curve {

using planar::Point;

// The side of an offset as its sign: the left normal of A -> B times side.
enum Side : int8_t { kLeft = 1, kRight = -1 };

// m = r * kFilterFactor: a curve drops a candidate closer than m to the
// last point it kept.
constexpr double kFilterFactor = 1.0e-4;
// t = r / kSimplifyDivisor: the simplifier's tolerance.
constexpr double kSimplifyDivisor = 100.0;
// A join whose offset ends lie closer than r / kCollapseDivisor emits E0 alone.
constexpr double kCollapseDivisor = 1000.0;
// A ring curve is tested for inversion when its ring has at most
// kInvertedRingPoints deduplicated points and the curve at most
// kInvertedPointsPerVertex times as many points; it is inverted when every
// point lies within kInvertedNearness * r of the ring.
constexpr uint64_t kInvertedRingPoints = 8;
constexpr uint64_t kInvertedPointsPerVertex = 4;
constexpr double kInvertedNearness = 0.99;

// The call's arc and join parameters: r, q, r / kCollapseDivisor, the
// bridge fraction (1/81 at q >= 8, else 1/2) and a power of two near 1 / r
// (exponent clamped to 1023) that scales the offset directions a join
// measures its sweep from.
struct Arcs {
    double r;
    int q;
    double collapse, bridge, scale;
};

__host__ inline Arcs make_arcs(double distance, int quadrant_segments) {
    const double r = std::fabs(distance);
    const int exponent = r > 0.0 ? -std::ilogb(r) : 0;
    return {r, quadrant_segments, r / kCollapseDivisor,
            quadrant_segments >= 8 ? 1.0 / 81.0 : 0.5,
            std::ldexp(1.0, exponent < 1023 ? exponent : 1023)};
}

#ifdef __CUDACC__

// One item's candidates, in order:
//   kOne: a;
//   kArc: a, the arc's interior points, b;
//   kCircle: a, the arc's interior points;
//   kBridge: a, c, d, b.
// An arc runs about centre c from start direction d (a unit vector; a = c +
// r d up to rounding) through `sweep` half turns (signed: positive
// counterclockwise) in `steps` equal steps; its interior points are steps
// 1 .. steps - 1 (none when steps <= 1).
enum Shape : uint8_t { kNone = 0, kOne = 1, kArc = 2, kCircle = 3, kBridge = 4 };

struct Piece {
    Point a, b, c, d;
    double sweep;
    uint32_t steps;
    uint8_t shape;
};

__device__ __forceinline__ uint64_t interior(uint32_t steps) { return steps >= 2 ? steps - 1 : 0; }

__device__ __forceinline__ uint64_t count(const Piece& piece) {
    switch (piece.shape) {
        case kOne: return 1;
        case kArc: return interior(piece.steps) + 2;
        case kCircle: return interior(piece.steps) + 1;
        case kBridge: return 4;
        default: return 0;
    }
}

// Interior point k (1 <= k < steps) of the arc of `piece`:
// c + r R(phi) d, phi = pi sweep k / steps.
__device__ __forceinline__ Point arc_point(const Piece& piece, double r, uint64_t k) {
    double s, c;
    sincospi(piece.sweep * double(k) / double(piece.steps), &s, &c);
    return {piece.c.x + r * (c * piece.d.x - s * piece.d.y),
            piece.c.y + r * (s * piece.d.x + c * piece.d.y)};
}

// Candidate k (k < count(piece)) of `piece`.
__device__ __forceinline__ Point candidate(const Piece& piece, double r, uint64_t k) {
    if (k == 0) return piece.a;
    if (piece.shape == kBridge) return k == 1 ? piece.c : k == 2 ? piece.d : piece.b;
    if (piece.shape == kArc && k > interior(piece.steps)) return piece.b;
    return arc_point(piece, r, k);
}

// The unit left normal of a -> b (a != b): finite wherever the difference
// is, its length scaled away.
__device__ __forceinline__ Point left_normal(Point a, Point b) {
    const double dx = b.x - a.x, dy = b.y - a.y, length = hypot(dx, dy);
    return {-dy / length, dx / length};
}

__device__ __forceinline__ Point offset(Point p, Point normal, double distance) {
    return {p.x + distance * normal.x, p.y + distance * normal.y};
}

__device__ __forceinline__ bool collapsed(Point e0, Point e1, double collapse) {
    return hypot(e0.x - e1.x, e0.y - e1.y) < collapse;
}

// Arc steps of a sweep of `half_turns` (at most 2) at q per quarter turn:
// floor(2 q half_turns + 1/2), and 0 for a NaN sweep (offset ends outside
// binary64), whose join is then its two offset ends.
__device__ __forceinline__ uint32_t arc_steps(double half_turns, int q) {
    return half_turns > 0.0 ? uint32_t(floor(2.0 * double(q) * half_turns + 0.5)) : 0u;
}

// The join at v of p -> v -> n (p != v != n) on `side`: E0 and E1 the
// offset ends of p -> v and v -> n at v.
//   collinear, continuing: none;
//   collinear, reversing: E0, the half-turn arc about v through the tip
//     v + r (v - p) / |v - p|, E1;
//   outer turn: E0 alone when |E0 E1| < r / 1000, else E0, the arc about v
//     in the turn's sense, E1;
//   inner turn: the point where the two closed offset segments meet (one
//     of their overlap when collinear), else E0 alone when |E0 E1| < r /
//     1000, else E0, B0, B1, E1 with B0, B1 the bridge fraction of the way
//     from E0 and E1 to v.
// The turn, the reversal and the meeting are decided exactly.
__device__ inline Piece join(Point p, Point v, Point n, int side, const Arcs& arcs) {
    Piece piece{};
    const double r = arcs.r, distance = side * r;
    const Point n0 = left_normal(p, v), n1 = left_normal(v, n);
    const Point e0 = offset(v, n0, distance), e1 = offset(v, n1, distance);
    const int turn = planar::orientation_index(p, v, n);
    if (turn == 0) {
        const double ux = v.x - p.x, uy = v.y - p.y, wx = n.x - v.x, wy = n.y - v.y;
        const bool reverses = (ux < 0.0 && wx > 0.0) || (ux > 0.0 && wx < 0.0) ||
                              (uy < 0.0 && wy > 0.0) || (uy > 0.0 && wy < 0.0);
        if (!reverses) return piece;
        // From side * n0 to the tip direction is a quarter turn clockwise on
        // the left and counterclockwise on the right.
        piece = {e0, e1, v, {side * n0.x, side * n0.y}, double(-side), uint32_t(2 * arcs.q),
                 kArc};
        return piece;
    }
    if (turn == -side) {
        if (collapsed(e0, e1, arcs.collapse)) {
            piece.a = e0;
            piece.shape = kOne;
            return piece;
        }
        const double ax = (e0.x - v.x) * arcs.scale, ay = (e0.y - v.y) * arcs.scale;
        const double bx = (e1.x - v.x) * arcs.scale, by = (e1.y - v.y) * arcs.scale;
        double half_turns = atan2(ax * by - ay * bx, ax * bx + ay * by) / M_PI * turn;
        if (!(half_turns > 0.0)) half_turns += 2.0;
        piece = {e0, e1, v, {side * n0.x, side * n0.y}, turn * half_turns,
                 arc_steps(half_turns, arcs.q), kArc};
        return piece;
    }
    const planar::Intersection meet =
        planar::intersect(offset(p, n0, distance), e0, e1, offset(n, n1, distance));
    if (meet.count > 0) {
        piece.a = meet.point[0];
        piece.shape = kOne;
        return piece;
    }
    piece.a = e0;
    if (collapsed(e0, e1, arcs.collapse)) {
        piece.shape = kOne;
        return piece;
    }
    const double f = arcs.bridge;
    piece.b = e1;
    piece.c = {e0.x + f * (v.x - e0.x), e0.y + f * (v.y - e0.y)};
    piece.d = {e1.x + f * (v.x - e1.x), e1.y + f * (v.y - e1.y)};
    piece.shape = kBridge;
    return piece;
}

// The end of a line at e, reached from s (s != e): the left offset end, the
// half-turn arc clockwise about e, the right offset end.
__device__ inline Piece line_end(Point s, Point e, const Arcs& arcs) {
    const Point normal = left_normal(s, e);
    return {offset(e, normal, arcs.r), offset(e, normal, -arcs.r), e, normal, -1.0,
            uint32_t(2 * arcs.q), kArc};
}

// The circle about c: (c.x + r, c.y), then clockwise through a full turn.
__device__ inline Piece circle(Point c, const Arcs& arcs) {
    return {{c.x + arcs.r, c.y}, {}, c, {1.0, 0.0}, -2.0, uint32_t(4 * arcs.q), kCircle};
}

__device__ inline Piece copy(Point p) { return {p, {}, {}, {}, 0.0, 0, kOne}; }

// Whether the simplifier deletes the middle of the live triple at input
// positions a < c < b on the side `sense` (+1 left: left turns, -1 right:
// right turns) at tolerance t: turn(a, c, b) is `sense`; x_c lies within t
// of segment x_a x_b; and within t of segment x_a x_i for every i = a, a +
// k, a + 2k, ... < b, k = max(1, (b - a) / 10), deleted positions included
// (x_a itself for i = a). `In` has `Point operator[](uint64_t) const`.
template <class In>
__device__ bool deletable(const In& in, uint64_t a, uint64_t c, uint64_t b, double t, int sense) {
    const Point pa = in[a], pc = in[c];
    if (!(planar::distance(pc, pa) < t)) return false;
    if (planar::orientation_index(pa, pc, in[b]) != sense) return false;
    if (!(planar::point_to_segment(pc, pa, in[b]) < t)) return false;
    const uint64_t k = (b - a) / 10 > 1 ? (b - a) / 10 : 1;
    for (uint64_t i = a + k; i < b; i += k)
        if (!(planar::point_to_segment(pc, pa, in[i]) < t)) return false;
    return true;
}

// Whether radius r > 0 erodes a ring of k points (stored or deduplicated)
// on its inner side: k < 4 always; k = 4 when the incenter of points 0, 1,
// 2 lies closer than r to segment 0 -> 1; k >= 5 when 2 r exceeds the
// box's narrower side (box_eroded). r = 0 erodes nothing.
__device__ __forceinline__ bool box_eroded(const segments::Box& box, double r) {
    return r > 0.0 && 2.0 * r > fmin(box.max_x - box.min_x, box.max_y - box.min_y);
}

template <class In>
__device__ bool eroded(const In& ring, uint64_t k, double r) {
    if (!(r > 0.0)) return false;
    if (k < 4) return true;
    const Point p0 = ring[0], p1 = ring[1], p2 = ring[2];
    const double w0 = hypot(p1.x - p2.x, p1.y - p2.y), w1 = hypot(p2.x - p0.x, p2.y - p0.y),
                 w2 = hypot(p0.x - p1.x, p0.y - p1.y), w = w0 + w1 + w2;
    const Point center{(w0 * p0.x + w1 * p1.x + w2 * p2.x) / w,
                       (w0 * p0.y + w1 * p1.y + w2 * p2.y) / w};
    return planar::point_to_segment(center, p0, p1) < r;
}

// Whether a ring curve of `points` points (closure included) of a ring of n
// deduplicated points (closure included) is tested for inversion.
__device__ __forceinline__ bool may_invert(uint64_t n, double r, uint64_t points) {
    return r != 0.0 && n >= 4 && n <= kInvertedRingPoints &&
           points <= kInvertedPointsPerVertex * n;
}

// The inversion test of a ring curve against its deduplicated ring
// ring[0 .. n - 1]: push the curve's points in order (closure included);
// `far` once a point or the midpoint of two consecutive points lies more
// than kInvertedNearness * r from every segment of the ring (a NaN distance
// counts as far). The curve is inverted when nothing pushed was far.
template <class In>
struct Inversion {
    In ring;
    uint64_t n;
    double near;
    Point last{};
    bool started = false, far = false;

    __device__ Inversion(In ring_, uint64_t n_, double r)
        : ring(ring_), n(n_), near(kInvertedNearness * r) {}

    __device__ bool is_far(Point p) const {
        double best = INFINITY;
        for (uint64_t i = 0; i + 1 < n; ++i) {
            const double d = planar::point_to_segment(p, ring[i], ring[i + 1]);
            if (d < best) best = d;
        }
        return !(best <= near);
    }

    __device__ void push(Point p) {
        if (far) return;
        if (started) far = is_far({0.5 * last.x + 0.5 * p.x, 0.5 * last.y + 0.5 * p.y});
        far = far || is_far(p);
        last = p;
        started = true;
    }
};

#endif

}  // namespace cugeo_geometry_cuda::geometry::buffer_curve
