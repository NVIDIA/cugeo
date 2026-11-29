// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the box arithmetic of the overlay clip box (contracts/geometry-overlay.md,
// "Clip box"): the margin a box grows by, the exact closed-box tests that
// decide which operand segments widen a clip box, the certificate of the
// ring clipper's crossings on a segment, and the ring dispositions the
// curve passes read (dropped, kept whole, clipped).
// Every box test is an exact binary64 comparison (-0 == +0); a comparison
// with a NaN side is false.
// Does not own: a row's clip box (region_overlay_rows.cu, clip_boxes) or
// the ring clipper (segments/ring_clip.cuh), whose cut of a segment the
// certificate replays.

#include "../geometry/planar_numerics.cuh"
#include "segments/ring_clip.cuh"
#include "segments/ring_facts.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::overlay::clip {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;

using Box = segments::Box;

__device__ inline bool empty(const Box& b) { return b.min_x > b.max_x || b.min_y > b.max_y; }

// The largest finite |side| of b (0 when none is finite).
__device__ inline double magnitude(const Box& b) {
    const auto finite = [](double v) { return isfinite(v) ? fabs(v) : 0.0; };
    return fmax(fmax(finite(b.min_x), finite(b.min_y)), fmax(finite(b.max_x), finite(b.max_y)));
}

// The clip margin of a box of magnitude `scale` (finite, >= 0): 2^(e-44)
// with 2^(e-1) <= scale < 2^e, at least 2^-1065. That is four pixels of
// the snap-rounding grid of a row whose largest ordinate is in the binade
// of `scale`, two of the next binade's (region-union.md, "Grid"; the
// smallest grid has 2^-1067 pixels), and 2^9 units in the last place of
// `scale`: so m / scale is in (2^-44, 2^-43] above 2^-1022.
__device__ inline double margin(double scale) {
    // Biased exponent of scale, a subnormal or zero scale taken as 2^-1022;
    // the margin is 2^(biased - 1066): normal from biased 44 up, else the
    // subnormal with bit biased + 8 set.
    int biased = int((uint64_t(__double_as_longlong(scale)) >> 52) & 0x7ff);
    if (biased == 0) biased = 1;
    return __longlong_as_double(biased > 43 ? (long long)(biased - 43) << 52
                                            : 1ll << (biased + 8));
}

// b with every side moved outward by m > 0, rounded outward, so each finite
// side moves strictly; a side may overflow to the outward infinity and an
// infinite side stays.
__device__ inline Box grow(const Box& b, double m) {
    return {__dsub_rd(b.min_x, m), __dsub_rd(b.min_y, m), __dadd_ru(b.max_x, m),
            __dadd_ru(b.max_y, m)};
}

// Whether closed boxes a and b share a point (false when either is empty).
__device__ inline bool meets(const Box& a, const Box& b) {
    return a.min_x <= b.max_x && b.min_x <= a.max_x && a.min_y <= b.max_y &&
           b.min_y <= a.max_y && !empty(a) && !empty(b);
}

// Whether closed box `inner` lies in closed box `outer`.
__device__ inline bool contains(const Box& outer, const Box& inner) {
    return inner.min_x >= outer.min_x && inner.max_x <= outer.max_x &&
           inner.min_y >= outer.min_y && inner.max_y <= outer.max_y;
}

// Whether segment ab meets closed box t: the box of its endpoints, NaN
// ordinates ignored per axis, meets t; a segment with both ordinates NaN on
// an axis meets nothing.
__device__ inline bool meets_segment(const Box& t, Point a, Point b) {
    return fmin(a.x, b.x) <= t.max_x && fmax(a.x, b.x) >= t.min_x && fmin(a.y, b.y) <= t.max_y &&
           fmax(a.y, b.y) >= t.min_y;
}

// Whether box b may hold a segment whose clip evaluates an orientation or a
// crossing (segments::clip::may_cut); callers test NaN points apart (chunk
// NaN flags).
__device__ inline bool straddles(const Box& c, const Box& b) { return segments::clip::may_cut(c, b); }

// Whether the exact crossing of the line through p and q with the side
// line that x lies on (horizontal: y = x.y, else x = x.x) is within beta of
// x along that line. p and q lie on either side of it, so the orientation
// of a point moving along it changes sign once, at the exact crossing; the
// two test points are rounded toward x, so a certified displacement is at
// most beta. False for a non-finite input.
__device__ inline bool near_crossing(Point p, Point q, Point x, bool horizontal, double beta) {
    const double f = horizontal ? x.x : x.y, v = horizontal ? x.y : x.x;
    if (!(isfinite(f) && isfinite(v) && isfinite(p.x) && isfinite(p.y) && isfinite(q.x) &&
          isfinite(q.y)))
        return false;
    const double lo = __dsub_ru(f, beta), hi = __dadd_rd(f, beta);
    const Point l = horizontal ? Point{lo, v} : Point{v, lo};
    const Point h = horizontal ? Point{hi, v} : Point{v, hi};
    return planar::orientation_index(p, q, l) * planar::orientation_index(p, q, h) <= 0;
}

// Whether the crossing on side line `at` (horizontal: y = at, else x = at)
// of segment ab is within beta of the exact one by its error bound,
// without computing it: the clip interpolates the ordinate v from the
// endpoint r nearer the line with a normal parameter (one division, two
// subtractions, one fused multiply-add: error under 5u(|v - r| + |v|) + 2
// subnormal units, u = 2^-53, when no step overflows) and clamps it to
// [lo, hi], the side, where the exact crossing lies (clamping only moves v
// toward it). So 16 eps (|v| + |v - r|) + 2^-1073 bounds the error, with
// |v| <= max(|lo|, |hi|) and |v - r| <= max(hi - min r, max r - lo). False
// when that bound, rounded up, exceeds beta, when the parameter may be
// subnormal, or when a step may overflow; finite endpoints.
__device__ inline bool bounded_crossing(Point a, Point b, double at, bool horizontal, double lo,
                                        double hi, double beta) {
    const double pa = horizontal ? a.y : a.x, pb = horizontal ? b.y : b.x;
    const double ra = horizontal ? a.x : a.y, rb = horizontal ? b.x : b.y;
    const double near = fmin(fabs(__dsub_rn(at, pa)), fabs(__dsub_rn(at, pb)));
    if (near == 0.0) return true;  // v is the endpoint's own ordinate, exact
    const double span = fabs(__dsub_rn(pb, pa));
    const double size = __dadd_ru(fmax(fabs(lo), fabs(hi)),
                                  fmax(__dsub_ru(hi, fmin(ra, rb)), __dsub_ru(fmax(ra, rb), lo)));
    // size < 2^1020 bounds |r|, |rise| and the result by 2^1022.
    return isfinite(span) && __dmul_ru(0x1p-1022, span) <= near && size < 0x1p1020 &&
           __dadd_ru(__dmul_ru(0x1p-48, size), 0x1p-1073) <= beta;
}

// Whether the clip's cut of segment ab of a ring clipped to c
// (segments::clip::cut) is certified: each entry or exit point it computes
// lies within beta = m / 8 of the exact crossing of ab's line with its
// side line, m the margin of R (ab meets c, so the distance by which its
// box lies beyond a side of c is not positive). The pieces of ab then lie
// within m / 8 of ab. A segment whose cut evaluates nothing is certified;
// one with a NaN endpoint, or whose cut evaluates an orientation or a
// crossing with an infinite endpoint, is not, nor is a non-finite
// crossing.
__device__ inline bool certified(const Box& c, double m, Point a, Point b) {
    if (isnan(a.x) || isnan(a.y) || isnan(b.x) || isnan(b.y)) return false;
    using segments::clip::band;
    // A segment that keeps an x or y band other than C's own passes no
    // corner and stays outside C: cut evaluates nothing.
    const int ax = band(a.x, c.min_x, c.max_x), bx = band(b.x, c.min_x, c.max_x);
    const int ay = band(a.y, c.min_y, c.max_y), by = band(b.y, c.min_y, c.max_y);
    if ((ax == bx && ax != 1) || (ay == by && ay != 1) || (ax == bx && ay == by)) return true;
    if (!(isfinite(a.x) && isfinite(a.y) && isfinite(b.x) && isfinite(b.y))) return false;
    using segments::clip::kExact;
    using segments::clip::kHorizontal;
    const double beta = __dmul_rd(m, 0.125);
    const segments::clip::Cut lines = segments::clip::cut<false>(c, a, b);
    const auto bounded = [&](Point x, uint8_t line) {
        return line == kExact ||
               (line == kHorizontal ? bounded_crossing(a, b, x.y, true, c.min_x, c.max_x, beta)
                                    : bounded_crossing(a, b, x.x, false, c.min_y, c.max_y, beta));
    };
    if (bounded(lines.v, lines.v_line) && bounded(lines.u, lines.u_line)) return true;
    const segments::clip::Cut k = segments::clip::cut(c, a, b);
    return (k.v_line == kExact || near_crossing(a, b, k.v, k.v_line == kHorizontal, beta)) &&
           (k.u_line == kExact || near_crossing(a, b, k.u, k.u_line == kHorizontal, beta));
}

// A ring whose box (ring facts: its points, NaN ignored) does not meet the
// clip box is dropped; an empty ring box (every point NaN) or an empty clip
// box drops it.
__device__ inline bool disjoint(const Box& clip, const Box& ring) {
    return empty(ring) || empty(clip) || ring.min_x > clip.max_x || ring.max_x < clip.min_x ||
           ring.min_y > clip.max_y || ring.max_y < clip.min_y;
}
// A ring whose box lies in the clip box is kept whole; any other ring that
// is not dropped is clipped.
__device__ inline bool covers(const Box& clip, const Box& ring) { return contains(clip, ring); }

}  // namespace cugeo_geometry_cuda::overlay::clip
