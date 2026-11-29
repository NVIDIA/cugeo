// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the device measure of one XY ring under contracts/geometry-functions.md
// "Area", taken by a warp or by one thread, and RowAreaFold, which combines a
// row's ring measures into the row's area. Users: region_row_measure.cuh (row
// measures, region-pair areas), device/region_union_areas.cu (union area
// output, operand areas) and device/grouped_point_hull.cu (a hull ring stored
// without its closing point).
// Does not own: how rings group into parts and rows, NULL and EMPTY rows, or
// ring orientation (device/buffer_rings.cu orients the buffer's rings).
//
// Fan form. About the first stored point, X = x - x[0] and Y = y - y[0], each
// one rounded subtraction. The doubled signed area is
//   S = sum for k = 1 .. m of t[k],  t[k] = X[k] Y[k + 1] - X[k + 1] Y[k],
// t[k] being the doubled signed area of the triangle p[0] p[k] p[k + 1]; a
// term is one rounded product and one fma. m = n - 2 for a ring of n stored
// points, the closing one counted (its term is 0), and h - 2 for a hull of h
// points. The terms read every stored point, so a NaN anywhere makes S NaN.
// The ring's area is |S| / 2: not negative, and +0 when all X or all Y are 0.
//
// Error, for a closed ring of n <= 2^50 finite points below 2^400 in
// magnitude. Wx, Wy are its box's sides, W the larger, L its edges' summed
// |dx| + |dy|, u = 2^-53, eta = 2^-1074, gamma(j) = j u / (1 - j u). As
// t[k] = X[k] dy - dx Y[k] over edge k, the terms' magnitudes sum to at most
// W L; a closed path has L >= 2 (Wx + Wy), so Wx Wy <= W L / 4. S carries:
// - subtraction error: X within u |X| and Y within u |Y| (exact when the
//   difference is subnormal). Summed by parts around the ring the first-order
//   change is sum over k of eX[k] (Y[k+1] - Y[k-1]) - eY[k] (X[k+1] - X[k-1]),
//   at most 2 u W L;
// - term error: u Wx Wy for the product, u |t[k]| for the fma, eta for
//   underflow; at most (m / 4 + 1) u W L + m eta over the terms;
// - addition error: gamma(d) times the terms' summed magnitude, d the most
//   additions one term meets: m - 1 for one thread, ceil(m / 32) - 1 +
//   ceil(log2 min(m, 32)) for a warp's lane sums and butterfly.
// Halved and with the second-order terms, |area - exact| <= (3/4)(d + m/4 + 3)
// u W L + n eta, inside the contract's gamma(n + 4) W L + n eta; a hull ring
// is the closed ring of n = h + 1 points. Ordinates that are integers of
// magnitude <= 2^20 with n <= 2^9, or such a ring scaled by a power of two in
// the normal range, give the exact area: X and Y below 2^21, products below
// 2^42, terms below 2^43 and partial sums below 2^52 are integers binary64
// holds.
//
// Large ordinates. A ring holding |x| or |y| >= 2^400 (kLargeHigh), or a
// non-finite ordinate, is measured once more by refined_terms with the same
// fan terms, from x and y scaled by powers of two so that each is below 2^461
// (no difference, product or sum of up to 2^52 products overflows). Each
// difference is an exact two-sum pair and each term's two products enter a
// double-double sum by error-free transformations, so the error comes only
// from lo's rounding (depth M: m + 3 for one thread, ceil(m / 32) + 13 for a
// warp), the cross terms and the dropped products of two low parts:
// refined_error reports 2 M u spread + (5 M + 5) u^2 magnitude + n 2^-600, with
// spread the two-sums' summed |lo| and magnitude the products' summed |p|.
// Partial sums stay within 1.25 W L and magnitude within m W L / 2, so for
// n <= 2^50 the reported error is at most 0.43 of B (one thread) or 0.005 of
// B (a warp), and below 2^-20 of B for n <= 2^30; the result carries a
// power-of-two exponent (RingArea). Any other ring measures under 2^857 with
// an error under 2^854.
// RowAreaFold adds a row's rings at the largest exponent among them, keeping
// its own rounding in a low part and an error bound once an exponent is
// positive. Its result is +inf only where that bound proves the exact area at
// least 2^1024 - 2^970, which rounds to infinity; a sum past binary64 without
// that proof returns the largest finite binary64, within 2^970 plus twice the
// bound of the exact area and so inside the contract's B. Under 3 points the
// area is +0; a NaN ordinate yields NaN, an infinite one NaN or +inf.

#include "double_double.cuh"

#include <cmath>
#include <cstdint>

namespace cugeo_geometry_cuda::geometry {

struct RingPoint {
    double x, y;
};

#ifdef __CUDACC__
// A ring's area as (value + low) 2^exponent. For a ring with an ordinate
// of magnitude >= 2^400, |value + low - exact 2^-exponent| <= error and
// max(|value|, error) is near 2^900 when exponent > 0; any other ring has
// low, error and exponent 0 (RowAreaFold::area's slack covers its error).
struct RingArea {
    double value, low, error;
    int exponent;
};

namespace ring_area_detail {

constexpr unsigned kFull = 0xffffffffu;
// The high word of 2^400: an ordinate whose |high word| is below it is
// below 2^400.
constexpr int kLargeHigh = (1023 + 400) << 20;

__device__ __forceinline__ int high(double v) { return __double2hiint(v) & 0x7fffffff; }

// The power of two that brings |v| <= largest below 2^461: a scaled term
// is then below 2^924 and a sum of up to 2^52 of them stays finite.
__device__ __forceinline__ int scale_exponent(double largest) {
    return largest >= 0x1p461 ? ilogb(largest) - 460 : 0;
}

// The area |hi + lo| 2^(e - 1) of the twice area hi + lo, within err 2^e
// (err > 0, |hi| and err below 2^1000), with the exponent lowered to 0 or
// until max(|hi|, err) nears 2^900, so that a row's fold of ring areas at
// its largest exponent loses at most 2^-1074 per value to underflow; a NaN
// gives NaN.
__device__ __forceinline__ RingArea normalized(double hi, double lo, double err, int e) {
    if (isnan(hi)) return {hi, 0.0, 0.0, 0};
    if (hi + lo < 0) hi = -hi, lo = -lo;
    const int exponent = max(0, e - 1 + ilogb(fmax(fabs(hi), err)) - 900);
    const int d = e - 1 - exponent;
    return {ldexp(hi, d), ldexp(lo, d), ldexp(err, d) + 0x1p-1072, exponent};
}

// The fan terms of the ring at(0 .. n - 1) (closed, or a hull without its
// closing point) for k = first, first + stride, ... while k + 1 < n, from x
// scaled by sx and y by sy (powers of two), added onto hi + lo. Each
// difference from the scaled first point is a two-sum pair (d, e) holding it
// exactly; the products of the leading parts enter hi by two-sums and their
// rounding errors (fma) and the cross terms d e' + e d' enter lo, as in Dot2
// (Ogita, Rump and Oishi, "Accurate sum and dot product", 2005); e e' is
// dropped. magnitude gathers the products' |p| + |q| and spread the two-sums'
// low parts' |lo|. Products are __dmul_rn so none fuses into a two-sum.
template <class At>
__device__ __forceinline__ void refined_terms(const At& at, uint64_t n, uint64_t first,
                                              uint64_t stride, double sx, double sy,
                                              double& hi, double& lo, double& magnitude,
                                              double& spread) {
    const RingPoint o = at(0);
    const double ox = __dmul_rn(o.x, sx), oy = __dmul_rn(o.y, sy);
    for (uint64_t k = first; k + 1 < n; k += stride) {
        const RingPoint a = at(k), b = at(k + 1);
        const planar::Dd ax = planar::two_sum(__dmul_rn(a.x, sx), -ox);
        const planar::Dd ay = planar::two_sum(__dmul_rn(a.y, sy), -oy);
        const planar::Dd bx = planar::two_sum(__dmul_rn(b.x, sx), -ox);
        const planar::Dd by = planar::two_sum(__dmul_rn(b.y, sy), -oy);
        const double p = __dmul_rn(ax.hi, by.hi), q = __dmul_rn(bx.hi, ay.hi);
        const planar::Dd up = planar::two_sum(hi, p);
        const planar::Dd down = planar::two_sum(up.hi, -q);
        hi = down.hi;
        lo += (up.lo + down.lo) +
              ((fma(ax.hi, by.hi, -p) - fma(bx.hi, ay.hi, -q)) +
               (fma(ax.hi, by.lo, ax.lo * by.hi) - fma(bx.hi, ay.lo, bx.lo * ay.hi)));
        magnitude += fabs(p) + fabs(q);
        spread += fabs(up.lo) + fabs(down.lo);
    }
}

// The bound on hi + lo's error against the scaled fan sum, `depth` the most
// additions in lo that one of its summands meets: lo's rounding, gamma(depth)
// times its summands (spread, and 3u magnitude for the products' errors and
// cross terms), plus 4u^2 magnitude for the dropped e e' and the cross terms'
// rounding, held by 2 depth u spread + (5 depth + 5) u^2 magnitude while
// depth u <= 2^-3 (with the rounding of spread, magnitude and this formula);
// plus n 2^-600 for underflow in the scaling and the products.
__device__ __forceinline__ double refined_error(double magnitude, double spread, uint64_t depth,
                                                uint64_t n) {
    const double d = double(depth);
    return fma(2.0 * d * 0x1p-53, spread,
               fma((5.0 * d + 5.0) * 0x1p-106, magnitude, double(n) * 0x1p-600));
}

__device__ __forceinline__ int point_high(RingPoint p) { return max(high(p.x), high(p.y)); }

// The doubled signed area (a - o) x (b - o) of triangle o a b: four rounded
// differences, a product rounded once and one fma.
__device__ __forceinline__ double fan_term(RingPoint o, RingPoint a, RingPoint b) {
    const double ax = a.x - o.x, ay = a.y - o.y, bx = b.x - o.x, by = b.y - o.y;
    return fma(ax, by, -__dmul_rn(bx, ay));
}

// The fan terms t[k] of at(0 .. count - 1) for k = first, first + stride, ...
// while k + 1 < count, added in that order onto +0, and in top the largest
// high word of the ordinates they read and of at(0)'s.
template <class At>
__device__ __forceinline__ double fan_sum(const At& at, uint64_t count, uint64_t first,
                                          uint64_t stride, int& top) {
    const RingPoint o = at(0);
    double sum = 0.0;
    top = point_high(o);
    for (uint64_t k = first; k + 1 < count; k += stride) {
        const RingPoint a = at(k), b = at(k + 1);
        sum += fan_term(o, a, b);
        top = max(top, max(point_high(a), point_high(b)));
    }
    return sum;
}

// S of the ring at(0 .. n - 1), n >= 3, on every lane, and whether any
// ordinate is >= 2^400 in magnitude or not finite. Lane l adds the terms
// k = 1 + l, 33 + l, ...; a butterfly joins the lanes, skipping the levels
// whose partners hold no term. All 32 lanes call this with the same ring.
template <class At>
__device__ double warp_fan_sum(const At& at, uint64_t n, unsigned lane, bool* large) {
    int top;
    double sum = fan_sum(at, n, 1 + lane, 32, top);
    const uint64_t terms = n - 2;
    for (unsigned offset = 16; offset; offset >>= 1)
        if (terms > offset) sum += __shfl_xor_sync(kFull, sum, offset);
    *large = __any_sync(kFull, top >= kLargeHigh);
    return __shfl_sync(kFull, sum, 0);
}

// The area of a ring with an ordinate of magnitude >= 2^400 or not finite,
// s its unscaled twice area: from ordinates scaled by powers of two below
// 2^461 (refined_terms) when the largest |x| and |y| are finite (a NaN
// still gives NaN), else |s| / 2 (an infinite ordinate). Inlined: an
// out-of-line call would take the accessor's captures by address and put
// them in local memory.
template <class At>
__device__ __forceinline__ RingArea warp_large_area(const At& at, uint64_t n, unsigned lane,
                                                    double s) {
    double mx = 0.0, my = 0.0;
    for (uint64_t k = lane; k < n; k += 32) {
        const RingPoint p = at(k);
        mx = fmax(mx, fabs(p.x));
        my = fmax(my, fabs(p.y));
    }
    for (unsigned offset = 16; offset; offset >>= 1) {
        mx = fmax(mx, __shfl_xor_sync(kFull, mx, offset));
        my = fmax(my, __shfl_xor_sync(kFull, my, offset));
    }
    if (!(isfinite(mx) && isfinite(my))) return {fabs(s) * 0.5, 0.0, 0.0, 0};
    const int ex = scale_exponent(mx), ey = scale_exponent(my);
    double hi = 0.0, lo = 0.0, magnitude = 0.0, spread = 0.0;
    refined_terms(at, n, 1 + lane, 32, ldexp(1.0, -ex), ldexp(1.0, -ey), hi, lo, magnitude,
                  spread);
    for (unsigned offset = 16; offset; offset >>= 1)
        if (n - 2 > offset) {
            const double h = __shfl_xor_sync(kFull, hi, offset);
            const double l = __shfl_xor_sync(kFull, lo, offset);
            magnitude += __shfl_xor_sync(kFull, magnitude, offset);
            spread += __shfl_xor_sync(kFull, spread, offset);
            const planar::Dd s = planar::two_sum(hi, h);
            hi = s.hi;
            lo += l + s.lo;
            spread += fabs(s.lo);
        }
    // A summand of lo meets 4 additions within its term and one per later term
    // of the lane's (n + 29) / 32, and 2 per butterfly level.
    return normalized(__shfl_sync(kFull, hi, 0), __shfl_sync(kFull, lo, 0),
                      refined_error(__shfl_sync(kFull, magnitude, 0),
                                    __shfl_sync(kFull, spread, 0), (n + 29) / 32 + 13, n),
                      ex + ey);
}

template <class At>
__device__ __forceinline__ RingArea thread_large_area(const At& at, uint64_t h, double s) {
    double mx = 0.0, my = 0.0;
    for (uint64_t k = 0; k < h; ++k) {
        const RingPoint p = at(k);
        mx = fmax(mx, fabs(p.x));
        my = fmax(my, fabs(p.y));
    }
    if (!(isfinite(mx) && isfinite(my))) return {fabs(s) * 0.5, 0.0, 0.0, 0};
    const int ex = scale_exponent(mx), ey = scale_exponent(my);
    double hi = 0.0, lo = 0.0, magnitude = 0.0, spread = 0.0;
    refined_terms(at, h, 1, 1, ldexp(1.0, -ex), ldexp(1.0, -ey), hi, lo, magnitude, spread);
    return normalized(hi, lo, refined_error(magnitude, spread, h + 1, h + 1), ex + ey);
}

}  // namespace ring_area_detail

// The area (RingArea) of the closed ring at(0 .. n - 1), at(i) a
// RingPoint; every lane returns it. All 32 lanes of a converged warp call
// this with the same ring. The bits are a function of the ring's points
// alone, whichever warp computes them.
template <class At>
__device__ RingArea warp_ring_area(const At& at, uint64_t n, unsigned lane) {
    if (n < 3) return {0.0, 0.0, 0.0, 0};
    bool large;
    const double s = ring_area_detail::warp_fan_sum(at, n, lane, &large);
    if (!large) return {fabs(s) * 0.5, 0.0, 0.0, 0};
    return ring_area_detail::warp_large_area(at, n, lane, s);
}

// A row's area from its rings' areas in storage order: per part the shell
// minus each hole in order, parts added in order, at the largest exponent
// of its rings. Every caller of the same rings folds the same bits. low
// carries the rings' low parts and the fold's rounding, and error bounds,
// in the fold's scale, the rings' errors and low's own rounding; both
// count only once a ring has exponent > 0.
struct RowAreaFold {
    double row = 0.0, part = 0.0, low = 0.0, error = 0.0;
    int exponent = 0;
    __device__ void shell(const RingArea& a) {
        const double v = take(a, 1.0);
        const planar::Dd s = planar::two_sum(row, part);
        row = s.hi;
        carry(s.lo);
        part = v;
    }
    __device__ void hole(const RingArea& a) {
        const double v = take(a, -1.0);
        const planar::Dd s = planar::two_sum(part, -v);
        part = s.hi;
        carry(s.lo);
    }
    // The row's area: row + part when no ring has exponent > 0. Else +inf
    // (or -inf for holes beyond their shells) only when the bound proves
    // |exact| at or beyond 2^1024 - 2^970, the largest finite binary64 when
    // the sum rounds beyond binary64 without that proof, else the sum
    // rounded. The slack 2^921 covers the rings of exponent 0 and error 0:
    // below 2^64 of them, each within 2^854.
    __device__ double area() const {
        auto [h, l] = planar::two_sum(row, part);
        if (exponent == 0 || !isfinite(h)) return h;
        l += low;
        const double bound = fma(fabs(l), 0x1p-53, error) + ldexp(0x1p921, -exponent);
        const planar::Dd sum = planar::two_sum(h, l);
        h = sum.hi;
        l = sum.lo;
        const double r = ldexp(h, exponent);
        if (isfinite(r)) return r;
        // |h| >= p, so gap is within 4u |gap| of |h| - p +- l: |h| - p is
        // exact up to 2p and beyond it at least |h| / 2 >> |l|.
        const double p = ldexp(1.0, 1024 - exponent);
        const double gap = (fabs(h) - p) + (h < 0 ? -l : l);
        const bool beyond = gap - fabs(gap) * 0x1p-51 - bound >= -ldexp(1.0, 970 - exponent);
        return copysign(beyond ? INFINITY : 0x1.fffffffffffffp1023, h);
    }

private:
    __device__ void carry(double q) {
        low += q;
        error = fma(fabs(low), 0x1p-53, error);
    }
    // a's value at the fold's exponent, raising that to a's first, and its
    // low part times sign into low. Each scaling down loses at most 2^-1075
    // per value to underflow.
    __device__ double take(const RingArea& a, double sign) {
        if (a.exponent > exponent) {
            const int d = exponent - a.exponent;
            row = ldexp(row, d);
            part = ldexp(part, d);
            low = ldexp(low, d);
            error = ldexp(error, d) + 0x1p-1072;
            exponent = a.exponent;
        }
        if (a.exponent == exponent) {
            error += a.error;
            carry(sign * a.low);
            return a.value;
        }
        const int d = a.exponent - exponent;
        error += ldexp(a.error, d) + 0x1p-1072;
        carry(sign * ldexp(a.low, d));
        return ldexp(a.value, d);
    }
};

// The area of the ring at(0 .. h - 1) stored without its closing point,
// h >= 3 (a convex hull), by one thread; +0 below 3 points.
template <class At>
__device__ double thread_ring_area(const At& at, uint64_t h) {
    if (h < 3) return 0.0;
    int top;
    const double s = ring_area_detail::fan_sum(at, h, 1, 1, top);
    if (top < ring_area_detail::kLargeHigh) return fabs(s) * 0.5;
    RowAreaFold fold;
    fold.shell(ring_area_detail::thread_large_area(at, h, s));
    return fold.area();
}
#endif

}  // namespace cugeo_geometry_cuda::geometry
