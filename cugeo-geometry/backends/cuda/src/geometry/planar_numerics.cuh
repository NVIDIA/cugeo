// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the planar binary64 primitives of the noding, ring, clipping and
// buffer kernels: single unfused operations, point equality and distance,
// the paired union's noding precision, the non-finite rule of orientation,
// segment intersection with its crossing point, line intersection, ring
// orientation and its peak order, order along a segment and ray crossings.
// Every function is pure and total: the same inputs give the same bits on
// every call and launch; none raises an error (callers refuse non-finite
// rows). Coordinates are planar, in the caller's units.
// Does not own: region predicates or the exact orientation sign
// (region_region.cuh), the error-free transformations and double-double
// arithmetic (double_double.cuh), or the snap-rounding grid
// (grid_predicates.cuh).

#include "double_double.cuh"
#include "region_region.cuh"
#include "unbounded_orientation.cuh"

#include <climits>
#include <cmath>
#include <cstdint>

namespace cugeo_geometry_cuda::geometry::planar {

// One IEEE binary64 operation, rounded to nearest even, never fused with a
// neighbor (host and device give the same bits).
__host__ __device__ __forceinline__ double add(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
__host__ __device__ __forceinline__ double sub(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
__host__ __device__ __forceinline__ double mul(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
__host__ __device__ __forceinline__ double div(double a, double b) {
#ifdef __CUDA_ARCH__
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
__device__ __forceinline__ double root(double a) { return __dsqrt_rn(a); }

// The paired union's precision for a row whose largest |ordinate| is m:
// tolerance[0] = m / 1e12 and tolerance[k] = tolerance[k - 1] * 10, each
// rounded once; decimal_scale = 10^(14 - d) (pow, then an exact integer
// where it lies within 1e-5 of one), d the integer part of
// fl(fl(ln m / ln 10) + 1), +0 for m = 0. NaN everywhere for m NaN,
// infinite or negative.
struct NodingPrecision {
    double tolerance[5];
    double decimal_scale;
};

__host__ __device__ inline NodingPrecision noding_precision(double m) {
    NodingPrecision out;
    if (!(m >= 0.0) || isinf(m)) {
        for (double& tolerance : out.tolerance) tolerance = NAN;
        out.decimal_scale = NAN;
        return out;
    }
    out.tolerance[0] = div(m, 1e12);
    for (int k = 1; k < 5; ++k) out.tolerance[k] = mul(out.tolerance[k - 1], 10.0);
    out.decimal_scale = 0.0;
    if (m > 0.0) {
        // 0x1.26bb1bbb55516p+1 is ln 10 rounded to binary64.
        const int digits = int(add(div(log(m), 0x1.26bb1bbb55516p+1), 1.0));
        double scale = pow(10.0, double(14 - digits));
        if (scale >= 1.0 && fabs(sub(scale, rint(scale))) < 1e-5) scale = rint(scale);
        out.decimal_scale = scale;
    }
    return out;
}

// Two binary64 ordinates, x then y (16 bytes): callers alias interleaved XY
// arrays as Point arrays.
struct Point {
    double x, y;
};

// IEEE equality of both ordinates: +0 equals -0, NaN equals nothing.
__device__ __forceinline__ bool same(Point a, Point b) { return a.x == b.x && a.y == b.y; }

// sqrt((a.x - b.x)^2 + (a.y - b.y)^2), each operation rounded once in that
// grouping.
__device__ __forceinline__ double distance(Point a, Point b) {
    const double dx = sub(a.x, b.x), dy = sub(a.y, b.y);
    return root(add(mul(dx, dx), mul(dy, dy)));
}

namespace detail {

__device__ __forceinline__ bool finite(double value) {
    return ((uint64_t(__double_as_longlong(value)) >> 52) & 0x7ffu) != 0x7ffu;
}

}  // namespace detail

// Exact sign of (p2 - p1) x (q - p1): +1 when q is left of p1 -> p2
// (counterclockwise), -1 right, 0 collinear, for every finite input
// (region_region::orient_finite); 0 when any input is NaN or infinite. A
// strict weak order's comparator may rely on it: swapping p1 and p2 negates
// it, rotating (p1, p2, q) keeps it.
__device__ __forceinline__ int orientation_index(double p1x, double p1y, double p2x, double p2y,
                                                 double qx, double qy) {
    if (!(detail::finite(p1x) && detail::finite(p1y) && detail::finite(p2x) &&
          detail::finite(p2y) && detail::finite(qx) && detail::finite(qy)))
        return 0;
    return region_region::orient_finite(p1x, p1y, p2x, p2y, qx, qy);
}

__device__ __forceinline__ int orientation_index(Point p1, Point p2, Point q) {
    return orientation_index(p1.x, p1.y, p2.x, p2.y, q.x, q.y);
}

// Euclidean distance from p to the closed segment [a, b]: distance() to a
// or b where p projects onto the line at or beyond that end (or a and b are
// the same point), else the perpendicular distance, with an absolute error
// below 8 eps |p - a| (eps = 2^-52) while no product overflows or
// underflows. NaN when any input is NaN.
__device__ __forceinline__ double point_to_segment(Point p, Point a, Point b) {
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double px = p.x - a.x, py = p.y - a.y;
    const double along = px * dx + py * dy, length2 = dx * dx + dy * dy;
    if (along <= 0.0) return distance(p, a);
    if (along >= length2) return distance(p, b);
    return fabs(px * dy - py * dx) / sqrt(length2);
}

// q in the closed box of p1 and p2 (IEEE minNum/maxNum per axis: a NaN
// endpoint ordinate is ignored; NaN in q, or in both endpoints on an axis,
// gives false).
__device__ __forceinline__ bool in_box(Point p1, Point p2, Point q) {
    return fmin(p1.x, p2.x) <= q.x && q.x <= fmax(p1.x, p2.x) && fmin(p1.y, p2.y) <= q.y &&
           q.y <= fmax(p1.y, p2.y);
}

// How a proper crossing's point is computed. kDoubleDouble: the parametric
// point evaluated in double-double from exact differences and rounded once,
// clamped into both closed boxes, within 1 ulp plus 2^-98 S / sin(angle) of
// the exact point (S the largest |ordinate| of the four endpoints): faithful
// unless the angle is small or an ordinate is much smaller than S, where
// the absolute term dominates (an exact 0 can come out as 2^-108 at S = 2).
// Where that term could exceed 4 eps S (the sine may be below 2^-48), an
// endpoint difference overflows, or one segment is so much shorter than the
// other that its products underflow, the crossing is the kExtended point
// instead (Intersection::extended). So every crossing is within 1 ulp plus
// 4 eps S of the exact point. kExtended: each ordinate from exact integer
// sums with a faithful division, within 1 ulp of the exact point for every
// finite input.
enum class Crossing : uint8_t { kDoubleDouble = 0, kExtended = 1 };

// count 0: no common point; 1: point[0]; 2: a collinear overlap from
// point[0] to point[1]. proper: one point, interior to both segments.
// extended: a proper crossing's point is the kExtended one (Crossing).
// Entries at count and above are unspecified. at(k) reads point[k] without
// indexing, so a record read in a loop stays in registers.
struct Intersection {
    int count = 0;
    bool proper = false;
    bool extended = false;
    Point point[2];
    __device__ __forceinline__ Point at(int k) const { return k == 0 ? point[0] : point[1]; }
};

namespace detail {

// Lexicographic (x, then y) order of points that are not the same.
__device__ __forceinline__ bool before(Point a, Point b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

// 2^-e for e the exponent of the largest of |a|, |b|, |c|, |d| (clamped to
// the normal range): differences multiplied by it lie below 2 in magnitude,
// so products of them neither overflow nor underflow, and a ratio of such
// products is unchanged.
__device__ __forceinline__ double unit_scale(double a, double b, double c, double d) {
    const double big = fmax(fmax(fabs(a), fabs(b)), fmax(fabs(c), fabs(d)));
    const long long biased = (__double_as_longlong(big) >> 52) & 0x7ff;
    const long long clamped = biased < 1 ? 1 : biased > 2045 ? 2045 : biased;
    return __longlong_as_double((2046 - clamped) << 52);
}

// p1 + t (p2 - p1) at the parameter t where the line through q1, q2 meets
// the line through p1, p2; non-finite for parallel lines. t is formed from
// differences scaled by unit_scale, so it does not overflow or underflow
// at either end of the binary64 range.
__device__ __forceinline__ Point line_point(Point p1, Point p2, Point q1, Point q2) {
    const double dx = p2.x - p1.x, dy = p2.y - p1.y;
    const double ex = q2.x - q1.x, ey = q2.y - q1.y;
    const double s = unit_scale(dx, dy, ex, ey);
    const double sdx = dx * s, sdy = dy * s, sex = ex * s, sey = ey * s;
    const double swx = (q1.x - p1.x) * s, swy = (q1.y - p1.y) * s;
    const double t = fma(swx, sey, -swy * sex) / fma(sdx, sey, -sdy * sex);
    return {fma(t, dx, p1.x), fma(t, dy, p1.y)};
}

__device__ __forceinline__ Dd scaled(Dd a, double s) { return {a.hi * s, a.lo * s}; }

// line_point in double-double: the differences are exact (two_sum), the
// cross products, t and p1 + t (p2 - p1) carry about 104 bits, and the
// result is that sum rounded once, within 1 ulp plus 2^-98 S / sin(angle) of
// the exact point. Non-finite where that does not hold or could exceed
// 4 eps S: a difference is not finite (overflow, whose two_sum low part is
// NaN and carries through every product to the point); the scaled directions'
// L1 norms multiply to less than 2^-950, so products of their ordinates
// lose bits below the subnormal range by more than the bound allows; or
// |d x e| < 2^-48 |d|_1 |e|_1, which holds for every sine below 2^-48.
__device__ __forceinline__ Point line_point_double_double(Point p1, Point p2, Point q1, Point q2) {
    const Dd dx = two_sum(p2.x, -p1.x), dy = two_sum(p2.y, -p1.y);
    const Dd ex = two_sum(q2.x, -q1.x), ey = two_sum(q2.y, -q1.y);
    const Dd wx = two_sum(q1.x, -p1.x), wy = two_sum(q1.y, -p1.y);
    const double s = unit_scale(dx.hi, dy.hi, ex.hi, ey.hi);
    const Dd sdx = scaled(dx, s), sdy = scaled(dy, s), sex = scaled(ex, s), sey = scaled(ey, s);
    const Dd swx = scaled(wx, s), swy = scaled(wy, s);
    const Dd den = dd_sub(dd_mul(sdx, sey), dd_mul(sdy, sex));
    const double norms = (fabs(sdx.hi) + fabs(sdy.hi)) * (fabs(sex.hi) + fabs(sey.hi));
    if (!(norms >= 0x1p-950 && fabs(den.hi) >= 0x1p-48 * norms)) return {NAN, NAN};
    const Dd t = dd_div(dd_sub(dd_mul(swx, sey), dd_mul(swy, sex)), den);
    return {dd_add({p1.x, 0.0}, dd_mul(t, dx)).hi, dd_add({p1.y, 0.0}, dd_mul(t, dy)).hi};
}

// A 256-bit two's complement integer, least significant limb first. Every
// loop below has a constant trip count, so the limbs stay in registers.
struct Limbs {
    uint64_t w[4];
};

__device__ __forceinline__ bool is_zero(const Limbs& a) { return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0; }

__device__ __forceinline__ void negate(Limbs& a) {
    uint64_t carry = 1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a.w[i] = ~a.w[i] + carry;
        carry = carry && a.w[i] == 0;
    }
}

__device__ __forceinline__ void add_to(Limbs& a, const Limbs& b) {
    uint64_t carry = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint64_t partial = a.w[i] + carry;
        const uint64_t out = partial + b.w[i];
        carry = uint64_t(partial < carry) + uint64_t(out < partial);
        a.w[i] = out;
    }
}

// a * 2^n for 0 <= n < 256 (bits shifted past the top are lost).
__device__ __forceinline__ void shift_left(Limbs& a, int n) {
    for (; n >= 64; n -= 64) {
        a.w[3] = a.w[2];
        a.w[2] = a.w[1];
        a.w[1] = a.w[0];
        a.w[0] = 0;
    }
    if (n == 0) return;
    a.w[3] = (a.w[3] << n) | (a.w[2] >> (64 - n));
    a.w[2] = (a.w[2] << n) | (a.w[1] >> (64 - n));
    a.w[1] = (a.w[1] << n) | (a.w[0] >> (64 - n));
    a.w[0] <<= n;
}

// floor(a / 2^n) of a nonnegative a, 0 <= n < 256.
__device__ __forceinline__ void shift_right(Limbs& a, int n) {
    for (; n >= 64; n -= 64) {
        a.w[0] = a.w[1];
        a.w[1] = a.w[2];
        a.w[2] = a.w[3];
        a.w[3] = 0;
    }
    if (n == 0) return;
    a.w[0] = (a.w[0] >> n) | (a.w[1] << (64 - n));
    a.w[1] = (a.w[1] >> n) | (a.w[2] << (64 - n));
    a.w[2] = (a.w[2] >> n) | (a.w[3] << (64 - n));
    a.w[3] >>= n;
}

// Bit length of a nonnegative a.
__device__ __forceinline__ int bit_length(const Limbs& a) {
    if (a.w[3]) return 256 - __clzll((long long)a.w[3]);
    if (a.w[2]) return 192 - __clzll((long long)a.w[2]);
    if (a.w[1]) return 128 - __clzll((long long)a.w[1]);
    return a.w[0] ? 64 - __clzll((long long)a.w[0]) : 0;
}

// (hi + lo) * 2^exponent, hi + lo an integer with 2^105 <= |hi + lo| < 2^106
// and hi its top 53 bits, or hi = lo = 0.
struct Wide {
    double hi, lo;
    int exponent;
};

// The sum of eight signed products of three factors each, term k being
// f[a] * f[b] * f[c] for a, b, c the k-th 4-bit fields of `first`,
// `second` and `third`, f = (p1.x, p1.y, p2.x, p2.y, q1.x, q1.y, q2.x,
// q2.y, 1), negated for k in {1, 2, 4, 7}; within a
// relative 2^-66 of the exact sum, exact when it is 0. The products of the
// inputs' integer significands (below 2^159) are added from the largest
// exponent down into a 256-bit integer, as orient_unbounded adds its terms,
// until the running sum outweighs the rest by 2^66. Inputs finite.
static __device__ __noinline__ Wide exact_sum(Point p1, Point p2, Point q1, Point q2,
                                              unsigned first, unsigned second, unsigned third) {
    constexpr unsigned kNegative = 0x96;
    using unbounded_detail::decompose;
    const auto factor = [&](unsigned fields, int k) {
        const unsigned i = (fields >> 4 * k) & 15;
        return i == 0   ? p1.x
               : i == 1 ? p1.y
               : i == 2 ? p2.x
               : i == 3 ? p2.y
               : i == 4 ? q1.x
               : i == 5 ? q1.y
               : i == 6 ? q2.x
               : i == 7 ? q2.y
                        : 1.0;
    };
    unsigned remaining = 0;
    for (int k = 0; k < 8; ++k)
        if (factor(first, k) != 0.0 && factor(second, k) != 0.0 && factor(third, k) != 0.0)
            remaining |= 1u << k;
    Limbs sum = {{0, 0, 0, 0}};
    int base = 0;
    while (remaining != 0) {
        int next = 0;
        int exponent = INT_MIN;
        for (int k = 0; k < 8; ++k) {
            if (!((remaining >> k) & 1u)) continue;
            const int e = decompose(factor(first, k)).exponent + decompose(factor(second, k)).exponent +
                          decompose(factor(third, k)).exponent;
            if (e > exponent) {
                next = k;
                exponent = e;
            }
        }
        remaining &= ~(1u << next);
        const auto a = decompose(factor(first, next)), b = decompose(factor(second, next)),
                   c = decompose(factor(third, next));
        const unsigned __int128 ab =
            (unsigned __int128)uint64_t(a.significand < 0 ? -a.significand : a.significand) *
            uint64_t(b.significand < 0 ? -b.significand : b.significand);
        const uint64_t mc = uint64_t(c.significand < 0 ? -c.significand : c.significand);
        const unsigned __int128 low = (unsigned __int128)uint64_t(ab) * mc;
        const unsigned __int128 high = (unsigned __int128)uint64_t(ab >> 64) * mc;
        const unsigned __int128 middle = (low >> 64) + uint64_t(high);
        Limbs term = {{uint64_t(low), uint64_t(middle), uint64_t(high >> 64) + uint64_t(middle >> 64), 0}};
        if ((a.significand < 0) ^ (b.significand < 0) ^ (c.significand < 0) ^ bool((kNegative >> next) & 1u))
            negate(term);
        if (is_zero(sum)) {
            sum = term;
            base = exponent;
            continue;
        }
        const int gap = base - exponent;
        Limbs magnitude = sum;
        if (int64_t(sum.w[3]) < 0) negate(magnitude);
        // Fewer than eight terms remain, each below 2^(159 + exponent): the
        // sum, at least 2^(bit_length - 1 + gap + exponent), outweighs them
        // by 2^66 once bit_length - 1 + gap >= 228; until then the shifted
        // sum stays below 2^229.
        if (bit_length(magnitude) - 1 + gap >= 228) break;
        shift_left(sum, gap);
        add_to(sum, term);
        base = exponent;
    }
    Wide out = {0.0, 0.0, 0};
    if (is_zero(sum)) return out;
    const bool negative = int64_t(sum.w[3]) < 0;
    if (negative) negate(sum);
    const int shift = bit_length(sum) - 106;
    if (shift > 0)
        shift_right(sum, shift);
    else
        shift_left(sum, -shift);
    const uint64_t top = (sum.w[1] << 11) | (sum.w[0] >> 53);
    const uint64_t rest = sum.w[0] & ((uint64_t(1) << 53) - 1);
    out.hi = __ull2double_rn(top) * 0x1p53;
    out.lo = __ull2double_rn(rest);
    if (negative) {
        out.hi = -out.hi;
        out.lo = -out.lo;
    }
    out.exponent = base + shift;
    return out;
}

// numerator / denominator rounded to binary64, within 1 ulp; 0 for a zero
// numerator.
__device__ __forceinline__ double quotient(const Wide& numerator, const Wide& denominator) {
    if (numerator.hi == 0.0) return 0.0;
    const Dd q = dd_div(quick_two_sum(numerator.hi, numerator.lo),
                        quick_two_sum(denominator.hi, denominator.lo));
    return scalbn(q.hi, numerator.exponent - denominator.exponent);
}

// The crossing of the lines through p1, p2 and q1, q2 (not parallel, finite
// inputs): x = (dx Cq - ex Cp) / D and y = (dy Cq - ey Cp) / D, with d, e the
// directions, Cp = p1 x p2, Cq = q1 x q2 and D = d x e, each expanded into
// eight products of input ordinates and summed exactly (exact_sum), then
// divided once.
static __device__ __noinline__ Point line_point_extended(Point p1, Point p2, Point q1, Point q2) {
    // Factor indices of terms 0..7 (signs + - - + - + + -): 0 p1.x, 1 p1.y,
    // 2 p2.x, 3 p2.y, 4 q1.x, 5 q1.y, 6 q2.x, 7 q2.y, 8 the factor 1.
    constexpr auto fields = [](unsigned t0, unsigned t1, unsigned t2, unsigned t3, unsigned t4,
                               unsigned t5, unsigned t6, unsigned t7) {
        return t0 | t1 << 4 | t2 << 8 | t3 << 12 | t4 << 16 | t5 << 20 | t6 << 24 | t7 << 28;
    };
    // D = p2.x q2.y - p2.x q1.y - p1.x q2.y + p1.x q1.y - p2.y q2.x + p2.y q1.x
    //     + p1.y q2.x - p1.y q1.x.
    const Wide d = exact_sum(p1, p2, q1, q2, fields(2, 2, 0, 0, 3, 3, 1, 1),
                             fields(7, 5, 7, 5, 6, 4, 6, 4), fields(8, 8, 8, 8, 8, 8, 8, 8));
    // dx Cq - ex Cp = p2.x q1.x q2.y - p2.x q1.y q2.x - p1.x q1.x q2.y
    //     + p1.x q1.y q2.x - q2.x p1.x p2.y + q2.x p1.y p2.x + q1.x p1.x p2.y
    //     - q1.x p1.y p2.x, and dy Cq - ey Cp with y for x in the first factor.
    constexpr unsigned second = fields(4, 5, 4, 5, 0, 1, 0, 1);
    constexpr unsigned third = fields(7, 6, 7, 6, 3, 2, 3, 2);
    const Wide x = exact_sum(p1, p2, q1, q2, fields(2, 2, 0, 0, 6, 6, 4, 4), second, third);
    const Wide y = exact_sum(p1, p2, q1, q2, fields(3, 3, 1, 1, 7, 7, 5, 5), second, third);
    return {quotient(x, d), quotient(y, d)};
}

// The point of a proper crossing. The segments are put in one canonical
// order first (each from its lexicographically lower endpoint, the segment
// with the lower first endpoint first), so exchanging the segments or
// reversing either gives the same bits. The extended point is the exact
// one rounded faithfully, so it lies in the overlap of the closed boxes,
// whose bounds are binary64 values. The double-double point is clamped to
// that overlap, which moves no ordinate away from the exact point; it is
// non-finite where line_point_double_double cannot meet its bound. One
// instance per mode, so a kernel that computes only double-double
// crossings does not carry the extended computation's registers.
template <Crossing mode>
static __device__ __noinline__ Point crossing_point(Point p1, Point p2, Point q1, Point q2) {
    if (before(p2, p1)) {
        const Point t = p1;
        p1 = p2;
        p2 = t;
    }
    if (before(q2, q1)) {
        const Point t = q1;
        q1 = q2;
        q2 = t;
    }
    if (before(q1, p1)) {
        const Point t1 = p1, t2 = p2;
        p1 = q1;
        p2 = q2;
        q1 = t1;
        q2 = t2;
    }
    if (mode == Crossing::kExtended) return line_point_extended(p1, p2, q1, q2);
    const Point x = line_point_double_double(p1, p2, q1, q2);
    if (!(isfinite(x.x) && isfinite(x.y))) return x;
    const double y_low = fmax(fmin(p1.y, p2.y), fmin(q1.y, q2.y));
    const double y_high = fmin(fmax(p1.y, p2.y), fmax(q1.y, q2.y));
    return {fmin(fmax(x.x, fmax(p1.x, q1.x)), fmin(p2.x, q2.x)), fmin(fmax(x.y, y_low), y_high)};
}

// Overlap of two collinear segments: both q ends on p, else both p ends on
// q, else one end of each (one point when they are the same), else none.
__device__ __forceinline__ Intersection collinear(Point p1, Point p2, Point q1, Point q2) {
    const bool q1_on = in_box(p1, p2, q1), q2_on = in_box(p1, p2, q2);
    const bool p1_on = in_box(q1, q2, p1), p2_on = in_box(q1, q2, p2);
    Intersection out;
    if (q1_on && q2_on) {
        out.count = 2;
        out.point[0] = q1;
        out.point[1] = q2;
    } else if (p1_on && p2_on) {
        out.count = 2;
        out.point[0] = p1;
        out.point[1] = p2;
    } else if ((q1_on || q2_on) && (p1_on || p2_on)) {
        out.point[0] = q1_on ? q1 : q2;
        out.point[1] = p1_on ? p1 : p2;
        out.count = same(out.point[0], out.point[1]) ? 1 : 2;
    }
    return out;
}

}  // namespace detail

// The common points of the closed segments [p1, p2] and [q1, q2], decided
// by exact orientations and closed boxes: none when the boxes are apart or
// one segment lies strictly on one side of the other's line; the collinear
// overlap when all four endpoint orientations are 0 (zero-length segments
// included: a point inside the other segment gives two equal points, q's
// first); else one point: the first of p1, p2, q1, q2 lying on the other
// segment, or for a proper crossing the computed point (Crossing), in both
// closed boxes and the same bits whatever the segments' order or direction.
// kPoint false leaves a proper crossing's point and `extended` unspecified,
// for passes that read only count and proper.
template <bool kPoint = true>
__device__ __forceinline__ Intersection intersect(Point p1, Point p2, Point q1, Point q2,
                                                  Crossing crossing = Crossing::kDoubleDouble) {
    Intersection out;
    if (fmax(p1.x, p2.x) < fmin(q1.x, q2.x) || fmax(q1.x, q2.x) < fmin(p1.x, p2.x) ||
        fmax(p1.y, p2.y) < fmin(q1.y, q2.y) || fmax(q1.y, q2.y) < fmin(p1.y, p2.y))
        return out;
    const int o1 = orientation_index(p1, p2, q1), o2 = orientation_index(p1, p2, q2);
    if (o1 * o2 > 0) return out;
    const int o3 = orientation_index(q1, q2, p1), o4 = orientation_index(q1, q2, p2);
    if (o3 * o4 > 0) return out;
    if ((o1 | o2 | o3 | o4) == 0) return detail::collinear(p1, p2, q1, q2);
    out.count = 1;
    if (o1 == 0 || o2 == 0 || o3 == 0 || o4 == 0) {
        out.point[0] = o3 == 0 ? p1 : o4 == 0 ? p2 : o1 == 0 ? q1 : q2;
        return out;
    }
    out.proper = true;
    if (!kPoint) return out;
    if (crossing == Crossing::kDoubleDouble) {
        const Point x = detail::crossing_point<Crossing::kDoubleDouble>(p1, p2, q1, q2);
        out.point[0] = x;
        if (isfinite(x.x) && isfinite(x.y)) return out;
    }
    out.extended = true;
    out.point[0] = detail::crossing_point<Crossing::kExtended>(p1, p2, q1, q2);
    return out;
}

// The point where the infinite lines through p1, p2 and q1, q2 meet, in
// binary64 (not clamped to the segments): within 32 eps S / sin(angle) of
// the exact point when it lies on both segments (S the largest |ordinate|);
// false, out untouched, when it is not finite (parallel lines).
__device__ __forceinline__ bool line_intersection(Point p1, Point p2, Point q1, Point q2,
                                                  Point& out) {
    const Point x = detail::line_point(p1, p2, q1, q2);
    if (!(isfinite(x.x) && isfinite(x.y))) return false;
    out = x;
    return true;
}

// Ring orientation. A ring is ring[0 .. n - 1] read as a cycle, ring[n - 1]
// followed by ring[0], so a closing point equal to ring[0] is one more
// repeated point. Its peak is its greatest point in the order of
// peak_outranks; on a simple ring the peak is a strict vertex of the convex
// hull, so the turn there has the sign of the ring's area.

// Whether point b at stored index j outranks point a at stored index i as a
// ring's peak: a NaN y ranks below every point, then greater y wins, then
// greater x (a NaN x below every number; -0 and +0 equal), then the greater
// index. A total order on a ring's indices whose y is not NaN, so a fold of
// the candidates in any order and grouping picks the same peak.
__device__ __forceinline__ bool peak_outranks(Point b, uint64_t j, Point a, uint64_t i) {
    if (isnan(b.y) || isnan(a.y)) return isnan(a.y) && !isnan(b.y);
    if (b.y != a.y) return b.y > a.y;
    if (isnan(b.x) != isnan(a.x)) return isnan(a.x);
    if (!isnan(b.x) && b.x != a.x) return b.x > a.x;
    return j > i;
}

// Whether the ring (n >= 1 points) turns left at position h: the exact
// orientation of the nearest points before and after h, around the cycle,
// that differ from ring[h] (same) is positive; false when every point
// equals ring[h].
// With h the ring's peak this is its orientation: counterclockwise iff a
// simple ring's signed area is positive; false for a flat or collinear ring
// and for a ring whose peak is the tip of a spike. O(n) worst case, O(1)
// plus the repeats of ring[h] otherwise. `In` has
// `Point operator[](uint64_t) const`.
template <class In>
__device__ bool counterclockwise_at(const In& ring, uint64_t n, uint64_t h) {
    const Point peak = ring[h];
    uint64_t before = h;
    Point prev;
    do {
        before = before == 0 ? n - 1 : before - 1;
        prev = ring[before];
    } while (before != h && same(prev, peak));
    if (before == h) return false;
    uint64_t after = h;
    Point next;
    do {
        after = after + 1 == n ? 0 : after + 1;
        next = ring[after];
    } while (same(next, peak));
    return orientation_index(prev, peak, next) > 0;
}

// Whether the ring (n >= 1 points) is counterclockwise: counterclockwise_at
// its peak, false when every y is NaN. O(n).
template <class In>
__device__ bool counterclockwise(const In& ring, uint64_t n) {
    uint64_t peak = 0;
    for (uint64_t i = 1; i < n; ++i)
        if (peak_outranks(ring[i], i, ring[peak], peak)) peak = i;
    return !isnan(ring[peak].y) && counterclockwise_at(ring, n, peak);
}

// The octant of a direction as a code: bit 0 set when x decreases (dx < 0),
// bit 1 when y decreases (dy < 0), bit 2 when |dy| > |dx|.
__device__ __forceinline__ int octant(double dx, double dy) {
    return int(dx < 0.0) | int(dy < 0.0) << 1 | int(fabs(dy) > fabs(dx)) << 2;
}

// Order of a and b along a segment whose direction has octant code `oct`:
// by the dominant axis, then the other, each in the direction of travel;
// 0 for the same point or unordered (NaN) keys. A strict weak order on the
// finite points of one segment.
__device__ __forceinline__ int along_compare(int oct, Point a, Point b) {
    const bool y_major = oct & 4;
    const double a1 = y_major ? a.y : a.x, b1 = y_major ? b.y : b.x;
    const double a2 = y_major ? a.x : a.y, b2 = y_major ? b.x : b.y;
    const bool down1 = oct & (y_major ? 2 : 1), down2 = oct & (y_major ? 1 : 2);
    const int first = int(a1 > b1) - int(a1 < b1);
    if (first != 0) return down1 ? -first : first;
    const int second = int(a2 > b2) - int(a2 < b2);
    return down2 ? -second : second;
}

// Location of p against a ring by the crossing number, its segments folded
// by add() in any order and partition (on: OR, crossings: sum): boundary if
// `on`, else interior iff `crossings` is odd. p is on segment (a, b) when
// their exact orientation is 0 and p lies in the segment's closed box.
// Otherwise the segment counts when it straddles p's horizontal line
// half-open (lower end at or below p.y, upper end above) and meets it
// strictly right of p, which is p strictly left of it directed upward.
// A NaN or infinite operand has orientation 0 and a NaN y straddles
// nothing; p with a NaN x is on every segment straddling its line, so
// p = (x, NaN) is exterior and p = (NaN, y) is boundary iff some segment
// straddles y.
struct RayCrossings {
    bool on = false;
    unsigned crossings = 0;

    __device__ void add(Point a, Point b, Point p) {
        const bool rising = a.y < b.y;
        const Point low = rising ? a : b, high = rising ? b : a;
        const bool straddles = low.y <= p.y && p.y < high.y;
        const bool boxed = in_box(a, b, p);
        if (!straddles && !boxed) return;
        const int turn = orientation_index(low, high, p);
        on |= turn == 0 && (boxed || (straddles && isnan(p.x)));
        crossings += straddles && turn > 0;
    }
};

}  // namespace cugeo_geometry_cuda::geometry::planar
