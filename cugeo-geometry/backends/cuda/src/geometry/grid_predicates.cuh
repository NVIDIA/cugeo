// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: exact integer arithmetic on a snap-rounding grid: a row's frame (the
// power of two whose integer multiples its coordinates are rounded to, and
// the power-of-two pixel size of its grid), the half-open pixel of a point,
// the exact test of a closed segment against a half-open pixel, and the
// pixel holding the crossing point of two segments that cross properly. A
// frame's coordinates are integers of at most 54 bits, so orientations are
// exact in 128-bit integers and a crossing's coordinate in a 192-bit
// numerator; binary grid predicates do not round.
// Decimal pixel queries take the original segment in scaled binary64
// coordinates; rounding its endpoints before the query changes incidence.
// Does not own: the snap-rounding passes that use them
// (region_union_snap*.cu) or the planar binary64 primitives
// (planar_numerics.cuh).

#include <cmath>
#include <cstdint>
#include <cstring>

#include "planar_numerics.cuh"

namespace cugeo_geometry_cuda::geometry::grid {

using i128 = __int128;
using u128 = unsigned __int128;

// Pixels are 2^kPixelShift units wide, so a row's grid has about
// 53 - kPixelShift = 46 bits per axis: the binary counterpart of the
// reference overlay's safe decimal scale (14 decimal digits of the largest
// ordinate).
constexpr int kPixelShift = 7;
constexpr int64_t kPixel = int64_t(1) << kPixelShift;
constexpr int64_t kHalfPixel = kPixel / 2;
// A frame whose coordinates cannot be rounded (a non-finite ordinate, or
// one whose grid would reach 2^1024).
constexpr int kNoFrame = INT32_MIN;

// The unit of a row whose largest |ordinate| has the bits `max_bits` (of a
// nonnegative binary64; NaN and infinity sort above every finite value):
// 2^unit with |ordinate| / 2^unit < 2^53, at least the least subnormal.
__host__ __device__ inline int frame_unit(uint64_t max_bits) {
    if (max_bits >= 0x7ff0000000000000ull) return kNoFrame;
#ifdef __CUDA_ARCH__
    const double largest = __longlong_as_double(static_cast<long long>(max_bits));
#else
    double largest;
    std::memcpy(&largest, &max_bits, sizeof(largest));
#endif
    int exponent = 0;
    (void)std::frexp(largest, &exponent);  // largest < 2^exponent
    if (exponent >= 1024) return kNoFrame;
    const int unit = exponent - 53;
    return unit < -1074 ? -1074 : unit;
}

// A coordinate in units (exact scaling, rounded half to even), and back.
__host__ __device__ inline int64_t to_units(double value, int unit) {
    return int64_t(std::nearbyint(std::ldexp(value, -unit)));
}
__host__ __device__ inline double from_units(int64_t value, int unit) {
    return std::ldexp(double(value), unit);
}

// floor(value / 2^shift).
__host__ __device__ inline int64_t floor_shift(int64_t value, int shift) {
    return value >= 0 ? value >> shift : -((-(value + 1)) >> shift) - 1;
}
// The pixel [k * kPixel - kHalfPixel, k * kPixel + kHalfPixel) holding an
// ordinate, and its centre in units.
__host__ __device__ inline int64_t pixel_of(int64_t units) {
    return floor_shift(units + kHalfPixel, kPixelShift);
}
__host__ __device__ inline int64_t pixel_centre(int64_t pixel) { return pixel * kPixel; }

struct IPoint {
    int64_t x, y;
};

// Sign of the orientation of c relative to the line a->b: 1 left
// (counterclockwise), -1 right, 0 collinear. Exact for |ordinates| < 2^60.
__host__ __device__ inline int orientation(IPoint a, IPoint b, IPoint c) {
    const i128 left = i128(b.x - a.x) * i128(c.y - a.y);
    const i128 right = i128(b.y - a.y) * i128(c.x - a.x);
    return left > right ? 1 : (left < right ? -1 : 0);
}
__host__ __device__ inline i128 orientation_value(IPoint a, IPoint b, IPoint c) {
    return i128(b.x - a.x) * i128(c.y - a.y) - i128(b.y - a.y) * i128(c.x - a.x);
}

// Nearest integer with half ties toward positive infinity. Adding 0.5
// before floor would round a value just below a half across the boundary.
__device__ inline double decimal_round(double value) {
    const double lower = std::floor(value);
    const double rounded = planar::sub(value, lower) >= 0.5 ? planar::add(lower, 1.0) : lower;
    return std::copysign(rounded, value);
}

// Normalized grid size of a positive fixed-precision scale. The reference
// normalizes a nearly integral reciprocal within its 1e-5 constructor bound.
__device__ inline double decimal_grid_size(double scale) {
    const double inverse = planar::div(1.0, scale);
    if (scale >= 1.0) return inverse;
    const double integral = std::round(inverse);
    return fabs(planar::sub(inverse, integral)) < 1e-5 ? integral : inverse;
}

// Fixed-precision model units and their world coordinates. scale is the
// reference's normalized finite positive scale; coarse grids use division
// then multiplication by their normalized grid size, not reciprocal arithmetic.
__device__ inline double decimal_position(double ordinate, double scale) {
    const double size = decimal_grid_size(scale);
    return size > 1.0 ? planar::div(ordinate, size) : planar::mul(ordinate, scale);
}

__device__ inline double decimal_units(double ordinate, double scale) {
    return decimal_round(decimal_position(ordinate, scale));
}

__device__ inline double decimal_world(double units, double scale) {
    const double size = decimal_grid_size(scale);
    return size > 1.0 ? planar::mul(units, size) : planar::div(units, scale);
}

// Original segment against [px - 0.5, px + 0.5) x [py - 0.5, py + 0.5)
// in decimal-frame units. Scaled ordinates and integral pixel centres
// are finite with magnitude below 2^52, making every corner representable.
// Corner signs are exact orientations (planar::orientation_index).
__device__ inline bool decimal_segment_meets_pixel(planar::Point a, planar::Point b,
                                                  double px, double py) {
    const double left = px - 0.5, right = px + 0.5;
    const double bottom = py - 0.5, top = py + 0.5;
    if (fmin(a.x, b.x) >= right || fmax(a.x, b.x) < left ||
        fmin(a.y, b.y) >= top || fmax(a.y, b.y) < bottom)
        return false;
    if (a.x == b.x || a.y == b.y) return true;
    const int ll = planar::orientation_index(a, b, {left, bottom});
    const int lr = planar::orientation_index(a, b, {right, bottom});
    const int ul = planar::orientation_index(a, b, {left, top});
    const int ur = planar::orientation_index(a, b, {right, top});
    const bool positive = ll > 0 || lr > 0 || ul > 0 || ur > 0;
    const bool negative = ll < 0 || lr < 0 || ul < 0 || ur < 0;
    // Opposite corner signs cross the pixel interior. A tangent touches
    // only a corner, of which only the lower-left one belongs to the pixel.
    return (positive && negative) || ll == 0;
}

namespace detail {

// A bound n / d (d > 0) on a segment parameter, open or closed.
struct Bound {
    int64_t n, d;
    bool open;
};
// Sign of n1 / d1 - n2 / d2 for positive denominators.
__host__ __device__ inline int compare(const Bound& a, const Bound& b) {
    const i128 l = i128(a.n) * i128(b.d), r = i128(b.n) * i128(a.d);
    return l < r ? -1 : (l > r ? 1 : 0);
}
__host__ __device__ inline void raise_lower(Bound& lower, Bound b) {
    const int c = compare(b, lower);
    if (c > 0 || (c == 0 && b.open)) lower = b;
}
__host__ __device__ inline void cut_upper(Bound& upper, Bound b) {
    const int c = compare(b, upper);
    if (c < 0 || (c == 0 && b.open)) upper = b;
}
// The parameters t in [0, 1] with low <= p + t * d < high, intersected
// into [lower, upper]; false when they are none.
__host__ __device__ inline bool axis(int64_t p, int64_t d, int64_t low, int64_t high,
                                     Bound& lower, Bound& upper) {
    if (d == 0) return low <= p && p < high;
    if (d > 0) {
        raise_lower(lower, {low - p, d, false});
        cut_upper(upper, {high - p, d, true});
    } else {
        cut_upper(upper, {p - low, -d, false});
        raise_lower(lower, {p - high, -d, true});
    }
    return true;
}

}  // namespace detail

// Whether the closed segment a->b has a point in the half-open pixel
// (px, py): [centre - kHalfPixel, centre + kHalfPixel) on each axis. Exact
// for |ordinates| <= 2^54.
__host__ __device__ inline bool segment_meets_pixel(IPoint a, IPoint b, int64_t px, int64_t py) {
    using detail::Bound;
    Bound lower{0, 1, false}, upper{1, 1, false};
    const int64_t x0 = pixel_centre(px) - kHalfPixel, y0 = pixel_centre(py) - kHalfPixel;
    if (!detail::axis(a.x, b.x - a.x, x0, x0 + kPixel, lower, upper) ||
        !detail::axis(a.y, b.y - a.y, y0, y0 + kPixel, lower, upper))
        return false;
    const int c = detail::compare(lower, upper);
    return c < 0 || (c == 0 && !lower.open && !upper.open);
}

// --- 192-bit two's complement integers (crossing numerators) ---------------

struct I192 {
    uint64_t w[3];  // least significant first
};

__host__ __device__ inline I192 make192(i128 v) {
    const u128 u = u128(v);
    const uint64_t high = v < 0 ? ~uint64_t(0) : 0;
    return {{uint64_t(u), uint64_t(u >> 64), high}};
}
__host__ __device__ inline I192 add(const I192& a, const I192& b) {
    I192 r;
    uint64_t carry = 0;
    for (int i = 0; i < 3; ++i) {
        const uint64_t s = a.w[i] + b.w[i];
        const uint64_t c1 = s < a.w[i];
        r.w[i] = s + carry;
        carry = c1 | (r.w[i] < s);
    }
    return r;
}
__host__ __device__ inline I192 negate(const I192& a) {
    I192 r{{~a.w[0], ~a.w[1], ~a.w[2]}};
    return add(r, I192{{1, 0, 0}});
}
__host__ __device__ inline I192 sub(const I192& a, const I192& b) { return add(a, negate(b)); }
__host__ __device__ inline bool negative(const I192& a) { return (a.w[2] >> 63) != 0; }
// a * b for |a| < 2^63 and |b| < 2^126.
__host__ __device__ inline I192 mul(int64_t a, i128 b) {
    const bool minus = (a < 0) != (b < 0);
    const uint64_t ua = a < 0 ? uint64_t(-a) : uint64_t(a);
    const u128 ub = b < 0 ? u128(-b) : u128(b);
    const u128 low = u128(ua) * uint64_t(ub);
    const u128 high = u128(ua) * uint64_t(ub >> 64) + (low >> 64);
    const I192 r{{uint64_t(low), uint64_t(high), uint64_t(high >> 64)}};
    return minus ? negate(r) : r;
}
// The value rounded to binary64 (relative error below 2^-51).
__host__ __device__ inline double to_double(const I192& a) {
    const bool minus = negative(a);
    const I192 m = minus ? negate(a) : a;
    const double v = std::ldexp(double(m.w[2]), 128) + std::ldexp(double(m.w[1]), 64) +
                     double(m.w[0]);
    return minus ? -v : v;
}
__host__ __device__ inline double to_double(i128 a) {
    const bool minus = a < 0;
    const u128 m = minus ? u128(-a) : u128(a);
    const double v = std::ldexp(double(uint64_t(m >> 64)), 64) + double(uint64_t(m));
    return minus ? -v : v;
}

// floor(num / den) for den > 0 when the quotient is below 2^60 in
// magnitude: a binary64 estimate (within 2^-48 of it relatively), then
// exact steps by the remainder.
__host__ __device__ inline int64_t floor_divide(const I192& num, i128 den) {
    const double estimate = std::floor(to_double(num) / to_double(den));
    int64_t q = int64_t(estimate);
    const I192 d = make192(den);
    I192 r = sub(num, mul(q, den));
    while (negative(r)) {
        --q;
        r = add(r, d);
    }
    while (!negative(sub(r, d))) {
        ++q;
        r = sub(r, d);
    }
    return q;
}

// Whether segments p0->p1 and q0->q1 cross at one point interior to both
// (no endpoint of one on the other): then *px, *py is the pixel holding the
// crossing point, exactly. Exact for |ordinates| <= 2^54.
__host__ __device__ inline bool crossing_pixel(IPoint p0, IPoint p1, IPoint q0, IPoint q1,
                                               int64_t* px, int64_t* py) {
    const i128 a = orientation_value(q0, q1, p0), b = orientation_value(q0, q1, p1);
    if (a == 0 || b == 0 || (a > 0) == (b > 0)) return false;
    const int c = orientation(p0, p1, q0), d = orientation(p0, p1, q1);
    if (c == 0 || d == 0 || c == d) return false;
    // The crossing is p0 + (p1 - p0) * a / (a - b); its pixel on an axis is
    // floor((p0 + half) * (a - b) + (p1 - p0) * a) / (a - b)) >> shift.
    i128 den = a - b, alpha = a;
    if (den < 0) {
        den = -den;
        alpha = -alpha;
    }
    const I192 nx = add(mul(p0.x + kHalfPixel, den), mul(p1.x - p0.x, alpha));
    const I192 ny = add(mul(p0.y + kHalfPixel, den), mul(p1.y - p0.y, alpha));
    *px = floor_shift(floor_divide(nx, den), kPixelShift);
    *py = floor_shift(floor_divide(ny, den), kPixelShift);
    return true;
}

}  // namespace cugeo_geometry_cuda::geometry::grid
