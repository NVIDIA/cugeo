// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: correctly rounded binary64 sin, cos and atan2 on the device, and
// the double-double arithmetic they evaluate in. glibc's atan2 is
// correctly rounded, and its sin and cos differ from correct rounding in
// a small fraction of arguments (about 0.15% for glibc 2.31, by one unit in
// the last place), where CUDA's own functions are only within two units.
// Evaluated in double-double: a three-part pi/2 reduction, Taylor series,
// and one Newton step on atan2's CUDA estimate; the double-double result
// rounds to the correctly rounded value unless the exact one lies within
// about 2^-100 relative of a rounding boundary. Arguments beyond 2^20 use
// CUDA's sin and cos. atan2 with a subnormal operand can be one unit off:
// its double-double correction underflows.
// A fast path evaluates the series' terms of degree 12 and up in binary64
// (|fast - full| <= 2^-80 relative) and returns its rounding when the value
// lies more than 2^-74 relative (atan2: 2^-72 of t) from a rounding
// boundary, so it returns exactly what the full evaluation does; otherwise
// (about 1 call in 10^6) the full evaluation runs.
// Does not own: the geography bounds that use them (point_threshold_numeric.cuh,
// spherical_arc.cuh, spheroid_arc.cuh, spheroid_axis_threshold.cuh).

#include <cmath>

namespace cugeo_geometry_cuda::geometry::rounded_trig {

struct DD {
    double hi, lo;
};

__device__ __forceinline__ DD two_sum(double a, double b) {
    const double s = __dadd_rn(a, b);
    const double bb = __dsub_rn(s, a);
    return {s, __dadd_rn(__dsub_rn(a, __dsub_rn(s, bb)), __dsub_rn(b, bb))};
}
__device__ __forceinline__ DD quick_two_sum(double a, double b) {
    const double s = __dadd_rn(a, b);
    return {s, __dsub_rn(b, __dsub_rn(s, a))};
}
__device__ __forceinline__ DD two_prod(double a, double b) {
    const double p = __dmul_rn(a, b);
    return {p, __fma_rn(a, b, -p)};
}
__device__ __forceinline__ DD add(DD a, DD b) {
    DD s = two_sum(a.hi, b.hi);
    const DD t = two_sum(a.lo, b.lo);
    s.lo = __dadd_rn(s.lo, t.hi);
    s = quick_two_sum(s.hi, s.lo);
    s.lo = __dadd_rn(s.lo, t.lo);
    return quick_two_sum(s.hi, s.lo);
}
__device__ __forceinline__ DD mul(DD a, DD b) {
    DD p = two_prod(a.hi, b.hi);
    p.lo = __dadd_rn(p.lo, __dadd_rn(__dmul_rn(a.hi, b.lo), __dmul_rn(a.lo, b.hi)));
    return quick_two_sum(p.hi, p.lo);
}
__device__ __forceinline__ DD mul(DD a, double b) {
    DD p = two_prod(a.hi, b);
    p.lo = __dadd_rn(p.lo, __dmul_rn(a.lo, b));
    return quick_two_sum(p.hi, p.lo);
}
__device__ __forceinline__ DD neg(DD a) { return {-a.hi, -a.lo}; }

// (-1)^k / (2k+1)! and (-1)^k / (2k)!, k = 0..15, as double-doubles.
__device__ __forceinline__ DD sin_coefficient(int k) {
    constexpr double c[16][2] = {
        {0x1.0000000000000p+0, 0x0p+0},
        {-0x1.5555555555555p-3, -0x1.5555555555555p-57},
        {0x1.1111111111111p-7, 0x1.1111111111111p-63},
        {-0x1.a01a01a01a01ap-13, -0x1.a01a01a01a01ap-73},
        {0x1.71de3a556c734p-19, -0x1.c154f8ddc6c00p-73},
        {-0x1.ae64567f544e4p-26, 0x1.c062e06d1f209p-80},
        {0x1.6124613a86d09p-33, 0x1.f28e0cc748ebep-87},
        {-0x1.ae7f3e733b81fp-41, -0x1.1d8656b0ee8cbp-97},
        {0x1.952c77030ad4ap-49, 0x1.ac981465ddc6cp-103},
        {-0x1.2f49b46814157p-57, -0x1.2650f61dbdcb4p-112},
        {0x1.71b8ef6dcf572p-66, -0x1.d043ae40c4647p-120},
        {-0x1.761b41316381ap-75, 0x1.3423c7d91404fp-130},
        {0x1.3f3ccdd165fa9p-84, -0x1.58ddadf344487p-139},
        {-0x1.d1ab1c2dccea3p-94, -0x1.054d0c78aea14p-149},
        {0x1.259f98b4358adp-103, 0x1.eaf8c39dd9bc5p-157},
        {-0x1.434d2e783f5bcp-113, -0x1.0b87b91be9affp-167},
    };
    return {c[k][0], c[k][1]};
}
__device__ __forceinline__ DD cos_coefficient(int k) {
    constexpr double c[16][2] = {
        {0x1.0000000000000p+0, 0x0p+0},
        {-0x1.0000000000000p-1, 0x0p+0},
        {0x1.5555555555555p-5, 0x1.5555555555555p-59},
        {-0x1.6c16c16c16c17p-10, 0x1.f49f49f49f49fp-65},
        {0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76},
        {-0x1.27e4fb7789f5cp-22, -0x1.cbbc05b4fa99ap-76},
        {0x1.1eed8eff8d898p-29, -0x1.2aec959e14c06p-83},
        {-0x1.93974a8c07c9dp-37, -0x1.05d6f8a2efd1fp-92},
        {0x1.ae7f3e733b81fp-45, 0x1.1d8656b0ee8cbp-101},
        {-0x1.6827863b97d97p-53, -0x1.eec01221a8b0bp-107},
        {0x1.e542ba4020225p-62, 0x1.ea72b4afe3c2fp-120},
        {-0x1.0ce396db7f853p-70, 0x1.aebcdbd20331cp-124},
        {0x1.f2cf01972f578p-80, -0x1.9ada5fcc1ab14p-135},
        {-0x1.88e85fc6a4e5ap-89, 0x1.71c37ebd16540p-143},
        {0x1.0a18a2635085dp-98, 0x1.b9e2e28e1aa54p-153},
        {-0x1.3932c5047d60ep-108, -0x1.832b7b530a627p-162},
    };
    return {c[k][0], c[k][1]};
}

struct SinCos {
    DD s, c;
};

// sin and cos of x (|x| <= 2^20) as double-doubles.
__device__ __noinline__ SinCos sincos_dd(double x) {
    constexpr double pio2[3] = {0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54,
                                -0x1.f1976b7ed8fbcp-110};
    const double k = rint(__dmul_rn(x, 0x1.45f306dc9c883p-1));
    DD r{x, 0.0};
    for (int i = 0; i < 3; ++i) r = add(r, neg(two_prod(k, pio2[i])));
    const DD z = mul(r, r);
    DD ps = sin_coefficient(15), pc = cos_coefficient(15);
    for (int i = 14; i >= 0; --i) {
        ps = add(mul(ps, z), sin_coefficient(i));
        pc = add(mul(pc, z), cos_coefficient(i));
    }
    ps = mul(ps, r);
    switch (static_cast<int>(static_cast<long long>(k) & 3)) {
        case 0: return {ps, pc};
        case 1: return {pc, neg(ps)};
        case 2: return {neg(ps), neg(pc)};
        default: return {neg(pc), ps};
    }
}

// --- fast path ---------------------------------------------------------------

// x reduced by the nearest multiple k of pi/2 (as sincos_dd reduces it).
struct Reduced {
    DD r, z;  // r = x - k pi/2, z = r^2
    int quadrant;
};
__device__ __forceinline__ Reduced reduce(double x) {
    constexpr double pio2[3] = {0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54,
                                -0x1.f1976b7ed8fbcp-110};
    const double k = rint(__dmul_rn(x, 0x1.45f306dc9c883p-1));
    DD r{x, 0.0};
    for (int i = 0; i < 3; ++i) r = add(r, neg(two_prod(k, pio2[i])));
    return {r, mul(r, r), static_cast<int>(static_cast<long long>(k) & 3)};
}

// The sine (r * P(z)) or cosine (P(z)) series with its terms of degree 12
// and up in binary64: they are below 2^-33 of the value, so their rounding
// errors stay below 2^-80 of it.
__device__ __forceinline__ DD series_fast(const Reduced& red, bool sine) {
    double tail = (sine ? sin_coefficient(15) : cos_coefficient(15)).hi;
    for (int i = 14; i >= 6; --i)
        tail = __dadd_rn(__dmul_rn(tail, red.z.hi),
                         (sine ? sin_coefficient(i) : cos_coefficient(i)).hi);
    DD p{tail, 0.0};
    for (int i = 5; i >= 0; --i)
        p = add(mul(p, red.z), sine ? sin_coefficient(i) : cos_coefficient(i));
    return sine ? mul(p, red.r) : p;
}

// Whether every value within `bound` of v.hi + v.lo (normalized: |lo| at most
// half an ulp of hi; hi finite and nonzero) rounds to v.hi.
__device__ __forceinline__ bool rounds_to_hi(DD v, double bound) {
    const double a = fabs(v.hi);
    const long long bits = __double_as_longlong(a);
    const bool outward = (v.lo > 0.0) == (v.hi > 0.0);
    const double gap = outward ? __dsub_rn(__longlong_as_double(bits + 1), a)
                               : __dsub_rn(a, __longlong_as_double(bits - 1));
    return __dadd_rn(fabs(v.lo), bound) < __dmul_rn(0.5, gap);
}

// sin (sine) or cos of x, |x| <= 2^20, x != 0 for sin.
__device__ __forceinline__ double sin_or_cos(double x, bool sine) {
    const Reduced red = reduce(x);
    // sin: P_s, P_c, -P_s, -P_c by quadrant; cos: P_c, -P_s, -P_c, P_s.
    const bool series_sine = sine == ((red.quadrant & 1) == 0);
    const bool negative = sine ? (red.quadrant & 2) != 0 : red.quadrant == 1 || red.quadrant == 2;
    DD v = series_fast(red, series_sine);
    if (negative) v = neg(v);
    if (rounds_to_hi(v, ldexp(fabs(v.hi), -74))) return v.hi;
    const SinCos full = sincos_dd(x);
    return sine ? full.s.hi : full.c.hi;
}

__device__ __forceinline__ double atan2_step(double t, double y, double x, const DD& s,
                                             const DD& c) {
    const DD numerator = add(mul(c, y), neg(mul(s, x)));
    const DD denominator = add(mul(c, x), mul(s, y));
    return __ddiv_rn(__dadd_rn(numerator.hi, numerator.lo),
                     __dadd_rn(denominator.hi, denominator.lo));
}

// atan2 from CUDA's estimate t of finite, nonzero y and x, with the full sine and cosine.
__device__ __noinline__ double atan2_refined(double t, double y, double x) {
    const SinCos full = sincos_dd(t);
    return quick_two_sum(t, atan2_step(t, y, x, full.s, full.c)).hi;
}

// --- the functions -------------------------------------------------------------

__device__ __forceinline__ double sin(double x) {
    if (!(fabs(x) <= 0x1p20)) return ::sin(x);
    if (x == 0.0) return x;
    return sin_or_cos(x, true);
}

__device__ __forceinline__ double cos(double x) {
    if (!(fabs(x) <= 0x1p20)) return ::cos(x);
    return sin_or_cos(x, false);
}

// atan2(y, x) of finite arguments: CUDA's estimate t, then
// t + (y cos t - x sin t) / (x cos t + y sin t) in double-double. The fast
// sine and cosine move the correction by at most about 2^-78 |t|.
__device__ __forceinline__ double atan2(double y, double x) {
    const double t = ::atan2(y, x);
    if (y == 0.0 || x == 0.0 || !isfinite(x) || !isfinite(y)) return t;
    if (fabs(t) <= 0x1p20) {
        const Reduced red = reduce(t);
        DD ps = series_fast(red, true), pc = series_fast(red, false), s, c;
        switch (red.quadrant) {
            case 0: s = ps, c = pc; break;
            case 1: s = pc, c = neg(ps); break;
            case 2: s = neg(ps), c = neg(pc); break;
            default: s = neg(pc), c = ps; break;
        }
        const DD sum = two_sum(t, atan2_step(t, y, x, s, c));
        if (rounds_to_hi(sum, ldexp(fabs(t), -72))) return sum.hi;
    }
    return atan2_refined(t, y, x);
}

// The full evaluations alone (the fast path's reference in tests).
__device__ __forceinline__ double sin_full(double x) {
    if (!(fabs(x) <= 0x1p20)) return ::sin(x);
    if (x == 0.0) return x;
    return sincos_dd(x).s.hi;
}
__device__ __forceinline__ double cos_full(double x) {
    if (!(fabs(x) <= 0x1p20)) return ::cos(x);
    return sincos_dd(x).c.hi;
}
__device__ __forceinline__ double atan2_full(double y, double x) {
    const double t = ::atan2(y, x);
    if (y == 0.0 || x == 0.0 || !isfinite(x) || !isfinite(y)) return t;
    return atan2_refined(t, y, x);
}

}  // namespace cugeo_geometry_cuda::geometry::rounded_trig
