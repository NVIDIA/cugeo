// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the exact sign of the planar orientation determinant of three finite
// binary64 points over the whole binary64 range, subnormals and values near
// DBL_MAX included, in integer arithmetic and registers
// (orient_unbounded_inline, and orient_unbounded out of line); and the integer
// test of whether a rounded product is one a floating filter's relative
// error bound covers (rounded_normally).
// Does not own: the adaptive predicates that try a floating filter first
// (region_region::orient, orient_finite and orient_finite_inline,
// region_relate::sum_of_products, midpoint::orient), or any NaN/infinity
// semantics: inputs must be finite.

#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace cugeo_geometry_cuda::geometry {

namespace unbounded_detail {

// value == significand * 2^exponent exactly, |significand| < 2^53.
struct Scaled {
    int64_t significand;
    int exponent;
};

__host__ __device__ inline Scaled decompose(double value) {
    uint64_t pattern = 0;
    memcpy(&pattern, &value, sizeof(pattern));
    const int biased = int((pattern >> 52) & 0x7ff);
    int64_t significand = int64_t(pattern & ((UINT64_C(1) << 52) - 1));
    int exponent = -1074;
    if (biased != 0) {
        significand |= int64_t(1) << 52;
        exponent = biased - 1075;
    }
    return {(pattern >> 63) ? -significand : significand, exponent};
}

__host__ __device__ inline int bit_length(unsigned __int128 value) {
    const uint64_t high = uint64_t(value >> 64);
    const uint64_t low = uint64_t(value);
#ifdef __CUDA_ARCH__
    if (high) return 128 - __clzll(static_cast<long long>(high));
    return low ? 64 - __clzll(static_cast<long long>(low)) : 0;
#else
    if (high) return 128 - __builtin_clzll(high);
    return low ? 64 - __builtin_clzll(low) : 0;
#endif
}

// Whether product == fl(left * right) is finite and either normal or an
// exact zero from a zero factor: isfinite(product) && (|product| >= DBL_MIN
// || left == 0 || right == 0), decided on the bit patterns with integer
// instructions, which cost far less than binary64 compares on GPUs with
// reduced binary64 throughput. A floating filter whose error bound is
// relative to its products may decide only when every product passes: a
// product rounded into the subnormal range carries an absolute error the
// bound does not cover.
__device__ __forceinline__ bool rounded_normally(double product, double left,
                                                 double right) {
    const uint64_t bits = uint64_t(__double_as_longlong(product));
    const unsigned exponent = unsigned(bits >> 52) & 0x7ffu;
    if (exponent - 1u < 0x7feu) return true;
    return exponent == 0u &&
           ((uint64_t(__double_as_longlong(left)) << 1) == 0 ||
            (uint64_t(__double_as_longlong(right)) << 1) == 0);
}

}  // namespace unbounded_detail

// The significand m (below 2^53, 0 for a zero) and exponent e of a finite x,
// |x| = m 2^e; returns the sign bit.
__host__ __device__ __forceinline__ bool unbounded_significand(double x, uint64_t& m, int& e) {
#ifdef __CUDA_ARCH__
    const uint64_t bits = uint64_t(__double_as_longlong(x));
#else
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
#endif
    const int field = int(bits >> 52) & 0x7ff;
    const uint64_t fraction = bits & 0xfffffffffffffull;
    m = field ? fraction | (uint64_t(1) << 52) : fraction;
    e = (field ? field : 1) - 1075;
    return (bits >> 63) != 0;
}

// The factors of term k of cross(A, B) + cross(B, C) + cross(C, A), which is
// (B - A) x (C - A); the odd terms enter negated.
__host__ __device__ __forceinline__ void unbounded_factors(int k, double ax, double ay, double bx,
                                                           double by, double cx, double cy,
                                                           double& u, double& v) {
    switch (k) {
        case 0: u = ax; v = by; break;
        case 1: u = ay; v = bx; break;
        case 2: u = bx; v = cy; break;
        case 3: u = by; v = cx; break;
        case 4: u = cx; v = ay; break;
        default: u = cy; v = ax; break;
    }
}

// Sign of (ax - cx) * (by - cy) - (ay - cy) * (bx - cx), which is
// (B - A) x (C - A), in exact arithmetic for any finite inputs, in registers
// with one term live at a time. Term k (unbounded_factors) is the integer
// product of two significands, below 2^106, times 2^e. The terms are summed in
// a 128-bit integer from the largest exponent down, a band of 17 exponents
// per pass, each pass recomputing them. The at most six terms left below a
// pass are below 2^(109 + e) for the largest remaining exponent e, so an
// accumulator that outweighs that bound has the final sign. Otherwise it is
// below 2^(109 + e - scale), rescales to 2^(e - 16) below 2^125, and every
// term enters below 2^122, so nothing overflows. No intermediate is rounded,
// so the sign is exact.
__host__ __device__ __forceinline__ int orient_unbounded_inline(double ax, double ay, double bx,
                                                                double by, double cx, double cy) {
    int top = INT_MIN;
#pragma unroll 1
    for (int k = 0; k < 6; ++k) {
        double u, v;
        unbounded_factors(k, ax, ay, bx, by, cx, cy, u, v);
        uint64_t mu, mv;
        int eu, ev;
        unbounded_significand(u, mu, eu);
        unbounded_significand(v, mv, ev);
        if (mu != 0 && mv != 0 && eu + ev > top) top = eu + ev;
    }
    if (top == INT_MIN) return 0;
    __int128 sum = 0;
    int high = INT_MAX, scale = top - 16;
    for (;;) {
        int next = INT_MIN;
#pragma unroll 1
        for (int k = 0; k < 6; ++k) {
            double u, v;
            unbounded_factors(k, ax, ay, bx, by, cx, cy, u, v);
            uint64_t mu, mv;
            int eu, ev;
            const bool negative =
                (unbounded_significand(u, mu, eu) != unbounded_significand(v, mv, ev)) != (k & 1);
            const int e = eu + ev;
            if (mu == 0 || mv == 0) continue;
            if (e >= scale && e < high) {
                // The band offset, at most 16, shifts the 64-bit factors.
                const int shift = e - scale, first = shift < 11 ? shift : 11;
                const auto value = static_cast<__int128>(
                    static_cast<unsigned __int128>(mu << first) * (mv << (shift - first)));
                sum += negative ? -value : value;
            } else if (e < scale && e > next) {
                next = e;
            }
        }
        const int sign = int(sum > 0) - int(sum < 0);
        if (next == INT_MIN) return sign;
        const int bound = 109 + next - scale;
        if (sign != 0) {
            const auto magnitude = static_cast<unsigned __int128>(sign < 0 ? -sum : sum);
            if (unbounded_detail::bit_length(magnitude) > bound) return sign;
            sum = static_cast<__int128>(static_cast<unsigned __int128>(sum) << (125 - bound));
        }
        high = scale;
        scale = next - 16;
    }
}

// orient_unbounded_inline out of line, so a kernel that can reach this rare
// tail pays a call frame instead of its registers.
static __host__ __device__ __noinline__ int orient_unbounded(double ax, double ay, double bx,
                                                             double by, double cx, double cy) {
    return orient_unbounded_inline(ax, ay, bx, by, cx, cy);
}

}  // namespace cugeo_geometry_cuda::geometry
