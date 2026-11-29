// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the tests' independent area model of polygons (exact integer
// arithmetic, rounded to nearest) and the tolerance B within which a shipped
// area keeps from it (contracts/geometry-functions.md AREA;
// contracts/region-union.md, "Area output").
// Does not own: the shipped area (src/geometry/ring_area.cuh) or how an
// overlay's area may differ from the reference's (overlay_tolerance.hpp).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace exact_area {

using U128 = unsigned __int128;

// A nonnegative integer M standing for M 2^-kBias, wide enough for any sum
// of up to 2^64 products of finite binary64 values: each value is m 2^e with
// a 53-bit integer m and e in [-1126, 971], so a product is below 2^106
// times 2^e, e in [-2252, 1942].
struct Wide {
    static constexpr int kBias = 2252, kLimbs = 70;
    std::array<uint64_t, kLimbs> limb{};
    // Adds v 2^shift (v < 2^128, shift >= 0) to M.
    void add(U128 v, int shift) {
        int i = shift / 64;
        const int r = shift % 64;
        uint64_t parts[3] = {uint64_t(v) << r,
                             r ? uint64_t(v >> (64 - r)) : uint64_t(v >> 64),
                             r ? uint64_t((v >> 64) >> (64 - r)) : 0};
        U128 carry = 0;
        for (int k = 0; i < kLimbs && (k < 3 || carry); ++k, ++i) {
            carry += U128(limb[i]) + (k < 3 ? parts[k] : 0);
            limb[i] = uint64_t(carry);
            carry >>= 64;
        }
    }
    void add(const Wide& other) {
        U128 carry = 0;
        for (int i = 0; i < kLimbs; ++i) {
            carry += U128(limb[i]) + other.limb[i];
            limb[i] = uint64_t(carry);
            carry >>= 64;
        }
    }
    bool less(const Wide& other) const {
        for (int i = kLimbs - 1; i >= 0; --i)
            if (limb[i] != other.limb[i]) return limb[i] < other.limb[i];
        return false;
    }
    // M - other, other <= M.
    Wide minus(const Wide& other) const {
        Wide out;
        uint64_t borrow = 0;
        for (int i = 0; i < kLimbs; ++i) {
            const uint64_t d = limb[i] - other.limb[i];
            out.limb[i] = d - borrow;
            borrow = (limb[i] < other.limb[i]) || (d < borrow);
        }
        return out;
    }
    // M 2^(scale - kBias), rounded to nearest from a 64-bit window whose low
    // bit keeps every discarded bit (so the conversion rounds once), then
    // scaled by a power of two (rounding again only for a subnormal result).
    double value(int scale) const {
        int top = kLimbs - 1;
        while (top >= 0 && !limb[top]) --top;
        if (top < 0) return 0;
        const int high = top * 64 + 63 - __builtin_clzll(limb[top]);
        const int low = high < 63 ? 0 : high - 63;
        uint64_t window = 0;
        for (int b = 0; b < 64 && low + b <= high; b += 1)
            window |= uint64_t((limb[(low + b) / 64] >> ((low + b) % 64)) & 1) << b;
        bool sticky = false;
        for (int b = 0; b < low && !sticky; ++b) sticky = (limb[b / 64] >> (b % 64)) & 1;
        return std::ldexp(double(window | uint64_t(sticky)), low + scale - kBias);
    }
    // M 2^(scale - kBias) as a long double, within a relative 2^-63: the
    // exponent range holds every M.
    long double wide_value(int scale) const {
        int top = kLimbs - 1;
        while (top >= 0 && !limb[top]) --top;
        if (top < 0) return 0;
        long double v = 0;
        for (int i = top; i >= 0 && i > top - 3; --i) v += std::ldexp((long double)limb[i], 64 * i);
        return std::ldexp(v, scale - kBias);
    }
};

// An exact signed sum of products of finite binary64 values.
struct ExactSum {
    Wide positive, negative;
    void add_product(double a, double b) {
        if (a == 0 || b == 0) return;
        int ea, eb;
        const auto ma = uint64_t(std::ldexp(std::fabs(std::frexp(a, &ea)), 53));
        const auto mb = uint64_t(std::ldexp(std::fabs(std::frexp(b, &eb)), 53));
        ((a < 0) != (b < 0) ? negative : positive)
            .add(U128(ma) * mb, ea + eb - 106 + Wide::kBias);
    }
    // |sum|, and whether the sum is negative.
    Wide magnitude(bool* negative_sum) const {
        *negative_sum = positive.less(negative);
        return *negative_sum ? negative.minus(positive) : positive.minus(negative);
    }
};

// The area of polygons (each a shell, then holes; rings closed; finite
// points with x and y) as an exact model: each ring's twice-area the
// shoelace sum over its edges of x[i] y[i+1] - x[i+1] y[i], kept as an exact
// integer multiple of 2^-2252; per part |shell| minus each |hole|, parts
// added, all exactly, then halved and rounded to nearest (twice only where
// the result is subnormal: within an ulp). Rings of fewer than 3 points add
// 0; the result is never -0.
template <class Polygons>
double of(const Polygons& polygons) {
    ExactSum total;
    for (const auto& polygon : polygons)
        for (size_t i = 0; i < polygon.size(); ++i) {
            const auto& ring = polygon[i];
            if (ring.size() < 3) continue;
            ExactSum twice;
            for (size_t k = 0; k + 1 < ring.size(); ++k) {
                twice.add_product(ring[k].x, ring[k + 1].y);
                twice.add_product(-ring[k + 1].x, ring[k].y);
            }
            bool ignored;
            (i == 0 ? total.positive : total.negative).add(twice.magnitude(&ignored));
        }
    bool negative;
    const double area = total.magnitude(&negative).value(-1);
    return area == 0 ? 0.0 : negative ? -area : area;
}

// The tolerance B of contracts/geometry-functions.md AREA for polygons as
// `of` reads them (rings of fewer than 3 points add nothing):
// B = sum over rings r of [gamma(n_r + 4) W_r L_r + n_r eta]
//     + (R + 1) u sum over rings of |A*_r| + eta,
// n_r the ring's points (closure included), W_r its box's larger side, L_r
// the sum over its edges of |dx| + |dy|, R the rings, A*_r the ring's exact
// area, u = 2^-53, eta = 2^-1074, gamma(m) = m u / (1 - m u). In long
// double, whose exponent range holds B for every finite input, raised by
// 2^-40 relative to cover its own rounding; NaN when an ordinate is not
// finite, so a comparison against it fails.
template <class Polygons>
long double bound(const Polygons& polygons) {
    constexpr long double u = 0x1p-53L, eta = 0x1p-1074L;
    long double terms = 0, areas = 0;
    uint64_t rings = 0;
    for (const auto& polygon : polygons)
        for (const auto& ring : polygon) {
            if (ring.size() < 3) continue;
            ++rings;
            long double min_x = ring[0].x, max_x = min_x, min_y = ring[0].y, max_y = min_y;
            long double length = 0;
            ExactSum twice;
            for (size_t k = 0; k < ring.size(); ++k) {
                if (!std::isfinite(ring[k].x) || !std::isfinite(ring[k].y)) return NAN;
                min_x = std::min<long double>(min_x, ring[k].x);
                max_x = std::max<long double>(max_x, ring[k].x);
                min_y = std::min<long double>(min_y, ring[k].y);
                max_y = std::max<long double>(max_y, ring[k].y);
                if (k + 1 == ring.size()) continue;
                length += std::fabs((long double)ring[k + 1].x - ring[k].x) +
                          std::fabs((long double)ring[k + 1].y - ring[k].y);
                twice.add_product(ring[k].x, ring[k + 1].y);
                twice.add_product(-ring[k + 1].x, ring[k].y);
            }
            const long double n = (long double)ring.size();
            const long double gamma = (n + 4) * u / (1 - (n + 4) * u);
            terms += gamma * std::max(max_x - min_x, max_y - min_y) * length + n * eta;
            bool ignored;
            areas += twice.magnitude(&ignored).wide_value(-1);
        }
    return (terms + (rings + 1) * u * areas + eta) * (1 + 0x1p-40L);
}


}  // namespace exact_area
