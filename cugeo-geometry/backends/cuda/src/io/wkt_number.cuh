// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "geometry_wkt.cuh"
#include "shortest_decimal.cuh"

namespace cugeo_geometry_cuda_export_wkt {

// digits * 10^exponent rounded to at most `places` digits after the point:
// half to even on the decimal digits, and zero when every digit falls more
// than one place past the last kept one. Trailing zeros are removed again.
__device__ __forceinline__ cugeo_geometry_cuda_shortest_decimal::Decimal round_places(cugeo_geometry_cuda_shortest_decimal::Decimal v,
                                                                        uint32_t places) {
    if (v.exponent >= 0 || uint32_t(-v.exponent) <= places) return v;
    const unsigned trim = unsigned(-v.exponent) - places;
    if (trim > decimal_length(v.digits)) return {0, 0};
    const uint64_t divisor = power10(trim), half = divisor / 2;
    uint64_t kept = v.digits / divisor;
    const uint64_t rest = v.digits - kept * divisor;
    if (rest > half || (rest == half && (kept & 1))) ++kept;
    if (kept == 0) return {0, 0};
    int32_t exponent = v.exponent + int32_t(trim);
    while (kept % 10 == 0) { kept /= 10; ++exponent; }
    return {kept, exponent};
}

// Fixed notation of digits * 10^exponent: no sign, point or fraction when
// they would be empty, so a value that rounded to zero is "0".
__device__ __forceinline__ void fixed(Text& t, bool negative, cugeo_geometry_cuda_shortest_decimal::Decimal v) {
    if (v.digits == 0) { t.put('0'); return; }
    if (negative) t.put('-');
    const unsigned n = decimal_length(v.digits);
    if (v.exponent >= 0) {
        digits(t, v.digits, n);
        for (int32_t k = 0; k < v.exponent; ++k) t.put('0');
        return;
    }
    const unsigned places = unsigned(-v.exponent);
    if (places < n) {
        const uint64_t scale = power10(places);
        digits(t, v.digits / scale, n - places);
        t.put('.');
        digits(t, v.digits % scale, places);
    } else {
        t.put('0');
        t.put('.');
        for (unsigned k = n; k < places; ++k) t.put('0');
        digits(t, v.digits, n);
    }
}

// ST_AsText requires shortest round-trip digits rounded to places; switch
// to exponent notation outside 1e-8 < |value| < 1e15 and normalize -0 to "0".
__device__ inline void number(Text& t, double value, uint32_t places) {
    const uint64_t bits = uint64_t(__double_as_longlong(value));
    const bool negative = (bits >> 63) != 0;
    const uint64_t magnitude = bits & ~(1ull << 63);
    if (magnitude > 0x7ff0000000000000ull) { t.put("NaN"); return; }
    if (magnitude == 0x7ff0000000000000ull) { t.put(negative ? "-Infinity" : "Infinity"); return; }
    if (magnitude == 0) { t.put('0'); return; }
    const auto shortest = cugeo_geometry_cuda_shortest_decimal::shortest(bits);
    const double size = fabs(value);
    if (size > 1e-8 && size < 1e15) {
        fixed(t, negative, round_places(shortest, places));
        return;
    }
    const unsigned n = decimal_length(shortest.digits);
    const int32_t exponent = shortest.exponent + int32_t(n) - 1;
    fixed(t, negative, round_places({shortest.digits, 1 - int32_t(n)}, places));
    t.put('e');
    t.put(exponent < 0 ? '-' : '+');
    const uint32_t e = uint32_t(exponent < 0 ? -exponent : exponent);
    digits(t, e, decimal_length(e));
}

__device__ __forceinline__ unsigned ordinates_of(unsigned dimension) {
    return dimension == CUGEO_GEOMETRY_CUDA_XY ? 2u : dimension == CUGEO_GEOMETRY_CUDA_XYZM ? 4u : 3u;
}
// The ordinates of one vertex (four slots x, y, z, m), space separated.
__device__ inline void coordinate(Text& t, const double* c, unsigned dimension, uint32_t places) {
    const unsigned n = ordinates_of(dimension);
    for (unsigned k = 0; k < n; ++k) {
        if (k) t.put(' ');
        number(t, c[dimension == CUGEO_GEOMETRY_CUDA_XYM && k == 2 ? 3 : k], places);
    }
}

} // namespace cugeo_geometry_cuda_export_wkt
