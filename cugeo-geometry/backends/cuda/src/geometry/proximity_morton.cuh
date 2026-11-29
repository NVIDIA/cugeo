// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "proximity_morton.h"

namespace cugeo_geometry_cuda::proximity_morton {

__device__ __forceinline__ uint32_t quantize_down(double value,
                                                   double lower,
                                                   double upper) {
    if (value <= lower || !(upper > lower)) return 0;
    if (value >= upper) return UINT32_MAX;
    const auto fraction = __ddiv_rd(__dsub_rd(value, lower),
                                    __dsub_ru(upper, lower));
    const auto scaled = __dmul_rd(fraction, double(UINT32_MAX));
    if (!(scaled > 0.)) return 0;
    if (scaled >= double(UINT32_MAX)) return UINT32_MAX;
    return static_cast<uint32_t>(floor(scaled));
}

__device__ __forceinline__ uint32_t quantize_up(double value, double lower,
                                                 double upper) {
    if (value <= lower || !(upper > lower)) return 0;
    if (value >= upper) return UINT32_MAX;
    const auto fraction = __ddiv_ru(__dsub_ru(value, lower),
                                    __dsub_rd(upper, lower));
    const auto scaled = __dmul_ru(fraction, double(UINT32_MAX));
    if (!(scaled > 0.)) return 0;
    if (scaled >= double(UINT32_MAX)) return UINT32_MAX;
    return static_cast<uint32_t>(ceil(scaled));
}

// Window corners without a binary64 division (a dozen times slower than a
// multiplication on parts with reduced binary64 rate, and a Point
// quantizes four corners per size class). With t the exact
// (value - lower) * UINT32_MAX / (upper - lower), both the product below
// and quantize_down's quotient are directed-rounded bounds of t within a
// few units of 2^-53 * t < 2^-20 of it, so their floors differ by at most
// one and the result, one cell lower, never exceeds quantize_down(value):
// the window's low corner only moves down (quantize_window_up: its high
// corner only up), so every key quantize_down gives a center inside the
// window still lies in the window's key interval, and the range only grows
// by keys whose rows the exact candidate test rejects. `scale` is
// UINT32_MAX / (upper - lower) rounded down (up for quantize_window_up),
// Header::window_scale.
__device__ __forceinline__ uint32_t quantize_window_down(double value,
                                                         double lower,
                                                         double upper,
                                                         double scale) {
    if (value <= lower || !(upper > lower)) return 0;
    if (value >= upper) return UINT32_MAX;
    const auto scaled = __dmul_rd(__dsub_rd(value, lower), scale);
    if (!(scaled >= 1.)) return 0;
    if (scaled >= double(UINT32_MAX)) return UINT32_MAX - 1;
    return static_cast<uint32_t>(floor(scaled)) - 1;
}

__device__ __forceinline__ uint32_t quantize_window_up(double value,
                                                       double lower,
                                                       double upper,
                                                       double scale) {
    if (value <= lower || !(upper > lower)) return 0;
    if (value >= upper) return UINT32_MAX;
    const auto scaled = __dmul_ru(__dsub_ru(value, lower), scale);
    if (!(scaled > 0.)) return 1;
    if (!(scaled < double(UINT32_MAX) - 1.)) return UINT32_MAX;
    return static_cast<uint32_t>(ceil(scaled)) + 1;
}

}  // namespace cugeo_geometry_cuda::proximity_morton
