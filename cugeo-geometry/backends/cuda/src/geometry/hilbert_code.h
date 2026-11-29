// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::hilbert_code {

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_HILBERT_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_HILBERT_HD
#endif

// Hilbert index of cell (x, y) of the 2^order by 2^order grid, for order in
// [1, 32] and x, y below 2^order; bits of x and y at or above `order` are
// ignored. The index is a bijection onto [0, 4^order): the curve starts at
// (0, 0) and ends at (2^order - 1, 0), and consecutive indices are
// edge-adjacent cells. Every aligned 2^k square is one run of
// 4^k consecutive indices, and the top 2j bits of an index of order k are the
// order-j index of (x >> (k - j), y >> (k - j)).
CUGEO_GEOMETRY_CUDA_HILBERT_HD constexpr uint64_t encode(uint32_t x, uint32_t y,
                                           uint32_t order) noexcept {
    uint64_t index = 0;
    for (uint32_t level = order; level-- > 0;) {
        const uint32_t right = (x >> level) & 1u;
        const uint32_t upper = (y >> level) & 1u;
        index = (index << 2) | ((3u * right) ^ upper);
        // The lower quadrants hold the curve's first and last quarters, each
        // the whole curve reflected across a diagonal: across y = x on the
        // left, across the anti-diagonal on the right. The upper quarters are
        // translated copies and need no change of frame.
        if (!upper) {
            if (right) {
                x = ~x;
                y = ~y;
            }
            const uint32_t t = x;
            x = y;
            y = t;
        }
    }
    return index;
}

#undef CUGEO_GEOMETRY_CUDA_HILBERT_HD

}  // namespace cugeo_geometry_cuda::geometry::hilbert_code
