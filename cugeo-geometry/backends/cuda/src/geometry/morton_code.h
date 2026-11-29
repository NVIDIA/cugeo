// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::morton_code {

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_MORTON_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_MORTON_HD
#endif

struct Coordinates {
    uint32_t x;
    uint32_t y;
};

struct Range {
    uint64_t first;
    uint64_t last;
};

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr bool valid_depth(uint32_t depth) noexcept {
    return depth <= 32;
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr uint64_t spread32(uint32_t value) noexcept {
    uint64_t bits = value;
    bits = (bits | (bits << 16)) & UINT64_C(0x0000ffff0000ffff);
    bits = (bits | (bits << 8)) & UINT64_C(0x00ff00ff00ff00ff);
    bits = (bits | (bits << 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    bits = (bits | (bits << 2)) & UINT64_C(0x3333333333333333);
    bits = (bits | (bits << 1)) & UINT64_C(0x5555555555555555);
    return bits;
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr uint32_t compact32(uint64_t value) noexcept {
    value &= UINT64_C(0x5555555555555555);
    value = (value | (value >> 1)) & UINT64_C(0x3333333333333333);
    value = (value | (value >> 2)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    value = (value | (value >> 4)) & UINT64_C(0x00ff00ff00ff00ff);
    value = (value | (value >> 8)) & UINT64_C(0x0000ffff0000ffff);
    value = (value | (value >> 16)) & UINT64_C(0x00000000ffffffff);
    return static_cast<uint32_t>(value);
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr uint64_t encode(uint32_t x,
                                          uint32_t y) noexcept {
    return spread32(x) | (spread32(y) << 1);
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr Coordinates decode(uint64_t code) noexcept {
    return {compact32(code), compact32(code >> 1)};
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr uint64_t child(uint64_t prefix,
                                         uint32_t quadrant) noexcept {
    return (prefix << 2) | (quadrant & 3u);
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr uint64_t parent(uint64_t prefix) noexcept {
    return prefix >> 2;
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr uint64_t low_mask(uint32_t bits) noexcept {
    return bits >= 64 ? UINT64_MAX
                      : (bits ? (uint64_t{1} << bits) - 1 : 0);
}

// Prefix bits occupy the low 2*depth bits in root-to-leaf order. Returning an
// inclusive interval avoids an unrepresentable 2^64 end sentinel for the root
// of a depth-32 tree.
CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr Range prefix_range(uint64_t prefix,
                                             uint32_t depth,
                                             uint32_t maximum_depth) noexcept {
    if (!valid_depth(depth) || !valid_depth(maximum_depth) ||
        depth > maximum_depth)
        return {1, 0};
    const uint32_t suffix_bits = 2 * (maximum_depth - depth);
    if (suffix_bits == 64) return {0, UINT64_MAX};
    const uint64_t first = prefix << suffix_bits;
    return {first, first | low_mask(suffix_bits)};
}

CUGEO_GEOMETRY_CUDA_MORTON_HD constexpr bool contains(Range range,
                                        uint64_t code) noexcept {
    return range.first <= code && code <= range.last;
}

#undef CUGEO_GEOMETRY_CUDA_MORTON_HD

}  // namespace cugeo_geometry_cuda::geometry::morton_code
