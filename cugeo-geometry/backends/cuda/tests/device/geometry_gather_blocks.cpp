// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_cpp_gather_blocks (src/device/geometry_gather.h), the grid every
// gather pass launches: ceil(n / 256) blocks, at least 1 and at most 4096,
// including at n == UINT64_MAX, the saturated part bound of a gather's
// empty-part pass. Host only.
#include "src/device/geometry_gather.h"

#include <cstdint>
#include <cstdio>

int main() {
    struct Case {
        uint64_t items;
        unsigned blocks;
    };
    const Case cases[] = {{0, 1},         {1, 1},          {256, 1},
                          {257, 2},       {1000000, 3907}, {4096 * 256, 4096},
                          {4096 * 256 + 1, 4096}, {UINT64_MAX - 255, 4096}, {UINT64_MAX, 4096}};
    int failed = 0;
    for (const auto& c : cases) {
        const auto blocks = cugeo_geometry_cuda_cpp_gather_blocks(c.items);
        if (blocks != c.blocks) {
            std::fprintf(stderr, "gather blocks(%llu) = %u, expected %u\n",
                         static_cast<unsigned long long>(c.items), blocks, c.blocks);
            failed = 1;
        }
    }
    const uint64_t limit = uint64_t(1) << 63;
    const uint64_t extents[] = {0, 1, limit - 2, limit - 1, limit, UINT64_MAX};
    const cugeo_geometry_cuda_cpp_wkb_gather_sum sum;
    for (auto a : extents) for (auto b : extents) for (auto c : extents) {
        const auto wide = __uint128_t(a) + b + c;
        const auto expected = wide >= limit ? limit : uint64_t(wide);
        const auto left = sum(sum({a, c}, {b, b}), {c, a});
        const auto right = sum({a, c}, sum({b, b}, {c, a}));
        if (left.bytes != expected || left.exceptions != expected ||
            right.bytes != expected || right.exceptions != expected) {
            std::fputs("private WKB gather checked associative sum failed\n", stderr);
            failed = 1;
        }
    }
    if (!failed) std::puts("geometry gather blocks and 216 checked sums: ok");
    return failed;
}
