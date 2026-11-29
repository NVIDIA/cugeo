// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/proximity_morton.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace pm = cugeo_geometry_cuda::proximity_morton;
using cugeo_geometry_cuda::geometry::morton_code::decode;
using cugeo_geometry_cuda::geometry::morton_code::encode;

}  // namespace

int main() {
    std::mt19937_64 rng(7);
    constexpr uint32_t top = (1u << 29) - 1;
    uint64_t checks = 0, failures = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        const uint32_t wx = 1 + rng() % 48, wy = 1 + rng() % 48;
        uint32_t x0, y0;
        switch (trial % 5) {
            case 0:  // Upper corner of the plane.
                x0 = top - (wx - 1);
                y0 = top - (wy - 1);
                break;
            case 1:  // Low x, high y.
                x0 = 0;
                y0 = top - (wy - 1);
                break;
            case 2:  // Straddles bit 28 on both axes.
                x0 = (1u << 28) - wx / 2;
                y0 = (1u << 28) - wy / 2;
                break;
            default:
                x0 = rng() % (top - wx);
                y0 = rng() % (top - wy);
        }
        const uint32_t x1 = x0 + wx - 1, y1 = y0 + wy - 1;
        const uint32_t cls = rng() % 64;
        // class_key takes 32-bit quantized coordinates; the codes keep the
        // top 29 bits of each axis.
        const uint64_t low = pm::class_key(cls, x0 << 3, y0 << 3);
        const uint64_t high = pm::class_key(cls, x1 << 3, y1 << 3);
        const uint64_t lo = low & pm::code_mask, hi = high & pm::code_mask;
        std::vector<uint64_t> inside;
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x) inside.push_back(encode(x, y));
        std::sort(inside.begin(), inside.end());
        const auto test = [&](uint64_t code) {
            if (code < lo || code > hi) return;
            const auto cell = decode(code);
            const bool in = cell.x >= x0 && cell.x <= x1 && cell.y >= y0 &&
                            cell.y <= y1;
            ++checks;
            if (pm::code_in_box(code, lo, hi) != in) {
                if (failures < 10)
                    std::printf("code_in_box code %llx low %llx high %llx\n",
                                (unsigned long long)code,
                                (unsigned long long)low,
                                (unsigned long long)high);
                ++failures;
                return;
            }
            if (in) return;
            const auto next =
                std::upper_bound(inside.begin(), inside.end(), code);
            const uint64_t expect = next == inside.end() ? UINT64_MAX : *next;
            const uint64_t got = pm::bigmin(code, lo, hi);
            if (got != expect) {
                if (failures < 10)
                    std::printf(
                        "bigmin code %llx low %llx high %llx got %llx "
                        "expect %llx\n",
                        (unsigned long long)code, (unsigned long long)low,
                        (unsigned long long)high, (unsigned long long)got,
                        (unsigned long long)expect);
                ++failures;
            }
        };
        for (int k = 0; k < 200; ++k) test(lo + rng() % (hi - lo + 1));
        for (const auto code : inside) {
            test(code + 1);
            test(code - 1);
            test(code + 2);
        }
        test(lo);
        test(hi);
    }
    std::printf("proximity morton bigmin29: %llu checks, %llu failures\n",
                (unsigned long long)checks, (unsigned long long)failures);
    // Reject vacuous probe sets whose intervals contain no sampled codes.
    return failures != 0 || checks < 10000000;
}
