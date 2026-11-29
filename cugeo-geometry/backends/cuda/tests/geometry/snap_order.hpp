// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the tests' host statement of the snap index's order rule
// (contracts/region-union.md, "Tolerance noder"): points ordered by the
// splitmix64 finalizer of bits(x) ^ rotl(bits(y), 32), then bits(x), then
// bits(y). Does not own: the models that take representatives in this order
// (region_union_snap.cu, region_union_strategies.cu).

#include "buffer_fixture.hpp"

#include <cstdint>
#include <cstring>
#include <tuple>

namespace snap_order {

// The order key of `p`: smaller keys come first.
inline std::tuple<uint64_t, uint64_t, uint64_t> priority(buffer_fixture::P p) {
    uint64_t x, y;
    std::memcpy(&x, &p.x, 8);
    std::memcpy(&y, &p.y, 8);
    uint64_t z = x ^ (y << 32 | y >> 32);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return {z ^ (z >> 31), x, y};
}

}  // namespace snap_order
