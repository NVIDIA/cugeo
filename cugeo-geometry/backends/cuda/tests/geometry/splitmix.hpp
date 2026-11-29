// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: splitmix64, the seeded generator of test and benchmark inputs that do
// not depend on the platform's random generators.
// Does not own: any generated row.

#include <cstdint>

namespace generated_rows {

struct Random {
    uint64_t state;
    double next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return double((z ^ (z >> 31)) >> 11) * 0x1p-53;
    }
    double range(double low, double high) { return low + (high - low) * next(); }
};

}  // namespace generated_rows
