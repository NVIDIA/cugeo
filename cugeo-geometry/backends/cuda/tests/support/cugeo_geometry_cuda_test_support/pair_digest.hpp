// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// pair_digest: the 64-bit FNV-1a hash of pairs of 64-bit words, taken over
// each pair's first word then its second, each word's eight bytes from the
// least significant, in the order the pairs are given. A test prints it beside
// its totals so that the answers of two builds can be compared without
// printing every pair; a caller whose pairs have no defined order sorts them
// first. The empty sequence hashes to the FNV-1a offset basis.
#include <cstdint>
#include <utility>
#include <vector>

namespace cugeo::geometry::cuda::test_support {

inline uint64_t pair_digest(const std::vector<std::pair<uint64_t, uint64_t>>& pairs) {
    uint64_t hash = 14695981039346656037ull;
    for (const auto& pair : pairs)
        for (const auto word : {pair.first, pair.second})
            for (int byte = 0; byte < 8; ++byte) {
                hash ^= (word >> (8 * byte)) & 0xff;
                hash *= 1099511628211ull;
            }
    return hash;
}

}  // namespace cugeo::geometry::cuda::test_support
