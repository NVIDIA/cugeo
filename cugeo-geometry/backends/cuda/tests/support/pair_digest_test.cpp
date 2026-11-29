// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cuda::test_support::pair_digest: the values of the
// 64-bit FNV-1a hash over each pair's two words, low byte first, computed
// independently (an arbitrary-precision model that reproduces the published
// FNV-1a 64 vector of "a", 0xaf63dc4c8601ec8c); the empty sequence's offset
// basis; and a different value for the same pairs in another order.
#include "cugeo_geometry_cuda_test_support/pair_digest.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace {
using cugeo::geometry::cuda::test_support::pair_digest;
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;

void expect(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
}  // namespace

int main() {
    expect(pair_digest({}) == 0xcbf29ce484222325ull, "the empty sequence hashes to the offset basis");
    expect(pair_digest({{0, 0}}) == 0x88201fb960ff6465ull, "one zero pair");
    expect(pair_digest({{1, 2}, {3, 4}}) == 0x898f7e1ce6964921ull, "two pairs");
    expect(pair_digest({{3, 4}, {1, 2}}) == 0x8844a625f81010a1ull, "two pairs in the other order");
    expect(pair_digest(Pairs{{UINT64_MAX, 0x0123456789abcdefull}}) == 0xc2b5fbc5675657edull,
           "every byte of both words");
    std::puts("pair_digest: 5 checks passed");
    return 0;
}
