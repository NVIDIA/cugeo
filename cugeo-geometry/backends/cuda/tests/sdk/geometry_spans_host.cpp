// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_members_fixture.hpp"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const char *contract) {
    if (!value)
        throw std::runtime_error(contract);
}

void wkb_span_differences() {
    const std::array<int64_t, 2> offsets{0, 3};
    const std::array<uint8_t, 3> payload{1, 2, 3}, changed{1, 2, 4};
    const std::array<uint64_t, 1> claims{0}, changed_claims{1};
    cugeo_geometry_cuda_geometry_desc want{};
    want.wkb_offsets = offsets.data();
    want.wkb_offsets_bytes = sizeof(offsets);
    want.wkb_payload = payload.data();
    want.wkb_payload_bytes = payload.size();
    want.wkb_nan_points = claims.data();
    want.wkb_nan_points_bytes = sizeof(claims);
    auto got = want;
    require(region_members::span_difference(want, got).empty(), "identical host storage spans");
    got.wkb_offsets_bytes -= sizeof(int64_t);
    require(region_members::span_difference(want, got) == "wkb_offsets", "WKB offset extent mismatch");
    got = want;
    got.wkb_payload = changed.data();
    require(region_members::span_difference(want, got) == "wkb_payload", "WKB payload byte mismatch");
    got = want;
    got.wkb_nan_points = changed_claims.data();
    require(region_members::span_difference(want, got) == "wkb_nan_points", "WKB logical claim mismatch");
    got = want;
    require(region_members::span_difference(want, got).empty(), "restored complete host storage spans");
}
} // namespace

int main() {
    try {
        wkb_span_differences();
        std::cout << "host geometry span comparison PASS\n";
    } catch (const std::exception &error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
