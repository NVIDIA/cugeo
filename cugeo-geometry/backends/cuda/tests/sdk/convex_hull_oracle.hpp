// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: a host model of ST_ConvexHull's vertices and their order
// (contracts/geometry-functions.md, CONVEX_HULL) for points whose
// coordinates are integers of magnitude below 2^62, with orientation exact in
// 128-bit integers: the oracle of the hull throughput benchmark and the
// convex hull capacity test.
// Does not own: which points a row contributes (the caller passes them) or
// the comparison with an SDK result.

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

namespace convex_hull_oracle {

using Points = std::vector<std::array<double, 2>>;

// Positions in `p` of its hull's vertices, each distinct point by its first
// position: none for no point; one point; two distinct points in input order;
// the two ends of collinear points, the lowest (least Y, then least X)
// first; else the strict extreme points clockwise from the lowest, the ring
// not closed. Andrew's monotone chain.
inline std::vector<uint64_t> hull(const Points& p) {
    std::vector<uint64_t> order(p.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
        return p[a][0] != p[b][0] ? p[a][0] < p[b][0] : p[a][1] < p[b][1];
    });
    order.erase(std::unique(order.begin(), order.end(),
                            [&](uint64_t a, uint64_t b) { return p[a] == p[b]; }),
                order.end());
    if (order.size() <= 2) {
        std::sort(order.begin(), order.end());
        return order;
    }
    const auto turn = [&](uint64_t a, uint64_t b, uint64_t c) {
        const auto i = [](double v) { return __int128(int64_t(v)); };
        const __int128 value = (i(p[b][0]) - i(p[a][0])) * (i(p[c][1]) - i(p[a][1])) -
                               (i(p[b][1]) - i(p[a][1])) * (i(p[c][0]) - i(p[a][0]));
        return value > 0 ? 1 : (value < 0 ? -1 : 0);
    };
    std::vector<uint64_t> ccw;
    for (int pass = 0; pass < 2; ++pass) {
        const uint64_t floor = ccw.size() + 1;
        for (uint64_t k = 0; k < order.size(); ++k) {
            const uint64_t q = pass == 0 ? order[k] : order[order.size() - 1 - k];
            if (pass == 1 && k == 0) continue;
            while (ccw.size() >= (pass == 0 ? 2 : floor) &&
                   turn(ccw[ccw.size() - 2], ccw.back(), q) <= 0)
                ccw.pop_back();
            ccw.push_back(q);
        }
    }
    ccw.pop_back();
    const auto lower = [&](uint64_t a, uint64_t b) {
        return p[a][1] < p[b][1] || (p[a][1] == p[b][1] && p[a][0] < p[b][0]);
    };
    if (ccw.size() == 2) {
        if (lower(ccw[1], ccw[0])) std::swap(ccw[0], ccw[1]);
        return ccw;
    }
    uint64_t low = 0;
    for (uint64_t k = 1; k < ccw.size(); ++k)
        if (lower(ccw[k], ccw[low])) low = k;
    std::vector<uint64_t> ring;
    for (uint64_t k = 0; k < ccw.size(); ++k)
        ring.push_back(ccw[(low + ccw.size() - k) % ccw.size()]);
    return ring;
}

}  // namespace convex_hull_oracle
