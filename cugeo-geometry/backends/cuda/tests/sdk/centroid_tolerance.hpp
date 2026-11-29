// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Compare the largest ordinate error in units of K max(1, M)
// (contracts/geometry-functions.md, CENTROID). Captured SQL answers also
// allow the reference's sequential rounding bound.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace centroid_tolerance {

constexpr double kCentroidRelative = 1e-13;
// Past this reference rounding bound a row is graded against the exact
// centroid only (the contract's reference rounding divergence).
constexpr double kReferenceCap = 5e-11;

using Vertices = std::vector<std::pair<double, double>>;
// A row's parts, each its sequences; in an areal row the first sequence of
// a part is its shell and the others its holes.
using Parts = std::vector<std::vector<Vertices>>;

// max(1, M) and K of a row, kept apart so that no product of them overflows.
struct Scale {
    double floor = 1.0, k = 1.0;
};

inline Scale scale(const Parts& parts, bool areal) {
    Scale s;
    for (const auto& part : parts)
        for (const auto& sequence : part)
            for (const auto& [x, y] : sequence) s.floor = std::max({s.floor, std::fabs(x), std::fabs(y)});
    if (!areal) return s;
    // Ring areas relative to each ring's first vertex, in units of `floor`,
    // so no product overflows; K is a ratio of areas and keeps no unit.
    double total = 0.0, absolute = 0.0;
    for (const auto& part : parts)
        for (std::size_t r = 0; r < part.size(); ++r) {
            const auto& ring = part[r];
            double twice = 0.0;
            for (std::size_t k = 0; k + 1 < ring.size(); ++k) {
                const double x0 = ring[k].first / s.floor - ring[0].first / s.floor;
                const double y0 = ring[k].second / s.floor - ring[0].second / s.floor;
                const double x1 = ring[k + 1].first / s.floor - ring[0].first / s.floor;
                const double y1 = ring[k + 1].second / s.floor - ring[0].second / s.floor;
                twice += x0 * y1 - x1 * y0;
            }
            total += r == 0 ? std::fabs(twice) : -std::fabs(twice);
            absolute += std::fabs(twice);
        }
    if (total != 0.0) s.k = absolute / std::fabs(total);
    return s;
}

// +inf when an ordinate of either point is not finite, or K is not.
inline double deviation(double got_x, double got_y, double want_x, double want_y, const Scale& s) {
    double worst = 0.0;
    for (const auto& [got, want] : {std::pair{got_x, want_x}, std::pair{got_y, want_y}}) {
        if (!std::isfinite(got) || !std::isfinite(want) || !std::isfinite(s.k))
            return std::numeric_limits<double>::infinity();
        const double d = std::fabs(got / s.floor - want / s.floor) / s.k;
        if (!(d <= worst)) worst = d;
    }
    return worst;
}

// (n - 1) u accounts for the SQL oracle's sequential sum of n terms.
inline double reference_rounding(std::size_t vertices) {
    return double(vertices > 1 ? vertices - 1 : 0) * 0x1p-53;
}

}  // namespace centroid_tolerance
