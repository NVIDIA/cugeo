// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Nearest ranking follows contracts/point-region-nearest.md with the pair
// distance band 2^-45 S + 2^-510 from contracts/distance-pairs.md.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nearest_ranking {

struct Counts {
    uint64_t reordered = 0, cut = 0;
};

// Rows retain (query, distance, target) order. Targets may cross the captured
// k cut only within its distance band; otherwise separated distances keep
// the captured ordering. Mismatches throw std::runtime_error naming what/row.
template <class Got, class Wanted, class Band>
void check(const std::vector<Got>& got, const std::vector<Wanted>& wanted,
           const std::map<std::pair<uint64_t, uint64_t>, double>& reference, const Band& band,
           const std::string& what, Counts& counts) {
    const auto expect = [](bool condition, const std::string& message) {
        if (!condition) throw std::runtime_error(message);
    };
    expect(got.size() == wanted.size(), what + ": " + std::to_string(got.size()) +
                                            " rows, PostGIS ranks " +
                                            std::to_string(wanted.size()));
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto& g = got[i];
        const auto row = what + " row " + std::to_string(i) + " (query " +
                         std::to_string(g.query) + ", target " + std::to_string(g.target) + ")";
        expect(g.query == wanted[i].query, row + ": query order");
        const auto found = reference.find({g.query, g.target});
        expect(found != reference.end(), row + ": PostGIS ranks it NULL");
        const double width = band(g.query, g.target);
        char values[96];
        std::snprintf(values, sizeof(values), ": distance %a, PostGIS %a", g.distance,
                      found->second);
        expect(std::fabs(g.distance - found->second) <= width, row + values);
        counts.reordered += g.target != wanted[i].target;
        if (i + 1 < got.size() && got[i + 1].query == g.query) {
            const auto& next = got[i + 1];
            expect(g.distance < next.distance ||
                       (g.distance == next.distance && g.target < next.target),
                   row + ": published order");
            expect(found->second <= reference.at({next.query, next.target}) +
                                        std::fmax(width, band(next.query, next.target)),
                   row + ": PostGIS order");
        }
        const auto same_query = [&](const Wanted& w) { return w.query == g.query; };
        if (std::none_of(wanted.begin(), wanted.end(), [&](const Wanted& w) {
                return same_query(w) && w.target == g.target;
            })) {
            ++counts.cut;
            const auto& last = *std::find_if(wanted.rbegin(), wanted.rend(), same_query);
            expect(std::fabs(found->second - last.distance) <=
                       std::fmax(width, band(last.query, last.target)),
                   row + ": across the k cut");
        }
    }
}

}  // namespace nearest_ranking
