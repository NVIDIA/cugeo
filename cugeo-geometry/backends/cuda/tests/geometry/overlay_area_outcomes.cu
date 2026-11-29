// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "region_union_harness.hpp"
#include "src/device/region_overlay.h"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace buffer_fixture;
using union_harness::TestWorkspace;
namespace ov = cugeo_geometry_cuda::overlay;
namespace ru = cugeo_geometry_cuda::region_union;

ov::GeometryColumn view(const DeviceColumn& d) {
    return {d.coordinates.data, d.row_parts.data, d.part_rings.data, d.ring_coordinates.data,
            d.states.data,      d.families.data,  d.dimensions.data, d.rows,
            d.parts,            d.rings,          d.vertices};
}

Geometry polygon(const Ring& shell) {
    Geometry g;
    g.family = 3;
    g.parts.push_back({shell});
    return g;
}

// Rows: 0 the square [0, 2]^2, 1 the square [1, 3]^2, 2 a bow tie over
// [0, 2]^2 (an invalid operand), 3 a 200-gon of radius 0.9 about (2, 2)
// (inside row 1, so every clip box keeps its 201 points),
// 4 MULTIPOLYGON(EMPTY, [0, 2]^2, EMPTY), 5 MULTIPOLYGON(EMPTY, EMPTY).
HostColumn column() {
    HostColumn h;
    h.add(polygon({{0, 0}, {0, 2}, {2, 2}, {2, 0}, {0, 0}}));
    h.add(polygon({{1, 1}, {1, 3}, {3, 3}, {3, 1}, {1, 1}}));
    h.add(polygon({{0, 0}, {2, 2}, {0, 2}, {2, 0}, {0, 0}}));
    Ring circle;
    for (int k = 0; k < 200; ++k) {
        const double a = -2 * M_PI * k / 200;
        circle.push_back({2 + 0.9 * std::cos(a), 2 + 0.9 * std::sin(a)});
    }
    circle.push_back(circle.front());
    h.add(polygon(circle));
    Geometry members = polygon({{0, 0}, {0, 2}, {2, 2}, {2, 0}, {0, 0}});
    members.family = 6;
    members.parts.insert(members.parts.begin(), Polygon{});
    members.parts.emplace_back();
    h.add(members);
    h.add(Geometry{6, {Polygon{}, Polygon{}}});
    return h;
}

struct Run {
    ov::AreaOutcome outcome;
    std::vector<double> areas;
    uint64_t caller_word = 0;
};

Run areas(const DeviceColumn& col, const std::vector<uint64_t>& left,
          const std::vector<uint64_t>& right, uint64_t max_points) {
    DeviceArray<uint64_t> l(left), r(right);
    // A run that stops leaves the later pairs' areas unwritten.
    DeviceArray<double> out(std::vector<double>(left.size(), std::nan("")));
    TestWorkspace ws;
    Run run;
    {
        cugeo_geometry_cuda::segments::Readback read(ws);
        constexpr int kCaller = ov::kFactsWords;
        const uint64_t marker = 0x5eed;
        checked(cudaMemcpy(read.word(kCaller), &marker, 8, cudaMemcpyHostToDevice), "marker");
        const ov::Operands op{view(col), view(col), l.data, r.data, left.size()};
        checked(cudaError_t(ov::intersection_areas(op, out.data, ws, run.outcome, &read,
                                                   max_points)),
                "intersection areas");
        checked(cudaDeviceSynchronize(), "intersection areas sync");
        run.caller_word = read[kCaller];
    }
    run.areas = out.host();
    return run;
}

}  // namespace

int main() {
    try {
        const HostColumn h = column();
        const DeviceColumn col(h);
        const uint64_t narrow = 64;  // under the 200-gon's curves, over every other pair's
        {
            // A failing pair before the over-wide one: it is the lowest failure.
            const Run run = areas(col, {0, 2, 0, 3, 0}, {1, 1, 1, 1, 1}, narrow);
            const auto& o = run.outcome;
            expect(o.exceeds_points && o.exceeding_row == 3, "the run stops at pair 3");
            expect(o.failed_row == 1 && o.failure == ru::kInvalidOperand,
                   "pair 1's invalid operand is the lowest failure before pair 3, got row " +
                       std::to_string(o.failed_row) + " failure " + std::to_string(o.failure));
            expect(run.areas[0] == 1.0 && run.areas[2] == 1.0 && run.areas[1] == 0.0,
                   "the pairs before pair 3 have their areas");
            expect(run.caller_word == 0x5eed, "the caller's word comes back with the reads");
        }
        {
            // The over-wide pair first: the failing pair after it is not run.
            const Run run = areas(col, {0, 3, 0, 2, 0}, {1, 1, 1, 1, 1}, narrow);
            const auto& o = run.outcome;
            expect(o.exceeds_points && o.exceeding_row == 1, "the run stops at pair 1");
            expect(o.failed_row == UINT64_MAX, "no pair before pair 1 fails");
            expect(run.areas[0] == 1.0, "pair 0 has its area");
        }
        {
            // Every pair in range: the failing pair and every area.
            const Run run = areas(col, {0, 3, 0, 2, 0}, {1, 1, 1, 1, 1},
                                  ru::Options{}.max_points);
            const auto& o = run.outcome;
            expect(!o.exceeds_points && o.exceeding_row == UINT64_MAX, "no pair is over");
            expect(o.failed_row == 3 && o.failure == ru::kInvalidOperand, "pair 3 fails");
            expect(run.areas[1] > 1.0 && run.areas[3] == 0.0 && run.areas[4] == 1.0,
                   "every other pair has its area");
        }
        {
            // EMPTY members bound no area: [0, 2]^2 and [1, 3]^2 overlap in 1.
            const Run run = areas(col, {4, 5, 1, 4}, {1, 1, 4, 5}, ru::Options{}.max_points);
            const auto& o = run.outcome;
            expect(!o.exceeds_points && o.failed_row == UINT64_MAX, "no pair fails");
            expect(run.areas[0] == 1.0 && run.areas[1] == 0.0 && run.areas[2] == 1.0 &&
                       run.areas[3] == 0.0,
                   "the pairs with EMPTY members have their other members' areas");
        }
        std::puts("overlay area outcomes: ok");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
