// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geography_wkb_fixture.hpp"

#include <algorithm>
#include <string_view>

using namespace geography_wkb_fixture;

namespace {

// Integrate the WGS84 meridian metric independently of the device inverse.
long double meridian(double from, double to) {
    const long double pi = std::acos(-1.L), f = 1.L / 298.257223563L, e2 = f * (2 - f);
    const long double a = from * pi / 180, b = to * pi / 180;
    auto radius = [&](long double phi) {
        const long double s = std::sin(phi), w = 1 - e2 * s * s;
        return 6378137.L * (1 - e2) / (w * std::sqrt(w));
    };
    auto integral = [&](unsigned panels) {
        const long double h = (b - a) / panels;
        long double sum = radius(a) + radius(b);
        for (unsigned i = 1; i < panels; ++i) sum += (i % 2 ? 4 : 2) * radius(a + i * h);
        return sum * h / 3;
    };
    long double previous = integral(2);
    for (unsigned panels = 4;; panels *= 2) {
        const long double current = integral(panels);
        if (std::fabs(current - previous) < 1e-9L) return std::fabs(current);
        previous = current;
    }
}

Geometry encoded(Fixture& f, cugeo_geometry_cuda_geometry* packed, uint64_t count) {
    WkbColumn column;
    for (const auto& record : exported(f, packed, count))
        column.append(record ? bytes(*record) : Bytes{}, record ? wire::decode(record->c_str()) : wire::Row{});
    return column.make(f, 4326);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view layout = argc == 2 ? argv[1] : "";
    if (argc != 1 && (layout != "packed" && layout != "wkb")) {
        std::cerr << "expected packed or wkb test layout\n";
        return 2;
    }
    Fixture f;
    struct Case { const char* left; const char* right; double from, to; };
    // Latitude bounds exclude the distant components. A shared meridian attains
    // the lower bound on the retained component, including an equator interior.
    const std::vector<Case> cases{
        {"POINT(0 12)", "MULTILINESTRING((100 65,105 66),(-1 0,1 0),(130 70,131 71))", 0, 12},
        {"LINESTRING(-42 25,-42 44)", "MULTILINESTRING((100 -60,101 -55),(-42 46,-42 60),(120 70,121 75))", 44, 46},
        {"POINT(180 -12)", "MULTILINESTRING((100 65,105 66),(179 0,-179 0),(130 70,131 71))", -12, 0},
        {"LINESTRING(13 80,13 81)", "MULTILINESTRING((100 -60,101 -55),(13 82,13 83))", 81, 82},
        {"LINESTRING(179 0,-179 0)", "LINESTRING(179 1,179 2)", 0, 1},
        {"LINESTRING(0 0,0 0)", "LINESTRING(0 1,0 1)", 0, 1},
        {"LINESTRING(0 0,0 1)", "LINESTRING(0 1,0 2)", 1, 1},
        {"MULTIPOINT((0 1),(20 0))", "MULTILINESTRING((-5 0,5 0),(20.994 0,20.994 0))", 0, 1},
        {"LINESTRING(-3 14,-1 13,0 12,1 13,3 14)", "LINESTRING(-3 0,-1 0,1 0,3 0)", 0, 12},
    };
    std::vector<std::optional<std::string>> left, right;
    std::vector<long double> expected;
    for (const auto& row : cases) {
        left.emplace_back(row.left); right.emplace_back(row.right);
        expected.push_back(meridian(row.from, row.to));
    }
    left.emplace_back(); right.emplace_back("POINT(0 0)");
    left.emplace_back("POINT EMPTY"); right.emplace_back("POINT(0 0)");
    auto a = f.decode(left), b = f.decode(right);
    auto wa = encoded(f, a.value, left.size()), wb = encoded(f, b.value, right.size());
    Pairs pairs;
    pairs.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID;
    pairs.count = left.size() + 1;
    std::vector<uint64_t> order;
    for (uint64_t i = 0; i < left.size(); ++i) order.push_back(i);
    order.push_back(0);
    pairs.left_rows = pairs.right_rows = order;
    uint64_t checked = 0;
    const auto compare = [&](auto lhs) {
        for (auto rhs : {b.value, wb.value}) {
            for (bool swap : {false, true}) {
                const auto out = swap ? f.run(rhs, lhs, pairs) : f.run(lhs, rhs, pairs);
                check(out.status, f.diagnostic);
                for (size_t i = 0; i < order.size(); ++i) {
                    const auto row = order[i];
                    expect(bool(out.valid[i]) == (row < cases.size()), "pruned row NULL/EMPTY");
                    if (!out.valid[i]) continue;
                    expect(std::isfinite(out.distances[i]) && std::fabs(out.distances[i] - expected[row]) <= 32e-6L,
                           "certified row minimum " + std::to_string(row));
                    if (expected[row] == 0) expect(out.distances[i] == 0, "exact topology zero");
                    ++checked;
                }
            }
        }
    };
    if (layout != "wkb") compare(a.value);
    if (layout != "packed") compare(wa.value);
    auto guarded = f.decode({"MULTILINESTRING((0 12,0 13),(0 0,180 0))"});
    pairs.count = 1; pairs.left_rows.reset(); pairs.right_rows.reset();
    expect(f.run(a.value, guarded.value, pairs).status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "a distant antipodal edge retains its typed guard");
    std::cout << "PASS " << checked << " modeled distances, packed/WKB, both orders, duplicates, NULL/EMPTY, antipodal guard\n";
}
