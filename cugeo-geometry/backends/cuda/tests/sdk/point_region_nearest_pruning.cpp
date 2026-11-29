// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Nearest-cursor traversal and refinement pruning against the host brute
// force. Owns: padding-subtree visit bounds over a non-power-of-two target
// count, exact k-nearest rows for large many-vertex polygons (Points inside,
// inside the box but outside, and far away; k in {1, 5, 33}; tied
// duplicates), the refinement work bound for far Points, and byte-identical
// output across query tiles narrower than the query set and across work
// quanta. Does not own cursor lifecycle, paging or telemetry contracts
// (point_region_nearest.cpp) or KNN bound certificates.
#include "point_region_nearest_fixture.hpp"
#include "nearest_point_tile.hpp"

#include <algorithm>
#include <cfloat>
#include <random>

namespace {

constexpr double kPi = 3.14159265358979323846;

// A star-shaped ring: `vertices` spokes at increasing angles, radii drawn in
// [inner, 1] * radius, so the ring is simple and has deep concavities whose
// points lie inside the bounding box but outside the polygon.
Ring star(std::mt19937_64& random, double cx, double cy, double radius,
          int vertices, double inner) {
    std::uniform_real_distribution<double> spoke(inner, 1.0);
    Ring ring;
    ring.reserve(vertices + 1);
    for (int i = 0; i < vertices; ++i) {
        const double angle = 2.0 * kPi * double(i) / double(vertices);
        const double r = radius * spoke(random);
        ring.emplace_back(cx + r * std::cos(angle), cy + r * std::sin(angle));
    }
    ring.push_back(ring.front());
    return ring;
}

Ring circle(double cx, double cy, double radius, int vertices) {
    Ring ring;
    for (int i = 0; i < vertices; ++i) {
        const double angle = 2.0 * kPi * double(i) / double(vertices);
        ring.emplace_back(cx + radius * std::cos(angle),
                          cy + radius * std::sin(angle));
    }
    ring.push_back(ring.front());
    return ring;
}

struct Expected {
    double distance;
    uint64_t target;
};

// The k nearest eligible targets of every Point in (distance, target) order.
std::vector<std::vector<Expected>> brute_top_k(
    const std::vector<RegionRow>& rows, const std::vector<PointRow>& points,
    uint64_t k) {
    std::vector<std::vector<Expected>> output(points.size());
    const auto distances = measured(points, rows);
    for (size_t query = 0; query < points.size(); ++query) {
        if (points[query].state != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        auto& all = output[query];
        for (uint64_t target = 0; target < rows.size(); ++target)
            if (rows[target].state == CUGEO_GEOMETRY_CUDA_NONEMPTY)
                all.push_back({distances[query * rows.size() + target], target});
        std::sort(all.begin(), all.end(),
                  [](const Expected& a, const Expected& b) {
                      return a.distance < b.distance ||
                             (a.distance == b.distance && a.target < b.target);
                  });
        if (all.size() > k) all.resize(k);
    }
    return output;
}

struct Run {
    std::vector<Row> rows;
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry;
};

Run nearest(Handles& handles, uint64_t count, uint64_t k) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto cursor_request = request(handles, 0, count, k);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "pruning cursor create");
    Run run;
    run.rows = drain(cursor, 64, 1ull << 31);
    run.telemetry = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             cursor, &run.telemetry, &diagnostic),
         diagnostic, "pruning telemetry");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    return run;
}

void expect_rows(const std::vector<Row>& rows,
                 const std::vector<std::vector<Expected>>& expected,
                 const std::string& at) {
    uint64_t total = 0;
    for (const auto& query : expected) total += query.size();
    expect(rows.size() == total, at + ": emitted " +
                                     std::to_string(rows.size()) +
                                     " rows, brute force " +
                                     std::to_string(total));
    uint64_t row = 0;
    for (uint64_t query = 0; query < expected.size(); ++query)
        for (uint64_t rank = 0; rank < expected[query].size(); ++rank, ++row) {
            const auto& want = expected[query][rank];
            const auto& got = rows[row];
            expect(got.query == query && got.target == want.target &&
                       bits(got.distance) == bits(want.distance),
                   at + ": query " + std::to_string(query) + " rank " +
                       std::to_string(rank) + " got target " +
                       std::to_string(got.target) + " distance " +
                       std::to_string(got.distance) + ", brute force " +
                       std::to_string(want.target) + " " +
                       std::to_string(want.distance));
        }
}

// 4097 unit squares on a grid: the prepared tree has 8192 leaf slots, so the
// root's right subtree holds one target and 4095 padding leaves. Its spine
// boxes are that target's box, so a Point there reaches the padding nodes,
// whose empty boxes prove nothing. Visits must stay near the tree height per
// retained target rather than grow with the padding.
void padding_subtrees_are_not_walked() {
    std::vector<RegionRow> rows;
    constexpr int side = 64;
    for (int i = 0; i < side * side; ++i) {
        const double x = 2.0 * (i % side), y = 2.0 * (i / side);
        rows.push_back(polygon(rectangle(x, y, x + 1.0, y + 1.0)));
    }
    rows.push_back(polygon(rectangle(130.0, 130.0, 131.0, 131.0)));
    std::mt19937_64 random(0x70616464ULL);
    std::uniform_real_distribution<double> near(128.0, 133.0);
    std::uniform_real_distribution<double> anywhere(-4.0, 134.0);
    std::vector<PointRow> points;
    for (int i = 0; i < 64; ++i) points.push_back({near(random), near(random)});
    for (int i = 0; i < 64; ++i)
        points.push_back({anywhere(random), anywhere(random)});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024);
    for (const uint64_t k : {1ull, 5ull}) {
        const auto run = nearest(handles, points.size(), k);
        expect_rows(run.rows, brute_top_k(rows, points, k),
                    "padding k=" + std::to_string(k));
        const auto per_query =
            run.telemetry.tree_node_visits / uint64_t(points.size());
        std::cout << "padding k=" << k << " tree node visits per query "
                  << per_query << '\n';
        // The padding forest alone is 8190 nodes.
        expect(per_query < 1000,
               "nearest traversal walked padding subtrees: " +
                   std::to_string(per_query) + " visits per query");
    }
}

struct LargeFixture {
    std::vector<RegionRow> rows;
    std::vector<PointRow> points;
};

// Large stars (up to 20,000 edges), one with a hole, a MultiPolygon of
// stars, a tied duplicate, NULL and EMPTY rows and small squares; 1,003 rows
// in all. Points sit inside stars, in their concavities (inside the box,
// outside the polygon), inside the hole, and far away.
LargeFixture large_polygons() {
    std::mt19937_64 random(0x7374617273ULL);
    LargeFixture f;
    struct Spec {
        double x, y, r;
        int vertices;
    };
    const Spec specs[] = {{0, 0, 40, 20000}, {120, 10, 30, 8000},
                          {-90, 70, 25, 4000}, {60, -110, 35, 12000},
                          {-60, -60, 15, 2000}};
    for (const auto& s : specs)
        f.rows.push_back(polygon(star(random, s.x, s.y, s.r, s.vertices, 0.3)));
    // A star with a hole around its centre.
    f.rows.push_back(polygon(star(random, 200, 200, 30, 6000, 0.6),
                             {circle(200, 200, 8, 3000)}));
    f.rows.push_back(multipolygon({star(random, -200, 150, 10, 3000, 0.4),
                                   star(random, -170, 150, 10, 3000, 0.4),
                                   star(random, -185, 180, 10, 3000, 0.4)}));
    f.rows.push_back(f.rows[1]);  // tie with row 1
    f.rows.push_back(null_polygon());
    f.rows.push_back(empty_polygon());
    std::uniform_real_distribution<double> field(-300.0, 300.0);
    while (f.rows.size() < 1003) {
        const double x = field(random), y = field(random);
        f.rows.push_back(polygon(rectangle(x, y, x + 0.5, y + 0.5)));
    }

    std::uniform_real_distribution<double> unit(0.0, 1.0);
    for (int i = 0; i < 24; ++i) {
        const auto& s = specs[i % 5];
        // Inside: well within the inner radius.
        const double a = 2.0 * kPi * unit(random);
        const double inside = 0.25 * s.r * unit(random);
        f.points.push_back(
            {s.x + inside * std::cos(a), s.y + inside * std::sin(a)});
        // Concavity band: between the inner and outer radii, often outside.
        const double band = s.r * (0.35 + 0.6 * unit(random));
        f.points.push_back({s.x + band * std::cos(a), s.y + band * std::sin(a)});
    }
    for (int i = 0; i < 8; ++i) {
        const double a = 2.0 * kPi * unit(random);
        f.points.push_back({200 + 5 * std::cos(a), 200 + 5 * std::sin(a)});
    }
    for (int i = 0; i < 16; ++i)
        f.points.push_back({1.0e4 * (unit(random) - 0.5) + 2000.0,
                            1.0e4 * (unit(random) - 0.5) - 3000.0});
    f.points.push_back({0, 0, CUGEO_GEOMETRY_CUDA_NULL});
    return f;
}

void large_polygons_match_brute_force() {
    const auto f = large_polygons();
    auto handles = prepare(HostPoints(f.points), HostRegions(f.rows),
                           1ull << 30, 4326, 4326, 1024, 1024);
    for (const uint64_t k : {1ull, 5ull, 33ull}) {
        const auto run = nearest(handles, f.points.size(), k);
        expect_rows(run.rows, brute_top_k(f.rows, f.points, k),
                    "large polygons k=" + std::to_string(k));
        std::cout << "large polygons k=" << k << " visits "
                  << run.telemetry.tree_node_visits << " refinements "
                  << run.telemetry.refinement_pairs << " launches "
                  << run.telemetry.cursor_launches << '\n';
    }
}

// A Point far to the right of a 20,000-edge star. It lies outside the
// star's box, so the membership walk is skipped, and an edge block's pruning
// box spans from its part's xmin to the block's xmax and y range, so every
// block whose xmax lies left of the nearest edge is beyond the running
// minimum. The refinement costs superblock skips rather than 20,000 metric
// steps. At the effective work quantum of 8 steps per launch, the membership
// walk alone costs over 600 launches.
void far_refinement_skips_edge_runs() {
    std::mt19937_64 random(0x666172ULL);
    std::vector<RegionRow> rows{polygon(star(random, 0, 0, 40, 20000, 0.3)),
                                polygon(rectangle(500, 500, 501, 501))};
    std::vector<PointRow> points{{400.0, 30.0}};
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 29,
                           4326, 4326, 1);
    const auto run = nearest(handles, 1, 2);
    expect_rows(run.rows, brute_top_k(rows, points, 2), "far refinement");
    std::cout << "far refinement launches " << run.telemetry.cursor_launches
              << '\n';
    expect(run.telemetry.cursor_launches < 100,
           "far refinement walked every edge: " +
               std::to_string(run.telemetry.cursor_launches) + " launches");
}

// Query tiles of 1 and 7 lanes over 89 Points, and work quanta that suspend
// lanes mid-descent and mid-refinement, must emit the brute-force rows.
void narrow_tiles_and_small_quanta() {
    const auto f = large_polygons();
    for (const uint64_t tile : {1ull, 7ull}) {
        for (const uint64_t work : {1ull, 1024ull}) {
            auto handles = prepare(HostPoints(f.points), HostRegions(f.rows),
                                   1ull << 30, 4326, 4326, work, tile);
            for (const uint64_t k : {5ull, 33ull}) {
                const auto run = nearest(handles, f.points.size(), k);
                expect_rows(run.rows, brute_top_k(f.rows, f.points, k),
                            "tile " + std::to_string(tile) + " work " +
                                std::to_string(work) + " k=" +
                                std::to_string(k));
                expect(run.telemetry.query_tiles ==
                           (f.points.size() + tile - 1) / tile,
                       "narrow tile did not split the query set");
            }
        }
    }
}

}  // namespace

int main() {
    try {
        padding_subtrees_are_not_walked();
        large_polygons_match_brute_force();
        far_refinement_skips_edge_runs();
        narrow_tiles_and_small_quanta();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "nearest pruning matches the brute force\n";
    return 0;
}
