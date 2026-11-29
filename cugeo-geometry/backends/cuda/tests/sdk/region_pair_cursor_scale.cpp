// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: prepared Region self-join cursor exactness on rows large enough to
// span vertex blocks and superblocks, many-part rows, holes, shared edges and
// lines, against the unpruned CPU Intersects reference.
// Does not own: the cursor state-machine contract (region_pair_cursor.cpp).
#include "region_pair_cursor_fixture.hpp"

#include <cmath>

namespace {

using namespace region_pair_fixture;

// Closed axis-aligned rectangle with `per_edge` vertices on every edge.
Ring dense_rectangle(double xmin, double ymin, double xmax, double ymax, int per_edge) {
    Ring ring;
    const Point corners[] = {{xmin, ymin}, {xmax, ymin}, {xmax, ymax}, {xmin, ymax}};
    for (int edge = 0; edge < 4; ++edge) {
        const auto [ax, ay] = corners[edge];
        const auto [bx, by] = corners[(edge + 1) % 4];
        for (int i = 0; i < per_edge; ++i) {
            const double t = static_cast<double>(i) / per_edge;
            ring.emplace_back(ax + t * (bx - ax), ay + t * (by - ay));
        }
    }
    ring.push_back(ring.front());
    return ring;
}

std::vector<Ring> islands(double x0, double y0, int count, double size) {
    std::vector<Ring> out;
    for (int i = 0; i < count; ++i) {
        const double x = x0 + 4.0 * (i % 10), y = y0 + 4.0 * (i / 10);
        out.push_back(rectangle(x, y, x + size, y + size));
    }
    return out;
}

struct Bounds {
    double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
};

Bounds bounds(const Row& row) {
    Bounds out;
    for (const auto& part : row.parts)
        for (const auto& ring : part)
            for (const auto& [x, y] : ring) {
                out.xmin = std::min(out.xmin, x);
                out.ymin = std::min(out.ymin, y);
                out.xmax = std::max(out.xmax, x);
                out.ymax = std::max(out.ymax, y);
            }
    return out;
}

std::vector<Row> rows() {
    std::vector<Row> out;
    out.push_back(polygon(star(0, 0, 100, 3000, 0.25)));                 // 0
    out.push_back(polygon(star(150, 0, 60, 2500, 0.2, true)));           // 1 crosses 0
    out.push_back(polygon(dense_rectangle(200, 0, 300, 100, 1200)));     // 2
    out.push_back(polygon(dense_rectangle(300, 0, 400, 100, 700)));      // 3 shares an edge with 2
    out.push_back(polygon(dense_rectangle(400.5, 0, 500, 100, 300)));    // 4 apart from 3
    out.push_back(polygon(rectangle(-5, -5, 5, 5)));                     // 5 nested in 0
    out.push_back(polygon(star(600, 0, 80, 2000, 0.0),
                          {star(600, 0, 40, 1500, 0.0, true)}));         // 6 with a hole
    out.push_back(polygon(rectangle(595, -5, 605, 5)));                  // 7 inside the hole
    out.push_back(polygon(rectangle(635, -5, 645, 5)));                  // 8 crosses the hole ring
    out.push_back(multipolygon(islands(0, 200, 100, 1.0)));              // 9
    out.push_back(multipolygon(islands(2, 202, 100, 1.0)));              // 10 interleaved, disjoint
    auto overlapping = islands(2, 202, 39, 1.0);
    overlapping.push_back(rectangle(36.5, 236.5, 37.5, 237.5));
    out.push_back(multipolygon(std::move(overlapping)));                 // 11 meets 9 once
    out.push_back(linestring({{-200, 0}, {-50, 0}, {0, 0}}));            // 12 crosses 0
    out.push_back(linestring({{-3, -3}, {3, 3}}));                       // 13 inside 0 and 5
    out.push_back(linestring({{590, 0}, {610, 0}}));                     // 14 in the hole, meets 7
    out.push_back(multipolygon({star(0, 600, 5, 40, 0.1),
                                star(20, 20, 10, 1100, 0.1)}));          // 15 second part in 0
    out.push_back(empty_polygon());                                      // 16
    out.push_back(null_polygon());                                       // 17
    out.push_back(polygon(rectangle(-5, -5, 5, 5)));                     // 18 duplicates 5
    // 19..118: a lattice of overlapping squares, enough candidates for
    // several batches of the fixture's 64-row output bound.
    for (int i = 0; i < 100; ++i) {
        const double x = 1000.0 + i % 10, y = i / 10;
        out.push_back(polygon(rectangle(x, y, x + 1.5, y + 1.5)));
    }
    return out;
}

PairBag reference(const HostRegions& regions, const std::vector<int64_t>& keys,
                  const std::vector<uint8_t>& validity, uint64_t first, uint64_t count) {
    std::vector<Bounds> boxes;
    for (const auto& row : regions.rows) boxes.push_back(bounds(row));
    PairBag expected;
    for (uint64_t left = first; left < first + count; ++left)
        for (uint64_t right = 0; right < regions.rows.size(); ++right) {
            const auto& a = boxes[left];
            const auto& b = boxes[right];
            if (!validity[left] || !validity[right] || keys[left] >= keys[right] ||
                a.xmax < b.xmin || b.xmax < a.xmin || a.ymax < b.ymin || b.ymax < a.ymin)
                continue;
            if (reference_intersects(regions.rows[left], regions.rows[right]))
                expected.emplace(left, right);
        }
    return expected;
}

void large_rows_match_reference() {
    HostRegions regions(rows());
    std::vector<int64_t> keys{40, 70, 10, 30, 5, 90, 20, 60, 15, 80,
                              45, 25, 95, 35, 65, 55, 75, 85, 90};
    for (int64_t i = 0; i < 100; ++i) keys.push_back(1000 + (i * 37) % 100);
    std::vector<uint8_t> validity(keys.size(), 1);
    validity[4] = 0;
    const auto expected = reference(regions, keys, validity, 0, keys.size());
    const PairBag required{{0, 1}, {2, 3}, {0, 5}, {8, 6}, {11, 9}, {0, 12}, {13, 0},
                           {13, 5}, {7, 14}, {0, 15}, {13, 18}};
    for (const auto& pair : required)
        expect(expected.count(pair) == 1, "reference lacks a designed contact");
    const PairBag forbidden{{6, 7}, {10, 9}, {6, 14}, {3, 4}, {5, 18}, {18, 5}};
    for (const auto& pair : forbidden)
        expect(!expected.count(pair), "reference holds a designed non-contact");

    auto handles = prepare(regions, keys, validity);
    const auto full = request(handles.index, keys.size());
    for (const auto capacity : {uint64_t{3}, uint64_t{64}}) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index, &full, &cursor,
                                             nullptr, &diagnostic),
             diagnostic, "scale cursor create");
        expect(drain(cursor, capacity, capacity == 3) == expected,
               "large-row cursor differs from the exact CPU reference");
        auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic),
             diagnostic, "scale telemetry");
        expect(telemetry.completed_left_rows == keys.size() &&
                   telemetry.exact_match_pairs == expected.size() &&
                   telemetry.emitted_pairs == expected.size() &&
                   telemetry.refinement_pairs >= telemetry.exact_match_pairs &&
                   telemetry.bbox_candidate_pairs >= telemetry.refinement_pairs &&
                   telemetry.refinement_pairs > 2 * 64,
               "large-row cursor telemetry mismatch");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    }

    auto sliced = full;
    sliced.left_offset = 5;
    sliced.left_count = 9;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index, &sliced, &cursor,
                                         nullptr, &diagnostic),
         diagnostic, "sliced scale cursor create");
    expect(drain(cursor, 2, false) == reference(regions, keys, validity, 5, 9),
           "sliced large-row cursor differs from the exact CPU reference");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

// In-band coordinates reach 2^400, beyond FLT_MAX, where every fp32 pruning
// box saturates. Rows there must still meet by crossing, nesting, a shared
// edge and a hole, on either side of the origin.
void coordinates_beyond_float_range_match_reference() {
    std::vector<Row> rows;
    for (const double scale : {1e50, -1e50, 0x1p395}) {
        const auto box = [scale](double a, double b, double c, double d) {
            return rectangle(std::min(a, c) * scale, std::min(b, d) * scale,
                             std::max(a, c) * scale, std::max(b, d) * scale);
        };
        rows.push_back(polygon(box(1, 2, 4, 3)));                      // crosses the next
        rows.push_back(polygon(box(2, 1, 3, 4)));
        rows.push_back(polygon(box(10, 10, 20, 20), {box(12, 12, 18, 18)}));
        rows.push_back(polygon(box(14, 14, 16, 16)));                  // inside the hole
        rows.push_back(polygon(box(11, 11, 19, 11.5)));                // inside the shell
        rows.push_back(polygon(box(20, 10, 21, 11)));                  // shares an edge
        rows.push_back(linestring({{5 * scale, 2.5 * scale}, {6 * scale, 2.5 * scale}}));
    }
    HostRegions regions(rows);
    // The reference's model of the index's row-ordinal keys.
    std::vector<int64_t> keys;
    for (int64_t i = 0; i < static_cast<int64_t>(rows.size()); ++i) keys.push_back(i);
    std::vector<uint8_t> validity(keys.size(), 1);
    const auto expected = reference(regions, keys, validity, 0, keys.size());
    for (const uint64_t base : {0, 7, 14}) {
        const PairBag required{{base, base + 1}, {base + 2, base + 4}, {base + 2, base + 5}};
        for (const auto& pair : required)
            expect(expected.count(pair) == 1, "reference lacks a designed far contact");
        expect(!expected.count({base + 2, base + 3}), "reference holds the hole contact");
    }
    auto handles = prepare(regions);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    const auto full = request(handles.index, keys.size());
    call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index, &full, &cursor,
                                         nullptr, &diagnostic),
         diagnostic, "far cursor create");
    expect(drain(cursor, 64, false) == expected,
           "cursor beyond the fp32 range differs from the exact CPU reference");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

}  // namespace

int main() {
    try {
        large_rows_match_reference();
        coordinates_beyond_float_range_match_reference();
    } catch (const std::exception& error) {
        std::cerr << "region-pair cursor scale test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "region-pair cursor scale test passed\n";
    return 0;
}
