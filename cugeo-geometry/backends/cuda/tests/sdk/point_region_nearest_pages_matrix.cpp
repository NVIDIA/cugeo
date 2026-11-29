// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Nearest-cursor page drains over a matrix of domains and page sizes,
// against the exhaustive measured distances. Owns: sparse, dense, block-empty,
// duplicate-point and tie-heavy domains at a three-row query tile; windows
// with a nonzero first query and an empty window; k = 1, 3 and above the
// eligible target count; pages of 1, 2, 7, 13, the exact domain bound, the
// pair count and its neighbours, and 2^20. Every page returned while the
// cursor stays ACTIVE is full, and the call count is minimal. Does not own
// the capacity-failure and single-domain cases (point_region_nearest_pages.cpp),
// traversal pruning or the lifecycle contracts (point_region_nearest.cpp).
#include "point_region_nearest_fixture.hpp"
#include "nearest_point_tile.hpp"

#include <algorithm>
#include <tuple>

namespace {

constexpr uint64_t kOwned = 1ull << 29;

std::vector<RegionRow> regions() {
    return std::vector<RegionRow>({
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(20, 0, 24, 4), {rectangle(21, 1, 23, 3)}),
        multipolygon({rectangle(40, 0, 42, 2), rectangle(60, 5, 61, 6)}),
        null_polygon(),
        polygon(rectangle(30, 10, 34, 12)),
        // Mirror images of row 0 around x = 10 and y = 10: points on those
        // axes tie at the k-th distance.
        polygon(rectangle(18, 0, 20, 2)),
        polygon(rectangle(0, 18, 2, 20)),
        empty_polygon(),
        // Overlaps row 0: points inside both tie at distance 0.
        polygon(rectangle(1, 1, 3, 3)),
    });
}

enum class Shape { sparse, dense, blocks, duplicates, ties };

const char* name(Shape shape) {
    switch (shape) {
    case Shape::sparse: return "sparse";
    case Shape::dense: return "dense";
    case Shape::blocks: return "blocks";
    case Shape::duplicates: return "duplicates";
    case Shape::ties: return "ties";
    }
    return "?";
}

HostPoints points(Shape shape, uint64_t count) {
    std::vector<PointRow> rows;
    for (uint64_t row = 0; row < count; ++row) {
        const PointRow absent{0, 0,
                              uint8_t(row % 2 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY)};
        const PointRow real{double(row % 37) * 1.75 - 3,
                            double((row * 7) % 23) * 0.5 - 1};
        switch (shape) {
        case Shape::sparse:
            rows.push_back(row % 16 == 5 ? real : absent);
            break;
        case Shape::dense:
            rows.push_back(real);
            break;
        case Shape::blocks:
            // Runs of 11 real rows between runs of 13 absent rows, so
            // whole tiles have zero pairs between full tiles.
            rows.push_back(row % 24 < 11 ? real : absent);
            break;
        case Shape::duplicates:
            rows.push_back(row % 5 == 4 ? absent
                                        : PointRow{1.5, 1.5 + (row % 2)});
            break;
        case Shape::ties:
            // (10, 1) ties rows 0 and 5; (1, 10) ties 0 and 6; (2, 2)
            // lies inside rows 0 and 8; (10, 10) ties 0, 5, 6.
            switch (row % 5) {
            case 0: rows.push_back({10, 1}); break;
            case 1: rows.push_back({1, 10}); break;
            case 2: rows.push_back({2, 2}); break;
            case 3: rows.push_back({10, 10}); break;
            default: rows.push_back(absent); break;
            }
            break;
        }
    }
    return HostPoints(rows);
}

std::vector<Row> oracle(const HostPoints& pts, const std::vector<RegionRow>& rs,
                        uint64_t first, uint64_t count, uint64_t k) {
    std::vector<Row> out;
    const auto distances = measured(pts, rs);
    for (uint64_t query = first; query < first + count; ++query) {
        if (pts.states[query] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        std::vector<Row> candidates;
        for (uint64_t target = 0; target < rs.size(); ++target) {
            if (rs[target].state != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            candidates.push_back(
                {query, target, distances[query * rs.size() + target]});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Row& a, const Row& b) {
                      return std::tie(a.distance, a.target) <
                             std::tie(b.distance, b.target);
                  });
        candidates.resize(std::min<size_t>(candidates.size(), k));
        out.insert(out.end(), candidates.begin(), candidates.end());
    }
    return out;
}

void expect_rows(const std::vector<Row>& actual,
                 const std::vector<Row>& expected, const std::string& what) {
    expect(actual.size() == expected.size(),
           what + ": row count " + std::to_string(actual.size()) + " != " +
               std::to_string(expected.size()));
    for (size_t row = 0; row < expected.size(); ++row)
        expect(actual[row].query == expected[row].query &&
                   actual[row].target == expected[row].target &&
                   bits(actual[row].distance) ==
                       bits(expected[row].distance),
               what + ": mismatch at row " + std::to_string(row) + " (q " +
                   std::to_string(actual[row].query) + " t " +
                   std::to_string(actual[row].target) + " vs q " +
                   std::to_string(expected[row].query) + " t " +
                   std::to_string(expected[row].target) + ")");
}

cugeo_geometry_cuda_point_region_nearest_cursor_info info(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto out = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &out,
                                                    &diagnostic),
         diagnostic, "cursor info");
    return out;
}

cugeo_geometry_cuda_point_region_nearest_cursor* open(const Handles& handles,
                                        uint64_t first, uint64_t count,
                                        uint64_t k) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto cursor_request = request(handles, first, count, k);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "cursor create");
    return cursor;
}

// Returns the page rows; `status` receives the call status.
std::vector<Row> next_page(cugeo_geometry_cuda_point_region_nearest_cursor* cursor,
                           uint64_t capacity, cugeo_geometry_cuda_status& status,
                           uint64_t* page_capacity = nullptr) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* page = nullptr;
    status = cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, &page,
                                                    nullptr, &diagnostic);
    if (status) {
        expect(page == nullptr, "failed next published a page");
        if (status != CUGEO_GEOMETRY_CUDA_CAPACITY && status != CUGEO_GEOMETRY_CUDA_CANCELLED)
            fail(std::string("next failed: ") + diagnostic.message);
        return {};
    }
    auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
    call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
         "page info");
    expect(page_info.length <= page_info.capacity &&
               page_info.capacity <= capacity,
           "page larger than requested");
    if (page_capacity) *page_capacity = page_info.capacity;
    std::vector<uint64_t> q(page_info.length), t(page_info.length);
    std::vector<double> d(page_info.length);
    call(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
             page, q.data(), t.data(), d.data(), page_info.length,
             &diagnostic),
         diagnostic, "copy pairs");
    cugeo_geometry_cuda_result_release(page);
    std::vector<Row> out;
    for (uint64_t i = 0; i < q.size(); ++i) out.push_back({q[i], t[i], d[i]});
    return out;
}

uint64_t matrix_cases = 0;

void drain_matrix() {
    const auto rs = regions();
    const uint64_t active_targets = 7;
    const uint64_t total = 96;
    for (auto shape : {Shape::sparse, Shape::dense, Shape::blocks,
                       Shape::duplicates, Shape::ties}) {
        const auto pts = points(shape, total);
        {
            const uint64_t tile = 3;
            auto handles = prepare(pts, HostRegions(rs), kOwned, 4326, 4326,
                                   1024, tile, 1ull << 24, 1ull << 20);
            for (auto window : {std::pair<uint64_t, uint64_t>{0, total},
                                {7, 41}, {95, 1}, {13, 0}}) {
                for (uint64_t k : {uint64_t(1), uint64_t(3), uint64_t(50)}) {
                    const auto expected = oracle(pts, rs, window.first,
                                                 window.second, k);
                    const auto bound =
                        window.second * std::min(k, active_targets);
                    std::vector<uint64_t> sizes{1, 2, 7, 13};
                    if (bound) sizes.push_back(bound);
                    if (expected.size()) {
                        sizes.push_back(expected.size());
                        if (expected.size() > 1)
                            sizes.push_back(expected.size() - 1);
                    }
                    sizes.push_back(expected.size() + 1);
                    sizes.push_back(1ull << 20);
                    for (auto capacity : sizes) {
                        const std::string what =
                            std::string(name(shape)) + " tile " +
                            std::to_string(tile) + " window " +
                            std::to_string(window.first) + "+" +
                            std::to_string(window.second) + " k " +
                            std::to_string(k) + " page " +
                            std::to_string(capacity);
                        auto* cursor =
                            open(handles, window.first, window.second, k);
                        std::vector<Row> actual;
                        uint64_t calls = 0;
                        while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
                            expect(++calls < 100000, what + ": no progress");
                            cugeo_geometry_cuda_status status;
                            uint64_t page_capacity = 0;
                            const auto page =
                                next_page(cursor, capacity, status,
                                          &page_capacity);
                            expect(!status, what + ": unexpected failure");
                            expect(page_capacity <= bound,
                                   what + ": page above the domain bound");
                            const auto state = info(cursor).state;
                            // Every page before DONE is full.
                            expect(state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE ||
                                       page.size() == capacity,
                                   what + ": ACTIVE page not full (" +
                                       std::to_string(page.size()) + ")");
                            actual.insert(actual.end(), page.begin(),
                                          page.end());
                        }
                        expect(info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE,
                               what + ": not DONE");
                        expect_rows(actual, expected, what);
                        // Contract ("Cursor, ownership, and telemetry"):
                        // query tiles; a window wider than the tile pages
                        // across tiles.
                        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
                        auto telemetry = descriptor<
                            cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
                        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
                                 cursor, &telemetry, &diagnostic),
                             diagnostic, "cursor telemetry");
                        expect(expected.empty() || window.second <= tile ||
                                   telemetry.query_tiles > 1,
                               what + ": the window ran in one query tile");
                        // Minimal page count: ceil(pairs / capacity), plus
                        // at most one trailing empty page.
                        const auto minimal =
                            (expected.size() + capacity - 1) / capacity;
                        expect(calls <= minimal + 1,
                               what + ": " + std::to_string(calls) +
                                   " calls for " + std::to_string(minimal) +
                                   " pages");
                        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
                        ++matrix_cases;
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    try {
        drain_matrix();
        std::cout << "nearest page matrix: " << matrix_cases
                  << " drains pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
