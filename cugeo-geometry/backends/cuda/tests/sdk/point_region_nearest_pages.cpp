// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Nearest-cursor page filling against the exhaustive measured distances. Owns: one page
// carrying many query tiles (most of them empty), pages split across tile
// boundaries, pages sized to what the remaining domain can emit, and the
// retryable capacity failure a consumer shrinks its page on. Does not own
// traversal pruning (point_region_nearest_pruning.cpp) or the cursor
// lifecycle and telemetry contracts (point_region_nearest.cpp).
#include "point_region_nearest_fixture.hpp"
#include "nearest_point_tile.hpp"

#include <algorithm>
#include <tuple>

namespace {

constexpr uint64_t kOwned = 1ull << 29;
constexpr uint64_t kQueries = 64;
constexpr uint64_t kK = 3;

// Every 16th query row is a Point; the rest alternate NULL and EMPTY, so
// the default two-row tiles are almost all empty.
HostPoints sparse_points() {
    std::vector<PointRow> rows;
    for (uint64_t row = 0; row < kQueries; ++row) {
        if (row % 16 == 5)
            rows.push_back({double(row), 1.0 + double(row % 7)});
        else
            rows.push_back({0, 0, row % 2 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY});
    }
    return HostPoints(rows);
}

std::vector<RegionRow> sparse_regions() {
    return std::vector<RegionRow>({
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(20, 0, 24, 4), {rectangle(21, 1, 23, 3)}),
        multipolygon({rectangle(40, 0, 42, 2), rectangle(60, 5, 61, 6)}),
        polygon(rectangle(30, 10, 34, 12)),
        null_polygon(),
    });
}

std::vector<Row> oracle(const HostPoints& points,
                        const std::vector<RegionRow>& rows) {
    std::vector<Row> out;
    const auto distances = measured(points, rows);
    for (uint64_t query = 0; query < points.states.size(); ++query) {
        if (points.states[query] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        std::vector<Row> candidates;
        for (uint64_t target = 0; target < rows.size(); ++target) {
            if (rows[target].state != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            candidates.push_back(
                {query, target, distances[query * rows.size() + target]});
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const Row& a, const Row& b) {
                      return std::tie(a.distance, a.target) <
                             std::tie(b.distance, b.target);
                  });
        candidates.resize(std::min<size_t>(candidates.size(), kK));
        out.insert(out.end(), candidates.begin(), candidates.end());
    }
    return out;
}

void expect_rows(const std::vector<Row>& actual,
                 const std::vector<Row>& expected, const std::string& what) {
    expect(actual.size() == expected.size(), what + ": row count mismatch");
    for (size_t row = 0; row < expected.size(); ++row)
        expect(actual[row].query == expected[row].query &&
                   actual[row].target == expected[row].target &&
                   bits(actual[row].distance) ==
                       bits(expected[row].distance),
               what + ": mismatch at row " + std::to_string(row));
}

cugeo_geometry_cuda_point_region_nearest_cursor* open(const Handles& handles) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto cursor_request = request(handles, 0, kQueries, kK);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "sparse nearest cursor create");
    return cursor;
}

cugeo_geometry_cuda_point_region_nearest_cursor_info info(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto out = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &out,
                                                    &diagnostic),
         diagnostic, "sparse cursor info");
    return out;
}

cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto out = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &out,
                                                         &diagnostic),
         diagnostic, "sparse cursor telemetry");
    return out;
}

void one_page_carries_every_tile() {
    const auto points = sparse_points();
    const auto rows = sparse_regions();
    const auto expected = oracle(points, rows);
    auto handles = prepare(points, HostRegions(rows), kOwned, 4326, 4326, 1024, 2,
                           1ull << 24, 4096);

    auto* reference = open(handles);
    expect_rows(drain(reference, 1, kOwned), expected, "one-pair pages");
    // `drain` ends with one call on the DONE cursor, which counts as a
    // batch. The page holding the last pair is full, so one more call runs
    // the trailing empty tiles and reports DONE.
    expect(info(reference).batches == expected.size() + 2,
           "one-pair pages did not yield one pair per call");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(reference);

    // 32 two-row tiles, 28 of them empty: one call drains them all into a
    // page sized to the domain's k slots, not to the requested capacity.
    auto* filled = open(handles);
    expect_rows(drain(filled, 1000, kOwned), expected, "one filled page");
    const auto filled_info = info(filled);
    const auto filled_telemetry = telemetry(filled);
    expect(filled_info.batches == 2 &&
               filled_telemetry.query_tiles == kQueries / 2 &&
               filled_telemetry.completed_query_rows == kQueries &&
               filled_telemetry.requested_pair_capacity == 1000 &&
               filled_telemetry.effective_pair_capacity == kQueries * kK &&
               filled_telemetry.maximum_emitted_page_rows == expected.size(),
           "sparse domain did not fill one page sized to its k slots");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(filled);

    // Five-pair pages cross tile boundaries and carry partial tiles; every
    // page but the last is full.
    auto* split = open(handles);
    expect_rows(drain(split, 5, kOwned), expected, "five-pair pages");
    const auto split_info = info(split);
    expect(split_info.batches == (expected.size() + 4) / 5 + 1,
           "five-pair pages were not filled across tiles");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(split);
}

// A page larger than the context admits is a retryable capacity failure
// that leaves the continuation untouched; halving until it fits drains the
// same rows.
void capacity_failure_shrinks_the_page() {
    const auto points = sparse_points();
    const auto rows = sparse_regions();
    const auto expected = oracle(points, rows);
    auto handles = prepare(points, HostRegions(rows), kOwned, 4326, 4326, 1024, 2,
                           1ull << 24, 16);
    auto* cursor = open(handles);
    uint64_t capacity = 1000;
    uint64_t rejected = 0;
    std::vector<Row> actual;
    for (uint64_t calls = 0; info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE;
         ++calls) {
        expect(calls < 1000, "shrinking nearest pages made no progress");
        const auto before = info(cursor);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_result* page = nullptr;
        const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_next(
            cursor, capacity, &page, nullptr, &diagnostic);
        if (status == CUGEO_GEOMETRY_CUDA_CAPACITY) {
            const auto after = info(cursor);
            expect(page == nullptr && after.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
                       after.batches == before.batches &&
                       after.emitted_rows == before.emitted_rows &&
                       after.completed_query_rows ==
                           before.completed_query_rows,
                   "capacity failure advanced the nearest continuation");
            ++rejected;
            capacity = std::max<uint64_t>(1, capacity / 2);
            continue;
        }
        call(status, diagnostic, "shrunk nearest next");
        auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
             "shrunk page info");
        expect(page_info.capacity <= 16 && page_info.length <= capacity,
               "shrunk nearest page exceeded its admission");
        std::vector<uint64_t> queries(page_info.length),
            targets(page_info.length);
        std::vector<double> distances(page_info.length);
        call(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
                 page, queries.data(), targets.data(), distances.data(),
                 page_info.length, &diagnostic),
             diagnostic, "copy shrunk nearest pairs");
        for (uint64_t row = 0; row < page_info.length; ++row)
            actual.push_back({queries[row], targets[row], distances[row]});
        cugeo_geometry_cuda_result_release(page);
    }
    expect(rejected > 0, "oversized nearest page was never rejected");
    expect(info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE,
           "shrinking nearest pages did not complete the domain");
    expect_rows(actual, expected, "shrunk pages");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

}  // namespace

int main() {
    try {
        one_page_carries_every_tile();
        capacity_failure_shrinks_the_page();
        std::cout << "nearest cursor page filling contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
