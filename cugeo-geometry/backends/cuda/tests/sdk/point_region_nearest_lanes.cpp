// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The nearest cursor's query tile (contracts/point-region-nearest.md,
// "Bounded indexed execution"): pages are byte-identical, (query row, target
// row, distance bits) and cursor state, whether the tile is point_tile, the
// device's resident query lanes or a forced widened tile, for the radius
// schedule, the general search, filter-then-refine and all-minimum. The
// point_tile cursor is the oracle; sdk_point_region_nearest, sdk_nearest_search,
// sdk_nearest_leaves and sdk_nearest_minimum grade it against unpruned
// accumulators and stored PostGIS answers. The query domain outnumbers the
// device's resident threads, so the device's tile holds fewer queries than the
// domain. Also: a capacity limit keeps the tile at point_tile. --small runs a
// reduced domain under the sanitizers.

#include "indexed_distance_fixture.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace rp = region_pair_fixture;
namespace dt = distance_test;
namespace id = indexed_distance;
using rp::expect;

struct Pair {
    uint64_t query, target, bits;
    bool operator==(const Pair& other) const {
        return query == other.query && target == other.target && bits == other.bits;
    }
};

struct Page {
    uint32_t state;
    std::vector<Pair> pairs;
    bool operator==(const Page& other) const {
        return state == other.state && pairs == other.pairs;
    }
};

struct Run {
    std::vector<Page> pages;
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry{};
};

// What a case asks for: fixed k, or all-minimum when k is 0; `strategy` is
// CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY (null: the rule's choice).
struct Request {
    uint64_t k;
    const char* strategy;
};

// The resident query lanes the nearest cursor's test hook
// (point_region_nearest_cursor.cpp) reports; kDeviceLanes: the device's.
constexpr uint64_t kDeviceLanes = UINT64_MAX;
uint64_t resident_lanes = kDeviceLanes;

void set(const char* name, const char* value) {
    if (value)
        setenv(name, value, 1);
    else
        unsetenv(name);
}

// A request over the first `count` rows of `queries`.
cugeo_geometry_cuda_point_region_nearest_request request_for(dt::Fixture& f, const id::Side& queries,
                                                             const id::Side& targets, Request what,
                                                             uint64_t count) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto query_info = rp::descriptor<cugeo_geometry_cuda_geometry_info>();
    rp::call(cugeo_geometry_cuda_geometry_get_info(f.context, queries.geometry.value, &query_info,
                                                   &diagnostic),
             diagnostic, "query info");
    auto index_info = rp::descriptor<cugeo_geometry_cuda_index_info>();
    rp::call(cugeo_geometry_cuda_index_get_info(targets.index, &index_info, &diagnostic), diagnostic,
             "index info");
    auto request = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    request.query_count = count;
    request.k = what.k;
    if (!what.k) request.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    request.expected_query_identity = query_info.identity;
    request.expected_region_identity = index_info.region_identity;
    return request;
}

// Every page of one cursor over all of `queries`, `capacity` pairs a page,
// with its resident query lanes replaced by `lanes` (kDeviceLanes: the device's).
Run run(dt::Fixture& f, const id::Side& queries, const id::Side& targets, Request what,
        uint64_t capacity, uint64_t lanes) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto request = request_for(f, queries, targets, what, queries.rows);
    set("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY", what.strategy);
    resident_lanes = lanes;
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    const auto created = cugeo_geometry_cuda_point_region_nearest_cursor_create(
        f.context, queries.geometry.value, targets.index, &request, &cursor, nullptr, &diagnostic);
    unsetenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY");
    resident_lanes = kDeviceLanes;
    rp::call(created, diagnostic, "nearest create");
    Run out;
    for (uint32_t state = CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE; state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE;) {
        expect(out.pages.size() < 1000000, "nearest cursor made no progress");
        cugeo_geometry_cuda_result* page = nullptr;
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, &page, nullptr,
                                                                      &diagnostic),
                 diagnostic, "nearest next");
        auto page_info = rp::descriptor<cugeo_geometry_cuda_result_info>();
        rp::call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
                 "page info");
        std::vector<uint64_t> query_rows(page_info.length), target_rows(page_info.length);
        std::vector<double> distances(page_info.length);
        const auto copied = cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
            page, query_rows.data(), target_rows.data(), distances.data(), page_info.length,
            &diagnostic);
        cugeo_geometry_cuda_result_release(page);
        rp::call(copied, diagnostic, "copy nearest pairs");
        auto info = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info, &diagnostic),
                 diagnostic, "nearest info");
        state = info.state;
        Page got{state, {}};
        for (uint64_t i = 0; i < page_info.length; ++i) {
            uint64_t bits;
            std::memcpy(&bits, &distances[i], sizeof(bits));
            got.pairs.push_back({query_rows[i], target_rows[i], bits});
        }
        out.pages.push_back(std::move(got));
    }
    out.telemetry = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &out.telemetry,
                                                                           &diagnostic),
             diagnostic, "nearest telemetry");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    return out;
}

void same(const Run& got, const Run& want, const std::string& what) {
    if (got.pages == want.pages) return;
    std::size_t page = 0;
    while (page < got.pages.size() && page < want.pages.size() &&
           got.pages[page] == want.pages[page])
        ++page;
    std::string detail = what + ": " + std::to_string(got.pages.size()) + " pages, point_tile " +
                         std::to_string(want.pages.size()) + ", first difference in page " +
                         std::to_string(page);
    if (page < got.pages.size() && page < want.pages.size()) {
        const auto& a = got.pages[page].pairs;
        const auto& b = want.pages[page].pairs;
        std::size_t at = 0;
        while (at < a.size() && at < b.size() && a[at] == b[at]) ++at;
        detail += " at pair " + std::to_string(at) + " of " + std::to_string(a.size()) + " (point_tile " +
                  std::to_string(b.size()) + ")";
        if (at < a.size() && at < b.size())
            detail += ": query " + std::to_string(a[at].query) + " target " +
                      std::to_string(a[at].target) + ", point_tile query " +
                      std::to_string(b[at].query) + " target " + std::to_string(b[at].target);
    }
    rp::fail(detail);
}

// 32 x 32 unit squares two units apart over the queries' [0, 64)^2.
rp::HostRegions squares() {
    std::vector<rp::Row> rows;
    for (int j = 0; j < 32; ++j)
        for (int i = 0; i < 32; ++i) {
            const double x = 2.0 * i, y = 2.0 * j;
            rows.push_back({CUGEO_GEOMETRY_CUDA_NONEMPTY, 3,
                            {{{{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}, {x, y}}}}});
        }
    return rp::HostRegions(std::move(rows));
}

// Above the device's resident threads, so above any kernel's resident lanes.
uint64_t resident_thread_capacity() {
    int device = 0, multiprocessors = 0, threads = 0;
    expect(cudaGetDevice(&device) == cudaSuccess &&
               cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) ==
                   cudaSuccess &&
               cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) ==
                   cudaSuccess,
           "device attributes unavailable");
    return uint64_t(multiprocessors) * uint64_t(threads);
}

void run_cases(bool small) {
    const uint64_t point_tile = small ? 16 : 4096;
    // A widened tile above point_tile that leaves a partial last tile.
    const uint64_t forced = 3 * point_tile + 5;
    // Above the forced tile and the device's resident threads. id::point_side
    // makes row i NULL when i % 17 == 3 and EMPTY when i % 19 == 5. The last
    // row is NONEMPTY, so every tile size reaches DONE on the page that
    // carries the last pair.
    uint64_t count = std::max(small ? 300 : resident_thread_capacity() + 1009, forced + 1);
    while ((count - 1) % 17 == 3 || (count - 1) % 19 == 5) ++count;
    dt::Fixture f(UINT64_C(1) << 20, point_tile);
    std::mt19937_64 rng(4135);
    const auto queries = id::point_side(f, rng, count, 811);
    auto points = id::point_side(f, rng, small ? 97 : 4099, 812);
    id::prepare(f, points);
    const auto polygons = id::upload(f, squares());
    struct Case {
        const char* name;
        const id::Side& targets;
        Request request;
        cugeo_geometry_cuda_candidate_strategy strategy;
    };
    const Case cases[] = {
        {"radius schedule", polygons, {3, nullptr}, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH},
        {"general search", points, {5, "binary_bvh"}, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH},
        {"filter-then-refine", points, {5, nullptr},
         CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES},
        {"all-minimum", polygons, {0, nullptr}, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH},
    };
    for (const auto& c : cases) {
        const std::string name = c.name;
        // A capacity that is no multiple of k, so pages and tiles split apart.
        const uint64_t capacity = small ? 61 : 4999;
        const auto baseline = run(f, queries, c.targets, c.request, capacity, 0);
        const auto device = run(f, queries, c.targets, c.request, capacity, kDeviceLanes);
        const auto widened = run(f, queries, c.targets, c.request, capacity, forced);
        // Contract ("Bounded indexed execution"; telemetry "admitted query
        // tile size"): no resident lanes keeps point_tile, and the widened
        // tile is bounded by the resident lanes and the query domain.
        expect(baseline.telemetry.admitted_query_tile_rows == point_tile,
               name + ": no resident lanes did not keep point_tile");
        expect(widened.telemetry.admitted_query_tile_rows == forced,
               name + ": the widened tile is not the resident lanes");
        expect(device.telemetry.admitted_query_tile_rows >= point_tile &&
                   (small || device.telemetry.admitted_query_tile_rows < count),
               name + ": the device's tile is outside [point_tile, resident lanes]");
        for (const auto* r : {&baseline, &device, &widened})
            expect(r->telemetry.candidate_strategy == c.strategy &&
                       r->telemetry.completed_query_rows == count,
                   name + ": a cursor ran another strategy or left queries");
        uint64_t pairs = 0;
        for (const auto& page : baseline.pages) pairs += page.pairs.size();
        expect(pairs != 0 && baseline.pages.size() > 1, name + ": the oracle emitted one page");
        same(device, baseline, name + " at the device's resident lanes");
        same(widened, baseline, name + " at " + std::to_string(forced) + " lanes");
        std::printf("%s: %llu queries, %llu pairs in %zu pages, tiles %llu (%llu), %llu (%llu), %llu (%llu)\n",
                    c.name, static_cast<unsigned long long>(count), static_cast<unsigned long long>(pairs),
                    baseline.pages.size(),
                    static_cast<unsigned long long>(baseline.telemetry.admitted_query_tile_rows),
                    static_cast<unsigned long long>(baseline.telemetry.query_tiles),
                    static_cast<unsigned long long>(device.telemetry.admitted_query_tile_rows),
                    static_cast<unsigned long long>(device.telemetry.query_tiles),
                    static_cast<unsigned long long>(widened.telemetry.admitted_query_tile_rows),
                    static_cast<unsigned long long>(widened.telemetry.query_tiles));
    }
}

// Contract ("Bounded indexed execution"): the widened tile is bounded by
// the workspace that fits a quarter of the admitted capacity. Under a shared
// limit whose room is twice the point_tile workspace, a radius schedule
// offered 3 * point_tile + 5 resident lanes keeps point_tile and emits the
// point_tile cursor's pages.
void capacity_keeps_point_tile(bool small) {
    const uint64_t point_tile = small ? 16 : 4096;
    uint64_t limit = UINT64_MAX;
    dt::Fixture f(UINT64_C(1) << 20, point_tile, &limit);
    std::mt19937_64 rng(4136);
    const auto queries = id::point_side(f, rng, small ? 300 : 20001, 821);
    const auto polygons = id::upload(f, squares());
    const Request what{3, nullptr};
    const uint64_t capacity = small ? 61 : 9973;
    const auto baseline = run(f, queries, polygons, what, capacity, 0);
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto probe_request = request_for(f, queries, polygons, what, point_tile);
    cugeo_geometry_cuda_point_region_nearest_cursor* probe = nullptr;
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
                 f.context, queries.geometry.value, polygons.index, &probe_request, &probe, nullptr,
                 &diagnostic),
             diagnostic, "point_tile probe create");
    auto probe_telemetry = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(probe, &probe_telemetry,
                                                                           &diagnostic),
             diagnostic, "point_tile probe telemetry");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(probe);
    const auto workspace = probe_telemetry.physical_workspace_peak_bytes;
    expect(probe_telemetry.admitted_query_tile_rows == point_tile && workspace != 0,
           "the probe did not admit a point_tile workspace");
    auto memory = rp::descriptor<cugeo_geometry_cuda_memory_info>();
    rp::call(cugeo_geometry_cuda_context_get_memory_info(f.context, &memory, &diagnostic), diagnostic,
             "memory info");
    limit = memory.owned_device_bytes + 2 * workspace;
    const auto limited = run(f, queries, polygons, what, capacity, 3 * point_tile + 5);
    limit = UINT64_MAX;
    expect(limited.telemetry.admitted_query_tile_rows == point_tile,
           "a quarter of the room did not bound the tile to point_tile");
    same(limited, baseline, "radius schedule under a capacity limit");
    std::printf("capacity: tile %llu with %llu bytes of room\n",
                static_cast<unsigned long long>(limited.telemetry.admitted_query_tile_rows),
                static_cast<unsigned long long>(2 * workspace));
}

}  // namespace

extern "C" uint64_t cugeo_geometry_cuda_test_nearest_resident_lanes(uint64_t lanes) {
    return resident_lanes == kDeviceLanes ? lanes : resident_lanes;
}

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
    try {
        run_cases(small);
        capacity_keeps_point_tile(small);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
    std::printf("PASS nearest query tiles%s\n", small ? " (small)" : "");
    return 0;
}
