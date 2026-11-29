// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "nearest_ranking.hpp"
#include "point_region_nearest_fixture.hpp"
#include "point_region_nearest_validity.hpp"

#include <algorithm>
#include <cstdio>
#include <map>

namespace point_region_nearest_search {

// Compare distances within 2^-45 S + 2^-510, where S is the largest finite
// coordinate magnitude; permit k-boundary ties only within that band.
void validity_shapes_ranked() {
    const auto fixture = validity_targets();
    auto handles = prepare(fixture.points, fixture.regions);
    const auto queries = fixture.ranked.size();
    std::map<std::pair<uint64_t, uint64_t>, double> reference;
    for (const auto& ranked : fixture.ranked)
        for (const auto& row : ranked) reference[{row.query, row.target}] = row.distance;
    const auto band = [&](uint64_t query, uint64_t target) { return fixture.band(query, target); };
    nearest_ranking::Counts counts;
    for (const uint64_t k : {uint64_t{1}, uint64_t{4}, fixture.targets}) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        const auto cursor_request = request(handles, 0, queries, k);
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries,
                                                      handles.index, &cursor_request, &cursor,
                                                      nullptr, &diagnostic),
             diagnostic, "validity nearest cursor");
        const auto rows = drain(cursor, 7, 1ull << 29);
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        std::vector<Row> want;
        for (const auto& ranked : fixture.ranked)
            want.insert(want.end(), ranked.begin(),
                        ranked.begin() + std::min<uint64_t>(k, ranked.size()));
        nearest_ranking::check(rows, want, reference, band,
                               "validity shapes k=" + std::to_string(k), counts);
    }
    std::cout << "validity shapes: " << queries << " queries, " << fixture.targets
              << " targets; " << counts.reordered
              << " positions differ from PostGIS inside the band, " << counts.cut
              << " targets across the k cut\n";
}

void resumable_progressive_radius() {
    HostPoints points({{0, 0}});
    Ring slow_shell;
    for (uint64_t i = 0; i < 1024; ++i) slow_shell.push_back({10, 0});
    slow_shell.insert(slow_shell.end(),
                      {{11, 0}, {11, 1}, {10, 1}, {10, 0}});
    HostRegions regions({
        polygon(std::move(slow_shell)),
        polygon(rectangle(20, 0, 21, 1)),
    });
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326, 1);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "resumable nearest cursor");
    // The radius rounds span many step launches, and one next still
    // finishes the tile and publishes its pair; drain adds one DONE next.
    const auto rows = drain(cursor, 1, 1ull << 29);
    expect(rows.size() == 1 && rows[0].query == 0 && rows[0].target == 0 &&
               std::isfinite(rows[0].distance) && rows[0].distance > 0,
           "resumable progressive-radius search lost its exact pair");
    auto cursor_info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &cursor_info,
                                                    &diagnostic),
         diagnostic, "resumable cursor info");
    expect(cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
               cursor_info.batches == 2 &&
               cursor_info.completed_query_rows == 1,
           "bounded radius work did not finish within one next: batches=" +
               std::to_string(cursor_info.batches) + " state=" +
               std::to_string(cursor_info.state));
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry,
                                                         &diagnostic),
         diagnostic, "resumable nearest telemetry");
    // Shell novelty (contracts/point-region-nearest.md) forbids refining a
    // target twice across radius rounds.
    expect(telemetry.radius_rounds != 0 && !telemetry.exhaustive_rounds &&
               telemetry.refinement_pairs != 0 &&
               telemetry.refinement_pairs <= 2,
           "progressive radius telemetry mismatch: rounds=" +
               std::to_string(telemetry.radius_rounds) +
               " exhaustive=" + std::to_string(telemetry.exhaustive_rounds) +
               " refinements=" +
               std::to_string(telemetry.refinement_pairs));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void density_seed_shell_equality() {
    HostPoints points({{0, 0}});
    HostRegions regions({
        polygon(rectangle(3, 0, 3, 0)),
        polygon(rectangle(4, 0, 4, 0)),
        polygon(rectangle(5, 0, 5, 0)),
        polygon(rectangle(6, 0, 6, 0)),
    });
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326, 1);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "density-seeded equality cursor");
    const auto rows = drain(cursor, 1, 1ull << 29);
    expect(rows.size() == 1 && rows[0].query == 0 &&
               rows[0].target == 0 && bits(rows[0].distance) == bits(3.0),
           "density-seeded equality search changed the exact nearest row");
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             cursor, &telemetry, &diagnostic),
         diagnostic, "density-seeded equality telemetry");
    // contracts/point-region-nearest.md: bounded indexed execution and shell novelty govern rounds and refinement counts.
    expect(telemetry.radius_rounds != 0 &&
               telemetry.exhaustive_rounds == 0 &&
               telemetry.refinement_pairs != 0 &&
               telemetry.refinement_pairs <= 4 &&
               telemetry.finite_distance_pairs <= telemetry.refinement_pairs,
           "equality shell telemetry: rounds=" +
               std::to_string(telemetry.radius_rounds) + " exhaustive=" +
               std::to_string(telemetry.exhaustive_rounds) +
               " refinements=" +
               std::to_string(telemetry.refinement_pairs) + " finite=" +
               std::to_string(telemetry.finite_distance_pairs));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void general_guard_shell_novelty() {
    HostPoints points({{0.1, 0.1}});
    HostRegions regions({
        polygon(rectangle(3.1, 0.1, 3.1, 0.1)),
        polygon(rectangle(4.1, 0.1, 4.1, 0.1)),
        polygon(rectangle(5.1, 0.1, 5.1, 0.1)),
        polygon(rectangle(6.1, 0.1, 6.1, 0.1)),
    });
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326, 1);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "general-guard shell cursor");
    const auto rows = drain(cursor, 1, 1ull << 29);
    expect(rows.size() == 1 && rows[0].query == 0 &&
               rows[0].target == 0 && std::isfinite(rows[0].distance) &&
               rows[0].distance > 2.9 && rows[0].distance < 3.1,
           "general-guard shell changed the exact nearest row");
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             cursor, &telemetry, &diagnostic),
         diagnostic, "general-guard shell telemetry");
    // contracts/point-region-nearest.md: bounded indexed execution and shell novelty govern rounds and refinement counts.
    expect(telemetry.radius_rounds != 0 &&
               telemetry.exhaustive_rounds == 0 &&
               telemetry.refinement_pairs != 0 &&
               telemetry.refinement_pairs <= 4 &&
               telemetry.finite_distance_pairs <= telemetry.refinement_pairs,
           "general guard shell telemetry mismatch: rounds=" +
               std::to_string(telemetry.radius_rounds) +
               " exhaustive=" +
               std::to_string(telemetry.exhaustive_rounds) +
               " refinements=" +
               std::to_string(telemetry.refinement_pairs) +
               " finite=" +
               std::to_string(telemetry.finite_distance_pairs));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

// Unproved binary32 bounds require exhaustive search; sentinel distances stay NULL.
void unproved_policy_exhaustive_fallback() {
    const auto search = [](double x, const std::vector<RegionRow>& targets,
                           const std::string& what) {
        HostPoints points({{x, 0}});
        HostRegions regions(targets);
        auto handles = prepare(points, regions);
        const auto cursor_request = request(handles, 0, 1, 1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
                 handles.context, handles.queries, handles.index,
                 &cursor_request, &cursor, nullptr, &diagnostic),
             diagnostic, (what + " cursor").c_str());
        const auto rows = drain(cursor, 1, 1ull << 29);
        auto telemetry =
            descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
                 cursor, &telemetry, &diagnostic),
             diagnostic, (what + " telemetry").c_str());
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        return std::pair{rows, telemetry};
    };
    const auto one_exhaustive_round =
        [](const cugeo_geometry_cuda_point_region_nearest_cursor_telemetry& telemetry,
           uint64_t finite, const std::string& what) {
            expect(telemetry.radius_rounds == 1 &&
                       telemetry.exhaustive_rounds == 1 &&
                       telemetry.bbox_candidate_pairs == 2 &&
                       telemetry.refinement_pairs == 2 &&
                       telemetry.finite_distance_pairs == finite,
                   what + " did not take one exact exhaustive fallback");
        };

    // Both targets are 1e40 and 2e40 away: refined, and neither is eligible.
    const auto [beyond, beyond_telemetry] =
        search(0,
               {polygon(rectangle(1.0e40, 0, 1.0e40, 0)),
                polygon(rectangle(2.0e40, 0, 2.0e40, 0))},
               "unproved-policy fallback beyond the binary32 maximum");
    expect(beyond.empty(),
           "unproved-policy fallback emitted a pair whose ST_Distance is NULL");
    one_exhaustive_round(beyond_telemetry, 0,
                         "unproved policy beyond the binary32 maximum");

    // The same unproved bounds with distances near 1e30: the exhaustive
    // round emits the nearest row with its measured distance.
    const std::vector<RegionRow> near_rows{
        polygon(rectangle(1.0e40 + 2.0e30, 0, 1.0e40 + 2.0e30, 0)),
        polygon(rectangle(1.0e40 + 1.0e30, 0, 1.0e40 + 1.0e30, 0)),
    };
    const auto [near, near_telemetry] =
        search(1.0e40, near_rows, "unproved-policy fallback");
    const double expected = measured(std::vector<PointRow>{{1.0e40, 0}}, near_rows)[1];
    expect(expected < double(FLT_MAX) && near.size() == 1 &&
               near[0].query == 0 && near[0].target == 1 &&
               bits(near[0].distance) == bits(expected),
           "unproved-policy fallback changed the exact nearest row");
    one_exhaustive_round(near_telemetry, 2, "unproved policy");
}

void minimum_seed_preserves_round_bound() {
    HostPoints points({{0x1p120, 0}});
    HostRegions regions({
        polygon(rectangle(0, 0, 0, 0)),
        polygon(rectangle(1.0e-12, 0, 1.0e-12, 0)),
        polygon(rectangle(2.0e-12, 0, 2.0e-12, 0)),
        polygon(rectangle(3.0e-12, 0, 3.0e-12, 0)),
    });
    auto handles = prepare(points, regions);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "minimum-seed round-bound cursor");
    const auto rows = drain(cursor, 1, 1ull << 29);
    expect(rows.size() == 1 && rows[0].query == 0 &&
               rows[0].target == 0 &&
               bits(rows[0].distance) == bits(0x1p120),
           "minimum-seed round-bound search changed the exact nearest row");
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             cursor, &telemetry, &diagnostic),
         diagnostic, "minimum-seed round-bound telemetry");
    // The doubling schedule from the minimum radius reaches the 2^120 gap
    // within the admitted 130-round bound, before the unpruned final round
    // (contracts/point-region-nearest.md, "Bounded indexed execution").
    expect(telemetry.radius_rounds != 0 &&
               telemetry.radius_rounds <= 130 &&
               telemetry.exhaustive_rounds == 0 &&
               telemetry.refinement_pairs <= 4,
           "minimum progressive seed exceeded its admitted round bound: "
           "rounds=" + std::to_string(telemetry.radius_rounds));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void page_and_typed_lease_lifetime() {
    HostPoints points({{1, 1}});
    HostRegions regions({polygon(rectangle(0, 0, 2, 2))});
    auto handles = prepare(points, regions);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "lifetime cursor create");
    cugeo_geometry_cuda_result* page = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_next(
             cursor, 1, &page, nullptr, &diagnostic),
         diagnostic, "lifetime page");

    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = -1;
    call(cugeo_geometry_cuda_context_cuda_identity(handles.context, &native, &ordinal,
                                     &diagnostic),
         diagnostic, "CUDA identity");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    cugeo_geometry_cuda_index_release(handles.index);
    handles.index = nullptr;
    cugeo_geometry_cuda_geometry_release(handles.regions);
    handles.regions = nullptr;
    cugeo_geometry_cuda_geometry_release(handles.queries);
    handles.queries = nullptr;
    cugeo_geometry_cuda_context_release(handles.context);
    handles.context = nullptr;

    uint64_t query = UINT64_MAX, target = UINT64_MAX;
    double distance = -1;
    call(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
             page, &query, &target, &distance, 1, &diagnostic),
         diagnostic, "lifetime host copy");
    expect(query == 0 && target == 0 && bits(distance) == 0,
           "nearest page did not outlive all producer handles");

    expect(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
               cuCtxSetCurrent(native) == CUDA_SUCCESS,
           "lease CUDA context bind failed");
    CUstream stream = nullptr;
    expect(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
           "lease stream create failed");
    auto view = descriptor<cugeo_geometry_cuda_cuda_point_region_nearest_result_view>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    call(cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(
             page, stream, &view, &lease, &diagnostic),
         diagnostic, "borrow nearest page");
    expect(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_NEAREST_PAIRS &&
               view.capacity == 1 && view.length == 1 && view.query_rows &&
               view.target_rows && view.distances &&
               view.cuda_context == native && view.device_ordinal == ordinal,
           "typed nearest-pair device view mismatch");
    uint64_t device_query = UINT64_MAX, device_target = UINT64_MAX;
    double device_distance = -1;
    expect(cuMemcpyDtoHAsync(
               &device_query,
               reinterpret_cast<CUdeviceptr>(view.query_rows),
               sizeof(device_query), stream) == CUDA_SUCCESS &&
               cuMemcpyDtoHAsync(
                   &device_target,
                   reinterpret_cast<CUdeviceptr>(view.target_rows),
                   sizeof(device_target), stream) == CUDA_SUCCESS &&
               cuMemcpyDtoHAsync(
                   &device_distance,
                   reinterpret_cast<CUdeviceptr>(view.distances),
                   sizeof(device_distance), stream) == CUDA_SUCCESS,
           "typed nearest-pair device reads failed");
    cugeo_geometry_cuda_result_release(page);
    call(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic,
         "nearest lease release");
    expect(device_query == 0 && device_target == 0 &&
               bits(device_distance) == 0,
           "typed lease did not preserve nearest page storage");
    expect(cuStreamDestroy(stream) == CUDA_SUCCESS &&
               cuCtxSetCurrent(previous) == CUDA_SUCCESS,
           "lease stream/context retire failed");
}

// contracts/allocation-accounting.md keeps control mirrors charged after cursor release.
void cursor_pinned_control_mirror_budget() {
    HostPoints points({{0, 0}, {6, 0}, {12, 0}, {18, 0}});
    HostRegions regions({polygon(rectangle(-1, -1, 1, 1)),
                         polygon(rectangle(5, -1, 7, 1)),
                         polygon(rectangle(11, -1, 13, 1))});
    auto handles = prepare(points, regions);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto memory = [&] {
        auto info = descriptor<cugeo_geometry_cuda_memory_info>();
        auto local = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_context_get_memory_info(handles.context, &info, &local),
             local, "memory info");
        return info;
    };
    const auto idle = memory().host_reserved_bytes;

    const auto cursor_request = request(handles, 0, 4, 2);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "mirror budget cursor create");
    const auto live = memory().host_reserved_bytes;
    expect(live >= idle + 136,
           "live nearest cursor did not charge its pinned control mirror");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    const auto kept = memory().host_reserved_bytes;
    expect(kept > idle && kept < live,
           "released nearest cursor kept its bookkeeping or the context lost its block");

    // Cancelled teardown releases the same bookkeeping.
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "mirror cancel cursor create");
    call(cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, &diagnostic),
         diagnostic, "mirror cancel");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    expect(memory().host_reserved_bytes == kept,
           "cancelled nearest cursor retained host bookkeeping");

    // A host budget that cannot admit metadata plus the mirror rejects the
    // cursor and leaves no reservation and no page-locked block behind.
    auto tight =
        prepare(points, regions, 1ull << 29, 4326, 4326, 1024, 2, 64);
    auto tight_diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto tight_request = request(tight, 0, 4, 2);
    auto tight_info = descriptor<cugeo_geometry_cuda_memory_info>();
    call(cugeo_geometry_cuda_context_get_memory_info(tight.context, &tight_info,
                                       &tight_diagnostic),
         tight_diagnostic, "tight memory info");
    const auto tight_idle = tight_info.host_reserved_bytes;
    cugeo_geometry_cuda_point_region_nearest_cursor* rejected =
        reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(uintptr_t{1});
    tight_diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_create(
        tight.context, tight.queries, tight.index, &tight_request, &rejected,
        nullptr, &tight_diagnostic);
    expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY && rejected == nullptr,
           "tight host budget admitted a nearest cursor");
    tight_diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_context_get_memory_info(tight.context, &tight_info,
                                       &tight_diagnostic),
         tight_diagnostic, "tight memory info after rejection");
    expect(tight_info.host_reserved_bytes == tight_idle,
           "rejected nearest cursor leaked a host reservation");
}




// Mix zero/nonzero counts and distance ties so constant offsets and
// scatter order cannot substitute for stable packing.
void wide_tile_pack_order() {
    constexpr uint64_t kQueries = 3000;
    constexpr double kTall = 1.0e6;
    std::vector<PointRow> query_rows;
    std::vector<uint64_t> expected_counts;
    for (uint64_t i = 0; i < kQueries; ++i) {
        const auto state = i % 7 == 3   ? uint8_t(CUGEO_GEOMETRY_CUDA_NULL)
                           : i % 11 == 5 ? uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY)
                                         : uint8_t(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        query_rows.push_back({0.0, double(i % 13), state});
        expected_counts.push_back(state == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 3 : 0);
    }
    HostPoints points(query_rows);
    // Targets span the whole query y range, so every distance is horizontal:
    // rows 1 and 3 both sit at distance 10 and must pack in target order.
    HostRegions regions({
        null_polygon(),
        polygon(rectangle(-11, -kTall, -10, kTall)),
        empty_polygon(),
        polygon(rectangle(10, -kTall, 11, kTall)),
        polygon(rectangle(20, -kTall, 21, kTall)),
    });
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326, 1024,
                           kQueries);
    // k exceeds the three active targets, so every nonempty query exhausts.
    const auto cursor_request = request(handles, 0, kQueries, 5);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "wide tile nearest cursor");
    const auto rows = drain(cursor, 64, 1ull << 29);

    uint64_t expected_total = 0;
    for (const auto count : expected_counts) expected_total += count;
    expect(rows.size() == expected_total,
           "wide tile pack emitted " + std::to_string(rows.size()) +
               " rows, expected " + std::to_string(expected_total));
    uint64_t position = 0;
    for (uint64_t query = 0; query < kQueries; ++query) {
        if (!expected_counts[query]) continue;
        const uint64_t targets[3] = {1, 3, 4};
        const double distances[3] = {10.0, 10.0, 20.0};
        for (int rank = 0; rank < 3; ++rank) {
            const auto& row = rows[position + rank];
            expect(row.query == query && row.target == targets[rank] &&
                       bits(row.distance) == bits(distances[rank]),
                   "wide tile pack order mismatch at output row " +
                       std::to_string(position + rank) + ": query " +
                       std::to_string(row.query) + " target " +
                       std::to_string(row.target));
        }
        position += 3;
    }
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry,
                                                         &diagnostic),
         diagnostic, "wide tile nearest telemetry");
    uint64_t nonempty = 0, nulls = 0, empties = 0;
    for (const auto& row : query_rows) {
        if (row.state == CUGEO_GEOMETRY_CUDA_NONEMPTY) ++nonempty;
        else if (row.state == CUGEO_GEOMETRY_CUDA_NULL) ++nulls;
        else ++empties;
    }
    expect(telemetry.query_tiles == 1 &&
               telemetry.completed_query_rows == kQueries &&
               telemetry.emitted_pairs == expected_total &&
               telemetry.null_query_rows == nulls &&
               telemetry.empty_query_rows == empties &&
               telemetry.inactive_target_rows == 2 &&
               telemetry.finite_distance_pairs == 3 * nonempty &&
               telemetry.exhaustive_rounds == nonempty,
           "wide tile telemetry mismatch: tiles=" +
               std::to_string(telemetry.query_tiles) + " completed=" +
               std::to_string(telemetry.completed_query_rows) + " emitted=" +
               std::to_string(telemetry.emitted_pairs) + " finite=" +
               std::to_string(telemetry.finite_distance_pairs) +
               " exhaustive=" + std::to_string(telemetry.exhaustive_rounds));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

// Suspension must reconstruct the same top-k bound regardless of work quantum.
void bounded_traversal_resumes_identically() {
    std::vector<PointRow> query_rows;
    for (int i = 0; i < 48; ++i) {
        const double angle = double(i) * 0.37;
        query_rows.push_back({40.0 + 30.0 * std::cos(angle),
                              40.0 + 30.0 * std::sin(angle), CUGEO_GEOMETRY_CUDA_NONEMPTY});
    }
    query_rows.push_back({0, 0, CUGEO_GEOMETRY_CUDA_NULL});
    query_rows.push_back({5, 5, CUGEO_GEOMETRY_CUDA_EMPTY});
    HostPoints points(query_rows);
    std::vector<RegionRow> region_rows;
    for (int i = 0; i < 90; ++i) {
        const double x = double((i * 37) % 90);
        const double y = double((i * 53) % 90);
        region_rows.push_back(polygon(rectangle(x, y, x + 0.75, y + 0.5)));
    }
    region_rows.push_back(null_polygon());
    region_rows.push_back(empty_polygon());
    HostRegions regions(region_rows);

    struct Schedule {
        uint64_t work_per_launch;
        uint64_t point_tile;
        uint64_t capacity;
    };
    const Schedule schedules[] = {
        {1, 1, 1},      {1, 7, 5},        {4, 50, 64},
        {1024, 1023, 64}, {1024, 1024, 64}, {1024, 1025, 64},
        {1ull << 20, 1ull << 20, 64},
    };
    std::vector<Row> reference;
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry reference_telemetry{};
    for (uint64_t index = 0; index < std::size(schedules); ++index) {
        const auto& schedule = schedules[index];
        auto handles = prepare(points, regions, 1ull << 29, 4326, 4326,
                               schedule.work_per_launch, schedule.point_tile);
        const auto cursor_request = request(handles, 0, query_rows.size(), 6);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
                 handles.context, handles.queries, handles.index,
                 &cursor_request, &cursor, nullptr, &diagnostic),
             diagnostic, "resumable bounded traversal cursor");
        const auto rows = drain(cursor, schedule.capacity, 1ull << 29);
        auto telemetry =
            descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
                 cursor, &telemetry, &diagnostic),
             diagnostic, "resumable bounded traversal telemetry");
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        const auto label = " (schedule " + std::to_string(index) + ")";
        if (!index) {
            expect(rows.size() == 48 * 6,
                   "bounded traversal lost rows" + label);
            reference = rows;
            reference_telemetry = telemetry;
            continue;
        }
        expect(rows.size() == reference.size(),
               "suspended bounded traversal changed the row count" + label);
        for (uint64_t row = 0; row < rows.size(); ++row)
            expect(rows[row].query == reference[row].query &&
                       rows[row].target == reference[row].target &&
                       bits(rows[row].distance) ==
                           bits(reference[row].distance),
                   "suspended bounded traversal changed output row " +
                       std::to_string(row) + label);
        expect(telemetry.radius_rounds == reference_telemetry.radius_rounds &&
                   telemetry.exhaustive_rounds ==
                       reference_telemetry.exhaustive_rounds &&
                   telemetry.tree_node_visits ==
                       reference_telemetry.tree_node_visits &&
                   telemetry.bbox_candidate_pairs ==
                       reference_telemetry.bbox_candidate_pairs &&
                   telemetry.refinement_pairs ==
                       reference_telemetry.refinement_pairs &&
                   telemetry.finite_distance_pairs ==
                       reference_telemetry.finite_distance_pairs,
               "suspended bounded traversal changed traversal telemetry" +
                   label);
    }
    // Every retained pair is sorted by (distance, target) inside its query and
    // the queries are emitted in order, which is what the bounded walk must not
    // disturb.
    for (uint64_t row = 1; row < reference.size(); ++row) {
        const auto& previous = reference[row - 1];
        const auto& current = reference[row];
        expect(current.query >= previous.query,
               "bounded traversal emitted queries out of order");
        if (current.query != previous.query) continue;
        expect(previous.distance < current.distance ||
                   (previous.distance == current.distance &&
                    previous.target < current.target),
               "bounded traversal broke the (distance, target) rank order");
    }
}

// The far shell inflates the seed radius; retaining the near shell must
// immediately tighten the k-th-distance bound for the others.
void bounded_radius_prunes_beyond_the_kth() {
    HostPoints points({{0, 0}});
    HostRegions regions({
        polygon(rectangle(5, 0, 5, 0)),
        polygon(rectangle(10, 0, 10, 0)),
        polygon(rectangle(15, 0, 15, 0)),
        polygon(rectangle(20, 0, 20, 0)),
        polygon(rectangle(1000, 0, 1000, 0)),
    });
    auto handles = prepare(points, regions);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "bounded radius cursor");
    const auto rows = drain(cursor, 4, 1ull << 29);
    expect(rows.size() == 1 && rows[0].query == 0 && rows[0].target == 0 &&
               bits(rows[0].distance) == bits(5.0),
           "bounded radius pruning changed the exact nearest row");
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry,
                                                         &diagnostic),
         diagnostic, "bounded radius telemetry");
    expect(telemetry.radius_rounds == 1 && !telemetry.exhaustive_rounds &&
               telemetry.bbox_candidate_pairs == 1 &&
               telemetry.refinement_pairs == 1 &&
               telemetry.finite_distance_pairs == 1,
           "bounded radius did not prune past the k-th distance: rounds=" +
               std::to_string(telemetry.radius_rounds) + " candidates=" +
               std::to_string(telemetry.bbox_candidate_pairs) +
               " refinements=" +
               std::to_string(telemetry.refinement_pairs));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

// The boxes touch the query while exact distances exceed its seed radius.
void radius_jump_collapses_rounds() {
    HostPoints points({{0, 0}});
    std::vector<RegionRow> region_rows;
    for (int i = 0; i < 4; ++i) {
        const double extent = 1000.0 - double(i);
        region_rows.push_back(
            polygon({{0, extent}, {extent, 0}, {extent, extent}, {0, extent}}));
    }
    // Filler far enough out that it never enters the k-th-distance round, but
    // present so the density seed stays small.
    for (int i = 0; i < 60; ++i)
        region_rows.push_back(polygon(
            rectangle(900.0 + double(i) * 0.5, 900.0,
                      900.0 + double(i) * 0.5 + 0.25, 900.25)));
    HostRegions regions(region_rows);
    auto handles = prepare(points, regions);
    const auto cursor_request = request(handles, 0, 1, 4);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "radius jump cursor");
    const auto rows = drain(cursor, 8, 1ull << 29);
    expect(rows.size() == 4, "radius jump search lost its exact pairs");
    for (uint64_t rank = 0; rank < rows.size(); ++rank) {
        // Rank order is by exact distance, so the smallest triangle first.
        const double extent = 997.0 + double(rank);
        const double expected = extent / std::sqrt(2.0);
        expect(rows[rank].query == 0 && rows[rank].target == 3 - rank &&
                   std::fabs(rows[rank].distance - expected) < 1.0e-9,
               "radius jump changed the exact nearest row at rank " +
                   std::to_string(rank) + ": target " +
                   std::to_string(rows[rank].target) + " distance " +
                   std::to_string(rows[rank].distance));
    }
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry,
                                                         &diagnostic),
         diagnostic, "radius jump telemetry");
    // One round to collect the four candidates, one confirming round at the
    // exact fourth distance. Doubling from the density seed needed more.
    expect(telemetry.radius_rounds == 2 && !telemetry.exhaustive_rounds,
           "radius jump did not collapse the doubling schedule: rounds=" +
               std::to_string(telemetry.radius_rounds) + " exhaustive=" +
               std::to_string(telemetry.exhaustive_rounds));
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

// k far beyond the eligible targets sizes the lane workspace by the
// eligible count: a k of 2^30 over three eligible targets must not reserve
// 2^30 slots per query, and it emits exactly the rows of k = 3.
void workspace_sized_by_eligible_targets() {
    HostPoints points({{0.5, 0.5}, {7.0, -3.0}, {0, 0, CUGEO_GEOMETRY_CUDA_NULL}});
    HostRegions regions({
        polygon(rectangle(0, 0, 1, 1)),
        null_polygon(),
        polygon(rectangle(4, 4, 5, 5)),
        empty_polygon(),
        polygon(rectangle(-6, 2, -5, 3)),
    });
    auto handles = prepare(points, regions);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    std::vector<Row> reference;
    uint64_t reference_workspace = 0;
    for (uint64_t k : {3ull, 4ull, 1ull << 30}) {
        const auto cursor_request = request(handles, 0, 3, k);
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
                 handles.context, handles.queries, handles.index,
                 &cursor_request, &cursor, nullptr, &diagnostic),
             diagnostic, "k-beyond-targets cursor create");
        const auto rows = drain(cursor, 8, 1ull << 29);
        auto telemetry =
            descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
                 cursor, &telemetry, &diagnostic),
             diagnostic, "k-beyond-targets telemetry");
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        expect(telemetry.k == k && rows.size() == 6,
               "k beyond eligible targets changed the emitted rows");
        if (k == 3) {
            reference = rows;
            reference_workspace = telemetry.logical_workspace_peak_bytes;
            continue;
        }
        for (uint64_t row = 0; row < rows.size(); ++row)
            expect(rows[row].query == reference[row].query &&
                       rows[row].target == reference[row].target &&
                       bits(rows[row].distance) ==
                           bits(reference[row].distance),
                   "k beyond eligible targets changed an exact row");
        expect(telemetry.logical_workspace_peak_bytes <=
                   reference_workspace,
               "k beyond eligible targets grew the lane workspace");
    }
}

}  // namespace point_region_nearest_search
