// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_nearest_fixture.hpp"
#include "nearest_point_tile.hpp"

namespace {

struct QuantumRun {
    std::vector<Row> rows;
    cugeo_geometry_cuda_point_region_nearest_cursor_info info{};
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry{};
};

Ring densified_rectangle(double extent, uint64_t segments_per_side);
RegionRow long_refinement_polygon();



QuantumRun run_quantum_case(uint64_t configured_work) {
    HostPoints points({{0, 0}});
    HostRegions regions({long_refinement_polygon()});
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326,
                           configured_work);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "quantum comparison cursor create");

    QuantumRun run;
    run.rows = drain(cursor, 1, 1ull << 29);
    run.info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &run.info,
                                                    &diagnostic),
         diagnostic, "quantum comparison cursor info");
    run.telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             cursor, &run.telemetry, &diagnostic),
         diagnostic, "quantum comparison telemetry");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    return run;
}

void nearest_private_work_quantum() {
    // Configured work 1, 16, 128, 1024, and the context admission maximum
    // exercise effective nearest work quanta 8, 128, 1024, and the checked
    // 1024 cap.
    const auto small = run_quantum_case(1);
    const auto reference = run_quantum_case(16);
    const auto base = run_quantum_case(128);
    const auto capped = run_quantum_case(1024);
    const auto maximum_admitted =
        run_quantum_case(UINT64_MAX / (32ull * 32ull));

    const auto exact = [&](const QuantumRun& run) {
        return run.rows.size() == 1 && run.rows[0].query == 0 &&
               run.rows[0].target == 0 &&
               bits(run.rows[0].distance) == bits(small.rows[0].distance) &&
               run.info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
               run.info.completed_query_rows == 1 &&
               run.info.emitted_rows == 1 &&
               run.telemetry.completed_query_rows == 1 &&
               run.telemetry.radius_rounds ==
                   small.telemetry.radius_rounds &&
               run.telemetry.tree_node_visits ==
                   small.telemetry.tree_node_visits &&
               run.telemetry.bbox_candidate_pairs ==
                   small.telemetry.bbox_candidate_pairs &&
               run.telemetry.refinement_pairs ==
                   small.telemetry.refinement_pairs &&
               run.telemetry.finite_distance_pairs ==
                   small.telemetry.finite_distance_pairs;
    };
    expect(exact(small) && exact(reference) && exact(base) && exact(capped) &&
               exact(maximum_admitted),
           "nearest work quantum changed exact output or logical progress");
    expect(small.telemetry.cursor_launches >
                   reference.telemetry.cursor_launches &&
               reference.telemetry.cursor_launches >
                   base.telemetry.cursor_launches &&
               base.telemetry.cursor_launches ==
                   capped.telemetry.cursor_launches &&
               capped.telemetry.cursor_launches ==
                   maximum_admitted.telemetry.cursor_launches,
           "nearest work quantum did not reduce and cap cursor launches");
    std::cout << "nearest quantum cursor launches: effective-8="
              << small.telemetry.cursor_launches << " effective-128="
              << reference.telemetry.cursor_launches << " effective-1024="
              << base.telemetry.cursor_launches << " capped-1024="
              << capped.telemetry.cursor_launches << " maximum-admitted="
              << maximum_admitted.telemetry.cursor_launches << '\n';
}

Ring densified_rectangle(double extent, uint64_t segments_per_side) {
    Ring ring;
    ring.reserve(4 * segments_per_side + 1);
    for (uint64_t i = 0; i < segments_per_side; ++i)
        ring.emplace_back(-extent + 2 * extent * double(i) /
                                        double(segments_per_side),
                          -extent);
    for (uint64_t i = 0; i < segments_per_side; ++i)
        ring.emplace_back(extent,
                          -extent + 2 * extent * double(i) /
                                        double(segments_per_side));
    for (uint64_t i = 0; i < segments_per_side; ++i)
        ring.emplace_back(extent - 2 * extent * double(i) /
                                       double(segments_per_side),
                          extent);
    for (uint64_t i = 0; i < segments_per_side; ++i)
        ring.emplace_back(-extent,
                          extent - 2 * extent * double(i) /
                                       double(segments_per_side));
    ring.push_back(ring.front());
    return ring;
}

// A Point at the centre of a densified square hole. No hole edge block lies
// beyond the running minimum, and the Point is not in the polygon interior,
// so neither edge pruning nor a coverage certificate can shorten the exact
// metric walk of the hole's 4096 edges.
RegionRow long_refinement_polygon() {
    return polygon(densified_rectangle(20, 1024),
                   {densified_rectangle(10, 1024)});
}

// A tile that needs hundreds of step launches (one densified polygon, work
// quantum 8) completes within one next: launches are batched between
// progress reads, and cancellation before next still publishes nothing.
void whole_tile_progress_and_cancellation() {
    HostPoints points({{0, 0}});
    HostRegions regions({long_refinement_polygon()});
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326, 1);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "whole-tile cursor create");

    cugeo_geometry_cuda_result* page = nullptr;
    auto step_stats = descriptor<cugeo_geometry_cuda_stats>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_next(
             cursor, 1, &page, &step_stats, &diagnostic),
         diagnostic, "whole-tile next");
    auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
    call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
         "whole-tile page info");
    auto info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info,
                                                    &diagnostic),
         diagnostic, "whole-tile cursor info");
    expect(page_info.length == 1 && info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
               info.batches == 1 && info.completed_query_rows == 1 &&
               info.submitted_launches > 64 &&
               step_stats.kernel_launches > 64 &&
               step_stats.scalar_reads < step_stats.kernel_launches / 4,
           "nearest next did not finish its tile with batched progress reads");
    cugeo_geometry_cuda_result_release(page);
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);

    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "cancelled whole-tile cursor create");
    call(cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, &diagnostic),
         diagnostic, "cancel whole-tile cursor");
    page = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(
               cursor, 1, &page, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CANCELLED &&
               page == nullptr,
           "cancelled nearest cursor published a page");
    auto cancelled = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
             cursor, &cancelled, &diagnostic),
         diagnostic, "cancelled whole-tile cursor info");
    expect(cancelled.state == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
               cancelled.terminal_status == CUGEO_GEOMETRY_CUDA_CANCELLED &&
               !cancelled.completed_query_rows && !cancelled.emitted_rows,
           "nearest cancellation changed committed progress");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void exact_order_paging_and_telemetry() {
    HostPoints points({{1, 1},
                       {12, 2},
                       {25, 1},
                       {0, 0, CUGEO_GEOMETRY_CUDA_NULL},
                       {0, 0, CUGEO_GEOMETRY_CUDA_EMPTY}});
    HostRegions regions({
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(10, 0, 14, 4), {rectangle(11, 1, 13, 3)}),
        multipolygon({rectangle(20, 0, 22, 2),
                      rectangle(30, 0, 32, 2)}),
        polygon(rectangle(0, 0, 2, 2)),
        null_polygon(),
        empty_polygon(),
    });
    constexpr uint64_t owned_limit = 1ull << 29;
    auto handles = prepare(points, regions, owned_limit, 4326, 4326, 1024, 2,
                           1ull << 24, 3);
    const auto cursor_request = request(handles, 0, 5, 7);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    auto create_stats = descriptor<cugeo_geometry_cuda_stats>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, &create_stats, &diagnostic),
         diagnostic, "nearest cursor create");
    expect(create_stats.reused_index == 1 &&
               create_stats.context_owned_device_bytes <= owned_limit,
           "nearest create did not reuse the admitted prepared index");

    auto initial = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &initial,
                                                         &diagnostic),
         diagnostic, "initial telemetry");
    expect(initial.provider == CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP &&
               initial.distance_mode == CUGEO_GEOMETRY_CUDA_KNN_PLANAR &&
               initial.first_query == 0 && initial.query_count == 5 &&
               initial.k == 7 && initial.index_preparation_count == 1 &&
               initial.index_reuse_count >= 1 &&
               initial.retained_index_bytes > 0 &&
               initial.admitted_query_tile_rows == 2 &&
               initial.null_query_rows == 1 &&
               initial.empty_query_rows == 1 &&
               initial.inactive_target_rows == 2 &&
               initial.logical_workspace_peak_bytes > 0 &&
               initial.physical_workspace_peak_bytes >=
                   initial.logical_workspace_peak_bytes,
           "initial fixed-k telemetry mismatch");

    cugeo_geometry_cuda_point_region_nearest_cursor* reused = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &reused, nullptr, &diagnostic),
         diagnostic, "reused nearest cursor create");
    auto index_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(handles.index, &index_info, &diagnostic),
         diagnostic, "reused index info");
    expect(index_info.preparation_count == 1 && index_info.reuse_count >= 2,
           "second nearest cursor rebuilt rather than reused the index");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(reused);

    const auto actual = drain(cursor, 1, owned_limit, 4);
    const std::vector<Row> expected{{0, 0, 0},  {0, 3, 0},  {0, 1, 9},
                                    {0, 2, 19}, {1, 1, 1},  {1, 2, 8},
                                    {1, 0, 10}, {1, 3, 10}, {2, 2, 3},
                                    {2, 1, 11}, {2, 0, 23}, {2, 3, 23}};
    expect(actual.size() == expected.size(),
           "k greater than eligible targets emitted the wrong row count");
    for (uint64_t row = 0; row < expected.size(); ++row) {
        expect(actual[row].query == expected[row].query &&
                   actual[row].target == expected[row].target &&
                   bits(actual[row].distance) == bits(expected[row].distance),
               "query-major distance/target ordering or exact distance mismatch at row " +
                   std::to_string(row));
    }

    auto info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info,
                                                    &diagnostic),
         diagnostic, "final cursor info");
    auto telemetry = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry,
                                                         &diagnostic),
         diagnostic, "final telemetry");
    expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE && info.completed_query_rows == 5 &&
               info.emitted_rows == expected.size() && info.batches >= 12 &&
               telemetry.completed_query_rows == 5 &&
               telemetry.emitted_pairs == expected.size() &&
               telemetry.requested_pair_capacity == 1 &&
               telemetry.effective_pair_capacity == 1 &&
               telemetry.maximum_emitted_page_rows == 1 &&
               telemetry.query_tiles == 3 &&
               telemetry.radius_rounds == 3 &&
               telemetry.exhaustive_rounds == 3 &&
               telemetry.tree_node_visits >= telemetry.bbox_candidate_pairs &&
               telemetry.bbox_candidate_pairs == 12 &&
               telemetry.refinement_pairs == 12 &&
               telemetry.finite_distance_pairs == 12 &&
               telemetry.cursor_launches > 0 &&
               telemetry.physical_workspace_peak_bytes >=
                   telemetry.logical_workspace_peak_bytes,
           "final fixed-k progress, telemetry, or page bound mismatch");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);

    const auto tie_request = request(handles, 0, 1, 1);
    cugeo_geometry_cuda_point_region_nearest_cursor* tie_cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &tie_request,
             &tie_cursor, nullptr, &diagnostic),
         diagnostic, "kth tie cursor create");
    const auto tie_rows = drain(tie_cursor, 1, owned_limit);
    expect(tie_rows.size() == 1 && tie_rows[0].query == 0 &&
               tie_rows[0].target == 0 && bits(tie_rows[0].distance) == 0,
           "equal-distance kth boundary did not use stable target identity");
    auto tie_telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             tie_cursor, &tie_telemetry, &diagnostic),
         diagnostic, "kth tie telemetry");
    expect(tie_telemetry.refinement_pairs == 2 &&
               tie_telemetry.finite_distance_pairs == 2,
           "duplicate equal-distance targets were not each refined once");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(tie_cursor);
}

void identity_owner_and_mode_guards() {
    HostPoints points({{1, 1}});
    HostRegions regions({polygon(rectangle(0, 0, 2, 2))});
    auto handles = prepare(points, regions);
    auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;

    auto stale_query = cursor_request;
    ++stale_query.expected_query_identity.lo;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, handles.index, &stale_query,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE &&
               !cursor,
           "stale immutable query identity was accepted");

    auto stale_target = cursor_request;
    ++stale_target.expected_region_identity.assurance_lo;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, handles.index, &stale_target,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE &&
               !cursor,
           "stale immutable target identity was accepted");

    auto spheroid = cursor_request;
    spheroid.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_SPHEROID;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, handles.index, &spheroid,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !cursor,
           "spheroid fixed-k mode was not rejected explicitly");

    auto foreign = prepare(points, regions);
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, foreign.index,
               &cursor_request, &cursor, nullptr, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_WRONG_OWNER &&
               !cursor,
           "foreign prepared index was accepted by nearest cursor");
}

void lifecycle_capacity_and_zero_domain() {
    HostPoints points({{1, 1}});
    HostRegions regions({polygon(rectangle(0, 0, 2, 2))});
    auto handles = prepare(points, regions);
    auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;

    auto invalid = cursor_request;
    invalid.k = 0;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, handles.index, &invalid,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !cursor,
           "zero k was accepted");
    invalid = cursor_request;
    invalid.k = uint64_t(INT32_MAX) + 1;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, handles.index, &invalid,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !cursor,
           "k above the fixed-k profile was accepted");
    invalid = cursor_request;
    invalid.flags = 1;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               handles.context, handles.queries, handles.index, &invalid,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !cursor,
           "unknown nearest flags were accepted");

    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "cancel cursor create");
    call(cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, &diagnostic),
         diagnostic, "cancel nearest cursor");
    cugeo_geometry_cuda_result* page = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(
               cursor, 1, &page, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CANCELLED &&
               page == nullptr,
           "cancelled nearest cursor published a page");
    auto cancelled = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
             cursor, &cancelled, &diagnostic),
         diagnostic, "cancelled nearest info");
    expect(cancelled.state == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
               cancelled.terminal_status == CUGEO_GEOMETRY_CUDA_CANCELLED &&
               !cancelled.batches && !cancelled.completed_query_rows &&
               !cancelled.emitted_rows,
           "cancelled nearest cursor committed progress");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);

    auto mismatched = prepare(points, regions, 1ull << 29, 4326, 3857);
    auto mismatch_request = request(mismatched, 0, 1, 1);
    cursor = nullptr;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(
               mismatched.context, mismatched.queries, mismatched.index,
               &mismatch_request, &cursor, nullptr, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !cursor,
           "present nearest operands with mismatched SRIDs were accepted");

    HostRegions no_regions({});
    auto empty_target = prepare(points, no_regions, 1ull << 29, 4326, 3857);
    auto empty_request = request(empty_target, 0, 1, 3);
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             empty_target.context, empty_target.queries, empty_target.index,
             &empty_request, &cursor, nullptr, &diagnostic),
         diagnostic, "empty-target cursor create");
    auto empty_info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &empty_info,
                                                    &diagnostic),
         diagnostic, "empty-target info");
    expect(empty_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
               empty_info.completed_query_rows == 1 &&
               !empty_info.emitted_rows,
           "empty target domain did not complete without output");
    expect(drain(cursor, 1, 1ull << 29).empty(),
           "empty target domain emitted nearest rows");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void selected_index_source_lineage() {
    HostPoints points({{1, 1}});
    HostRegions regions({
        polygon(rectangle(100, 0, 102, 2)),
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(200, 0, 202, 2)),
        polygon(rectangle(10, 0, 12, 2)),
    });
    auto handles = prepare(points, regions);
    HostRegions literal_regions({polygon(rectangle(0, 0, 12, 2))});
    auto literal_desc = literal_regions.geometry(901);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* literal = nullptr;
    call(cugeo_geometry_cuda_geometry_upload(handles.context, &literal_desc, &literal,
                               &diagnostic),
         diagnostic, "selection literal upload");
    auto filter = descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    filter.row_count = 4;
    cugeo_geometry_cuda_result* selection = nullptr;
    call(cugeo_geometry_cuda_filter_literal_region_intersects(
             handles.context, literal, handles.regions, &filter, &selection,
             nullptr, &diagnostic),
         diagnostic, "selection mask");
    cugeo_geometry_cuda_index* selected = nullptr;
    call(row_ordinal_index::prepare_selected(handles.context, handles.regions, selection,
                                             &selected, nullptr, nullptr, &diagnostic),
         diagnostic, "selected nearest index");
    cugeo_geometry_cuda_result_release(selection);
    cugeo_geometry_cuda_geometry_release(literal);
    cugeo_geometry_cuda_index_release(handles.index);
    handles.index = selected;

    const auto cursor_request = request(handles, 0, 1, 2);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "selected nearest cursor");
    const auto rows = drain(cursor, 1, 1ull << 29);
    expect(rows.size() == 2 && rows[0].query == 0 && rows[0].target == 1 &&
               bits(rows[0].distance) == bits(0.0) &&
               rows[1].query == 0 && rows[1].target == 3 &&
               bits(rows[1].distance) == bits(9.0),
           "selected nearest index lost original target source-row lineage");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void selected_query_rows_contract() {
    HostPoints points({
        {1, 1},
        {11, 1},
        {0, 0, CUGEO_GEOMETRY_CUDA_NULL},
        {31, 1},
        {0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
    });
    HostRegions regions({
        polygon(rectangle(0, 0, 2, 2)),
        polygon(rectangle(10, 0, 12, 2)),
        polygon(rectangle(30, 0, 32, 2)),
    });
    auto handles = prepare(points, regions, 1ull << 29, 4326, 4326, 1024, 2,
                           1ull << 24, 3);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = -1;
    call(cugeo_geometry_cuda_context_cuda_identity(handles.context, &native, &ordinal,
                                     &diagnostic),
         diagnostic, "selected-query CUDA identity");
    expect(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
               cuCtxSetCurrent(native) == CUDA_SUCCESS,
           "selected-query CUDA context bind failed");
    CUstream producer = nullptr;
    CUdeviceptr device_rows = 0;
    expect(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
               cuMemAlloc(&device_rows, 5 * sizeof(uint64_t)) ==
                   CUDA_SUCCESS,
           "selected-query device input allocation failed");
    const auto selection = [&](const std::vector<uint64_t>& rows) {
        expect(rows.size() <= 5 &&
                   (rows.empty() ||
                    cuMemcpyHtoDAsync(device_rows, rows.data(),
                                      rows.size() * sizeof(uint64_t),
                                      producer) == CUDA_SUCCESS),
               "selected-query row upload failed");
        auto out = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        out.count = rows.size();
        out.rows = rows.empty()
            ? nullptr
            : reinterpret_cast<const uint64_t*>(device_rows);
        out.rows_bytes = rows.size() * sizeof(uint64_t);
        out.cuda_context = native;
        out.producer_stream = producer;
        out.device_ordinal = ordinal;
        return out;
    };

    const std::vector<uint64_t> selected{0, 2, 3, 4};
    auto selected_request = request(handles, 0, selected.size(), 1);
    auto selected_desc = selection(selected);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    auto create_stats = descriptor<cugeo_geometry_cuda_stats>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
             handles.context, handles.queries, handles.index,
             &selected_request, &selected_desc, &cursor, &create_stats,
             &diagnostic),
         diagnostic, "selected-query nearest cursor");
    expect(create_stats.d2d_bytes == selected_desc.rows_bytes &&
               !create_stats.h2d_bytes,
           "selected query rows were not retained device-to-device");
    const std::vector<uint64_t> replacement(4, UINT64_MAX);
    expect(cuMemcpyHtoDAsync(device_rows, replacement.data(),
                             replacement.size() * sizeof(uint64_t),
                             producer) == CUDA_SUCCESS &&
               cuStreamSynchronize(producer) == CUDA_SUCCESS,
           "selected-query caller mutation failed");
    const auto selected_output = drain(cursor, 1, 1ull << 29, 4);
    expect(selected_output.size() == 2 &&
               selected_output[0].query == 0 &&
               selected_output[0].target == 0 &&
               bits(selected_output[0].distance) == bits(0.0) &&
               selected_output[1].query == 3 &&
               selected_output[1].target == 2 &&
               bits(selected_output[1].distance) == bits(0.0),
           "selected query rows lost sparse source order or lineage");
    auto telemetry =
        descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(
             cursor, &telemetry, &diagnostic),
         diagnostic, "selected-query nearest telemetry");
    expect(telemetry.query_count == 4 &&
               telemetry.completed_query_rows == 4 &&
               telemetry.query_tiles == 2 &&
               telemetry.null_query_rows == 1 &&
               telemetry.empty_query_rows == 1 &&
               telemetry.emitted_pairs == 2,
           "selected query telemetry mismatch");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);

    const std::vector<uint64_t> parity_rows{1, 2, 3};
    auto explicit_request = request(handles, 0, parity_rows.size(), 1);
    auto parity_desc = selection(parity_rows);
    cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
             handles.context, handles.queries, handles.index,
             &explicit_request, &parity_desc, &cursor, nullptr,
             &diagnostic),
         diagnostic, "explicit parity cursor");
    const auto explicit_output = drain(cursor, 2, 1ull << 29);
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    const auto contiguous_request = request(handles, 1, 3, 1);
    cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index,
             &contiguous_request, &cursor, nullptr, &diagnostic),
         diagnostic, "contiguous parity cursor");
    const auto contiguous_output = drain(cursor, 2, 1ull << 29);
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    expect(explicit_output.size() == contiguous_output.size(),
           "selected and contiguous query domains differ in cardinality");
    for (uint64_t i = 0; i < explicit_output.size(); ++i)
        expect(explicit_output[i].query == contiguous_output[i].query &&
                   explicit_output[i].target ==
                       contiguous_output[i].target &&
                   bits(explicit_output[i].distance) ==
                       bits(contiguous_output[i].distance),
               "selected and contiguous query domains differ in output");

    const auto rejected = [&](const std::vector<uint64_t>& rows,
                              const char* message) {
        auto invalid = request(handles, 0, rows.size(), 1);
        auto invalid_desc = selection(rows);
        auto rejected_stats = descriptor<cugeo_geometry_cuda_stats>();
        cursor = reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(
            uintptr_t{1});
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
                   handles.context, handles.queries, handles.index,
                   &invalid, &invalid_desc, &cursor, &rejected_stats,
                   &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !cursor && rejected_stats.kernel_launches == 1 &&
                   rejected_stats.scalar_reads == 1,
               message);
    };
    rejected({0, 5},
             "out-of-bounds selected query row reached geometry preflight");
    rejected({0, 0},
             "duplicate selected query row reached geometry preflight");
    rejected({3, 0},
             "unsorted selected query rows reached geometry preflight");

    auto invalid = request(handles, 0, 2, 1);
    auto invalid_desc = selection({0, 1});
    invalid_desc.rows_bytes = sizeof(uint64_t);
    cursor = reinterpret_cast<cugeo_geometry_cuda_point_region_nearest_cursor*>(
        uintptr_t{1});
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
               handles.context, handles.queries, handles.index, &invalid,
               &invalid_desc, &cursor, nullptr, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !cursor,
           "short selected query row extent was accepted");
    invalid = request(handles, 0, 1, 1);
    invalid_desc = selection({0});
    invalid_desc.rows = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
               handles.context, handles.queries, handles.index, &invalid,
               &invalid_desc, &cursor, nullptr, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !cursor,
           "selected query bytes without a list were accepted");
    invalid = request(handles, 1, 1, 1);
    invalid_desc = selection({0});
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
               handles.context, handles.queries, handles.index, &invalid,
               &invalid_desc, &cursor, nullptr, &diagnostic) ==
               CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !cursor,
           "selected rows with first_query were accepted");

    auto empty = request(handles, 0, 0, 1);
    const auto empty_desc = selection({});
    cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
             handles.context, handles.queries, handles.index, &empty,
             &empty_desc, &cursor, nullptr, &diagnostic),
         diagnostic, "empty selected-query cursor");
    auto empty_info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
             cursor, &empty_info, &diagnostic),
         diagnostic, "empty selected-query info");
    expect(empty_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
               !empty_info.completed_query_rows &&
               drain(cursor, 1, 1ull << 29).empty(),
           "empty selected query domain did not complete without output");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    expect(cuMemFree(device_rows) == CUDA_SUCCESS &&
               cuStreamDestroy(producer) == CUDA_SUCCESS &&
               cuCtxSetCurrent(previous) == CUDA_SUCCESS,
           "selected-query device input retirement failed");
}

void non_axis_exact_distance() {
    HostPoints points({{3, 3}});
    HostRegions regions({polygon(
        {{0, 0}, {2, 0}, {0, 2}, {0, 0}})});
    auto handles = prepare(points, regions);
    const auto cursor_request = request(handles, 0, 1, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index, &cursor_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "non-axis nearest cursor");
    const auto rows = drain(cursor, 1, 1ull << 29);
    expect(rows.size() == 1 && bits(rows[0].distance) == bits(std::sqrt(8.0)),
           "non-axis exact binary64 segment distance mismatch");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}
}  // namespace

namespace point_region_nearest_search {

void validity_shapes_ranked();
void resumable_progressive_radius();
void density_seed_shell_equality();
void general_guard_shell_novelty();
void unproved_policy_exhaustive_fallback();
void minimum_seed_preserves_round_bound();
void page_and_typed_lease_lifetime();
void cursor_pinned_control_mirror_budget();
void wide_tile_pack_order();
void bounded_traversal_resumes_identically();
void bounded_radius_prunes_beyond_the_kth();
void radius_jump_collapses_rounds();
void workspace_sized_by_eligible_targets();

}  // namespace point_region_nearest_search

using namespace point_region_nearest_search;

int main() {
    try {
            nearest_private_work_quantum();
        whole_tile_progress_and_cancellation();
        exact_order_paging_and_telemetry();
        identity_owner_and_mode_guards();
        lifecycle_capacity_and_zero_domain();
        selected_index_source_lineage();
        selected_query_rows_contract();
        non_axis_exact_distance();
        validity_shapes_ranked();
        resumable_progressive_radius();
        density_seed_shell_equality();
        general_guard_shell_novelty();
        unproved_policy_exhaustive_fallback();
        minimum_seed_preserves_round_bound();
        page_and_typed_lease_lifetime();
        cursor_pinned_control_mirror_budget();
        wide_tile_pack_order();
        bounded_traversal_resumes_identically();
        bounded_radius_prunes_beyond_the_kth();
        radius_jump_collapses_rounds();
        workspace_sized_by_eligible_targets();
        std::cout << "fixed-k Point-to-Region nearest contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
