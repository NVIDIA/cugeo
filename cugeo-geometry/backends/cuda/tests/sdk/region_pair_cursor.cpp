// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_pair_cursor_fixture.hpp"

#include <algorithm>

namespace {

using namespace region_pair_fixture;

void mixed_family_exactness() {
    HostRegions regions({
        linestring({{0, 0}, {10, 10}}),
        linestring({{0, 10}, {10, 0}}),
        linestring({{5, 5}, {15, 15}}),
        linestring({{10, 10}, {12, 8}}),
        linestring({{20, 20}, {21, 21}}),
        polygon(rectangle(2, 2, 8, 8)),
        polygon(rectangle(0, 0, 10, 10), {rectangle(3, 3, 7, 7)}),
        linestring({{4, 5}, {6, 5}}),
        linestring({{3, 4}, {4, 4}}),
        null_linestring(),
        empty_linestring(),
        linestring({{0, 10}, {10, 0}}),
    });
    const std::vector<int64_t> keys{5, 6, 7, 8, 9, 20, 30, 10, 11, 12, 13, 14};
    const std::vector<uint8_t> validity(keys.size(), 1);
    PairBag expected;
    for (uint64_t left = 0; left < regions.rows.size(); ++left)
        for (uint64_t right = 0; right < regions.rows.size(); ++right)
            if (keys[left] < keys[right] &&
                reference_intersects(regions.rows[left], regions.rows[right]))
                expected.emplace(left, right);
    expect(expected.count({0, 1}) == 1, "crossing lines missing from reference");
    expect(expected.count({0, 2}) == 1, "collinear overlap missing from reference");
    expect(expected.count({0, 3}) == 1, "endpoint touch missing from reference");
    expect(expected.count({4, 5}) == 0, "disjoint line/polygon reference mismatch");
    expect(expected.count({7, 6}) == 0, "line inside polygon hole intersected");
    expect(expected.count({8, 5}) == 1, "contained line/polygon pair missing");

    auto handles = prepare(regions, keys, validity);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto geometry_info = descriptor<cugeo_geometry_cuda_geometry_info>();
    call(cugeo_geometry_cuda_geometry_get_info(handles.context, handles.geometry,
                                 &geometry_info, &diagnostic),
         diagnostic, "mixed geometry info");
    expect(geometry_info.family_mask ==
               (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON),
           "mixed geometry family evidence was not preserved");
    const auto cursor_request = request(handles.index, regions.rows.size());
    for (const auto capacity : {uint64_t{1}, uint64_t{7}}) {
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index,
                                             &cursor_request, &cursor, nullptr,
                                             &diagnostic),
             diagnostic, "mixed cursor create");
        expect(drain(cursor, capacity, false) == expected,
               "mixed-family cursor differs from exact CPU reference");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    }
}

// A row with a coordinate outside the warp refinement's band takes the
// serial classifier; lines must keep their contacts there too.
void out_of_band_mixed_families() {
    constexpr double tiny = 0x1p-400;
    HostRegions regions({
        polygon(rectangle(0, 0, 4, 4)),
        linestring({{tiny, 1}, {6, 1}}),
        linestring({{-1, tiny}, {-1, 5}}),
        linestring({{-2, 2}, {tiny, 2}}),
        polygon({{tiny, 10}, {4, 10}, {4, 14}, {tiny, 14}, {tiny, 10}}),
        linestring({{2, 9}, {2, 11}}),
        linestring({{5, 1}, {7, 1}}),
    });
    PairBag expected;
    for (uint64_t left = 0; left < regions.rows.size(); ++left)
        for (uint64_t right = left + 1; right < regions.rows.size(); ++right)
            if (reference_intersects(regions.rows[left], regions.rows[right]))
                expected.emplace(left, right);
    expect(expected == PairBag{{0, 1}, {0, 3}, {2, 3}, {4, 5}, {1, 6}},
           "out-of-band reference differs from the designed contacts");
    auto handles = prepare(regions);
    const auto cursor_request = request(handles.index, regions.rows.size());
    for (const auto capacity : {uint64_t{1}, uint64_t{16}}) {
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index,
                                             &cursor_request, &cursor, nullptr,
                                             &diagnostic),
             diagnostic, "out-of-band cursor create");
        expect(drain(cursor, capacity, false) == expected,
               "out-of-band mixed-family cursor differs from exact CPU reference");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    }
}

void correctness_and_paging() {
    HostRegions regions({
        polygon(rectangle(0, 0, 10, 10)),
        polygon(rectangle(8, 8, 12, 12)),
        polygon(rectangle(20, 20, 22, 22)),
        polygon(rectangle(2, 2, 4, 4)),
        polygon(rectangle(0, 0, 10, 10), {rectangle(3, 3, 7, 7)}),
        polygon(rectangle(4, 4, 6, 6)),
        multipolygon({rectangle(30, 30, 31, 31),
                      rectangle(9, 9, 11, 11)}),
        null_polygon(),
        empty_polygon(),
        polygon(rectangle(8, 8, 12, 12)),
        polygon({{0, 0}, {4, 0}, {0, 4}, {0, 0}}),
        polygon({{4, 4}, {4, 1}, {1, 4}, {4, 4}}),
        // Distinct double-precision boxes whose conservative outward FP32
        // bounds overlap at the 2^24 rounding edge.
        polygon(rectangle(16777216.0, 0, 16777216.25, 1)),
        polygon(rectangle(16777216.5, 0, 16777216.75, 1)),
    });
    const std::vector<int64_t> keys{50, 10, 30, 40, 20, 60,
                                    15, 70, 5,  10, 25, 35,
                                    75, 80};
    const std::vector<uint8_t> validity{1, 1, 1, 1, 1, 1,
                                        1, 1, 1, 1, 0, 1,
                                        1, 1};
    PairBag expected;
    for (uint64_t left = 0; left < regions.rows.size(); ++left)
        for (uint64_t right = 0; right < regions.rows.size(); ++right)
            if (validity[left] && validity[right] &&
                keys[left] < keys[right] &&
                reference_intersects(regions.rows[left], regions.rows[right]))
                expected.emplace(left, right);
    expect(expected.count({1, 0}) == 1,
           "reference did not exercise nonmonotonic key orientation");
    expect(expected.count({0, 1}) == 0,
           "reference accidentally substituted row order for key order");
    expect(expected.count({1, 9}) == 0,
           "equal duplicate keys were not excluded by the reference");
    expect(expected.count({12, 13}) == 0,
           "rounding-edge boxes unexpectedly intersect in the reference");

    auto handles = prepare(regions, keys, validity);
    const auto cursor_request = request(handles.index, regions.rows.size());

    auto run = [&](uint64_t capacity, bool retry) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        auto create_stats = descriptor<cugeo_geometry_cuda_stats>();
        call(cugeo_geometry_cuda_region_pair_cursor_create(
                 handles.context, handles.index, handles.index, &cursor_request, &cursor,
                 &create_stats, &diagnostic),
             diagnostic, "cursor create");
        const auto result = drain(cursor, capacity, retry);
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic),
             diagnostic, "final info");
        auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry,
                                                    &diagnostic),
             diagnostic, "final telemetry");
        expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
                   info.completed_left_rows == regions.rows.size() &&
                   info.emitted_rows == expected.size(),
               "final cursor progress mismatch");
        expect(telemetry.completed_left_rows == regions.rows.size() &&
                   telemetry.bbox_candidate_pairs >=
                       telemetry.refinement_pairs &&
                   telemetry.refinement_pairs >
                       telemetry.exact_match_pairs &&
                   telemetry.exact_match_pairs == expected.size() &&
                   telemetry.emitted_pairs == expected.size() &&
                   telemetry.index_preparation_count == 1 &&
                   telemetry.index_reuse_count >= 1 &&
                   telemetry.requested_pair_capacity == capacity &&
                   telemetry.effective_pair_capacity ==
                       std::min(capacity, telemetry.refinement_pairs) &&
                   telemetry.maximum_emitted_page_rows <= capacity,
               "final region-pair telemetry mismatch");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        return result;
    };

    const auto capacity_one = run(1, true);
    const auto capacity_four = run(4, false);
    // The whole result row bound: the page is sized to the candidates.
    const auto capacity_bound = run(64, false);
    expect(capacity_bound == expected,
           "row-bound cursor differs from unpruned CPU reference");
    expect(capacity_one == expected,
           "capacity-one cursor differs from unpruned CPU reference");
    expect(capacity_four == expected,
           "capacity-four cursor differs from unpruned CPU reference");

    auto sliced_request = cursor_request;
    sliced_request.left_offset = 1;
    sliced_request.left_count = 5;
    PairBag sliced_expected;
    for (uint64_t left = sliced_request.left_offset;
         left < sliced_request.left_offset + sliced_request.left_count;
         ++left)
        for (uint64_t right = 0; right < regions.rows.size(); ++right)
            if (validity[left] && validity[right] &&
                keys[left] < keys[right] &&
                reference_intersects(regions.rows[left],
                                     regions.rows[right]))
                sliced_expected.emplace(left, right);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* sliced = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &sliced_request, &sliced,
             nullptr, &diagnostic),
         diagnostic, "sliced cursor create");
    expect(drain(sliced, 2, false) == sliced_expected,
           "sliced left domain differs from unpruned CPU reference");
    cugeo_geometry_cuda_region_pair_cursor_release(sliced);
}

void cancellation_and_descriptors() {
    HostRegions regions({polygon(rectangle(0, 0, 2, 2)),
                         polygon(rectangle(1, 1, 3, 3))});
    const std::vector<int64_t> keys{9, 3};
    const std::vector<uint8_t> validity{1, 1};
    auto handles = prepare(regions, keys, validity);
    auto cursor_request = request(handles.index, regions.rows.size());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();

    auto stale = cursor_request;
    ++stale.expected_key_version_lo;
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    expect(cugeo_geometry_cuda_region_pair_cursor_create(
               handles.context, handles.index, handles.index, &stale, &cursor, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE &&
               cursor == nullptr,
           "stale region-pair key version was accepted");

    cursor_request.flags = 1;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(
               handles.context, handles.index, handles.index, &cursor_request, &cursor,
               nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "nonzero region-pair flags were accepted");
    cursor_request.flags = 0;

    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &cursor_request, &cursor,
             nullptr, &diagnostic),
         diagnostic, "cancel cursor create");
    call(cugeo_geometry_cuda_region_pair_cursor_cancel(cursor, &diagnostic), diagnostic,
         "cursor cancel");
    cugeo_geometry_cuda_result* page = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_next(cursor, 1, &page, nullptr,
                                         &diagnostic) == CUGEO_GEOMETRY_CUDA_CANCELLED &&
               page == nullptr,
           "cancelled region-pair cursor published a page");
    auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic),
         diagnostic, "cancel info");
    expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED && !info.batches &&
               !info.completed_left_rows && !info.emitted_rows,
           "cancelled cursor committed progress");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

void zero_domain() {
    HostRegions regions({});
    const std::vector<int64_t> keys;
    const std::vector<uint8_t> validity;
    auto handles = prepare(regions, keys, validity);
    const auto cursor_request = request(handles.index, 0);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &cursor_request, &cursor,
             nullptr, &diagnostic),
         diagnostic, "zero-domain cursor create");
    auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic),
         diagnostic, "zero-domain cursor info");
    expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE && !info.completed_left_rows &&
               !info.emitted_rows,
           "zero-domain cursor did not start DONE");
    const auto pairs = drain(cursor, 1, false);
    expect(pairs.empty(), "zero-domain cursor emitted a pair");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

void interleaved_index_reuse() {
    HostRegions regions({polygon(rectangle(0, 0, 2, 2)),
                         polygon(rectangle(1, 1, 3, 3))});
    auto handles = prepare(regions);
    const auto cursor_request = request(handles.index, 2);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* first = nullptr;
    cugeo_geometry_cuda_region_pair_cursor* second = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &cursor_request, &first,
             nullptr, &diagnostic),
         diagnostic, "first reuse cursor create");
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &cursor_request, &second,
             nullptr, &diagnostic),
         diagnostic, "second reuse cursor create");
    const PairBag expected{{0, 1}};
    expect(drain(first, 1, false) == expected,
           "later index reuse invalidated the first cursor snapshot");
    expect(drain(second, 1, false) == expected,
           "interleaved index reuse invalidated the second cursor");
    cugeo_geometry_cuda_region_pair_cursor_release(second);
    cugeo_geometry_cuda_region_pair_cursor_release(first);
}

void selected_index_source_rows() {
    HostRegions regions({
        polygon(rectangle(0, 0, 3, 3)),
        polygon(rectangle(100, 100, 101, 101)),
        polygon(rectangle(1, 1, 4, 4)),
        polygon(rectangle(2, 2, 5, 5)),
    });
    HostRegions literal_regions({polygon(rectangle(-1, -1, 6, 6))});
    const std::vector<int64_t> keys{50, 10, 20, 30};
    const std::vector<uint8_t> validity(4, 1);
    auto handles = prepare(regions, keys, validity);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* literal = nullptr;
    auto literal_desc = literal_regions.geometry();
    call(cugeo_geometry_cuda_geometry_upload(handles.context, &literal_desc, &literal,
                               &diagnostic),
         diagnostic, "literal upload");
    auto filter = descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    filter.row_count = regions.rows.size();
    cugeo_geometry_cuda_result* selection = nullptr;
    call(cugeo_geometry_cuda_filter_literal_region_intersects(
             handles.context, literal, handles.geometry, &filter, &selection,
             nullptr, &diagnostic),
         diagnostic, "literal selection");
    auto group_keys = descriptor<cugeo_geometry_cuda_group_keys>();
    group_keys.values = keys.data();
    group_keys.validity = validity.data();
    group_keys.rows = keys.size();
    group_keys.version_hi = 919;
    group_keys.version_lo = 929;
    cugeo_geometry_cuda_index* selected = nullptr;
    auto selected_telemetry = descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    call(cugeo_geometry_cuda_index_prepare_selected(
             handles.context, handles.geometry, selection, &group_keys,
             &selected, &selected_telemetry, nullptr, &diagnostic),
         diagnostic, "selected index prepare");
    expect(selected_telemetry.selected_rows == 3,
           "literal filter selected the wrong region rows");
    const auto cursor_request = request(selected, 3);
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, selected, selected, &cursor_request, &cursor, nullptr,
             &diagnostic),
         diagnostic, "selected cursor create");
    const auto actual = drain(cursor, 1, false);
    const PairBag expected{{2, 0}, {2, 3}, {3, 0}};
    expect(actual == expected,
           "selected self-pair cursor lost original source-row identity");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    cugeo_geometry_cuda_index_release(selected);
    cugeo_geometry_cuda_result_release(selection);
    cugeo_geometry_cuda_geometry_release(literal);
}

void result_and_lease_lifetime() {
    HostRegions regions({polygon(rectangle(0, 0, 2, 2)),
                         polygon(rectangle(1, 1, 3, 3))});
    auto handles = prepare(regions);
    const auto cursor_request = request(handles.index, 2);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &cursor_request, &cursor,
             nullptr, &diagnostic),
         diagnostic, "lifetime cursor create");
    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = -1;
    call(cugeo_geometry_cuda_context_cuda_identity(handles.context, &native, &ordinal,
                                     &diagnostic),
         diagnostic, "CUDA identity");
    cugeo_geometry_cuda_index_release(handles.index);
    handles.index = nullptr;
    cugeo_geometry_cuda_geometry_release(handles.geometry);
    handles.geometry = nullptr;
    cugeo_geometry_cuda_context_release(handles.context);
    handles.context = nullptr;

    cugeo_geometry_cuda_result* page = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_next(cursor, 1, &page, nullptr,
                                       &diagnostic),
         diagnostic, "lifetime page");
    auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
    call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
         "lifetime page info");
    expect(page_info.length == 1,
           "lifetime fixture did not publish one pair");

    expect(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
               cuCtxSetCurrent(native) == CUDA_SUCCESS,
           "lease CUDA context bind failed");
    CUstream stream = nullptr;
    expect(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
           "lease stream create failed");
    auto view = descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    call(cugeo_geometry_cuda_result_borrow_rows_device(page, stream, &view, &lease,
                                         &diagnostic),
         diagnostic, "borrow pair page");
    expect(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS && view.length == 1 &&
               view.capacity == 1 && view.left_rows && view.right_rows &&
               view.cuda_context == native && view.device_ordinal == ordinal,
           "leased pair-page view mismatch");
    uint64_t left = UINT64_MAX, right = UINT64_MAX;
    expect(cuMemcpyDtoHAsync(
               &left, reinterpret_cast<CUdeviceptr>(view.left_rows),
               sizeof(left), stream) == CUDA_SUCCESS &&
               cuMemcpyDtoHAsync(
                   &right, reinterpret_cast<CUdeviceptr>(view.right_rows),
                   sizeof(right), stream) == CUDA_SUCCESS,
           "leased pair device reads failed");

    cugeo_geometry_cuda_result_release(page);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    call(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic,
         "lease release");
    expect(left == 0 && right == 1,
           "lease did not preserve pair page beyond all producer handles");
    expect(cuStreamDestroy(stream) == CUDA_SUCCESS &&
               cuCtxSetCurrent(previous) == CUDA_SUCCESS,
           "lease stream/context retire failed");
}

void unsupported_numeric_is_terminal() {
    HostRegions regions({
        polygon({{-1.0e308, -1.0e308},
                 {1.0e308, 1.0e308},
                 {1.0e308, -1.0e308},
                 {-1.0e308, -1.0e308}}),
        polygon(rectangle(-1, -1, 1, 1)),
    });
    auto handles = prepare(regions);
    const auto cursor_request = request(handles.index, 2);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(
             handles.context, handles.index, handles.index, &cursor_request, &cursor,
             nullptr, &diagnostic),
         diagnostic, "numeric cursor create");
    cugeo_geometry_cuda_result* page = reinterpret_cast<cugeo_geometry_cuda_result*>(uintptr_t{1});
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_next(cursor, 4, &page, nullptr,
                                         &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               page == nullptr &&
               std::string(diagnostic.message).find("source pair (0, 1)") !=
                   std::string::npos,
           "unsupported exact numeric envelope did not fail closed");
    auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic),
         diagnostic, "numeric terminal info");
    expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED &&
               info.terminal_status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !info.batches &&
               !info.emitted_rows,
           "numeric refinement failure published partial progress");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

// MultiPolygons of many parts whose Intersects is decided by the first
// vertex of a late ring: L holds 33 x 33 unit squares every 3 units (more
// than 1024 parts, so its part superblocks span two scans), and every other
// row lies over L's last 13 x 13 squares without crossing them: D between
// them, V and E with a last part touching L at a vertex and along an edge,
// H a frame around each square (each square in a hole), I a frame with an
// island inside L's last square, J a last part holding one of L's late
// squares, K a last part crossing one with no vertex inside the other, so
// that only their segments meet. Keys put I before L and J and K after it,
// so that each probe direction and L's late segments decide a pair.
void multipart_probes() {
    std::vector<Ring> grid, between, frames;
    for (int i = 0; i < 33; ++i)
        for (int j = 0; j < 33; ++j) grid.push_back(rectangle(3 * i, 3 * j, 3 * i + 1, 3 * j + 1));
    for (int i = 20; i < 32; ++i)
        for (int j = 20; j < 32; ++j)
            between.push_back(rectangle(3 * i + 1.5, 3 * j + 1.5, 3 * i + 2.5, 3 * j + 2.5));
    const auto frame = [](double low, double high, double inset) {
        Ring hole = rectangle(low + inset, low + inset, high - inset, high - inset);
        std::reverse(hole.begin(), hole.end());
        return Part{rectangle(low, low, high, high), hole};
    };
    Row framed{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {}};
    for (int i = 20; i < 33; ++i)
        for (int j = 20; j < 33; ++j) {
            auto part = frame(0, 2, 0.25);
            for (auto& ring : part)
                for (auto& [x, y] : ring) x += 3 * i - 0.5, y += 3 * j - 0.5;
            framed.parts.push_back(std::move(part));
        }
    const auto with_last = [&](Ring last) {
        auto parts = between;
        parts.back() = std::move(last);
        return multipolygon(std::move(parts));
    };
    Row island = multipolygon(between);
    island.parts.push_back(frame(95.6, 97.4, 0.2));
    island.parts.push_back(Part{rectangle(96.25, 96.25, 96.75, 96.75)});
    Row holder = multipolygon(between);
    holder.parts.push_back(Part{rectangle(95.8, 92.8, 97.2, 94.2)});
    Row bar = multipolygon(between);
    bar.parts.push_back(Part{rectangle(95.8, 90.4, 97.2, 90.6)});
    HostRegions regions({
        multipolygon(grid),
        multipolygon(between),
        with_last(rectangle(97, 97, 97.4, 97.4)),
        with_last(rectangle(97, 96.2, 97.5, 96.8)),
        framed,
        island,
        holder,
        bar,
    });
    const std::vector<int64_t> keys{3, 1, 2, 4, 5, 0, 6, 7};
    const std::vector<uint8_t> validity(keys.size(), 1);
    PairBag expected;
    for (uint64_t left = 0; left < regions.rows.size(); ++left)
        for (uint64_t right = 0; right < regions.rows.size(); ++right)
            if (keys[left] < keys[right] &&
                reference_intersects(regions.rows[left], regions.rows[right]))
                expected.emplace(left, right);
    expect(expected.count({1, 0}) == 0, "squares between L's intersect it in the reference");
    expect(expected.count({2, 0}) == 1, "vertex touch missing from reference");
    expect(expected.count({0, 3}) == 1, "edge touch missing from reference");
    expect(expected.count({0, 4}) == 0, "squares in frame holes intersect in the reference");
    expect(expected.count({5, 0}) == 1, "island in L's square missing from reference");
    expect(expected.count({0, 6}) == 1, "part holding L's square missing from reference");
    expect(expected.count({0, 7}) == 1, "part crossing L's square missing from reference");

    auto handles = prepare(regions, keys, validity);
    const auto cursor_request = request(handles.index, regions.rows.size());
    for (const auto capacity : {uint64_t{1}, uint64_t{64}}) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index,
                                             &cursor_request, &cursor, nullptr, &diagnostic),
             diagnostic, "multipart cursor create");
        expect(drain(cursor, capacity, false) == expected,
               "multipart cursor differs from exact CPU reference");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    }

    // Each pair alone, a batch of one candidate that every warp of the grid
    // shares (eight warps under CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS=1): I's
    // island is in its fifth probe batch, L's held square in its
    // thirty-fourth and its crossed square in its sixth vertex superblock, so
    // a warp other than the first decides each pair.
    for (auto const& [first, second] :
         {std::pair<size_t, size_t>{5, 0}, {0, 6}, {0, 7}}) {
        HostRegions pair({regions.rows[first], regions.rows[second]});
        auto pair_handles = prepare(pair);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        const auto pair_request = request(pair_handles.index, 2);
        call(cugeo_geometry_cuda_region_pair_cursor_create(pair_handles.context, pair_handles.index,
                                             pair_handles.index, &pair_request, &cursor, nullptr,
                                             &diagnostic),
             diagnostic, "multipart pair cursor create");
        expect(drain(cursor, 64, false) == PairBag{{0, 1}},
               "multipart pair decided by a later probe batch was missed");
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    }
}

// One bar crossed by 16384 thin bars: one left row whose candidates make one
// batch (the batch holds a whole left row) of more warps than any device
// below a thousand multiprocessors holds at once, so that the batch runs the
// whole stage. No first vertex of either bar lies in the other; each pair
// meets only where their edges cross.
void crossings_in_one_batch() {
    constexpr int kBars = 16384;
    std::vector<Row> rows{polygon(rectangle(0, 0, kBars, 1))};
    for (int i = 0; i < kBars; ++i) rows.push_back(polygon(rectangle(i + 0.25, -1, i + 0.75, 2)));
    HostRegions regions(rows);
    PairBag expected;
    for (uint64_t right = 1; right < rows.size(); ++right) {
        expect(reference_intersects(regions.rows[0], regions.rows[right]),
               "crossing bars disjoint in the reference");
        expected.emplace(0, right);
    }
    auto handles = prepare(regions);
    const auto cursor_request = request(handles.index, regions.rows.size());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index,
                                         &cursor_request, &cursor, nullptr, &diagnostic),
         diagnostic, "crossings cursor create");
    expect(drain(cursor, 64, false) == expected,
           "crossings in one batch differ from exact CPU reference");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

}  // namespace

int main() {
    try {
        correctness_and_paging();
        mixed_family_exactness();
        out_of_band_mixed_families();
        multipart_probes();
        crossings_in_one_batch();
        cancellation_and_descriptors();
        zero_domain();
        interleaved_index_reuse();
        selected_index_source_rows();
        result_and_lease_lifetime();
        unsupported_numeric_is_terminal();
        std::cout << "prepared Region self-pair cursor contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
