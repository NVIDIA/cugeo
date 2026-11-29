// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the two-input contracts of the prepared Region pair cursor
// (CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE): exact Intersects pairs of a left index's
// domain against a different right index over every region-layout family
// (mixed-column Point rows, LineStrings, Polygons with holes,
// MultiPolygons, NULL/EMPTY rows, boundary touches, rows wide enough for
// the warp refinement), paging, sliced, selected and empty left domains,
// empty right indexes, one index on both sides, descriptor/identity/CRS
// refusals, and CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH over the same inputs.
// Does not own: the keyed self-join contracts (region_pair_cursor.cpp) or
// first-match numeric refusals (region_pair_cursor_out_of_band.cu).
//
//   cugeo_geometry_cuda_sdk_region_pair_cursor_two_input [--first-match]
//
// --first-match runs only the first-match contracts, for the entry that
// caps the grid so that their kernel's loop wraps.

#include "region_pair_cursor_fixture.hpp"

#include <cmath>
#include <cstring>
#include <cuda.h>
#include <random>

namespace {

using namespace region_pair_fixture;

cugeo_geometry_cuda_region_pair_request two_input_request(cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                                            uint64_t offset, uint64_t count) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>();
    auto right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left, &left_info, &diagnostic), diagnostic, "left info");
    call(cugeo_geometry_cuda_index_get_info(right, &right_info, &diagnostic), diagnostic, "right info");
    auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
    out.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    out.left_offset = offset;
    out.left_count = count;
    out.expected_left_identity = left_info.region_identity;
    out.expected_right_identity = right_info.region_identity;
    return out;
}

// A ring of `n` vertices around (cx, cy), on a 1/4 grid so that the CPU
// reference's arithmetic is exact.
Ring circle(double cx, double cy, double radius, int n) {
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const double angle = 2 * M_PI * i / n;
        ring.emplace_back(std::round((cx + radius * std::cos(angle)) * 4) / 4,
                          std::round((cy + radius * std::sin(angle)) * 4) / 4);
    }
    ring.push_back(ring.front());
    return ring;
}

std::vector<Row> random_rows(std::mt19937_64& rng, size_t count) {
    std::uniform_int_distribution<int> coordinate(0, 24);
    std::uniform_int_distribution<int> kind(0, 9);
    auto at = [&] { return double(coordinate(rng)); };
    std::vector<Row> rows;
    for (size_t i = 0; i < count; ++i) {
        switch (kind(rng)) {
            case 0:
                rows.push_back(point(at(), at()));
                break;
            case 1: {
                Ring line{{at(), at()}};
                const auto n = 1 + coordinate(rng) % 4;
                for (int v = 0; v < n; ++v) line.emplace_back(at(), at());
                rows.push_back(linestring(line));
                break;
            }
            case 2:
            case 3: {
                const auto x = at(), y = at();
                const auto w = 1 + coordinate(rng) % 6, h = 1 + coordinate(rng) % 6;
                rows.push_back(polygon(rectangle(x, y, x + w, y + h)));
                break;
            }
            case 4: {
                const auto x = at(), y = at();
                rows.push_back(polygon(rectangle(x, y, x + 8, y + 8),
                                       {rectangle(x + 2, y + 2, x + 6, y + 6)}));
                break;
            }
            case 5: {
                const auto x = at(), y = at();
                rows.push_back(multipolygon(
                    {rectangle(x, y, x + 2, y + 2), rectangle(x + 4, y + 4, x + 7, y + 6)}));
                break;
            }
            case 6:
                // Wide rows: many 32-vertex blocks, the warp refinement.
                rows.push_back(polygon(circle(at(), at(), 3 + coordinate(rng) % 6, 150),
                                       {circle(12, 12, 1, 40)}));
                break;
            case 7: {
                Ring line;
                for (int v = 0; v < 90; ++v)
                    line.emplace_back(v * 0.25, 12 + 6 * std::sin(v * 0.2 + coordinate(rng)));
                for (auto& p : line) p.second = std::round(p.second * 4) / 4;
                rows.push_back(linestring(line));
                break;
            }
            case 8:
                rows.push_back(coordinate(rng) % 2 ? null_polygon() : null_linestring());
                break;
            default:
                rows.push_back(coordinate(rng) % 2 ? empty_polygon() : empty_linestring());
                break;
        }
    }
    return rows;
}

PairBag expected_pairs(const HostRegions& left, const HostRegions& right, uint64_t offset,
                       uint64_t count, const std::vector<uint64_t>& left_rows = {}) {
    PairBag expected;
    for (uint64_t i = offset; i < offset + count; ++i) {
        const auto l = left_rows.empty() ? i : left_rows[i];
        for (uint64_t r = 0; r < right.rows.size(); ++r)
            if (reference_intersects(left.rows[l], right.rows[r])) expected.emplace(l, r);
    }
    return expected;
}

struct TwoInputs {
    Handles left;
    Handles right;  // shares left's context
    ~TwoInputs() { right.context = nullptr; }
};

void prepare_two(TwoInputs& inputs, const HostRegions& left, const HostRegions& right) {
    inputs.left.context = create_context();
    inputs.right.context = inputs.left.context;
    upload_and_prepare(inputs.left, left);
    upload_and_prepare(inputs.right, right);
}

PairBag run(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
            const cugeo_geometry_cuda_region_pair_request& request, uint64_t capacity, bool retry) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(context, left, right, &request, &cursor, nullptr,
                                         &diagnostic),
         diagnostic, "two-input cursor create");
    auto bag = drain(cursor, capacity, retry);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return bag;
}

// Runs seeds part+1, part+1+parts, ... of seeds 1 through 4.
void random_two_inputs(uint64_t part = 0, uint64_t parts = 1) {
    expect(part < parts && part < 4, "random seed part selects no seed");
    for (uint64_t seed = part + 1; seed <= 4; seed += parts) {
        std::mt19937_64 rng(seed);
        HostRegions left(random_rows(rng, 70), 4326, 71);
        HostRegions right(random_rows(rng, 55), 4326, 72);
        TwoInputs inputs;
        prepare_two(inputs, left, right);
        const auto full = expected_pairs(left, right, 0, left.rows.size());
        expect(!full.empty(), "random fixture produced no pairs");
        const auto request =
            two_input_request(inputs.left.index, inputs.right.index, 0, left.rows.size());
        for (const auto capacity : {uint64_t{1}, uint64_t{5}, uint64_t{64}}) {
            expect(run(inputs.left.context, inputs.left.index, inputs.right.index, request,
                       capacity, capacity == 5) == full,
                   "two-input cursor differs from exact CPU reference (seed " +
                       std::to_string(seed) + ")");
        }
        // The reverse orientation emits the transposed pairs.
        PairBag transposed;
        for (const auto& [l, r] : full) transposed.emplace(r, l);
        const auto reverse =
            two_input_request(inputs.right.index, inputs.left.index, 0, right.rows.size());
        expect(run(inputs.left.context, inputs.right.index, inputs.left.index, reverse, 7,
                   false) == transposed,
               "reversed two-input cursor is not the transposed pair bag");
        // A sliced left domain (a chunk of a streamed side).
        const auto sliced = two_input_request(inputs.left.index, inputs.right.index, 13, 29);
        expect(run(inputs.left.context, inputs.left.index, inputs.right.index, sliced, 3,
                   false) == expected_pairs(left, right, 13, 29),
               "sliced two-input domain differs from exact CPU reference");
    }
}

void boundary_cases() {
    HostRegions left({
        polygon(rectangle(0, 0, 4, 4)),          // shares an edge with right 0
        polygon(rectangle(4, 4, 6, 6)),          // corner touch with right 0
        linestring({{-2, 2}, {0, 2}}),           // endpoint on right 1's edge
        point(2, 2),                             // inside right 1
        point(10, 10),                           // on right 2's boundary
        polygon(rectangle(21, 21, 22, 22)),      // inside right 3's hole
        multipolygon({rectangle(30, 30, 31, 31), rectangle(19, 19, 20, 20)}),
        null_polygon(),
        empty_polygon(),
        linestring({{0, 0}, {4, 4}}),            // collinear with right 4
    });
    HostRegions right({
        polygon(rectangle(4, 0, 8, 4)),
        polygon(rectangle(0, 0, 4, 4)),
        polygon(rectangle(10, 10, 12, 12)),
        polygon(rectangle(18, 18, 26, 26), {rectangle(20, 20, 24, 24)}),
        linestring({{2, 2}, {6, 6}}),
        empty_linestring(),
        null_linestring(),
    }, 4326, 99);
    const auto expected = expected_pairs(left, right, 0, left.rows.size());
    for (const auto& pair : std::vector<std::pair<uint64_t, uint64_t>>{
             {0, 0}, {1, 0}, {2, 1}, {3, 1}, {4, 2}, {6, 3}, {9, 4}, {0, 4}})
        expect(expected.count(pair) == 1, "reference lost a boundary pair");
    expect(expected.count({5, 3}) == 0, "reference intersected a row inside a hole");
    TwoInputs inputs;
    prepare_two(inputs, left, right);
    const auto request =
        two_input_request(inputs.left.index, inputs.right.index, 0, left.rows.size());
    expect(run(inputs.left.context, inputs.left.index, inputs.right.index, request, 2, false) ==
               expected,
           "boundary two-input pairs differ from exact CPU reference");
}

void one_index_both_sides() {
    std::mt19937_64 rng(9);
    HostRegions regions(random_rows(rng, 40));
    auto handles = prepare(regions);
    const auto request = two_input_request(handles.index, handles.index, 0, 40);
    expect(run(handles.context, handles.index, handles.index, request, 9, false) ==
               expected_pairs(regions, regions, 0, 40),
           "keyless self pairs differ from exact CPU reference");
}

void selected_left_rows() {
    std::mt19937_64 rng(11);
    HostRegions left(random_rows(rng, 30), 4326, 81);
    HostRegions right(random_rows(rng, 30), 4326, 82);
    TwoInputs inputs;
    prepare_two(inputs, left, right);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    const std::vector<uint64_t> chosen{1, 4, 5, 9, 17, 22, 29};
    // The selection mask from device-resident row IDs.
    CUcontext native{}, previous{};
    int32_t ordinal = -1;
    call(cugeo_geometry_cuda_context_cuda_identity(inputs.left.context, &native, &ordinal, &diagnostic),
         diagnostic, "context identity");
    cuCtxGetCurrent(&previous);
    cuCtxSetCurrent(native);
    CUstream producer{};
    expect(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "stream");
    CUdeviceptr device_rows{};
    expect(cuMemAlloc(&device_rows, chosen.size() * sizeof(uint64_t)) == CUDA_SUCCESS &&
               cuMemcpyHtoDAsync(device_rows, chosen.data(), chosen.size() * sizeof(uint64_t),
                                 producer) == CUDA_SUCCESS,
           "row upload");
    auto rows = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    rows.count = chosen.size();
    rows.rows = reinterpret_cast<const uint64_t*>(device_rows);
    rows.rows_bytes = chosen.size() * sizeof(uint64_t);
    rows.cuda_context = native;
    rows.producer_stream = producer;
    rows.device_ordinal = ordinal;
    cugeo_geometry_cuda_result* mask = nullptr;
    call(cugeo_geometry_cuda_region_selection_create_device(inputs.left.context, inputs.left.geometry, &rows,
                                              &mask, nullptr, &diagnostic),
         diagnostic, "left selection");
    cuMemFree(device_rows);
    cuStreamDestroy(producer);
    cuCtxSetCurrent(previous);
    cugeo_geometry_cuda_index* selected = nullptr;
    call(row_ordinal_index::prepare_selected(inputs.left.context, inputs.left.geometry, mask,
                                             &selected, nullptr, nullptr, &diagnostic),
         diagnostic, "selected left index");
    cugeo_geometry_cuda_result_release(mask);
    const auto pair_request =
        two_input_request(selected, inputs.right.index, 0, chosen.size());
    const auto actual =
        run(inputs.left.context, selected, inputs.right.index, pair_request, 4, false);
    cugeo_geometry_cuda_index_release(selected);
    expect(actual == expected_pairs(left, right, 0, chosen.size(), chosen),
           "selected left rows did not keep their source-row identity");
}

void refusals() {
    HostRegions left({polygon(rectangle(0, 0, 1, 1))}, 4326, 61);
    HostRegions right({polygon(rectangle(0, 0, 1, 1))}, 3857, 62);
    TwoInputs inputs;
    prepare_two(inputs, left, right);
    auto request = two_input_request(inputs.left.index, inputs.right.index, 0, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                           inputs.right.index, &request, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !cursor &&
               std::string(diagnostic.message).find("mixed SRID") != std::string::npos,
           "differing SRIDs were not refused");
    // An empty left domain evaluates nothing: no CRS error.
    auto empty = two_input_request(inputs.left.index, inputs.right.index, 0, 0);
    expect(run(inputs.left.context, inputs.left.index, inputs.right.index, empty, 1, false)
               .empty(),
           "an empty left domain emitted pairs");
    // ST_Intersects is strict: a side of only NULL rows evaluates no pair and
    // raises no SRID error, in either role; a NULL row ahead of an EMPTY one
    // leaves the EMPTY row's family to the SQL oracle's message.
    HostRegions nulls({null_linestring(), null_polygon()}, 4326, 63);
    HostRegions later({null_linestring(), empty_linestring(), polygon(rectangle(0, 0, 1, 1))},
                      4326, 64);
    for (const bool null_left : {true, false}) {
        TwoInputs mixed;
        prepare_two(mixed, null_left ? nulls : right, null_left ? right : nulls);
        const auto rows = null_left ? nulls.rows.size() : right.rows.size();
        expect(run(mixed.left.context, mixed.left.index, mixed.right.index,
                   two_input_request(mixed.left.index, mixed.right.index, 0, rows), 1, false)
                   .empty(),
               std::string("a NULL-only ") + (null_left ? "left" : "right") +
                   " side of mixed SRIDs emitted pairs or failed");
    }
    TwoInputs leading;
    prepare_two(leading, later, right);
    expect(run(leading.left.context, leading.left.index, leading.right.index,
               two_input_request(leading.left.index, leading.right.index, 0, 1), 1, false)
               .empty(),
           "a NULL-only left domain of mixed SRIDs emitted pairs or failed");
    auto evaluated = two_input_request(leading.left.index, leading.right.index, 0, 3);
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(leading.left.context, leading.left.index,
                                           leading.right.index, &evaluated, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !cursor &&
               std::string(diagnostic.message) ==
                   "ST_Intersects: Operation on mixed SRID geometries (LineString, 4326) != "
                   "(Polygon, 3857)",
           std::string("mixed SRIDs past a NULL row: ") + diagnostic.message);
    auto keyed = request;
    keyed.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                           inputs.right.index, &keyed, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a keyed relation over two indexes was accepted");
    auto versioned = request;
    versioned.expected_key_version_lo = 1;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                           inputs.right.index, &versioned, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a keyless request naming a key version was accepted");
    auto stale = request;
    ++stale.expected_left_identity.lo;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                           inputs.right.index, &stale, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
           "a stale left identity was accepted");
    stale = request;
    ++stale.expected_right_identity.hi;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                           inputs.right.index, &stale, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
           "a stale right identity was accepted");
    auto relation = request;
    relation.key_relation = 0;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                           inputs.right.index, &relation, &cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "an unknown key relation was accepted");
}

// Contract, include/cugeo/geometry/cuda/api.h: cugeo_geometry_cuda_region_pair_request
// (CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH): exactly one pair of the complete bag for
// each left row that has one.
void expect_first_match(const PairBag& got, const PairBag& full, const std::string& label) {
    std::set<uint64_t> rows, expected;
    for (const auto& pair : full) expected.insert(pair.first);
    for (const auto& pair : got) {
        expect(full.count(pair) != 0, label + ": a first-match pair is not an exact pair");
        expect(rows.insert(pair.first).second, label + ": a left row was emitted twice");
    }
    expect(rows == expected, label + ": first-match left rows differ from the exact bag's");
}

cugeo_geometry_cuda_region_pair_request first_match_request(cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                                              uint64_t offset, uint64_t count) {
    auto out = two_input_request(left, right, offset, count);
    out.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH;
    return out;
}

void first_match() {
    for (const uint64_t seed : {1u, 2u, 3u, 4u}) {
        std::mt19937_64 rng(seed);
        HostRegions left(random_rows(rng, 70), 4326, 71);
        HostRegions right(random_rows(rng, 55), 4326, 72);
        TwoInputs inputs;
        prepare_two(inputs, left, right);
        const auto label = "first match (seed " + std::to_string(seed) + ")";
        const auto request =
            first_match_request(inputs.left.index, inputs.right.index, 0, left.rows.size());
        const auto full = expected_pairs(left, right, 0, left.rows.size());
        for (const auto capacity : {uint64_t{1}, uint64_t{5}, uint64_t{64}})
            expect_first_match(run(inputs.left.context, inputs.left.index, inputs.right.index,
                                   request, capacity, capacity == 5),
                               full, label);
        PairBag transposed;
        for (const auto& [l, r] : full) transposed.emplace(r, l);
        expect_first_match(run(inputs.left.context, inputs.right.index, inputs.left.index,
                               first_match_request(inputs.right.index, inputs.left.index, 0,
                                                   right.rows.size()),
                               7, false),
                           transposed, label + " reversed");
        expect_first_match(run(inputs.left.context, inputs.left.index, inputs.right.index,
                               first_match_request(inputs.left.index, inputs.right.index, 13, 29),
                               3, false),
                           expected_pairs(left, right, 13, 29), label + " sliced");
    }
    // Boundary contact, a row inside a hole, NULL and EMPTY rows on both sides.
    HostRegions left({polygon(rectangle(0, 0, 4, 4)), linestring({{-2, 2}, {0, 2}}),
                      polygon(rectangle(21, 21, 22, 22)), null_polygon(), empty_polygon(),
                      point(10, 10)});
    HostRegions right({polygon(rectangle(4, 0, 8, 4)), polygon(rectangle(0, 0, 4, 4)),
                       polygon(rectangle(18, 18, 26, 26), {rectangle(20, 20, 24, 24)}),
                       polygon(rectangle(10, 10, 12, 12)), empty_linestring(), null_linestring()},
                      4326, 99);
    TwoInputs boundary;
    prepare_two(boundary, left, right);
    expect_first_match(run(boundary.left.context, boundary.left.index, boundary.right.index,
                           first_match_request(boundary.left.index, boundary.right.index, 0,
                                               left.rows.size()),
                           2, false),
                       expected_pairs(left, right, 0, left.rows.size()), "first-match boundary");
    // A left row inside 40 right rows refines one of them and emits one pair.
    std::vector<Row> covering(40, polygon(rectangle(0, 0, 10, 10)));
    TwoInputs stacked;
    prepare_two(stacked, HostRegions({polygon(rectangle(2, 2, 3, 3))}, 4326, 73),
                HostRegions(covering, 4326, 74));
    const auto one = first_match_request(stacked.left.index, stacked.right.index, 0, 1);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(stacked.left.context, stacked.left.index,
                                         stacked.right.index, &one, &cursor, nullptr,
                                         &diagnostic),
         diagnostic, "stacked first-match create");
    const auto bag = drain(cursor, 4, false);
    auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
         "stacked first-match telemetry");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    expect(bag.size() == 1 && bag.begin()->first == 0 && telemetry.refinement_pairs == 1 &&
               telemetry.exact_match_pairs == 1 &&
               telemetry.candidate_strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
           "a first-match left row did not stop at its first match on the BVH");
    // Only ST_Intersects without keys stops at a first match.
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_TOUCHES, CUGEO_GEOMETRY_CUDA_DWITHIN}) {
        auto refused = one;
        refused.operation = operation;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cursor = nullptr;
        expect(cugeo_geometry_cuda_region_pair_cursor_create(stacked.left.context, stacked.left.index,
                                               stacked.right.index, &refused, &cursor, nullptr,
                                               &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   !cursor,
               "a first-match cursor accepted operation " + std::to_string(operation));
    }
    // Refused id arrays, their stream and capacity come together and belong
    // to a first-match cursor; the descriptor is refused before either array
    // is read.
    uint64_t unread[2]{};
    for (const auto* what : {"one refused id array", "refused id arrays without first match",
                             "refused id arrays without capacity"}) {
        auto stray = one;
        stray.refused_left_ids = unread;
        stray.refused_right_ids = unread + 1;
        stray.refused_ids_stream = reinterpret_cast<CUstream>(unread);
        stray.refused_capacity = 1;
        if (what[0] == 'o') stray.refused_right_ids = nullptr;
        else if (std::strstr(what, "first match")) stray.flags = 0;
        else stray.refused_capacity = 0;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cursor = nullptr;
        expect(cugeo_geometry_cuda_region_pair_cursor_create(stacked.left.context, stacked.left.index,
                                               stacked.right.index, &stray, &cursor, nullptr,
                                               &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !cursor,
               std::string(what) + " was accepted");
    }
    auto handles = prepare(HostRegions({polygon(rectangle(0, 0, 1, 1))}));
    auto keyed = request(handles.index, 1);
    keyed.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH;
    diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cursor = nullptr;
    expect(cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index, &keyed,
                                           &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !cursor,
           "a keyed first-match cursor was accepted");
}

// Contract, include/cugeo/geometry/cuda/api.h: cugeo_geometry_cuda_region_pair_request (SRID and
// negative-radius errors only when both sides hold rows),
// cugeo_geometry_cuda_region_pair_cursor_info (DONE next returns an empty PAIRS result),
// cugeo_geometry_cuda_candidate_strategy and cugeo_geometry_cuda_candidate_decline (NONE when no
// candidate pass ran, so no pass counter advances).
void empty_right_index() {
    TwoInputs inputs;
    prepare_two(inputs, HostRegions({polygon(rectangle(0, 0, 1, 1))}, 4326, 63),
                HostRegions({polygon(rectangle(0, 0, 1, 1))}, 3857, 64));
    Handles empty;
    empty.context = inputs.left.context;
    struct Shared {
        Handles& handles;
        ~Shared() { handles.context = nullptr; }
    } shared{empty};
    upload_and_prepare(empty, HostRegions({}, 3857, 65));
    auto& left = inputs.left;
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_DWITHIN}) {
        for (const bool empty_left : {true, false}) {
            auto* right_index = empty_left ? inputs.right.index : empty.index;
            const auto label = std::string(empty_left ? "empty left domain" : "empty right index") +
                               " under operation " + std::to_string(operation);
            auto request = two_input_request(left.index, right_index, 0, empty_left ? 0 : 1);
            request.operation = operation;
            if (operation == CUGEO_GEOMETRY_CUDA_DWITHIN) request.radius = -1;
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
            call(cugeo_geometry_cuda_region_pair_cursor_create(left.context, left.index, right_index, &request,
                                                 &cursor, nullptr, &diagnostic),
                 diagnostic, (label + ": create").c_str());
            auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
            call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic), diagnostic,
                 (label + ": info").c_str());
            expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE, label + ": cursor was not created DONE");
            cugeo_geometry_cuda_result* page = nullptr;
            call(cugeo_geometry_cuda_region_pair_cursor_next(cursor, 1, &page, nullptr, &diagnostic), diagnostic,
                 (label + ": terminal next").c_str());
            auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
            call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
                 (label + ": page info").c_str());
            cugeo_geometry_cuda_result_release(page);
            expect(page_info.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS && page_info.length == 0,
                   label + ": terminal page is not an empty pair page");
            call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic), diagnostic,
                 (label + ": info after next").c_str());
            auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
            call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic),
                 diagnostic, (label + ": telemetry").c_str());
            cugeo_geometry_cuda_region_pair_cursor_release(cursor);
            expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE && info.emitted_rows == 0,
                   label + ": terminal next did not stay DONE or emitted pairs");
            expect(telemetry.candidate_strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE &&
                       telemetry.candidate_decline == CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE &&
                       !telemetry.completed_left_rows && !telemetry.tree_node_visits &&
                       !telemetry.bbox_candidate_pairs && !telemetry.refinement_pairs &&
                       !telemetry.exact_match_pairs && !telemetry.emitted_pairs,
                   label + ": telemetry reports evaluated work");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (argc > 2 || (argc == 2 && mode != "--first-match" && mode != "--contracts" &&
                         mode != "--random-0" && mode != "--random-1")) {
            std::cerr << "usage: " << argv[0]
                      << " [--first-match|--contracts|--random-0|--random-1]\n";
            return 2;
        }
        if (mode == "--random-0" || mode == "--random-1") {
            random_two_inputs(mode == "--random-0" ? 0 : 1, 2);
            std::cout << "prepared Region two-input random pair cursor part passes\n";
            return 0;
        }
        first_match();
        if (mode == "--first-match") {
            std::cout << "prepared Region first-match pair cursor contracts pass\n";
            return 0;
        }
        boundary_cases();
        if (mode.empty()) random_two_inputs();
        one_index_both_sides();
        selected_left_rows();
        refusals();
        empty_right_index();
        std::cout << "prepared Region two-input pair cursor contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
