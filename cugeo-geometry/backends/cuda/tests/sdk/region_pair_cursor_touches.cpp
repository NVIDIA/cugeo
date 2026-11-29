// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The oracle is exact for its fixture, as region_pair_cursor_relate.cpp's:
// areal rows are rectilinear with integer vertices, Points sit on the half
// grid and LineStrings have integer vertices. Two such areal interiors meet
// exactly when some open unit cell lies in both (cell centres), a line's
// pieces between integer grid lines each have one location against an
// areal row (piece midpoints), and two lines meet in segment-pair contacts
// computed exactly.

#include "region_pair_relation_model.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace {

using namespace region_pair_fixture;
using region_pair_relation_model::areal;
using region_pair_relation_model::box;
using region_pair_relation_model::piece_midpoints;
using region_pair_relation_model::touches;

PairBag expected_pairs(const HostRegions& left, const HostRegions& right, uint64_t offset,
                       uint64_t count) {
    PairBag expected;
    for (uint64_t l = offset; l < offset + count; ++l)
        for (uint64_t r = 0; r < right.rows.size(); ++r)
            if (touches(left.rows[l], right.rows[r])) expected.emplace(l, r);
    return expected;
}

cugeo_geometry_cuda_region_pair_request touches_request(cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                                          uint64_t offset, uint64_t count) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>();
    auto right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left, &left_info, &diagnostic), diagnostic, "left info");
    call(cugeo_geometry_cuda_index_get_info(right, &right_info, &diagnostic), diagnostic, "right info");
    auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
    out.operation = CUGEO_GEOMETRY_CUDA_TOUCHES;
    out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    out.left_offset = offset;
    out.left_count = count;
    out.expected_left_identity = left_info.region_identity;
    out.expected_right_identity = right_info.region_identity;
    return out;
}

struct TwoInputs {
    Handles left;
    Handles right;  // shares left's context
    TwoInputs(const HostRegions& l, const HostRegions& r) {
        left.context = create_context();
        right.context = left.context;
        upload_and_prepare(left, l);
        upload_and_prepare(right, r);
    }
    ~TwoInputs() { right.context = nullptr; }
};

PairBag run(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
            const cugeo_geometry_cuda_region_pair_request& request, uint64_t capacity, bool retry) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(context, left, right, &request, &cursor, nullptr,
                                         &diagnostic),
         diagnostic, "touches cursor create");
    auto bag = drain(cursor, capacity, retry);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return bag;
}

PairBag transposed(const PairBag& bag) {
    PairBag out;
    for (const auto& [a, b] : bag) out.emplace(b, a);
    return out;
}

// SQL spatial extension 3.6.4 / linked geometry library 3.14.1 treats the
// zero-length LineString as its repeated Point for these captured pairs.
void hand_cases() {
    HostRegions left({
        polygon(rectangle(0, 0, 4, 4)),                                // 0
        polygon(rectangle(0, 0, 8, 8), {rectangle(2, 2, 6, 6)}),       // 1
        multipolygon({rectangle(0, 0, 2, 2), rectangle(2, 2, 4, 4)}),  // 2
        linestring({{0, 0}, {4, 0}, {4, 4}}),                          // 3
        linestring({{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}}),          // 4 closed
        point(2, 2),                                                   // 5
        polygon({{0, 0}, {8, 0}, {0, 8}, {0, 0}}),                     // 6 a triangle
        linestring({{0, 0}, {4, 4}, {0, 4}, {4, 0}}),                  // 7 self-crossing
    }, 4326, 41);
    HostRegions right({
        polygon(rectangle(0, 0, 4, 4)),             // 0
        polygon(rectangle(4, 0, 6, 4)),             // 1
        polygon(rectangle(4, 4, 6, 6)),             // 2
        polygon(rectangle(2, 2, 6, 6)),             // 3
        polygon(rectangle(1, 1, 3, 3)),             // 4
        polygon(rectangle(0, 0, 2, 2)),             // 5
        linestring({{4, 2}, {6, 2}}),               // 6
        linestring({{4, 0}, {4, 4}}),               // 7
        linestring({{2, 2}, {6, 2}}),               // 8
        linestring({{1, 1}, {2, 2}}),               // 9
        linestring({{2, -2}, {2, 0}}),              // 10
        linestring({{2, 0}, {2, -2}}),              // 11
        point(4, 2),                                // 12
        point(2, 2),                                // 13
        point(0, 0),                                // 14
        point(4, 4),                                // 15
        linestring({{8, 0}, {0, 8}}),               // 16
        polygon({{8, 0}, {8, 8}, {0, 8}, {8, 0}}),  // 17
        linestring({{2, 4}, {2, 6}}),               // 18
        linestring({{4, 2}, {4, 2}}),               // 19 zero-length
        linestring({{1, 0}, {3, 0}}),               // 20
        linestring({{4, 4}, {6, 6}, {4, 6}, {4, 4}}),  // 21 closed
        linestring({{2, 2}, {3, 3}}),               // 22
        polygon(rectangle(2, 2, 3, 3)),             // 23
        linestring({{1, 1}, {3, 3}}),               // 24
        null_polygon(),                             // 25
        empty_linestring(),                         // 26
    }, 4326, 42);
    const std::vector<std::pair<uint64_t, std::vector<uint64_t>>> touching = {
        {0, {1, 2, 6, 7, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21}},
        {1, {2, 3, 6, 8, 10, 11, 12, 13, 14, 18, 19, 20, 21, 22, 23}},
        {2, {1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21}},
        {3, {0, 1, 2, 5, 6, 10, 11, 14, 15, 16, 17, 21}},
        {4, {0, 1, 2, 5, 6, 10, 11, 17, 18}},
        {5, {3, 5, 8, 9, 22, 23}},
        {6, {2, 10, 11, 14, 15, 16, 17, 20, 21}},
        {7, {1, 2, 7, 8, 14, 17, 18}},
    };
    PairBag expected;
    for (const auto& [l, rs] : touching)
        for (const auto r : rs) expected.emplace(l, r);
    // The oracle must agree wherever it is exact: not for the triangles
    // (left 6, right 17), whose diagonal edges cut unit cells.
    for (uint64_t l = 0; l < left.rows.size(); ++l)
        for (uint64_t r = 0; r < right.rows.size(); ++r)
            if (l != 6 && r != 17)
                expect(touches(left.rows[l], right.rows[r]) == (expected.count({l, r}) == 1),
                       "oracle disagrees with PostGIS on Touches(" + std::to_string(l) + ", " +
                           std::to_string(r) + ")");
    TwoInputs inputs(left, right);
    const auto forward = touches_request(inputs.left.index, inputs.right.index, 0, left.rows.size());
    expect(run(inputs.left.context, inputs.left.index, inputs.right.index, forward, 5, true) ==
               expected,
           "Touches differs from PostGIS on the hand cases");
    const auto backward =
        touches_request(inputs.right.index, inputs.left.index, 0, right.rows.size());
    expect(run(inputs.left.context, inputs.right.index, inputs.left.index, backward, 3, false) ==
               transposed(expected),
           "Touches is not symmetric on the hand cases");
}

// The integer-grid model is not exact here. Answers are captured SQL spatial
// extension 3.6.4 / linked geometry library 3.14.1 pairs.
void off_grid_cases() {
    const std::vector<Row> rows = {
        polygon({{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}}),                       // 0
        polygon({{4, 0}, {8, 0}, {8, 4}, {4, 4}, {4, 0}}),                       // 1
        polygon({{4.000000000001, 0}, {8, 0}, {8, 4}, {4.000000000001, 4},
                 {4.000000000001, 0}}),                                          // 2 gap
        polygon({{3.999999999999, 0}, {8, 0}, {8, 4}, {3.999999999999, 4},
                 {3.999999999999, 0}}),                                          // 3 overlap
        multipolygon({{{20, 0}, {22, 0}, {22, 2}, {20, 2}, {20, 0}},
                      {{22, 2}, {24, 2}, {24, 4}, {22, 4}, {22, 2}}}),           // 4
        linestring({{20, 4}, {24, 0}}),                                          // 5
        linestring({{21, 3}, {23, 1}}),                                          // 6
        linestring({{21, 1}, {23, 3}}),                                          // 7
        linestring({{22, 0}, {22, 4}}),                                          // 8
        polygon({{50, 0}, {53, 0}, {50, 3}, {50, 0}}),                           // 9
        polygon({{53, 0}, {53, 3}, {50, 3}, {53, 0}}),                           // 10
        polygon({{51, 2}, {53, 2}, {53, 3}, {51, 2}}),                           // 11
        polygon({{50.1, 2.9}, {53, 2.9}, {53, 3.5}, {50.1, 2.9}}),               // 12
        polygon({{60, 0}, {60.3, 0}, {60, 0.7}, {60, 0}}),                       // 13
        polygon({{60.3, 0}, {60.3, 0.7}, {60, 0.7}, {60.3, 0}}),                 // 14
        polygon({{60.3, 0}, {60.3, 0.7}, {60, 0.7}, {60.15, 0.35}, {60.3, 0}}),  // 15
        point(60.15, 0.35),                                                      // 16
        linestring({{60.3, 0}, {60, 0.7}}),                                      // 17
        linestring({{30, 0}, {34, 0}, {34, 4}, {32, 4}, {32, 0}}),               // 18
        point(32, 0),                                                            // 19
        linestring({{32, -1}, {32, 1}}),                                         // 20
        polygon({{44, 0}, {46, 0}, {46, 4}, {44, 4}, {44, 0}}),                  // 21
    };
    const std::vector<std::pair<uint64_t, std::vector<uint64_t>>> touching = {
        {0, {1}},          {1, {0}},          {4, {5, 6, 8}},        {5, {4}},
        {6, {4}},          {8, {4}},          {9, {10, 11}},         {10, {9}},
        {11, {9}},         {13, {14, 15, 16, 17}}, {14, {13, 16, 17}}, {15, {13, 16, 17}},
        {16, {13, 14, 15}}, {17, {13, 14, 15}}, {18, {19}},          {19, {18}},
    };
    PairBag expected;
    for (const auto& [l, rs] : touching)
        for (const auto r : rs) expected.emplace(l, r);
    HostRegions left(rows, 4326, 43), right(rows, 4326, 44);
    TwoInputs inputs(left, right);
    const auto request = touches_request(inputs.left.index, inputs.right.index, 0, rows.size());
    expect(run(inputs.left.context, inputs.left.index, inputs.right.index, request, 4, false) ==
               expected,
           "Touches differs from PostGIS off the integer grid");
}

// Captured SQL spatial extension 3.6.4 / linked geometry library 3.14.1 pairs:
// crossing an edge meets the interior even beside EMPTY parts; touching
// a polygon vertex alone does not.
void ringless_member_cases() {
    const Ring square = rectangle(0, 0, 4, 4);
    HostRegions left({
        {CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {Part{}, Part{square}}},                                  // 0
        {CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {Part{square}, Part{}}},                                  // 1
        {CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {Part{}, Part{}, Part{square}, Part{}}},                  // 2
        {CUGEO_GEOMETRY_CUDA_EMPTY, 6, {Part{}, Part{}}},                                           // 3
        {CUGEO_GEOMETRY_CUDA_NONEMPTY, 6,
         {Part{rectangle(0, 0, 2, 2)}, Part{}, Part{rectangle(2, 2, 4, 4)}}},          // 4
    }, 4326, 47);
    HostRegions right({
        linestring({{-1, 2}, {5, 2}}),       // 0
        linestring({{-1, -1}, {5, 5}}),      // 1
        linestring({{1, 3}, {3, 1}}),        // 2
        linestring({{4, 2}, {6, 2}}),        // 3
        polygon(rectangle(4, 0, 6, 4)),      // 4
        linestring({{2, -1}, {2, 1}}),       // 5
    }, 4326, 48);
    const std::vector<std::pair<uint64_t, std::vector<uint64_t>>> touching = {
        {0, {3, 4}}, {1, {3, 4}}, {2, {3, 4}}, {4, {0, 2, 3, 4, 5}},
    };
    PairBag expected;
    for (const auto& [l, rs] : touching)
        for (const auto r : rs) expected.emplace(l, r);
    for (uint64_t l = 0; l < left.rows.size(); ++l)
        for (uint64_t r = 0; r < right.rows.size(); ++r)
            expect(touches(left.rows[l], right.rows[r]) == (expected.count({l, r}) == 1),
                   "oracle disagrees with PostGIS on ringless-member Touches(" +
                       std::to_string(l) + ", " + std::to_string(r) + ")");
    TwoInputs inputs(left, right);
    expect(run(inputs.left.context, inputs.left.index, inputs.right.index,
               touches_request(inputs.left.index, inputs.right.index, 0, left.rows.size()), 4,
               false) == expected,
           "Touches differs from PostGIS on rows with EMPTY members");
    expect(run(inputs.left.context, inputs.right.index, inputs.left.index,
               touches_request(inputs.right.index, inputs.left.index, 0, right.rows.size()), 4,
               false) == transposed(expected),
           "Touches differs from PostGIS on rows with EMPTY members, operands exchanged");
}

// A long strip with a vertex at every unit of its bottom edge (63 vertex
// blocks of 32, so that under a capped grid its items run several blocks)
// and one unit dent into the second block's span; a rectangle below it
// meets the dent's interior (not Touches) and one further along meets only
// the bottom edge (Touches). Both operand orders.
void dented_strip() {
    Ring strip{{0, 0}};
    for (int x = 1; x <= 2000; ++x) {
        strip.emplace_back(x, 0);
        if (x == 40) strip.insert(strip.end(), {{40, -1}, {41, -1}});
    }
    strip.insert(strip.end(), {{2000, 1}, {0, 1}, {0, 0}});
    HostRegions left({polygon(strip)}, 4326, 45);
    HostRegions right({polygon(rectangle(10, -100, 100, 0)),
                       polygon(rectangle(1000, -100, 1100, 0))},
                      4326, 46);
    const auto expected = expected_pairs(left, right, 0, 1);
    expect(expected == PairBag{{uint64_t{0}, uint64_t{1}}},
           "the oracle misses the dented strip");
    TwoInputs inputs(left, right);
    for (const auto capacity : {uint64_t{1}, uint64_t{64}}) {
        expect(run(inputs.left.context, inputs.left.index, inputs.right.index,
                   touches_request(inputs.left.index, inputs.right.index, 0, 1), capacity,
                   false) == expected,
               "dented strip Touches pairs differ from the oracle");
        expect(run(inputs.left.context, inputs.right.index, inputs.left.index,
                   touches_request(inputs.right.index, inputs.left.index, 0, 2), capacity,
                   false) == transposed(expected),
               "dented strip Touches differs with the operands exchanged");
    }
}

std::vector<Row> random_rows(std::mt19937_64& rng, size_t count) {
    std::uniform_int_distribution<int> coordinate(0, 16);
    std::uniform_int_distribution<int> kind(0, 12);
    auto at = [&] { return double(coordinate(rng)); };
    std::vector<Row> rows;
    while (rows.size() < count) {
        switch (kind(rng)) {
            case 0:
                rows.push_back(point(coordinate(rng) * 0.5 + 2, coordinate(rng) * 0.5 + 2));
                break;
            case 1: {
                Ring line{{at(), at()}};
                const auto n = 1 + coordinate(rng) % 3;
                for (int v = 0; v < n; ++v)
                    line.emplace_back(line.back().first + coordinate(rng) % 5 - 2,
                                      line.back().second + coordinate(rng) % 5 - 2);
                if (coordinate(rng) % 4 == 0) line.push_back(line.front());  // maybe closed
                rows.push_back(linestring(line));
                break;
            }
            case 2: {
                const auto x = at(), y = at();
                const auto w = 1 + coordinate(rng) % 6;
                rows.push_back(coordinate(rng) % 2 ? linestring({{x, y}, {x + w, y}})
                                                   : linestring({{x, y}, {x, y + w}, {x + 2, y + w}}));
                break;
            }
            case 3:
            case 4:
            case 5: {
                // Rectangles on a coarse grid share edges and corners often.
                const auto x = 2.0 * (coordinate(rng) % 8), y = 2.0 * (coordinate(rng) % 8);
                const auto w = 2.0 * (1 + coordinate(rng) % 3), h = 2.0 * (1 + coordinate(rng) % 3);
                rows.push_back(polygon(rectangle(x, y, x + w, y + h)));
                break;
            }
            case 6: {
                const auto x = 2.0 * (coordinate(rng) % 6), y = 2.0 * (coordinate(rng) % 6);
                rows.push_back(polygon(rectangle(x, y, x + 6, y + 6),
                                       {rectangle(x + 2, y + 2, x + 4, y + 4)}));
                break;
            }
            case 7: {
                const auto x = at(), y = at();
                rows.push_back(coordinate(rng) % 2
                                   ? multipolygon({rectangle(x, y, x + 2, y + 2),
                                                   rectangle(x + 4, y + 4, x + 7, y + 6)})
                                   : multipolygon({rectangle(x, y, x + 2, y + 2),
                                                   rectangle(x + 2, y + 2, x + 4, y + 4)}));
                break;
            }
            case 8: {
                // A comb wider than one superblock: 2 * 600 + 3 vertices.
                if (coordinate(rng) % 3) break;
                const auto x = at(), y = at();
                Ring ring{{x, y}, {x + 600, y}};
                for (int k = 599; k >= 0; --k) {
                    const double top = y + 2 + (k % 2);
                    ring.emplace_back(x + k + 1, top);
                    ring.emplace_back(x + k, top);
                }
                ring.emplace_back(x, y);
                rows.push_back(polygon(ring));
                break;
            }
            case 9:
                rows.push_back(coordinate(rng) % 2 ? null_polygon() : empty_linestring());
                break;
            case 10: {
                const auto x = at(), y = at();
                rows.push_back(linestring({{x, y}, {x, y}, {x, y}}));  // zero-length
                break;
            }
            default:
                if (!rows.empty())
                    rows.push_back(rows[std::uniform_int_distribution<size_t>(
                        0, rows.size() - 1)(rng)]);
                break;
        }
    }
    return rows;
}

void random_cases() {
    std::mt19937_64 rng(20261004);
    for (int round = 0; round < 3; ++round) {
        HostRegions left(random_rows(rng, 70), 4326, 50 + round);
        HostRegions right(random_rows(rng, 90), 4326, 60 + round);
        TwoInputs inputs(left, right);
        const auto full = expected_pairs(left, right, 0, left.rows.size());
        expect(!full.empty(), "random Touches fixture has no touching pair");
        const auto request =
            touches_request(inputs.left.index, inputs.right.index, 0, left.rows.size());
        for (const auto capacity : {uint64_t{1}, uint64_t{7}, uint64_t{64}})
            expect(run(inputs.left.context, inputs.left.index, inputs.right.index, request,
                       capacity, capacity == 7) == full,
                   "Touches pairs differ from the oracle (round " + std::to_string(round) +
                       ", capacity " + std::to_string(capacity) + ")");
        const auto offset = left.rows.size() / 4, count = left.rows.size() / 2;
        expect(run(inputs.left.context, inputs.left.index, inputs.right.index,
                   touches_request(inputs.left.index, inputs.right.index, offset, count), 3,
                   false) == expected_pairs(left, right, offset, count),
               "sliced Touches pairs differ from the oracle");
        const auto backward =
            touches_request(inputs.right.index, inputs.left.index, 0, right.rows.size());
        expect(run(inputs.left.context, inputs.right.index, inputs.left.index, backward, 64,
                   false) == transposed(full),
               "Touches differs with the operands exchanged");
        // One index on both sides: a self-join.
        const auto self = touches_request(inputs.left.index, inputs.left.index, 0, left.rows.size());
        expect(run(inputs.left.context, inputs.left.index, inputs.left.index, self, 64, false) ==
                   expected_pairs(left, left, 0, left.rows.size()),
               "Touches self-join differs from the oracle");
    }
}

}  // namespace

int main() {
    try {
        hand_cases();
        off_grid_cases();
        ringless_member_cases();
        dented_strip();
        random_cases();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("region-pair cursor Touches: ok");
    return 0;
}
