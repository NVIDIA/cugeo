// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the containment contracts of the prepared Region pair cursor
// (CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_COVERED_BY under
// CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE): exact pairs over every region-layout family
// against an independent CPU oracle, adversarial boundary cases (shared
// edges, holes, lines on boundaries, equal rows, MultiPolygon parts,
// LineStrings folding back over themselves),
// rows wider than one 1024-vertex superblock, paging, sliced domains,
// operand order, one index on both sides, the numeric-envelope refusal, and
// Intersects of zero-length lines at candidate-count boundaries.
// Does not own: general Intersects pairs (region_pair_cursor_two_input.cpp).

#include "region_pair_relation_model.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace {

using namespace region_pair_fixture;
using region_pair_relation_model::expected_pairs;
using region_pair_relation_model::oracle;

const char* name(uint32_t operation) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_CONTAINS: return "Contains";
        case CUGEO_GEOMETRY_CUDA_COVERS: return "Covers";
        case CUGEO_GEOMETRY_CUDA_WITHIN: return "Within";
        default: return "CoveredBy";
    }
}

constexpr uint32_t kOperations[] = {CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN, CUGEO_GEOMETRY_CUDA_COVERS,
                                    CUGEO_GEOMETRY_CUDA_COVERED_BY};

cugeo_geometry_cuda_region_pair_request relate_request(uint32_t operation, cugeo_geometry_cuda_index* left,
                                         cugeo_geometry_cuda_index* right, uint64_t offset, uint64_t count) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>();
    auto right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left, &left_info, &diagnostic), diagnostic, "left info");
    call(cugeo_geometry_cuda_index_get_info(right, &right_info, &diagnostic), diagnostic, "right info");
    auto out = descriptor<cugeo_geometry_cuda_region_pair_request>();
    out.operation = operation;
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
         diagnostic, "relate cursor create");
    auto bag = drain(cursor, capacity, retry);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return bag;
}

// A rectilinear polygon of `columns` unit columns whose top alternates
// between heights 2 and 3: 2 * columns + 3 vertices.
Ring comb(double x, double y, int columns) {
    Ring ring{{x, y}, {x + columns, y}};
    for (int k = columns - 1; k >= 0; --k) {
        const double top = y + 2 + (k % 2);
        ring.emplace_back(x + k + 1, top);
        ring.emplace_back(x + k, top);
    }
    ring.emplace_back(x, y);
    return ring;
}

Row l_shape(double x, double y) {
    return polygon({{x, y}, {x + 6, y}, {x + 6, y + 2}, {x + 2, y + 2}, {x + 2, y + 6},
                    {x, y + 6}, {x, y}});
}

std::vector<Row> relate_rows(std::mt19937_64& rng, size_t count) {
    std::uniform_int_distribution<int> coordinate(0, 20);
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
                if (line[0] == line[1]) line[1].first += 1;
                rows.push_back(linestring(line));
                break;
            }
            case 2: {
                // Along grid lines, where rectangle edges lie.
                const auto x = at(), y = at();
                const auto w = 1 + coordinate(rng) % 6;
                rows.push_back(coordinate(rng) % 2 ? linestring({{x, y}, {x + w, y}})
                                                   : linestring({{x, y}, {x, y + w}, {x + 2, y + w}}));
                break;
            }
            case 3:
            case 4: {
                const auto x = at(), y = at();
                const auto w = 1 + coordinate(rng) % 8, h = 1 + coordinate(rng) % 8;
                rows.push_back(polygon(rectangle(x, y, x + w, y + h)));
                break;
            }
            case 5: {
                const auto x = at(), y = at();
                rows.push_back(polygon(rectangle(x, y, x + 8, y + 8),
                                       {rectangle(x + 2, y + 2, x + 6, y + 6)}));
                break;
            }
            case 6:
                rows.push_back(l_shape(at(), at()));
                break;
            case 7: {
                const auto x = at(), y = at();
                rows.push_back(coordinate(rng) % 2
                                   ? multipolygon({rectangle(x, y, x + 2, y + 2),
                                                   rectangle(x + 4, y + 4, x + 7, y + 6)})
                                   : multipolygon({rectangle(x, y, x + 2, y + 2),
                                                   rectangle(x + 2, y + 2, x + 4, y + 4)}));
                break;
            }
            case 8:
                if (coordinate(rng) % 3 == 0) rows.push_back(polygon(comb(at(), at(), 600)));
                break;
            case 9:
                rows.push_back(coordinate(rng) % 2 ? null_polygon() : empty_linestring());
                break;
            default:
                // A duplicate: equal rows contain each other.
                if (!rows.empty())
                    rows.push_back(rows[std::uniform_int_distribution<size_t>(
                        0, rows.size() - 1)(rng)]);
                break;
        }
    }
    return rows;
}

void compare(uint32_t operation, const HostRegions& left, const HostRegions& right,
             const TwoInputs& inputs, const std::string& label) {
    const auto full = expected_pairs(operation, left, right, 0, left.rows.size());
    const auto request = relate_request(operation, inputs.left.index, inputs.right.index, 0,
                                        left.rows.size());
    for (const auto capacity : {uint64_t{1}, uint64_t{7}, uint64_t{64}}) {
        expect(run(inputs.left.context, inputs.left.index, inputs.right.index, request, capacity,
                   capacity == 7) == full,
               std::string(name(operation)) + " pairs differ from the oracle (" + label +
                   ", capacity " + std::to_string(capacity) + ")");
    }
    const auto offset = left.rows.size() / 4, count = left.rows.size() / 2;
    const auto sliced =
        relate_request(operation, inputs.left.index, inputs.right.index, offset, count);
    expect(run(inputs.left.context, inputs.left.index, inputs.right.index, sliced, 3, false) ==
               expected_pairs(operation, left, right, offset, count),
           std::string(name(operation)) + " sliced pairs differ from the oracle (" + label + ")");
}

void boundary_cases() {
    const Ring square = rectangle(0, 0, 4, 4);
    HostRegions left({
        polygon(square),                                              // 0 the container
        polygon(rectangle(0, 0, 8, 8), {rectangle(2, 2, 6, 6)}),      // 1 with a hole
        multipolygon({rectangle(0, 0, 2, 2), rectangle(2, 2, 4, 4)}), // 2 corner-touching parts
        l_shape(0, 0),                                                // 3 non-convex
        linestring({{0, 0}, {4, 0}, {4, 4}}),                         // 4 a line
        point(2, 2),                                                  // 5
        null_polygon(),                                               // 6
        empty_polygon(),                                              // 7
    });
    HostRegions right({
        polygon(square),                                       // 0 equal to left 0
        polygon(rectangle(0, 0, 2, 4)),                        // 1 shares three edges
        polygon(rectangle(2, 2, 6, 6)),                        // 2 fills left 1's hole
        polygon(rectangle(1, 1, 3, 3)),                        // 3 across left 2's touch point
        linestring({{0, 0}, {4, 0}}),                          // 4 on left 0's boundary
        linestring({{0, 0}, {2, 2}}),                          // 5 boundary to interior
        linestring({{1, 1}, {7, 1}}),                          // 6 crosses left 1's hole? no: below it
        linestring({{1, 3}, {7, 3}}),                          // 7 through left 1's hole
        point(4, 2),                                           // 8 on left 0's boundary
        point(2, 2),                                           // 9 equal to left 5
        point(4, 4),                                           // 10 end of left 4
        linestring({{4, 0}, {4, 2}}),                          // 11 along left 4
        multipolygon({rectangle(0, 0, 1, 1), rectangle(3, 3, 4, 4)}),  // 12 parts in two parts
        polygon(rectangle(2, 2, 4, 4)),                        // 13 left 3's notch
        empty_polygon(),                                       // 14
        null_linestring(),                                     // 15
        polygon(rectangle(1, 1, 7, 7)),                        // 16 around left 1's hole
        polygon(rectangle(0, 0, 8, 8), {rectangle(2, 2, 6, 6)}),  // 17 equal to left 1
    }, 4326, 99);
    struct Case {
        uint32_t operation;
        uint64_t l, r;
        bool expected;
    };
    const Case cases[] = {
        {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 0, true},  {CUGEO_GEOMETRY_CUDA_WITHIN, 0, 0, true},
        {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 1, true},  {CUGEO_GEOMETRY_CUDA_CONTAINS, 1, 2, false},
        {CUGEO_GEOMETRY_CUDA_COVERS, 1, 2, false},   {CUGEO_GEOMETRY_CUDA_CONTAINS, 2, 3, false},
        {CUGEO_GEOMETRY_CUDA_COVERS, 0, 4, true},    {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 4, false},
        {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 5, true},  {CUGEO_GEOMETRY_CUDA_CONTAINS, 1, 6, true},
        {CUGEO_GEOMETRY_CUDA_COVERS, 1, 7, false},   {CUGEO_GEOMETRY_CUDA_COVERS, 0, 8, true},
        {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 8, false}, {CUGEO_GEOMETRY_CUDA_CONTAINS, 5, 9, true},
        {CUGEO_GEOMETRY_CUDA_COVERS, 4, 10, true},   {CUGEO_GEOMETRY_CUDA_CONTAINS, 4, 10, false},
        {CUGEO_GEOMETRY_CUDA_CONTAINS, 4, 11, true}, {CUGEO_GEOMETRY_CUDA_CONTAINS, 2, 12, true},
        {CUGEO_GEOMETRY_CUDA_COVERS, 3, 13, false},  {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 13, true},
        {CUGEO_GEOMETRY_CUDA_CONTAINS, 6, 0, false}, {CUGEO_GEOMETRY_CUDA_CONTAINS, 0, 14, false},
        {CUGEO_GEOMETRY_CUDA_COVERED_BY, 5, 0, true}, {CUGEO_GEOMETRY_CUDA_WITHIN, 5, 13, false},
        {CUGEO_GEOMETRY_CUDA_COVERS, 1, 16, false},  {CUGEO_GEOMETRY_CUDA_CONTAINS, 1, 17, true},
        {CUGEO_GEOMETRY_CUDA_COVERS, 0, 17, false},  {CUGEO_GEOMETRY_CUDA_WITHIN, 0, 17, false},
    };
    TwoInputs inputs(left, right);
    for (const auto operation : kOperations) {
        const auto expected = expected_pairs(operation, left, right, 0, left.rows.size());
        for (const auto& c : cases)
            if (c.operation == operation)
                expect(expected.count({c.l, c.r}) == (c.expected ? 1u : 0u),
                       std::string("oracle disagrees with PostGIS on ") + name(operation) +
                           "(" + std::to_string(c.l) + ", " + std::to_string(c.r) + ")");
        compare(operation, left, right, inputs, "boundary");
    }
}

// Diagonal edges, outside the oracle's reach: answers worked by hand.
void diagonal_cases() {
    const Ring diamond{{4, 1}, {5, 2}, {4, 3}, {3, 2}, {4, 1}};
    HostRegions holder({
        polygon(rectangle(0, 0, 8, 8), {diamond}),     // 0: a diamond hole
        polygon({{0, 0}, {8, 0}, {0, 8}, {0, 0}}),     // 1: a triangle
    }, 4326, 31);
    HostRegions held({
        polygon(rectangle(1, 1, 7, 7)),                // 0 holds the hole, which meets its edge at (4, 1)
        polygon(rectangle(1, 1, 3, 3)),                // 1 the hole touches its edge at (3, 2)
        linestring({{0, 8}, {8, 0}}),                  // 2 the triangle's hypotenuse
        linestring({{1, 1}, {4, 4}}),                  // 3 ends on the hypotenuse
        polygon({{1, 1}, {5, 1}, {1, 5}, {1, 1}}),     // 4 overlaps the hole
        point(4, 1),                                   // 5 a hole vertex
        linestring({{4, 1}, {4, 3}}),                  // 6 across the hole
        linestring({{2, 6}, {6, 2}}),                  // 7 along the hypotenuse
        polygon({{4, 1}, {7, 1}, {7, 4}, {4, 1}}),     // 8 shares a hole edge, outside it
    }, 4326, 32);
    // {held row, covers, contains} per holder row.
    const bool covers[2][9] = {{false, true, true, true, false, true, false, true, true},
                               {false, true, true, true, true, true, true, true, false}};
    const bool contains[2][9] = {{false, true, true, true, false, false, false, true, true},
                                 {false, true, false, true, true, true, true, false, false}};
    PairBag expected_covers, expected_contains;
    for (uint64_t h = 0; h < 2; ++h)
        for (uint64_t r = 0; r < 9; ++r) {
            if (covers[h][r]) expected_covers.emplace(h, r);
            if (contains[h][r]) expected_contains.emplace(h, r);
        }
    auto transposed = [](const PairBag& bag) {
        PairBag out;
        for (const auto& [a, b] : bag) out.emplace(b, a);
        return out;
    };
    TwoInputs inputs(holder, held);
    auto check = [&](uint32_t operation, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right, uint64_t rows,
                     const PairBag& expected) {
        const auto request = relate_request(operation, left, right, 0, rows);
        expect(run(inputs.left.context, left, right, request, 4, false) == expected,
               std::string(name(operation)) + " differs on diagonal cases");
    };
    check(CUGEO_GEOMETRY_CUDA_COVERS, inputs.left.index, inputs.right.index, 2, expected_covers);
    check(CUGEO_GEOMETRY_CUDA_CONTAINS, inputs.left.index, inputs.right.index, 2, expected_contains);
    check(CUGEO_GEOMETRY_CUDA_COVERED_BY, inputs.right.index, inputs.left.index, 9, transposed(expected_covers));
    check(CUGEO_GEOMETRY_CUDA_WITHIN, inputs.right.index, inputs.left.index, 9, transposed(expected_contains));
}

// A proper crossing does not settle Covers if another holder segment
// contains the held segment beyond it. Expected pairs are SQL spatial
// extension 3.6.4 / linked geometry library 3.14.1 captures.
void self_crossing_lines() {
    HostRegions holder({
        linestring({{0, 0}, {2, 2}, {2, 0}, {0, 2}}),   // 0 an X closed into a bow
        linestring({{0, 0}, {2, 0}, {1, 1}, {1, -1}}),  // 1 its last segment crosses its first
    }, 4326, 33);
    HostRegions held({
        linestring({{0, 0}, {2, 2}}),            // 0
        linestring({{0, 0}, {2, 2}, {2, 0}}),    // 1
        linestring({{0, 2}, {2, 0}}),            // 2
        linestring({{1, -0.5}, {1, 0.5}}),       // 3
        linestring({{0, 0}, {2, 0}}),            // 4
        linestring({{0, 1}, {2, 1}}),            // 5
        point(1, 1),                             // 6
        linestring({{0.5, 0.5}, {1.5, 1.5}}),    // 7
        linestring({{1, 0}, {1, 1}, {1.5, 1.5}}),  // 8
    }, 4326, 34);
    // Covers and Contains agree on every pair here.
    const bool covers[2][9] = {{true, true, true, false, false, false, true, true, false},
                               {false, false, false, true, true, false, true, false, false}};
    PairBag expected;
    for (uint64_t h = 0; h < 2; ++h)
        for (uint64_t r = 0; r < 9; ++r)
            if (covers[h][r]) expected.emplace(h, r);
    TwoInputs inputs(holder, held);
    for (const auto operation : {CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_CONTAINS}) {
        expect(expected_pairs(operation, holder, held, 0, 2) == expected,
               std::string("oracle disagrees with PostGIS on self-crossing ") + name(operation));
        compare(operation, holder, held, inputs, "self-crossing lines");
    }
}

// A zero-length LineString is the point it repeats under every operation
// (api.h): a Point covers and contains it, an unclosed line covers but does
// not contain it at an end, a closed line has no ends, and it intersects
// what holds its point. Answers from that contract (the SQL oracle differs on
// several of these pairs, Intersects included).
void zero_length_lines() {
    HostRegions holder({
        point(1, 1),                                             // 0
        linestring({{0, 0}, {1, 1}}),                            // 1 unclosed
        linestring({{1, 1}, {1, 1}}),                            // 2 zero-length
        linestring({{0, 0}, {2, 0}, {2, 2}, {0, 2}, {0, 0}}),    // 3 closed
        polygon(rectangle(0, 0, 2, 2)),                          // 4
    }, 4326, 35);
    HostRegions held({
        linestring({{1, 1}, {1, 1}}),                    // 0
        linestring({{0, 0}, {0, 0}, {0, 0}}),            // 1
        linestring({{2, 0}, {2, 0}}),                    // 2
        point(1, 1),                                     // 3
        linestring({{0.5, 0.5}, {0.5, 0.5}}),            // 4
    }, 4326, 36);
    const bool covers[5][5] = {{true, false, false, true, false},
                               {true, true, false, true, true},
                               {true, false, false, true, false},
                               {false, true, true, false, false},
                               {true, true, true, true, true}};
    const bool contains[5][5] = {{true, false, false, true, false},
                                 {false, false, false, false, true},
                                 {true, false, false, true, false},
                                 {false, true, true, false, false},
                                 {true, false, false, true, true}};
    const bool intersects[5][5] = {{true, false, false, true, false},
                                   {true, true, false, true, true},
                                   {true, false, false, true, false},
                                   {false, true, true, false, false},
                                   {true, true, true, true, true}};
    PairBag expected_covers, expected_contains, covered_by, within, expected_intersects,
        intersected;
    for (uint64_t h = 0; h < 5; ++h)
        for (uint64_t r = 0; r < 5; ++r) {
            if (covers[h][r]) expected_covers.emplace(h, r), covered_by.emplace(r, h);
            if (contains[h][r]) expected_contains.emplace(h, r), within.emplace(r, h);
            if (intersects[h][r]) expected_intersects.emplace(h, r), intersected.emplace(r, h);
        }
    TwoInputs inputs(holder, held);
    auto check = [&](uint32_t operation, cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                     const PairBag& expected) {
        const auto request = relate_request(operation, left, right, 0, 5);
        for (const auto capacity : {uint64_t{1}, uint64_t{64}})
            expect(run(inputs.left.context, left, right, request, capacity, false) == expected,
                   std::string(name(operation)) + " zero-length LineString pairs differ");
    };
    check(CUGEO_GEOMETRY_CUDA_COVERS, inputs.left.index, inputs.right.index, expected_covers);
    check(CUGEO_GEOMETRY_CUDA_CONTAINS, inputs.left.index, inputs.right.index, expected_contains);
    check(CUGEO_GEOMETRY_CUDA_COVERED_BY, inputs.right.index, inputs.left.index, covered_by);
    check(CUGEO_GEOMETRY_CUDA_WITHIN, inputs.right.index, inputs.left.index, within);
    check(CUGEO_GEOMETRY_CUDA_INTERSECTS, inputs.left.index, inputs.right.index, expected_intersects);
    check(CUGEO_GEOMETRY_CUDA_INTERSECTS, inputs.right.index, inputs.left.index, intersected);
}

// A single diagonal meets every candidate box; alternating zero-length
// lines lie on and off it. Counts straddle complete atomic words, including
// batches with no candidates and an empty left domain.
void flag_counts() {
    uint64_t checked = 0;
    for (uint64_t count = 0; count <= 9; ++count) {
        HostRegions left({linestring({{0, 0}, {4, 4}})}, 4326, 91);
        std::vector<Row> rows;
        for (uint64_t i = 0; i < count; ++i) {
            const double y = i % 2 ? 2 : 1;
            rows.push_back(linestring({{1, y}, {1, y}}));
        }
        rows.push_back(null_linestring());
        rows.push_back(empty_linestring());
        rows.push_back(point(10, 10));
        HostRegions right(rows, 4326, 92);
        PairBag expected;
        for (uint64_t r = 0; r < right.rows.size(); ++r)
            if (reference_intersects(left.rows[0], right.rows[r])) expected.emplace(0, r);
        TwoInputs inputs(left, right);
        const auto request = relate_request(CUGEO_GEOMETRY_CUDA_INTERSECTS, inputs.left.index,
                                            inputs.right.index, 0, 1);
        for (const uint64_t capacity : {1u, 3u, 64u})
            expect(run(inputs.left.context, inputs.left.index, inputs.right.index,
                       request, capacity, false) == expected,
                   "Intersects count-boundary pairs differ at " + std::to_string(count));
        const auto empty = relate_request(CUGEO_GEOMETRY_CUDA_INTERSECTS, inputs.left.index,
                                          inputs.right.index, 0, 0);
        expect(run(inputs.left.context, inputs.left.index, inputs.right.index,
                   empty, 1, false).empty(), "empty Intersects domain emitted pairs");
        ++checked;
    }
    expect(checked != 0, "no flag-count cases ran");
    std::cout << "Intersects flag-count cases: " << checked << '\n';
}

// Valid MultiPolygon parts touching at a point that lies inside an edge of
// one part: a line crossing that edge properly there passes into the other
// part, so the crossing alone does not settle Covers false. Expected
// answers are the SQL spatial extension 3.5 and its linked geometry library (Covers and Contains agree here).
void touching_parts() {
    const Ring lower{{-1, -1}, {1, -1}, {1, 0}, {-1, 0}, {-1, -1}};
    const Ring wedge{{0, 0}, {1, 1}, {-1, 1}, {0, 0}};
    HostRegions holder({
        multipolygon({lower, wedge}),                                            // 0
        multipolygon({{{1, 1}, {-1, 1}, {0, 0}, {1, 1}},
                      {{1, 0}, {-1, 0}, {-1, -1}, {1, -1}, {1, 0}}}),            // 1 restarted
        polygon(lower),                                                          // 2 one part
    }, 4326, 37);
    HostRegions held({
        linestring({{0, -0.5}, {0, 0.5}}),               // 0 through the touch point
        linestring({{0, 0.5}, {0, -0.5}}),               // 1 reversed
        linestring({{-0.5, -0.5}, {0.5, 0.5}}),          // 2 on into the wedge's edge
        linestring({{0.5, -0.5}, {0, 0}, {0, 0.5}}),     // 3 a vertex at the touch point
        linestring({{0.2, -0.5}, {0.2, 0.5}}),           // 4 crosses away from it
        linestring({{0.3, -0.5}, {-0.1, 0.3}}),          // 5
        linestring({{0.5, -0.5}, {-0.5, 0.5}}),          // 6 on the wedge's other edge
        linestring({{0.1, -0.3}, {-0.1, 0.3}}),          // 7 into the wedge
        linestring({{0.3, -0.1}, {-0.3, 0.1}}),          // 8 past the wedge
        polygon(rectangle(-0.1, -0.5, 0.1, 0.5)),        // 9
        polygon({{0, -0.5}, {0.5, -0.5}, {0, 0}, {0, -0.5}}),  // 10
    }, 4326, 38);
    PairBag expected;
    for (const uint64_t h : {0u, 1u})
        for (const uint64_t r : {0u, 1u, 2u, 3u, 6u, 7u, 10u}) expected.emplace(h, r);
    expected.emplace(2, 10);
    PairBag transposed;
    for (const auto& [h, r] : expected) transposed.emplace(r, h);
    TwoInputs inputs(holder, held);
    for (const auto capacity : {uint64_t{1}, uint64_t{64}}) {
        for (const auto operation : {CUGEO_GEOMETRY_CUDA_COVERS, CUGEO_GEOMETRY_CUDA_CONTAINS}) {
            const auto request =
                relate_request(operation, inputs.left.index, inputs.right.index, 0, 3);
            expect(run(inputs.left.context, inputs.left.index, inputs.right.index, request,
                       capacity, false) == expected,
                   std::string(name(operation)) + " touching-part pairs differ");
        }
        for (const auto operation : {CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_WITHIN}) {
            const auto request =
                relate_request(operation, inputs.right.index, inputs.left.index, 0, 11);
            expect(run(inputs.left.context, inputs.right.index, inputs.left.index, request,
                       capacity, false) == transposed,
                   std::string(name(operation)) + " touching-part pairs differ");
        }
    }
}

// LineStrings that run back along themselves (valid): a segment whose ring
// neighbour folds back over it is touched by that neighbour beyond their
// shared vertex, so a contact on it must be located against both. The
// complete 13x13 SQL spatial extension 3.6.4 / linked geometry library 3.14.1 pair lists independently
// calibrate these folded-line rows.
void folding_lines() {
    HostRegions rows({
        linestring({{0, 0}, {4, 0}, {2, 0}}),            // 0 folds back at its middle vertex
        linestring({{2, 0}, {0, 0}, {4, 0}}),            // 1 its second segment runs back over its first
        linestring({{0, 0}, {4, 0}, {2, 0}, {2, 2}}),    // 2 folds, then leaves the fold
        linestring({{0, 0}, {4, 0}}),                    // 3
        linestring({{2, 0}, {3, 0}}),                    // 4
        linestring({{3, 0}, {5, 0}}),                    // 5
        linestring({{0, 0}, {2, 0}, {1, 0}, {3, 0}}),    // 6 folds twice
        linestring({{4, 0}, {0, 0}, {0, 2}, {0, 1}}),    // 7
        polygon(rectangle(0, -1, 4, 1)),                 // 8
        point(4, 0),                                     // 9
        point(2, 0),                                     // 10 an end of 0 and 1, inside 2
        point(0, 2),                                     // 11
        polygon(rectangle(0, 0, 4, 2)),                  // 12 the folds lie on its boundary
    }, 4326, 39);
    const std::vector<std::pair<uint64_t, uint64_t>> covers{
        {0, 0},  {0, 1},  {0, 3},  {0, 4},  {0, 6},  {0, 9},  {0, 10}, {1, 0},  {1, 1},
        {1, 3},  {1, 4},  {1, 6},  {1, 9},  {1, 10}, {2, 0},  {2, 1},  {2, 2},  {2, 3},
        {2, 4},  {2, 6},  {2, 9},  {2, 10}, {3, 0},  {3, 1},  {3, 3},  {3, 4},  {3, 6},
        {3, 9},  {3, 10}, {4, 4},  {4, 10}, {5, 5},  {5, 9},  {6, 4},  {6, 6},  {6, 10},
        {7, 0},  {7, 1},  {7, 3},  {7, 4},  {7, 6},  {7, 7},  {7, 9},  {7, 10}, {7, 11},
        {8, 0},  {8, 1},  {8, 3},  {8, 4},  {8, 6},  {8, 8},  {8, 9},  {8, 10}, {9, 9},
        {10, 10}, {11, 11}, {12, 0}, {12, 1}, {12, 2}, {12, 3}, {12, 4}, {12, 6}, {12, 7},
        {12, 9}, {12, 10}, {12, 11}, {12, 12}};
    const std::vector<std::pair<uint64_t, uint64_t>> contains{
        {0, 0},  {0, 1},  {0, 3},  {0, 4},  {0, 6},  {0, 9},  {1, 0},  {1, 1},  {1, 3},
        {1, 4},  {1, 6},  {2, 0},  {2, 1},  {2, 2},  {2, 3},  {2, 4},  {2, 6},  {2, 9},
        {2, 10}, {3, 0},  {3, 1},  {3, 3},  {3, 4},  {3, 6},  {3, 10}, {4, 4},  {5, 5},
        {5, 9},  {6, 4},  {6, 6},  {6, 10}, {7, 0},  {7, 1},  {7, 3},  {7, 4},  {7, 6},
        {7, 7},  {7, 10}, {7, 11}, {8, 0},  {8, 1},  {8, 3},  {8, 4},  {8, 6},  {8, 8},
        {8, 10}, {9, 9},  {10, 10}, {11, 11}, {12, 2}, {12, 12}};
    const auto n = rows.rows.size();
    TwoInputs inputs(rows, rows);
    for (const auto operation : kOperations) {
        const bool strict = operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_WITHIN;
        const bool transpose = operation == CUGEO_GEOMETRY_CUDA_WITHIN || operation == CUGEO_GEOMETRY_CUDA_COVERED_BY;
        PairBag expected;
        for (const auto& [a, b] : strict ? contains : covers)
            transpose ? expected.emplace(b, a) : expected.emplace(a, b);
        expect(expected_pairs(operation, rows, rows, 0, n) == expected,
               std::string("oracle disagrees with PostGIS on folding lines ") + name(operation));
        compare(operation, rows, rows, inputs, "folding lines");
    }
}

void random_inputs() {
    for (const uint64_t seed : {1u, 2u, 3u}) {
        std::mt19937_64 rng(seed);
        HostRegions left(relate_rows(rng, 60), 4326, 71);
        HostRegions right(relate_rows(rng, 50), 4326, 72);
        TwoInputs inputs(left, right);
        bool any = false;
        for (const auto operation : kOperations) {
            any |= !expected_pairs(operation, left, right, 0, left.rows.size()).empty();
            compare(operation, left, right, inputs, "seed " + std::to_string(seed));
        }
        expect(any, "random relate fixture produced no pairs");
    }
}

// An island in a hole, touching the hole's reflex corner at a vertex the
// island repeats, so its segments there are not lone; the island is part 2
// of a MultiPolygon whose first part pads its shell to 25 vertices, so that
// the island's segments open a vertex block (32 vertices a block) and that
// block is the smaller of every pair it forms with the shell's (blocks run
// on across rows, so the next row is no larger than the island). The
// island, as b, is covered by the MultiPolygon.
void island_in_hole(const Ring& island) {
    Ring shell{{0, 0}, {100, 0}};
    for (int y = 4; y <= 80; y += 4) shell.emplace_back(100, y);
    shell.insert(shell.end(), {{100, 100}, {0, 100}, {0, 0}});
    const Ring hole{{50, 40}, {70, 40}, {70, 70}, {40, 70}, {40, 50}, {50, 50}, {50, 40}};
    HostRegions holder({Row{CUGEO_GEOMETRY_CUDA_NONEMPTY, 6, {Part{shell, hole}, Part{island}}},
                        polygon(rectangle(50, 50, 60, 60))},
                       4326, 43);
    HostRegions held({polygon(rectangle(50, 50, 60, 60)), polygon(rectangle(45, 45, 55, 55))},
                     4326, 44);
    expect(shell.size() + hole.size() == 32, "the island does not start a vertex block");
    expect(oracle(holder.rows[0], held.rows[0], true), "the oracle misses the island");
    const TwoInputs forward(holder, held), backward(held, holder);
    for (const auto operation : kOperations) {
        compare(operation, holder, held, forward, "island");
        compare(operation, held, holder, backward, "island, exchanged");
    }
}

// Rows whose vertex blocks all meet: a shell retracing a square and a valid
// spiral corridor, held by rows on, inside and across their boundaries.
void meeting_blocks() {
    HostRegions holder({polygon(retraced(101)), polygon(spiral(256))}, 4326, 47);
    HostRegions held({point(2, 2), point(0, 2), point(2, 0.5), point(3, 1),
                      linestring({{0, 0}, {4, 0}}), linestring({{2, 0}, {2, 2}}),
                      polygon(rectangle(1, -1, 3, 1)), polygon(rectangle(1, 1, 3, 3)),
                      polygon(rectangle(0, 0, 4, 4)), polygon(rectangle(3, -1, 5, 5))},
                     4326, 48);
    for (const uint64_t row : {0, 1})
        expect(expected_pairs(CUGEO_GEOMETRY_CUDA_CONTAINS, holder, held, row, 1).size() > 1,
               "the oracle finds too few pairs of a meeting-block row");
    const TwoInputs forward(holder, held), backward(held, holder);
    for (const auto operation : kOperations) {
        compare(operation, holder, held, forward, "meeting blocks");
        compare(operation, held, holder, backward, "meeting blocks, exchanged");
    }
}

// Rows wider than one superblock on both sides, nested, equal and touching.
void wide_rows() {
    HostRegions left({polygon(comb(0, 0, 600)), polygon(comb(0, 0, 600)),
                      polygon(rectangle(0, 0, 600, 3))},
                     4326, 41);
    HostRegions right({polygon(comb(0, 0, 600)), polygon(comb(0, 0, 599)),
                       polygon(rectangle(100, 0, 101, 2)), linestring({{0, 0}, {600, 0}}),
                       linestring({{0, 2}, {600, 2}}), point(300.5, 2.5), point(301.5, 2.5)},
                      4326, 42);
    TwoInputs inputs(left, right);
    for (const auto operation : kOperations) compare(operation, left, right, inputs, "wide");
}

void one_index_both_sides() {
    std::mt19937_64 rng(9);
    HostRegions regions(relate_rows(rng, 40));
    auto handles = prepare(regions);
    for (const auto operation : kOperations) {
        const auto request = relate_request(operation, handles.index, handles.index, 0, 40);
        expect(run(handles.context, handles.index, handles.index, request, 9, false) ==
                   expected_pairs(operation, regions, regions, 0, 40),
               std::string(name(operation)) + " self pairs differ from the oracle");
    }
}

// The out-of-band row is first, then after 40 other rows (200 vertices, so
// that a one-block grid wraps before it reaches the row).
void refusals() {
    for (const uint64_t leading : {uint64_t{0}, uint64_t{40}}) {
        std::vector<Row> rows;
        for (uint64_t i = 0; i < leading; ++i)
            rows.push_back(polygon(rectangle(10 + 3.0 * i, 10, 11 + 3.0 * i, 11)));
        rows.push_back(polygon(rectangle(0, 0, 1e200, 1e200)));
        HostRegions left(rows, 4326, 61);
        HostRegions right({polygon(rectangle(1, 1, 2, 2))}, 4326, 62);
        TwoInputs inputs(left, right);
        const auto request = relate_request(CUGEO_GEOMETRY_CUDA_CONTAINS, inputs.left.index,
                                            inputs.right.index, 0, leading + 1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                             inputs.right.index, &request, &cursor, nullptr,
                                             &diagnostic),
             diagnostic, "out-of-band cursor create");
        cugeo_geometry_cuda_result* page = nullptr;
        const auto status = cugeo_geometry_cuda_region_pair_cursor_next(cursor, 4, &page, nullptr, &diagnostic);
        const auto pair = "ST_Contains source pair (" + std::to_string(leading) + ", 0)";
        expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   std::string(diagnostic.message).find(pair) != std::string::npos,
               "an out-of-band containment pair was not refused");
        if (page) cugeo_geometry_cuda_result_release(page);
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        if (leading) continue;
        auto bad = request;
        bad.operation = 99;
        diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        expect(cugeo_geometry_cuda_region_pair_cursor_create(inputs.left.context, inputs.left.index,
                                               inputs.right.index, &bad, &cursor, nullptr,
                                               &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
               "an unknown operation was admitted by the region-pair cursor");
    }
}

struct IntegerRect {
    int xmin, ymin, xmax, ymax;
};

struct ArealInput {
    IntegerRect shell;
    std::vector<IntegerRect> holes;
};

using Cells = std::set<std::pair<int, int>>;

Cells unit_cells(const ArealInput& input) {
    auto inside = [](IntegerRect rect, int x, int y) {
        return rect.xmin <= x && x < rect.xmax && rect.ymin <= y && y < rect.ymax;
    };
    Cells cells;
    for (int x = input.shell.xmin; x < input.shell.xmax; ++x)
        for (int y = input.shell.ymin; y < input.shell.ymax; ++y)
            if (std::none_of(input.holes.begin(), input.holes.end(),
                             [&](IntegerRect hole) { return inside(hole, x, y); }))
                cells.emplace(x, y);
    return cells;
}

HostRegions areal_regions(const std::vector<ArealInput>& descriptions, uint64_t version) {
    auto ring = [](IntegerRect rect) {
        return rectangle(rect.xmin, rect.ymin, rect.xmax, rect.ymax);
    };
    std::vector<Row> rows;
    for (const auto& input : descriptions) {
        std::vector<Ring> holes;
        for (const auto& hole : input.holes) holes.push_back(ring(hole));
        rows.push_back(polygon(ring(input.shell), std::move(holes)));
    }
    return HostRegions(std::move(rows), 4326, version);
}

PairBag areal_pairs(uint32_t operation, const std::vector<ArealInput>& left,
                    const std::vector<ArealInput>& right) {
    PairBag expected;
    for (uint64_t l = 0; l < left.size(); ++l) {
        const auto left_cells = unit_cells(left[l]);
        expect(!left_cells.empty(), "areal left row has no interior cell");
        for (uint64_t r = 0; r < right.size(); ++r) {
            const auto right_cells = unit_cells(right[r]);
            expect(!right_cells.empty(), "areal right row has no interior cell");
            const bool reverse = operation == CUGEO_GEOMETRY_CUDA_WITHIN || operation == CUGEO_GEOMETRY_CUDA_COVERED_BY;
            const auto& outer = reverse ? right_cells : left_cells;
            const auto& inner = reverse ? left_cells : right_cells;
            // For these nonempty regular-closed unit-cell polygons, inclusion of
            // interiors also includes their boundaries and supplies interior contact.
            if (std::includes(outer.begin(), outer.end(), inner.begin(), inner.end()))
                expected.emplace(l, r);
        }
    }
    return expected;
}

void areal_unit_hole() {
    const std::vector<ArealInput> left{{{0, 0, 3, 3}, {{1, 1, 2, 2}}},
                                       {{0, 0, 3, 3}, {}},
                                       {{1, 1, 2, 2}, {}}};
    const std::vector<ArealInput> right{{{0, 0, 3, 3}, {}},
                                        {{0, 0, 3, 3}, {{1, 1, 2, 2}}},
                                        {{1, 1, 2, 2}, {}}};
    const auto left_rows = areal_regions(left, 81);
    const auto right_rows = areal_regions(right, 82);
    const TwoInputs inputs(left_rows, right_rows);
    auto check = [&](const std::vector<ArealInput>& a, const std::vector<ArealInput>& b,
                     const HostRegions& a_rows, const HostRegions& b_rows,
                     cugeo_geometry_cuda_index* a_index, cugeo_geometry_cuda_index* b_index) {
        for (const auto operation : kOperations) {
            const auto expected = areal_pairs(operation, a, b);
            expect(expected_pairs(operation, a_rows, b_rows, 0, a.size()) == expected,
                   std::string(name(operation)) + " unit-hole model pairs differ");
            const auto request = relate_request(operation, a_index, b_index, 0, a.size());
            for (const auto capacity : {uint64_t{1}, uint64_t{7}, uint64_t{64}})
                expect(run(inputs.left.context, a_index, b_index, request, capacity,
                           capacity == 7) == expected,
                       std::string(name(operation)) + " unit-hole SDK pairs differ");
        }
    };
    check(left, right, left_rows, right_rows, inputs.left.index, inputs.right.index);
    check(right, left, right_rows, left_rows, inputs.right.index, inputs.left.index);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--flag-counts") {
            flag_counts();
            return 0;
        }
        expect(argc == 1, "unknown relation fixture option");
        flag_counts();
        boundary_cases();
        diagonal_cases();
        self_crossing_lines();
        zero_length_lines();
        touching_parts();
        folding_lines();
        random_inputs();
        island_in_hole({{50, 50}, {50, 50}, {60, 50}, {60, 60}, {50, 60}, {50, 50}});
        // Every vertex repeated: none of the island's segments is lone.
        island_in_hole({{50, 50}, {50, 50}, {60, 50}, {60, 50}, {60, 60}, {60, 60}, {50, 60},
                        {50, 60}, {50, 50}});
        meeting_blocks();
        wide_rows();
        one_index_both_sides();
        refusals();
        areal_unit_hole();
        std::cout << "prepared Region containment pair cursor contracts pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
