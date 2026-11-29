// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// --sanitizer omits intentional CUDA API failures, which memcheck reports.
// --sanitizer --small also omits cases over 200,000 rows and the all-pair
// infinite-radius case, and uses one Point-join seed.

#include "region_pair_cursor_fixture.hpp"
#include "../../src/index/candidate_index.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>

using namespace region_pair_fixture;

namespace {

enum class Ask { Bvh, PackedStr, Quadtree };
constexpr Ask kAsks[] = {Ask::Bvh, Ask::PackedStr};

void ask(Ask strategy) {
    const char* const knob = strategy == Ask::PackedStr  ? "packed_str"
                             : strategy == Ask::Quadtree ? "quadtree"
                                                         : "binary_bvh";
    expect(setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", knob, 1) == 0, "candidate evidence knob");
}

struct Ran {
    cugeo_geometry_cuda_candidate_strategy strategy;
    cugeo_geometry_cuda_candidate_decline decline;
};

constexpr Ran kBvh{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE};
constexpr Ran kStr{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE};
constexpr Ran kQuadtree{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE};
constexpr Ran kNone{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE};

struct Box {
    double xmin, ymin, xmax, ymax;
};

// Regions and their VALUES group keys; empty keys index by row ordinal.
struct Operand {
    HostRegions regions;
    std::vector<int64_t> keys;
    std::vector<uint8_t> valid;
};

void upload_keyed(Handles& handles, const HostRegions& regions, const std::vector<int64_t>& keys,
                  const std::vector<uint8_t>& valid) {
    if (keys.empty())
        upload_and_prepare(handles, regions);
    else
        upload_and_prepare(handles, regions, keys, valid);
}

struct Side {
    std::vector<std::optional<Box>> boxes;  // none: NULL or EMPTY
    std::vector<int64_t> keys;
    std::vector<uint8_t> valid;
    HostRegions regions;
    Side(std::vector<std::optional<Box>> b, std::vector<int64_t> k, std::vector<uint8_t> v,
         uint64_t version)
        : boxes(std::move(b)), keys(std::move(k)), valid(std::move(v)),
          regions(rows_of(boxes), 4326, version) {}
    // Point rows, NULL and EMPTY included, when every present box is a
    // point; else Polygon rows.
    static std::vector<Row> rows_of(const std::vector<std::optional<Box>>& boxes) {
        const bool points = std::all_of(boxes.begin(), boxes.end(), [](const auto& b) {
            return !b || (b->xmin == b->xmax && b->ymin == b->ymax);
        });
        std::vector<Row> rows;
        for (size_t i = 0; i < boxes.size(); ++i)
            rows.push_back(boxes[i] && points ? point(boxes[i]->xmin, boxes[i]->ymin)
                           : boxes[i] ? polygon(rectangle(boxes[i]->xmin, boxes[i]->ymin,
                                                          boxes[i]->xmax, boxes[i]->ymax))
                           : Row{uint8_t(i % 2 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_EMPTY),
                                 uint8_t(points ? 1 : 3), {}});
        return rows;
    }
};

struct Expected {
    PairBag pairs;
    uint64_t candidates = 0, null_keys = 0, key_order = 0, skipped = 0;
};

bool meets(Box a, Box b) {
    return a.xmin <= b.xmax && b.xmin <= a.xmax && a.ymin <= b.ymax && b.ymin <= a.ymax;
}
bool holds(Box a, Box b) {
    return a.xmin <= b.xmin && b.xmax <= a.xmax && a.ymin <= b.ymin && b.ymax <= a.ymax;
}
// Whether the interiors of a and b meet, for boxes that are not both points.
bool interiors_meet(Box a, Box b) {
    return a.xmin < b.xmax && b.xmin < a.xmax && a.ymin < b.ymax && b.ymin < a.ymax;
}
bool is_point(Box b) { return b.xmin == b.xmax && b.ymin == b.ymax; }
double gap(Box a, Box b) {
    const double dx = std::max({0., b.xmin - a.xmax, a.xmin - b.xmax});
    const double dy = std::max({0., b.ymin - a.ymax, a.ymin - b.ymax});
    return std::sqrt(dx * dx + dy * dy);
}

// The candidate rule the cursor applies before refinement: closed-box
// containment for the containment predicates, closed-box contact otherwise.
bool rule(uint32_t operation, Box a, Box b) {
    if (operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_COVERS) return holds(a, b);
    if (operation == CUGEO_GEOMETRY_CUDA_WITHIN || operation == CUGEO_GEOMETRY_CUDA_COVERED_BY) return holds(b, a);
    return meets(a, b);
}

// Each predicate between non-degenerate rectangles and points as box
// arithmetic: a rectangle contains a point only in its interior and touches
// it only on its boundary; two points meet only when equal and never touch.
bool exact(uint32_t operation, Box a, Box b, double radius) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_CONTAINS:
            return holds(a, b) && (is_point(a) || !is_point(b) || interiors_meet(a, b));
        case CUGEO_GEOMETRY_CUDA_WITHIN:
            return exact(CUGEO_GEOMETRY_CUDA_CONTAINS, b, a, radius);
        case CUGEO_GEOMETRY_CUDA_COVERS:
            return holds(a, b);
        case CUGEO_GEOMETRY_CUDA_COVERED_BY:
            return holds(b, a);
        case CUGEO_GEOMETRY_CUDA_TOUCHES:
            return meets(a, b) && !(is_point(a) && is_point(b)) && !interiors_meet(a, b);
        case CUGEO_GEOMETRY_CUDA_DWITHIN:
            return gap(a, b) <= radius;
        default:
            return meets(a, b);
    }
}

Expected model(const Side& left, const Side& right, const cugeo_geometry_cuda_region_pair_request& request) {
    Expected out;
    const bool keyed = request.key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
    const bool dwithin = request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    for (uint64_t l = request.left_offset; l < request.left_offset + request.left_count; ++l) {
        if (!left.boxes[l] || (keyed && !left.valid[l])) {
            ++out.skipped;
            continue;
        }
        for (uint64_t r = 0; r < right.boxes.size(); ++r) {
            if (!right.boxes[r]) continue;
            const auto a = *left.boxes[l], b = *right.boxes[r];
            const bool match = exact(request.operation, a, b, request.radius);
            const bool candidate = dwithin ? match : rule(request.operation, a, b);
            out.candidates += !dwithin && candidate;
            if (keyed && !right.valid[r]) {
                out.null_keys += candidate;
                continue;
            }
            if (keyed && !(left.keys[l] < right.keys[r])) {
                out.key_order += candidate;
                continue;
            }
            if (match) out.pairs.emplace(l, r);
        }
    }
    return out;
}

// Rectangles of sides 1 to 6 or, with `points`, Points, on a grid of 41 by 41.
Side random_side(std::mt19937_64& rng, size_t rows, uint64_t version, bool points = false) {
    std::uniform_int_distribution<int> at(0, 40), size(1, 6), kind(0, 15);
    std::vector<std::optional<Box>> boxes;
    std::vector<int64_t> keys;
    std::vector<uint8_t> valid;
    for (size_t i = 0; i < rows; ++i) {
        const int k = kind(rng);
        if (k == 0) boxes.push_back(std::nullopt);
        else if (k == 1 && !boxes.empty()) boxes.push_back(boxes.back());  // duplicate
        else {
            const double x = at(rng), y = at(rng);
            boxes.push_back(points ? Box{x, y, x, y} : Box{x, y, x + size(rng), y + size(rng)});
        }
        keys.push_back(int64_t(at(rng)) / 2);  // duplicate keys
        valid.push_back(kind(rng) != 0);
    }
    return Side(std::move(boxes), std::move(keys), std::move(valid), version);
}

// The context and the two indexes of a cursor.
struct Operands {
    cugeo_geometry_cuda_context* context;
    cugeo_geometry_cuda_index *left, *right;
};

struct Inputs {
    Handles left, right;  // right shares left's context, or is left
    bool self = false;
    ~Inputs() {
        if (self) right.index = nullptr;
        right.context = nullptr;
    }
    operator Operands() const { return {left.context, left.index, right.index}; }
    Operands swapped() const { return {left.context, right.index, left.index}; }
};

void prepare(Inputs& inputs, cugeo_geometry_cuda_context* context, const HostRegions& left,
             const std::vector<int64_t>& left_keys, const std::vector<uint8_t>& left_valid,
             const Operand* right) {
    inputs.left.context = context;
    upload_keyed(inputs.left, left, left_keys, left_valid);
    inputs.self = !right;
    inputs.right.context = inputs.left.context;
    if (right)
        upload_keyed(inputs.right, right->regions, right->keys, right->valid);
    else
        inputs.right.index = inputs.left.index;
}

void prepare(Inputs& inputs, const Side& left, const Side* right) {
    const auto operand =
        right ? std::optional<Operand>(Operand{right->regions, right->keys, right->valid})
              : std::nullopt;
    prepare(inputs, create_context(), left.regions, left.keys, left.valid,
            operand ? &*operand : nullptr);
}

cugeo_geometry_cuda_region_pair_request make_request(Operands inputs, uint32_t operation,
                                       uint32_t key_relation, uint64_t offset, uint64_t count,
                                       double radius = 0) {
    auto out = request(inputs.left, count);
    auto info = descriptor<cugeo_geometry_cuda_index_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_index_get_info(inputs.right, &info, &diagnostic), diagnostic, "info");
    out.expected_right_identity = info.region_identity;
    out.operation = operation;
    out.key_relation = key_relation;
    if (key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE)
        out.expected_key_version_hi = out.expected_key_version_lo = 0;
    out.left_offset = offset;
    out.radius = radius;
    return out;
}

cugeo_geometry_cuda_index_info index_info(cugeo_geometry_cuda_index* index) {
    auto info = descriptor<cugeo_geometry_cuda_index_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_index_get_info(index, &info, &diagnostic), diagnostic, "index info");
    return info;
}

uint64_t retained(cugeo_geometry_cuda_index* index) { return index_info(index).retained_device_bytes; }

cugeo_geometry_cuda_memory_info memory(cugeo_geometry_cuda_context* context) {
    auto info = descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic), diagnostic, "memory info");
    return info;
}

cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry_of(cugeo_geometry_cuda_region_pair_cursor* cursor) {
    auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic), diagnostic,
         "telemetry");
    return telemetry;
}

bool reports(const cugeo_geometry_cuda_region_pair_cursor_telemetry& telemetry, Ran ran) {
    return telemetry.candidate_strategy == ran.strategy &&
           telemetry.candidate_decline == ran.decline;
}

struct Owned {
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    ~Owned() {
        if (cursor) cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    }
};

cugeo_geometry_cuda_region_pair_cursor* create(Operands inputs, const cugeo_geometry_cuda_region_pair_request& request,
                                 Ask strategy, Ran ran, cugeo_geometry_cuda_stats* stats = nullptr) {
    ask(strategy);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(inputs.context, inputs.left, inputs.right, &request,
                                         &cursor, stats, &diagnostic),
         diagnostic, "region-pair cursor create");
    const auto telemetry = telemetry_of(cursor);
    if (!reports(telemetry, ran)) {
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        fail("the created cursor ran strategy " + std::to_string(telemetry.candidate_strategy) +
             " with decline " + std::to_string(telemetry.candidate_decline) + ", not " +
             std::to_string(ran.strategy) + " with " + std::to_string(ran.decline));
    }
    return cursor;
}

struct Outcome {
    PairBag bag;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry;
};

// Creates and drains one cursor under `strategy`, which must run `ran`.
Outcome run(Operands inputs, const cugeo_geometry_cuda_region_pair_request& request, uint64_t capacity,
            Ask strategy, Ran ran) {
    Owned owned{create(inputs, request, strategy, ran)};
    Outcome out{drain(owned.cursor, capacity, false), telemetry_of(owned.cursor)};
    expect(reports(out.telemetry, ran),
           "the drained cursor does not report the strategy it was expected to run");
    return out;
}

// Every count a strategy's candidates decide.
bool same_candidates(const cugeo_geometry_cuda_region_pair_cursor_telemetry& a,
                     const cugeo_geometry_cuda_region_pair_cursor_telemetry& b) {
    return a.bbox_candidate_pairs == b.bbox_candidate_pairs &&
           a.null_key_rejections == b.null_key_rejections &&
           a.key_order_rejections == b.key_order_rejections &&
           a.refinement_pairs == b.refinement_pairs &&
           a.exact_match_pairs == b.exact_match_pairs && a.emitted_pairs == b.emitted_pairs &&
           a.skipped_inactive_left_rows == b.skipped_inactive_left_rows;
}

// Runs `request` at three page capacities under each strategy: the BVH must
// run `bvh`, packed STR `str` and, when given, the quadtree `quadtree`. Every
// run has the model's pairs and counts, and all strategies the same pairs
// and candidate counts.
void check(Operands inputs, const Side& left, const Side& right,
           const cugeo_geometry_cuda_region_pair_request& request, Ran bvh = kBvh, Ran str = kStr,
           std::optional<Ran> quadtree = std::nullopt) {
    const auto expected = model(left, right, request);
    const bool dwithin = request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    std::vector<std::pair<Ask, Ran>> strategies{{Ask::Bvh, bvh}, {Ask::PackedStr, str}};
    if (quadtree) strategies.emplace_back(Ask::Quadtree, *quadtree);
    for (const uint64_t capacity : {uint64_t{1}, uint64_t{3}, uint64_t{64}}) {
        std::optional<Outcome> first;
        for (const auto& [strategy, ran] : strategies) {
            auto outcome = run(inputs, request, capacity, strategy, ran);
            expect(outcome.bag == expected.pairs, "pair bag differs from the rectangle model");
            const auto& t = outcome.telemetry;
            expect(t.skipped_inactive_left_rows == expected.skipped &&
                       t.null_key_rejections == expected.null_keys &&
                       t.key_order_rejections == expected.key_order &&
                       (dwithin ||
                        (t.bbox_candidate_pairs == expected.candidates &&
                         t.refinement_pairs ==
                             expected.candidates - expected.null_keys - expected.key_order)),
                   "candidate telemetry differs from the rectangle model");
            if (!first) {
                first = std::move(outcome);
                continue;
            }
            expect(outcome.bag == first->bag && same_candidates(outcome.telemetry,
                                                                first->telemetry),
                   "strategies differ in pairs or candidates");
        }
    }
}

// Duplicate, NULL and EMPTY rows and keys over a STRICT_ASCENDING self-join
// and its left-domain slices, past one STR page (output_rows) of rows.
void random_self_joins() {
    for (const uint64_t seed : {1u, 2u, 3u}) {
        std::mt19937_64 rng(seed);
        const auto side = random_side(rng, 150, 71);
        Inputs inputs;
        prepare(inputs, side, nullptr);
        for (const auto& [offset, count] :
             std::vector<std::pair<uint64_t, uint64_t>>{{0, 150}, {7, 90}, {149, 1}})
            check(inputs, side, side,
                  make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING,
                               offset, count));
    }
}

// Every operation between two inputs: shared edges and corners, nested and
// equal rectangles, and gaps of exactly 1 along one axis.
void two_input_operations(bool small) {
    std::mt19937_64 rng(4);
    auto left = random_side(rng, 120, 71);
    auto right = random_side(rng, 80, 72);
    const std::vector<std::optional<Box>> touching = {
        Box{0, 0, 2, 2}, Box{2, 0, 4, 2}, Box{4, 2, 6, 4}, Box{0, 0, 4, 4},
        Box{1, 1, 2, 2}, Box{7, 0, 9, 2}, std::nullopt, Box{0, 0, 2, 2}};
    for (size_t i = 0; i < touching.size(); ++i) {
        left.boxes[i] = touching[i];
        right.boxes[i] = touching[(i + 3) % touching.size()];
    }
    left = Side(left.boxes, left.keys, left.valid, 71);
    right = Side(right.boxes, right.keys, right.valid, 72);
    Inputs inputs;
    prepare(inputs, left, &right);
    for (const uint32_t operation : {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS, CUGEO_GEOMETRY_CUDA_WITHIN})
        check(inputs, left, right,
              make_request(inputs, operation, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 120));
    for (const double radius : {1.0, std::nextafter(1.0, 0.0), 0.0, 3.5, double(INFINITY)})
        if (!small || std::isfinite(radius))
            check(inputs, left, right,
                  make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 5, 100, radius));
    for (const auto strategy : kAsks) {
        const auto empty = run(
            inputs, make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 9, 0), 1,
            strategy, kNone);
        expect(empty.bag.empty(), "an empty left domain emitted pairs");
    }
}

constexpr uint32_t kTopology[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS,   CUGEO_GEOMETRY_CUDA_WITHIN,
                                  CUGEO_GEOMETRY_CUDA_COVERS,     CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};

// Right indexes of Points, the quadtree's, with duplicate, NULL and EMPTY
// rows and keys: every predicate under STRICT_ASCENDING and unkeyed
// self-joins and their slices, and every predicate from rectangles, Points on
// their edges and corners among them.
void point_joins(bool small) {
    for (const uint64_t seed : {11u, 12u}) {
        if (small && seed != 11u) continue;
        std::mt19937_64 rng(seed);
        const auto points = random_side(rng, 150, 74, true);
        Inputs inputs;
        prepare(inputs, points, nullptr);
        for (const uint32_t key :
             {CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING})
            for (auto const& [first, count] : {std::pair<uint64_t, uint64_t>{0, 150}, {7, 90}}) {
                for (const uint32_t operation : kTopology)
                    check(inputs, points, points,
                          make_request(inputs, operation, key, first, count), kBvh, kStr,
                          kQuadtree);
                check(inputs, points, points,
                      make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, key, first, count, 2.0), kBvh, kStr,
                      kQuadtree);
            }
    }
    std::mt19937_64 rng(13);
    const auto rectangles = random_side(rng, 120, 71);
    const auto points = random_side(rng, 80, 74, true);
    Inputs inputs;
    prepare(inputs, rectangles, &points);
    for (const uint32_t operation : kTopology)
        check(inputs, rectangles, points,
              make_request(inputs, operation, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 120), kBvh, kStr,
              kQuadtree);
    for (const double radius : {1.0, std::nextafter(1.0, 0.0), 0.0, 3.5, double(INFINITY)})
        if (!small || std::isfinite(radius))
            check(inputs, rectangles, points,
                  make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 5, 100, radius),
                  kBvh, kStr, kQuadtree);
}

// Captured SQL spatial extension 3.6.4 boundary answers. Repeated rows give
// BVH internal nodes the row box/magnitude, so finer node pruning loses hits.
//  - A: box gap exactly 1, but the evaluated distance is 1 - 2^-53, within
//    the radius only through the lower bound's magnitude guard.
//  - B: box gap 1, beyond the radius by less than that guard: a candidate
//    that refinement rejects.
//  - C: a radius of FLT_MAX, which reaches every row, between boxes farther
//    apart than FLT_MAX.
//  - D: a radius equal to the guarded lower bound of a box gap, which a
//    query box reaches only when its margin is rounded outward.
//  - E: a radius whose guarded margin rounds up to the box gap's lower bound
//    and reaches it only with the margin's one-step widening.
//  - F: a Point 2^-26 left of a rectangle that starts at 1 + 2^-23. The
//    Point's binary32 box starts one binary32 step left of the rectangle, at
//    1: a query box from the rectangle meets that box but holds its min
//    corner only once its min sides extend by the step.
//  - F': F transposed, for the y sides.
//  - G: a rectangle 1 from one whose far side lies at 1e10, at radius
//    0.9999: the lower bound's guard at that magnitude puts the box gap
//    within the radius, so the rule admits a candidate that refinement
//    rejects, and a node test must take its margin at the right rows'
//    magnitude.
void dwithin_reach_edges() {
    struct Edge {
        Row a, b;
        double radius;
        bool within;
    };
    const Edge edges[] = {
        {point(1, -24.5), polygon({{0, 0}, {-1e-30, -49}, {-49, 0}, {0, 0}}),
         0.9999999999999999, true},
        {polygon(rectangle(0, 0, 1, 1)), polygon(rectangle(2, 0, 3, 1)), 1 - 2e-14, false},
        {polygon(rectangle(-3e38, 0, -2.9e38, 1)), polygon(rectangle(1e38, 0, 1.1e38, 1)),
         double(FLT_MAX), true},
        {polygon(rectangle(3699.369140625, 0, 3700.369140625, 1)),
         polygon(rectangle(8022.9453125, 0, 8023.9453125, 1)), 4322.576171874885, false},
        {polygon(rectangle(-1e10 - 1024, 0, -1e10, 1)),
         polygon(rectangle(0.5 + 0x1p-24, 0, 1, 1)), 10000000000.499857, false},
        {point(1 + 0x7p-26, 0.5), polygon(rectangle(1 + 0x1p-23, 0, 2, 1)), 0x1p-26, true},
        {point(0.5, 1 + 0x7p-26), polygon(rectangle(0, 1 + 0x1p-23, 1, 2)), 0x1p-26, true},
        {polygon(rectangle(-1, 0, 0, 1)), polygon(rectangle(1, 0, 1e10, 1)), 0.9999, false},
    };
    for (const auto& edge : edges) {
        for (const bool swapped : {false, true})
            for (const uint64_t copies : {uint64_t{1}, uint64_t{256}}) {
                const auto& near = swapped ? edge.a : edge.b;
                const Operand left{HostRegions({swapped ? edge.b : edge.a}, 4326, 71), {}, {}};
                const Operand right{HostRegions(std::vector<Row>(copies, near), 4326, 72), {},
                                    {}};
                Inputs inputs;
                prepare(inputs, create_context(), left.regions, left.keys, left.valid, &right);
                const auto request = make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN,
                                                  CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 1, edge.radius);
                PairBag expected;
                for (uint64_t j = 0; edge.within && j < copies; ++j) expected.emplace(0, j);
                std::vector<std::pair<Ask, Ran>> strategies{{Ask::Bvh, kBvh},
                                                            {Ask::PackedStr, kStr}};
                if (near.family == 1) strategies.emplace_back(Ask::Quadtree, kQuadtree);
                for (const auto& [strategy, ran] : strategies) {
                    const auto outcome = run(inputs, request, copies == 1 ? 1 : 64, strategy, ran);
                    expect(outcome.bag == expected,
                           "ST_DWithin differs from PostGIS at its reach");
                    expect(outcome.telemetry.bbox_candidate_pairs == copies &&
                               outcome.telemetry.refinement_pairs == copies,
                           "a strategy did not admit the pairs the candidate rule reaches");
                }
            }
    }
}

// Rows past the binary32 range clamp their prepared boxes. ST_DWithin cannot
// prune by a clamped right box, so packed STR and the quadtree decline it and
// the BVH runs.
void clamped_coordinates() {
    const std::vector<std::optional<Box>> wide = {Box{0, 0, 1e39, 1}, Box{-1e39, 0, 0, 1},
                                                  Box{0, 0, 1, 1}, Box{5, 5, 6, 6}};
    const std::vector<std::optional<Box>> small = {Box{0, 0, 1, 1}, Box{2, 0, 3, 1},
                                                   Box{-3, 0, -2, 1}, Box{8, 8, 9, 9}};
    const Side clamped(wide, {0, 1, 2, 3}, {1, 1, 1, 1}, 71);
    const Side bounded(small, {0, 1, 2, 3}, {1, 1, 1, 1}, 72);
    for (const bool clamped_left : {true, false}) {
        const auto& left = clamped_left ? clamped : bounded;
        const auto& right = clamped_left ? bounded : clamped;
        Inputs inputs;
        prepare(inputs, left, &right);
        const auto rows = left.boxes.size();
        check(inputs, left, right,
              make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, rows));
        check(inputs, left, right,
              make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, rows, 1.0), kBvh,
              clamped_left ? kStr
                           : Ran{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
                                 CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE});
    }
    const Side points({Box{1e39, 0.5, 1e39, 0.5}, Box{0.5, 0.5, 0.5, 0.5},
                       Box{-1e39, 0.5, -1e39, 0.5}, Box{2, 1, 2, 1}},
                      {0, 1, 2, 3}, {1, 1, 1, 1}, 74);
    Inputs inputs;
    prepare(inputs, bounded, &points);
    check(inputs, bounded, points,
          make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 4), kBvh, kStr,
          kQuadtree);
    constexpr Ran kNonfinite{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
                             CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE};
    check(inputs, bounded, points,
          make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 4, 1.0), kBvh,
          kNonfinite, kNonfinite);
}

// A right box at the binary32 clamp proves nothing under ST_DWithin, so the
// candidate test admits it for every present left row however far it lies.
// One rectangle against 256 copies of a rectangle past the binary32 range,
// whose BVH internal nodes are then at the clamp: every copy is a candidate
// and, 1e39 apart at radius 1, none a pair.
void clamped_right_candidates() {
    constexpr uint64_t copies = 256;
    const Operand left{HostRegions({polygon(rectangle(0, 0, 1, 1))}, 4326, 75), {}, {}};
    const Operand right{
        HostRegions(std::vector<Row>(copies, polygon(rectangle(1e39, 0, 2e39, 1))), 4326, 76),
        {}, {}};
    Inputs inputs;
    prepare(inputs, create_context(), left.regions, left.keys, left.valid, &right);
    const auto outcome =
        run(inputs, make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 1, 1.0),
            64, Ask::Bvh, kBvh);
    expect(outcome.bag.empty(), "rows 1e39 apart are within radius 1");
    expect(outcome.telemetry.bbox_candidate_pairs == copies,
           "the BVH pruned a right row at the clamp, which the candidate test admits");
    // A NaN radius admits no row: each of the 32 lanes visits the root of its
    // subtree of the 256-leaf tree and enters nothing beneath it.
    const auto nan = run(inputs,
                         make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 1,
                                      std::numeric_limits<double>::quiet_NaN()),
                         64, Ask::Bvh, kBvh);
    expect(nan.bag.empty() && nan.telemetry.bbox_candidate_pairs == 0,
           "a NaN radius admitted a right row at the clamp");
    expect(nan.telemetry.tree_node_visits == 32,
           "a NaN radius visited " + std::to_string(nan.telemetry.tree_node_visits) +
               " BVH nodes over right rows at the clamp, not one per lane");
    // A negative radius raises before any walk, as both sides hold a row.
    const Operands operands = inputs;
    const auto negative =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_DWITHIN, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 1, -1.0);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Owned owned;
    ask(Ask::Bvh);
    expect(cugeo_geometry_cuda_region_pair_cursor_create(operands.context, operands.left, operands.right,
                                           &negative, &owned.cursor, nullptr,
                                           &diagnostic) == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
           "a negative radius over right rows at the clamp did not raise");
}

// The right index retains one STR overlay, which every later cursor reuses,
// until its release returns the context to the bytes it owned empty. The
// index reports host descriptor bytes only once the overlay holds a shared
// page.
void overlay_lifetime() {
    std::mt19937_64 rng(5);
    const auto side = random_side(rng, 60, 71);
    Inputs inputs;
    inputs.left.context = create_context();
    const auto empty = memory(inputs.left.context).owned_device_bytes;
    upload_and_prepare(inputs.left, side.regions, side.keys, side.valid);
    inputs.self = true;
    inputs.right.context = inputs.left.context;
    inputs.right.index = inputs.left.index;
    const auto request =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, 0, 60);
    const auto expected = model(side, side, request).pairs;
    // A self-join's cursor reports its one index's retained bytes once.
    const auto drained = [&](Ask strategy, Ran ran) {
        const auto outcome = run(inputs, request, 64, strategy, ran);
        expect(outcome.bag == expected, "pairs differ from the rectangle model");
        const auto bytes = retained(inputs.left.index);
        expect(outcome.telemetry.retained_index_bytes == bytes,
               "a self-join cursor does not report its index's retained bytes");
        return bytes;
    };
    const auto before = retained(inputs.left.index);
    expect(drained(Ask::Bvh, kBvh) == before, "the BVH retained bytes in the index");
    expect(index_info(inputs.left.index).retained_host_bytes == 0,
           "an index without a shared page reports host descriptor bytes");
    const auto after = drained(Ask::PackedStr, kStr);
    expect(after > before, "the index does not retain its overlay");
    // The overlay of 60 rows is smaller than a page, so it takes a shared one.
    expect(index_info(inputs.left.index).retained_host_bytes > 0,
           "an overlay on a shared page reports no host descriptor bytes");
    expect(drained(Ask::PackedStr, kStr) == after, "a later cursor did not reuse the overlay");
    cugeo_geometry_cuda_index_release(inputs.left.index);
    cugeo_geometry_cuda_geometry_release(inputs.left.geometry);
    inputs.left.index = inputs.right.index = nullptr;
    inputs.left.geometry = nullptr;
    expect(memory(inputs.left.context).owned_device_bytes == empty,
           "index release did not return its overlay");
}

// Two indexes whose overlays share one physical page: a cursor between them
// reports the page once. The case holds only when every buffer of the
// context outside the indexes' dedicated arenas sits on that page, which the
// context's owned bytes show.
void shared_overlay_page() {
    std::mt19937_64 rng(6);
    const auto a = random_side(rng, 40, 71);
    const auto b = random_side(rng, 30, 72);
    Inputs inputs;
    prepare(inputs, a, &b);
    const auto a_arena = retained(inputs.left.index);
    const auto b_arena = retained(inputs.right.index);
    const auto forward =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 40);
    const auto backward =
        make_request(inputs.swapped(), CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, 30);
    run(inputs, forward, 64, Ask::PackedStr, kStr);
    run(inputs.swapped(), backward, 64, Ask::PackedStr, kStr);
    const auto page = retained(inputs.left.index) - a_arena;
    const auto owned = memory(inputs.left.context).owned_device_bytes;
    expect(page > 0 && retained(inputs.right.index) - b_arena == page &&
               owned == a_arena + b_arena + page,
           "the overlays do not share one page with every other buffer");
    for (const auto strategy : kAsks) {
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        Owned cursor{create(inputs, forward, strategy, strategy == Ask::PackedStr ? kStr : kBvh,
                            &stats)};
        const auto telemetry = telemetry_of(cursor.cursor);
        expect(telemetry.retained_index_bytes == owned,
               "a cursor's retained index bytes count a shared page twice");
        expect(stats.retained_bytes <= memory(inputs.left.context).owned_device_bytes,
               "a cursor retains more bytes than its context owns");
    }
}

// Disjoint unit squares on a grid, `rows` of them, keyed by row ordinal.
Operand squares(uint64_t rows, uint64_t version) {
    std::vector<Row> regions;
    for (uint64_t i = 0; i < rows; ++i) {
        const double x = double(i % 1000) * 3, y = double(i / 1000) * 3;
        regions.push_back(polygon(rectangle(x, y, x + 1, y + 1)));
    }
    return {HostRegions(std::move(regions), 4326, version), {}, {}};
}

// Distinct Points on a grid, `rows` of them, keyed by row ordinal.
Operand grid_points(uint64_t rows, uint64_t version) {
    std::vector<Row> regions;
    for (uint64_t i = 0; i < rows; ++i)
        regions.push_back(point(double(i % 1000) * 3, double(i / 1000) * 3));
    return {HostRegions(std::move(regions), 4326, version), {}, {}};
}

cugeo_geometry_cuda_context* context_of(uint64_t owned_device_bytes, uint64_t output_rows,
                          const cugeo_geometry_cuda_device_allocator* allocator = nullptr) {
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = owned_device_bytes;
    options.host_output_bytes = 1ull << 24;
    options.output_rows = output_rows;
    options.point_tile = 3;
    options.work_per_launch = 2;
    options.device_allocator = allocator;
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &context, &diagnostic), diagnostic, "context create");
    return context;
}

constexpr uint64_t kSquares = 200'000;

// A context whose owned-byte limit is the BVH run's peak fits the BVH but
// not the overlay: packed STR over squares, and the quadtree over Points,
// decline with CAPACITY, the BVH returns the same pairs, and the context
// keeps no byte of the attempt.
void capacity_decline(bool points) {
    const auto operand = points ? grid_points(kSquares, 74)
                                : squares(kSquares, 71);
    PairBag expected;
    uint64_t peak = 0;
    {
        Inputs inputs;
        prepare(inputs, context_of(1ull << 30, 4096), operand.regions, operand.keys,
                operand.valid, nullptr);
        const auto request =
            make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, kSquares);
        expected = run(inputs, request, 4096, Ask::Bvh, kBvh).bag;
        peak = memory(inputs.left.context).owned_device_peak_bytes;
    }
    expect(expected.size() == kSquares, "each row meets only itself");
    Inputs inputs;
    prepare(inputs, context_of(peak, 4096), operand.regions, operand.keys, operand.valid,
            nullptr);
    const auto baseline = memory(inputs.left.context).owned_device_bytes;
    const auto index = retained(inputs.left.index);
    const auto request =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, kSquares);
    const auto outcome = run(inputs, request, 4096, points ? Ask::Quadtree : Ask::PackedStr,
                             {CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
                              CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY});
    expect(outcome.bag == expected, "the CAPACITY fallback differs from the BVH");
    expect(retained(inputs.left.index) == index &&
               memory(inputs.left.context).owned_device_bytes == baseline,
           "a declined overlay left bytes in the context");
}

// A Point index retains its quadtree beside its packed STR, each reused by
// later cursors, until its release returns the context to the bytes it
// owned empty. Each overlay of kSquares rows exceeds a page, so each adds
// its own bytes.
void quadtree_overlay_lifetime() {
    const auto operand = grid_points(kSquares, 74);
    Inputs inputs;
    inputs.left.context = context_of(1ull << 30, 4096);
    const auto empty = memory(inputs.left.context).owned_device_bytes;
    upload_keyed(inputs.left, operand.regions, operand.keys, operand.valid);
    inputs.self = true;
    inputs.right.context = inputs.left.context;
    inputs.right.index = inputs.left.index;
    const auto request =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, kSquares);
    PairBag expected;
    for (uint64_t i = 0; i < kSquares; ++i) expected.emplace(i, i);
    const auto drained = [&](Ask strategy, Ran ran) {
        expect(run(inputs, request, 4096, strategy, ran).bag == expected,
               "each Point does not meet only itself");
        return retained(inputs.left.index);
    };
    const auto bvh = drained(Ask::Bvh, kBvh);
    const auto quadtree = drained(Ask::Quadtree, kQuadtree);
    expect(quadtree > bvh, "the index does not retain its quadtree");
    const auto both = drained(Ask::PackedStr, kStr);
    expect(both > quadtree, "the index does not retain packed STR beside its quadtree");
    expect(drained(Ask::Quadtree, kQuadtree) == both && drained(Ask::PackedStr, kStr) == both,
           "a later cursor did not reuse an overlay");
    cugeo_geometry_cuda_index_release(inputs.left.index);
    cugeo_geometry_cuda_geometry_release(inputs.left.geometry);
    inputs.left.index = inputs.right.index = nullptr;
    inputs.left.geometry = nullptr;
    expect(memory(inputs.left.context).owned_device_bytes == empty,
           "index release did not return its overlays");
}

// Two live quadtree cursors over one index of Points, from a 16-row left
// slice so that their workspaces are small. An unconstrained run measures the
// first cursor: its peak, its live bytes and the overlay it retains. The
// budget is the larger of that peak and those live bytes plus one more
// overlay's retained bytes: the second cursor fits only by reusing the first
// one's overlay, since another build needs both pair buffers, scratch and
// staging beside it.
void quadtree_overlay_budget() {
    constexpr uint64_t kLeft = 16, kPageRows = 64;
    const auto operand = grid_points(kSquares, 74);
    uint64_t empty = 0;
    const auto self_join = [&](uint64_t limit, Inputs& inputs) {
        inputs.left.context = context_of(limit, kPageRows);
        empty = memory(inputs.left.context).owned_device_bytes;
        upload_keyed(inputs.left, operand.regions, operand.keys, operand.valid);
        inputs.self = true;
        inputs.right.context = inputs.left.context;
        inputs.right.index = inputs.left.index;
    };
    uint64_t peak = 0, live = 0, overlay = 0;
    {
        Inputs inputs;
        self_join(1ull << 30, inputs);
        const auto index = retained(inputs.left.index);
        Owned first{create(inputs,
                           make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0,
                                        kLeft),
                           Ask::Quadtree, kQuadtree)};
        overlay = retained(inputs.left.index) - index;
        const auto info = memory(inputs.left.context);
        live = info.owned_device_bytes;
        peak = info.owned_device_peak_bytes;
    }
    expect(overlay != 0, "the first quadtree cursor retained no overlay");
    PairBag expected;
    for (uint64_t i = 0; i < kLeft; ++i) expected.emplace(i, i);
    Inputs inputs;
    self_join(std::max(peak, live + overlay), inputs);
    const auto request =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, kLeft);
    {
        Owned first{create(inputs, request, Ask::Quadtree, kQuadtree)};
        Owned second{create(inputs, request, Ask::Quadtree, kQuadtree)};
        for (auto* cursor : {first.cursor, second.cursor}) {
            expect(drain(cursor, 4, false) == expected,
                   "a quadtree cursor in the budget does not pair each Point with itself");
            expect(reports(telemetry_of(cursor), kQuadtree),
                   "a quadtree cursor in the budget did not run the quadtree");
        }
    }
    cugeo_geometry_cuda_index_release(inputs.left.index);
    cugeo_geometry_cuda_geometry_release(inputs.left.geometry);
    inputs.left.index = inputs.right.index = nullptr;
    inputs.left.geometry = nullptr;
    expect(memory(inputs.left.context).owned_device_bytes == empty,
           "the budgeted context did not return to empty");
}

// The packed-STR page sizes to the room the context measures, at most
// output_rows pairs. The limit is the peak of a packed-STR run whose
// output_rows is a quarter of 2^20, below the peak of a run whose page is
// 2^20, so it admits a page of output_rows / 4 but not one of output_rows:
// under it, a cursor with output_rows at 2^20 runs packed STR at a smaller
// page and returns the BVH's pairs.
void smaller_page() {
    constexpr uint64_t kRows = 20'000, kPageRows = uint64_t{1} << 20;
    const auto operand = squares(kRows, 73);
    const auto drained = [&](uint64_t limit, uint64_t page_rows, Ask strategy, Ran ran,
                             PairBag* bag) {
        Inputs inputs;
        prepare(inputs, context_of(limit, page_rows), operand.regions, operand.keys,
                operand.valid, nullptr);
        auto outcome = run(inputs,
                           make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0,
                                        kRows),
                           4096, strategy, ran);
        if (bag) *bag = std::move(outcome.bag);
        return memory(inputs.left.context).owned_device_peak_bytes;
    };
    PairBag expected, quarter_bag, budgeted;
    drained(1ull << 30, kPageRows, Ask::Bvh, kBvh, &expected);
    expect(expected.size() == kRows, "each square meets only itself");
    const auto quarter = drained(1ull << 30, kPageRows / 4, Ask::PackedStr, kStr, &quarter_bag);
    const auto whole = drained(1ull << 30, kPageRows, Ask::PackedStr, kStr, nullptr);
    expect(whole > quarter, "the peak of a quarter page admits a page of output_rows");
    drained(quarter, kPageRows, Ask::PackedStr, kStr, &budgeted);
    expect(quarter_bag == expected && budgeted == expected,
           "packed STR at a smaller page differs from the BVH");
}

// A caller device allocator that refuses the next `refusals` allocations of
// at least `min_bytes`, recording their sizes, and serves the rest. With
// `pending`, each refusal first leaves cudaErrorMemoryAllocation as the CUDA
// runtime's last error, counted in `pended`.
struct Refusing {
    uint64_t refusals = 0, min_bytes = 0;
    std::vector<uint64_t> refused;
    bool pending = false;
    uint64_t pended = 0;
    static cugeo_geometry_cuda_status allocate(void* self, uint64_t bytes, uint64_t, CUstream_st* stream,
                                 void** out) {
        auto& r = *static_cast<Refusing*>(self);
        *out = nullptr;
        if (r.refusals && bytes >= r.min_bytes) {
            --r.refusals;
            r.refused.push_back(bytes);
            if (void* never = nullptr; r.pending)
                r.pended += cudaMalloc(&never, size_t{1} << 62) == cudaErrorMemoryAllocation;
            return CUGEO_GEOMETRY_CUDA_CAPACITY;
        }
        return cuMemAllocAsync(reinterpret_cast<CUdeviceptr*>(out), bytes, stream) == CUDA_SUCCESS
                   ? CUGEO_GEOMETRY_CUDA_SUCCESS
                   : CUGEO_GEOMETRY_CUDA_CAPACITY;
    }
    static void deallocate(void*, void* pointer, uint64_t, uint64_t, CUstream_st* stream) {
        cuMemFreeAsync(reinterpret_cast<CUdeviceptr>(pointer), stream);
    }
};

// The packed-STR workspace of 300,000 right and kSquares left rows tries
// pages of 2^20, 2^19 and the floor, the right row count; each attempt
// exceeds 12 MiB, unlike every other allocation of a create whose overlay an
// earlier cursor built. Refusing one or two attempts leaves packed STR
// running at a smaller page; refusing all three declines CAPACITY. Every run
// returns the BVH's pairs, also when each refusal leaves an out-of-memory
// error pending (`pending_errors`).
void retried_workspace(bool pending_errors) {
    constexpr uint64_t kRight = 300'000, kLeft = kSquares;
    const auto right = squares(kRight, 74);
    const auto left = squares(kLeft, 75);
    Refusing refusing;
    auto allocator = descriptor<cugeo_geometry_cuda_device_allocator>();
    allocator.user_data = &refusing;
    allocator.allocate = Refusing::allocate;
    allocator.deallocate = Refusing::deallocate;
    const auto drained = [&](Ask strategy, Ran ran, uint64_t refusals, bool pending = false) {
        Inputs inputs;
        prepare(inputs, context_of(2ull << 30, uint64_t{1} << 20, &allocator), left.regions,
                left.keys, left.valid, &right);
        const auto request = [&](uint64_t rows) {
            return make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, rows);
        };
        if (strategy == Ask::PackedStr) run(inputs, request(1), 64, Ask::PackedStr, kStr);
        refusing = {refusals, 12ull << 20, {}, pending};
        auto bag = run(inputs, request(kLeft), 4096, strategy, ran).bag;
        expect(refusing.pended == (pending ? refusals : 0),
               "an impossible cudaMalloc did not run out of memory");
        expect(refusing.refused.size() == refusals && !refusing.refusals,
               "the workspace did not ask for each refused page");
        for (size_t k = 1; k < refusing.refused.size(); ++k)
            expect(refusing.refused[k] < refusing.refused[k - 1],
                   "a refused workspace was retried at no smaller page");
        refusing = {};
        return bag;
    };
    const auto expected = drained(Ask::Bvh, kBvh, 0);
    expect(expected.size() == kLeft, "each left square meets only its right twin");
    constexpr Ran kDeclined{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
                            CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY};
    expect(drained(Ask::PackedStr, kStr, 1) == expected &&
               drained(Ask::PackedStr, kStr, 2) == expected &&
               drained(Ask::PackedStr, kDeclined, 3) == expected,
           "a retried or declined workspace differs from the BVH");
    if (pending_errors)
        expect(drained(Ask::PackedStr, kStr, 1, true) == expected &&
                   drained(Ask::PackedStr, kDeclined, 3, true) == expected,
               "a workspace refused with out-of-memory pending differs from the BVH");
}

// Over a 64-row right index, whose overlay is small, the limit is the BVH
// run's peak: the one-row packed-STR cursor fits, but not the workspace of
// kSquares left rows, whose query boxes alone exceed what the BVH leaves.
// Packed STR declines with CAPACITY and the BVH returns its pairs. An overlay
// built by the declined call is released with it; one an earlier cursor
// built stays with the index.
void declined_workspace() {
    const auto left = squares(kSquares, 73);
    const auto right = squares(64, 72);
    const auto prepared = [&](uint64_t limit, Inputs& inputs) {
        prepare(inputs, context_of(limit, 64), left.regions, left.keys, left.valid, &right);
    };
    const auto request = [](Inputs& inputs, uint64_t rows) {
        return make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, rows);
    };
    PairBag expected;
    uint64_t limit = 0;
    {
        Inputs inputs;
        prepared(1ull << 30, inputs);
        expected = run(inputs, request(inputs, kSquares), 64, Ask::Bvh, kBvh).bag;
        limit = memory(inputs.left.context).owned_device_peak_bytes;
    }
    expect(expected.size() == 64, "each right square meets only its left twin");
    constexpr Ran kDeclined{CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
                            CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY};
    for (const bool earlier : {false, true}) {
        Inputs inputs;
        prepared(limit, inputs);
        if (earlier) run(inputs, request(inputs, 1), 64, Ask::PackedStr, kStr);
        const auto baseline = memory(inputs.left.context).owned_device_bytes;
        const auto index = retained(inputs.right.index);
        expect(run(inputs, request(inputs, kSquares), 64, Ask::PackedStr, kDeclined).bag ==
                   expected,
               "the CAPACITY fallback differs from the BVH");
        expect(retained(inputs.right.index) == index &&
                   memory(inputs.left.context).owned_device_bytes == baseline,
               earlier ? "a declined cursor released an overlay an earlier cursor built"
                       : "a declined workspace kept the overlay its call built");
    }
}

// A cancel during next while packed STR pages candidates. The left domain is
// one square over kSquares unit squares, every key equal: STRICT_ASCENDING
// rejects each candidate, so next runs one batch of `pages` STR pages of 64
// pairs and emits nothing. Each page passes one checkpoint, which advances
// the cursor's progress counter; the candidate pass reads the device once,
// for its plan, so an uncancelled next makes at most three reads (the batch
// plan, the candidate plan and the refinement) over its `pages` pages. A
// cancel requested inside the paging takes effect at the next page boundary:
// next passes at most one more checkpoint, reads no more than an uncancelled
// next, returns CANCELLED, and the context returns to the bytes it owned
// with only the overlay retained.
void cancellation() {
    constexpr uint64_t kPage = 64;
    std::vector<Row> regions{polygon(rectangle(-1, -1, 3000, 600))};
    for (uint64_t i = 0; i < kSquares; ++i) {
        const double x = double(i % 1000) * 3, y = double(i / 1000) * 3;
        regions.push_back(polygon(rectangle(x, y, x + 1, y + 1)));
    }
    const uint64_t rows = kSquares + 1, pages = (rows + kPage - 1) / kPage;
    const HostRegions operand(std::move(regions), 4326, 71);
    Inputs inputs;
    prepare(inputs, context_of(1ull << 30, kPage), operand, std::vector<int64_t>(rows, 0),
            std::vector<uint8_t>(rows, 1), nullptr);
    const auto request = make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS,
                                      CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, 0, 1);
    const auto ran = run(inputs, request, kPage, Ask::PackedStr, kStr);
    expect(ran.bag.empty() && ran.telemetry.bbox_candidate_pairs == rows,
           "the square does not page one candidate per row without a pair");
    const auto baseline = memory(inputs.left.context).owned_device_bytes;
    const auto progress = [](cugeo_geometry_cuda_region_pair_cursor* cursor) {
        auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor, &info, &diagnostic), diagnostic,
             "cursor info");
        return info.submitted_launches;
    };
    const auto next = [](cugeo_geometry_cuda_region_pair_cursor* cursor, cugeo_geometry_cuda_result** result,
                         cugeo_geometry_cuda_stats* stats) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        return cugeo_geometry_cuda_region_pair_cursor_next(cursor, kPage, result, stats, &diagnostic);
    };
    uint64_t whole_passed = 0, whole_reads = 0;
    {
        Owned cursor{create(inputs, request, Ask::PackedStr, kStr)};
        const auto start = progress(cursor.cursor);
        cugeo_geometry_cuda_result* result = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        expect(next(cursor.cursor, &result, &stats) == CUGEO_GEOMETRY_CUDA_SUCCESS && result,
               "an uncancelled next failed");
        cugeo_geometry_cuda_result_release(result);
        whole_passed = progress(cursor.cursor) - start;
        whole_reads = stats.scalar_reads;
        expect(whole_passed >= pages && whole_reads <= 3,
               "packed STR paged without a checkpoint per page and one read per pass");
    }
    Owned cursor{create(inputs, request, Ask::PackedStr, kStr)};
    const auto start = progress(cursor.cursor);
    std::atomic<bool> returned{false};
    std::atomic<uint64_t> cancelled_at{0};
    std::thread canceller([&] {
        while (!returned && progress(cursor.cursor) < start + 30) std::this_thread::yield();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_region_pair_cursor_cancel(cursor.cursor, &diagnostic);
        cancelled_at = progress(cursor.cursor);
    });
    cugeo_geometry_cuda_result* result = nullptr;
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    const auto status = next(cursor.cursor, &result, &stats);
    returned = true;
    canceller.join();
    auto info = descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor.cursor, &info, &diagnostic), diagnostic,
         "cursor info");
    expect(status == CUGEO_GEOMETRY_CUDA_CANCELLED && !result && info.state == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED,
           "a cancel during packed-STR pages did not cancel next");
    const auto passed = info.submitted_launches - start;
    expect(cancelled_at - start < pages && info.submitted_launches - cancelled_at <= 1 &&
               passed < whole_passed && stats.scalar_reads <= whole_reads,
           "a cancel inside packed-STR paging passed a page boundary");
    cugeo_geometry_cuda_result_release(result);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor.cursor);
    cursor.cursor = nullptr;
    expect(memory(inputs.left.context).owned_device_bytes == baseline,
           "a cancelled cursor left bytes in the context");
}

// quadtree evidence over a right index that is not all Points runs the BVH
// with decline NONE (the quadtree indexes Points only), with the model's
// pairs; evidence naming no strategy of this build fails
// creation as a capability gap.
void evidence_values() {
    std::mt19937_64 rng(9);
    const auto side = random_side(rng, 150, 71);
    Inputs inputs;
    prepare(inputs, side, nullptr);
    const auto request =
        make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING, 0, 150);
    expect(run(inputs, request, 64, Ask::Quadtree, kBvh).bag == model(side, side, request).pairs,
           "quadtree evidence over rectangles differs from the rectangle model");
    expect(!setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", "unpruned", 1), "candidate evidence knob");
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    const auto status = cugeo_geometry_cuda_region_pair_cursor_create(
        inputs.left.context, inputs.left.index, inputs.right.index, &request, &cursor, nullptr,
        &diagnostic);
    ask(Ask::Bvh);
    if (cursor) cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !cursor,
           "evidence naming no strategy was not refused as unsupported");
}

}  // namespace

// A left domain of more rows than one batch-cursor plan covers
// (candidate_batch_plan_limit), which a plan of more refuses: rectangles
// mostly far from a right side of Points, with NULL rows, so the count pass
// at create and the one refinement batch each plan the overlay in two ranges.
// Every strategy emits the model's pairs and candidate counts in left-row
// order. Packed STR and the quadtree emit the sequence of their two
// single-plan slices in turn, and each pass reads one control scalar more
// than the first slice's: one read for the extra range.
void rows_past_one_plan() {
    constexpr uint64_t kLimit = cugeo_geometry_cuda::index::candidate_batch_plan_limit;
    const uint64_t rows = kLimit + 7;
    std::vector<std::optional<Box>> boxes;
    for (uint64_t l = 0; l < rows; ++l) {
        const bool near = l % 1031 == 0 || (l + 3 >= kLimit && l <= kLimit + 2) || l + 3 >= rows;
        const double x = double(l % 37), y = double(l / 37 % 37);
        boxes.push_back(l % 8191 == 5 ? std::nullopt
                        : near        ? std::optional<Box>(Box{x, y, x + 5 + l % 3, y + 5})
                                      : std::optional<Box>(Box{x + 100, y, x + 101, y + 1}));
    }
    const Side left(std::move(boxes), std::vector<int64_t>(rows, 0), std::vector<uint8_t>(rows, 1),
                    91);
    std::vector<std::optional<Box>> points;
    for (int i = 0; i < 64; ++i)
        points.push_back(Box{double(i % 8) * 5, double(i / 8) * 5, double(i % 8) * 5,
                             double(i / 8) * 5});
    const Side right(std::move(points), std::vector<int64_t>(64, 0), std::vector<uint8_t>(64, 1),
                     92);
    Inputs inputs;
    const Operand operand{right.regions, right.keys, right.valid};
    prepare(inputs, context_of(1ull << 31, 4096), left.regions, left.keys, left.valid, &operand);
    const auto request = make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE, 0, rows);
    const auto expected = model(left, right, request);
    // A batch takes up to output_rows candidates, so one batch spans the
    // domain.
    expect(expected.pairs.size() > 1000 && expected.candidates < 4096,
           "the domain's candidates fit one batch");
    struct Drained {
        Outcome outcome;
        PairSequence sequence;
        uint64_t create_reads = 0, next_reads = 0;
    };
    const auto drained = [&](const cugeo_geometry_cuda_region_pair_request& r, Ask strategy, Ran ran) {
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        Owned owned{create(inputs, r, strategy, ran, &stats)};
        Drained out;
        out.create_reads = stats.scalar_reads;
        out.outcome = {drain(owned.cursor, 4096, false, &out.sequence, &out.next_reads),
                       telemetry_of(owned.cursor)};
        return out;
    };
    std::optional<Outcome> first;
    for (const auto& [strategy, ran] : {std::pair{Ask::Bvh, kBvh}, std::pair{Ask::PackedStr, kStr},
                                        std::pair{Ask::Quadtree, kQuadtree}}) {
        // The first cursor of an overlay builds it, and the index keeps it,
        // so the cursors measured below read only for their own passes.
        if (strategy != Ask::Bvh) Owned{create(inputs, request, strategy, ran)};
        auto whole = drained(request, strategy, ran);
        const auto& outcome = whole.outcome;
        expect(outcome.bag == expected.pairs &&
                   outcome.telemetry.bbox_candidate_pairs == expected.candidates &&
                   outcome.telemetry.skipped_inactive_left_rows == expected.skipped,
               "a domain past one plan differs from the rectangle model");
        expect(std::is_sorted(whole.sequence.begin(), whole.sequence.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; }),
               "pairs past one plan are not in left-row order");
        if (first)
            expect(outcome.bag == first->bag && same_candidates(outcome.telemetry, first->telemetry),
                   "strategies differ in pairs or candidates past one plan");
        else
            first = outcome;
        if (strategy == Ask::Bvh) continue;
        PairSequence sliced;
        uint64_t create_reads = 0, next_reads = 0;
        for (const auto& [offset, count] : {std::pair{uint64_t{0}, kLimit}, std::pair{kLimit, uint64_t{7}}}) {
            auto part = drained(make_request(inputs, CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE,
                                             offset, count),
                                strategy, ran);
            sliced.insert(sliced.end(), part.sequence.begin(), part.sequence.end());
            if (offset == 0) create_reads = part.create_reads, next_reads = part.next_reads;
        }
        expect(whole.sequence == sliced,
               "a domain past one plan differs from its slices in pairs or order");
        expect(whole.create_reads == create_reads + 1 && whole.next_reads == next_reads + 1,
               "a domain past one plan read " + std::to_string(whole.create_reads) + " and " +
                   std::to_string(whole.next_reads) + " control scalars at create and next, its first slice " +
                   std::to_string(create_reads) + " and " + std::to_string(next_reads) +
                   ": not one more per pass for the extra range");
    }
}

int main(int argc, char** argv) {
    const bool sanitizer = argc > 1 && std::string(argv[1]) == "--sanitizer";
    const bool small = sanitizer && argc > 2 && std::string(argv[2]) == "--small";
    try {
        random_self_joins();
        two_input_operations(small);
        point_joins(small);
        dwithin_reach_edges();
        clamped_coordinates();
        clamped_right_candidates();
        overlay_lifetime();
        if (!small) {
            quadtree_overlay_lifetime();
            quadtree_overlay_budget();
        }
        shared_overlay_page();
        if (!small) {
            capacity_decline(false);
            capacity_decline(true);
        }
        smaller_page();
        if (!small) {
            retried_workspace(!sanitizer);
            declined_workspace();
        }
        rows_past_one_plan();
        if (!small) cancellation();
        evidence_values();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "region-pair cursor strategies passed\n";
    return 0;
}
