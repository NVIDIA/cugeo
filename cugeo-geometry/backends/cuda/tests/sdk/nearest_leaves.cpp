// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Filter-then-refine of the fixed-k nearest cursor (contracts/
// point-region-nearest.md, "Filter then refine") against its general BVH
// search, each forced through CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY: the (query row,
// target row, distance bits) pages are identical, and each cursor reports
// the strategy that ran. The BVH search is the oracle; sdk_nearest_search
// grades it against unpruned accumulators and stored PostGIS answers.
// Also: the selection rule (k <= 128 over Point targets) and the spill-pool
// decline to the BVH search. --small runs a reduced set for the sanitizers.

#include "indexed_distance_fixture.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace rp = region_pair_fixture;
namespace dt = distance_test;
namespace id = indexed_distance;
using rp::expect;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct Pair {
    uint64_t query, target, bits;
    bool operator==(const Pair& other) const {
        return query == other.query && target == other.target && bits == other.bits;
    }
};

// A Point column: NULL rows have state CUGEO_GEOMETRY_CUDA_NULL, EMPTY rows CUGEO_GEOMETRY_CUDA_EMPTY.
struct Points {
    std::vector<double> x, y;
    std::vector<uint8_t> states;
    void add(double px, double py, uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY) {
        x.push_back(state == CUGEO_GEOMETRY_CUDA_EMPTY ? kNaN : px);
        y.push_back(state == CUGEO_GEOMETRY_CUDA_EMPTY ? kNaN : py);
        states.push_back(state);
    }
    std::size_t size() const { return states.size(); }
};

id::Side upload(dt::Fixture& f, const Points& p, uint64_t version, bool indexed) {
    std::vector<double> xy;
    std::vector<uint8_t> dimensions(p.size(), CUGEO_GEOMETRY_CUDA_XY);
    for (std::size_t i = 0; i < p.size(); ++i) xy.insert(xy.end(), {p.x[i], p.y[i], 0., 0.});
    auto desc = rp::descriptor<cugeo_geometry_cuda_geometry_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    desc.rows = desc.vertices = p.size();
    desc.coordinate_stride_bytes = 32;
    desc.coordinates = xy.data();
    desc.coordinates_bytes = xy.size() * sizeof(double);
    desc.states = p.states.data();
    desc.dimensions = dimensions.data();
    desc.states_bytes = desc.dimensions_bytes = p.size();
    desc.identity = {version, 31, version, 31, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 32611};
    id::Side side;
    side.geometry = f.upload(desc);
    side.rows = p.size();
    for (const auto state : p.states) side.nonempty.push_back(state == CUGEO_GEOMETRY_CUDA_NONEMPTY);
    if (indexed) id::prepare(f, side);
    return side;
}

struct Run {
    std::vector<Pair> pairs;
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry{};
};

// The cursor's pages under `strategy` (null: the rule's choice), over every
// query row or the `selected` ones, `capacity` pairs per page.
Run run(dt::Fixture& f, const id::Side& queries, const id::Side& targets, uint64_t k,
        const char* strategy, uint64_t capacity, const std::vector<uint64_t>* selected = nullptr) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto query_info = rp::descriptor<cugeo_geometry_cuda_geometry_info>();
    rp::call(cugeo_geometry_cuda_geometry_get_info(f.context, queries.geometry.value, &query_info, &diagnostic),
             diagnostic, "query info");
    auto index_info = rp::descriptor<cugeo_geometry_cuda_index_info>();
    rp::call(cugeo_geometry_cuda_index_get_info(targets.index, &index_info, &diagnostic), diagnostic,
             "index info");
    auto request = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    request.query_count = selected ? selected->size() : queries.rows;
    request.k = k;
    request.expected_query_identity = query_info.identity;
    request.expected_region_identity = index_info.region_identity;
    if (strategy)
        setenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY", strategy, 1);
    else
        unsetenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY");
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    cugeo_geometry_cuda_status created;
    if (selected) {
        auto rows = dt::device_copy(*selected);
        auto selection = rp::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        selection.rows = static_cast<const uint64_t*>(rows.pointer);
        selection.rows_bytes = selected->size() * 8;
        selection.count = selected->size();
        selection.cuda_context = f.native;
        selection.device_ordinal = f.ordinal;
        selection.producer_stream = reinterpret_cast<CUstream>(f.stream);
        created = cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
            f.context, queries.geometry.value, targets.index, &request, &selection, &cursor,
            nullptr, &diagnostic);
    } else {
        created = cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, queries.geometry.value,
                                                           targets.index, &request, &cursor,
                                                           nullptr, &diagnostic);
    }
    unsetenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY");
    rp::call(created, diagnostic, "nearest create");
    Run out;
    for (uint64_t calls = 0;; ++calls) {
        expect(calls < 1000000, "nearest cursor made no progress");
        auto info = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info, &diagnostic),
                 diagnostic, "nearest info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, &page, nullptr,
                                                        &diagnostic),
                 diagnostic, "nearest next");
        auto page_info = rp::descriptor<cugeo_geometry_cuda_result_info>();
        rp::call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic, "page info");
        std::vector<uint64_t> query_rows(page_info.length), target_rows(page_info.length);
        std::vector<double> distances(page_info.length);
        const auto status = cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
            page, query_rows.data(), target_rows.data(), distances.data(), page_info.length,
            &diagnostic);
        cugeo_geometry_cuda_result_release(page);
        rp::call(status, diagnostic, "copy nearest pairs");
        for (uint64_t i = 0; i < page_info.length; ++i) {
            uint64_t bits;
            std::memcpy(&bits, &distances[i], sizeof(bits));
            out.pairs.push_back({query_rows[i], target_rows[i], bits});
        }
    }
    out.telemetry = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &out.telemetry, &diagnostic),
             diagnostic, "nearest telemetry");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    return out;
}

void same(const Run& got, const Run& want, const std::string& what) {
    if (got.pairs == want.pairs) return;
    std::size_t at = 0;
    while (at < got.pairs.size() && at < want.pairs.size() && got.pairs[at] == want.pairs[at])
        ++at;
    std::string detail = what + ": " + std::to_string(got.pairs.size()) + " pairs, BVH " +
                         std::to_string(want.pairs.size()) + ", first difference at " +
                         std::to_string(at);
    const auto describe = [](const Pair& p) {
        double d;
        std::memcpy(&d, &p.bits, sizeof(d));
        char text[96];
        std::snprintf(text, sizeof(text), " (%llu, %llu, %.17g)",
                      static_cast<unsigned long long>(p.query),
                      static_cast<unsigned long long>(p.target), d);
        return std::string(text);
    };
    if (at < got.pairs.size()) detail += " got" + describe(got.pairs[at]);
    if (at < want.pairs.size()) detail += " want" + describe(want.pairs[at]);
    rp::fail(detail);
}

// Contract ("Filter then refine", Telemetry): the strategy and decline that
// ran, and work counters that each bound the next.
void reports(const Run& run, cugeo_geometry_cuda_candidate_strategy strategy, cugeo_geometry_cuda_candidate_decline decline,
             const std::string& what) {
    const auto& t = run.telemetry;
    expect(t.candidate_strategy == strategy && t.candidate_decline == decline,
           what + ": telemetry reports strategy " + std::to_string(t.candidate_strategy) +
               " decline " + std::to_string(t.candidate_decline));
    expect(t.tree_node_visits >= t.bbox_candidate_pairs &&
               t.bbox_candidate_pairs >= t.refinement_pairs &&
               t.refinement_pairs >= t.finite_distance_pairs &&
               t.finite_distance_pairs >= t.emitted_pairs,
           what + ": work counters do not bound each other");
}

// Filter-then-refine and the BVH search over `queries` and `targets` at
// each k: identical pages, at two page capacities and over a selected query
// domain, and each strategy reported.
void differential(dt::Fixture& f, const id::Side& queries, const id::Side& targets,
                  const std::vector<uint64_t>& ks, const std::string& what) {
    std::vector<uint64_t> selected;
    for (uint64_t row = 1; row < queries.rows; row += 2) selected.push_back(row);
    for (const auto k : ks) {
        const auto name = what + " k " + std::to_string(k);
        const auto bvh = run(f, queries, targets, k, "binary_bvh", UINT64_C(1) << 24);
        reports(bvh, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE,
                name + " forced BVH");
        const auto leaves = run(f, queries, targets, k, "morton_leaves", UINT64_C(1) << 24);
        reports(leaves, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE,
                name + " forced leaves");
        same(leaves, bvh, name);
        same(run(f, queries, targets, k, nullptr, 7), bvh, name + " rule, pages of 7");
        same(run(f, queries, targets, k, "morton_leaves", 1 << 20, &selected),
             run(f, queries, targets, k, "binary_bvh", 1 << 20, &selected),
             name + " selected rows");
    }
}

double uniform(std::mt19937_64& rng, double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}

Points uniform_points(std::mt19937_64& rng, std::size_t n, double side) {
    Points p;
    for (std::size_t i = 0; i < n; ++i) p.add(uniform(rng, 0, side), uniform(rng, 0, side));
    return p;
}

// Zipf-weighted Gaussian clusters, 1% exact duplicates of earlier Points.
Points clustered_points(std::mt19937_64& rng, std::size_t n) {
    std::vector<double> cx, cy, sigma, weight;
    for (int c = 0; c < 24; ++c) {
        cx.push_back(uniform(rng, 0, 1000));
        cy.push_back(uniform(rng, 0, 1000));
        sigma.push_back(uniform(rng, 0.5, 20));
        weight.push_back(1.0 / (c + 1));
    }
    std::discrete_distribution<int> pick(weight.begin(), weight.end());
    std::normal_distribution<double> normal(0, 1);
    Points p;
    for (std::size_t i = 0; i < n; ++i) {
        if (i > 0 && i % 100 == 0) {
            const auto from = std::uniform_int_distribution<std::size_t>(0, i - 1)(rng);
            p.add(p.x[from], p.y[from]);
            continue;
        }
        const auto c = pick(rng);
        p.add(cx[c] + sigma[c] * normal(rng), cy[c] + sigma[c] * normal(rng));
    }
    return p;
}

// Near ties below binary32 resolution at UTM magnitudes. Two anchors put the
// overlay's box origin at (5e5, 5e6), where the queries' coordinates relative
// to it, about 2.1e5 and -8.8e5, are binary32 values (multiples of 1/64 and
// 1/16): only boxes rounded outward bound their targets, which lie within a
// few binary32 steps of the queries, jittered by nanometres, with exact
// duplicates and mirrored ties.
struct NearTies {
    Points queries, targets;
};

NearTies near_ties(std::mt19937_64& rng, int count) {
    NearTies out;
    out.targets.add(0, 0);
    out.targets.add(1.0e6, 1.0e7);
    for (int i = 0; i < count; ++i) {
        const double qx = 712345.0 + (i % 40) * 0.109375, qy = 4123457.0 + (i / 40) * 0.1875;
        out.queries.add(qx, qy);
        for (int t = 0; t < 8; ++t) {
            const double x = qx + uniform(rng, -0.08, 0.08) + uniform(rng, -1e-9, 1e-9);
            const double y = qy + uniform(rng, -0.08, 0.08);
            out.targets.add(x, y);
            if (t == 0) out.targets.add(x, y);
        }
        const double d = uniform(rng, 0.004, 0.03);
        out.targets.add(qx + d, qy);
        out.targets.add(qx - d, qy);
        out.targets.add(qx, std::nextafter(qy + d, kInf));
    }
    return out;
}

// Queries off the binary32 grid. Runs of 4 identical Points at (0, 0) and
// (2^22, 2^22) put the box origin at (2^21, 2^21); each group's Points lie
// near 2^20 from it, where a binary32 step u is 1/8, as runs of 4 (one leaf
// each): P1 one step to the query's left, P2 one step right and up. The
// query sits 0.45u right of the grid point, nearer P2 (1.141u) than P1
// (1.45u); only its outward interval admits P2 ("Coarse step").
NearTies off_grid_queries() {
    NearTies out;
    const double u = 0.125;
    for (int r = 0; r < 4; ++r) out.targets.add(0, 0);
    for (int i = 0; i < 8; ++i) {
        const double gx = 3145728.0 + 4 * i, gy = 3145728.0;
        for (int r = 0; r < 4; ++r) out.targets.add(gx - u, gy);
        for (int r = 0; r < 4; ++r) out.targets.add(gx + u, gy + u);
        out.queries.add(gx + 0.45 * u, gy);
    }
    for (int r = 0; r < 4; ++r) out.targets.add(4194304.0, 4194304.0);
    return out;
}

// Coordinates near 1e-25: every squared bound underflows binary32, so only a
// far bound rounded up stays positive and bounds the k nearest.
NearTies underflow(std::mt19937_64& rng) {
    NearTies out;
    for (int i = 0; i < 2000; ++i) out.targets.add(uniform(rng, 0, 1e-24), uniform(rng, 0, 1e-24));
    for (int i = 0; i < 20; ++i) out.queries.add(uniform(rng, 0, 1e-24), uniform(rng, 0, 1e-24));
    return out;
}

// 32 Points within 1e-4 of the origin, the first 8 leaves in Morton order,
// and 500 Points 5 to 10 away: at k = 33 the window threshold must reach
// beyond the 32 near Points.
NearTies one_short(std::mt19937_64& rng) {
    NearTies out;
    for (int i = 0; i < 32; ++i) out.targets.add(uniform(rng, 0, 1e-4), uniform(rng, 0, 1e-4));
    for (int i = 0; i < 500; ++i) out.targets.add(uniform(rng, 4, 7), uniform(rng, 4, 7));
    for (const auto& [x, y] : std::vector<std::pair<double, double>>{
             {5e-5, 5e-5}, {1e-5, 9e-5}, {9e-5, 2e-5}})
        out.queries.add(x, y);
    return out;
}

void run_cases(bool small) {
    dt::Fixture f(UINT64_C(1) << 20, 128);
    std::mt19937_64 rng(3845);
    const std::vector<uint64_t> all_k{1, 10, 32, 33, 128};
    const std::vector<uint64_t> few_k = small ? std::vector<uint64_t>{10, 33, 128} : all_k;
    uint64_t version = 7100;

    // Uniform.
    {
        const auto targets = upload(f, uniform_points(rng, small ? 300 : 4000, 1000), ++version, true);
        const auto queries = upload(f, uniform_points(rng, small ? 40 : 700, 1000), ++version, false);
        differential(f, queries, targets, few_k, "uniform");
    }
    if (!small) {
        // Clustered, queries from the same clusters and uniform over the box.
        auto query_points = clustered_points(rng, 400);
        const auto spread = uniform_points(rng, 300, 1000);
        for (std::size_t i = 0; i < spread.size(); ++i) query_points.add(spread.x[i], spread.y[i]);
        const auto targets = upload(f, clustered_points(rng, 6000), ++version, true);
        const auto queries = upload(f, query_points, ++version, false);
        differential(f, queries, targets, all_k, "clustered");
    }
    if (!small) {
        // Duplicate stacks of thousands: three stacks of 2500 identical
        // Points, scattered Points, queries on, beside and between stacks.
        Points t;
        for (int s = 0; s < 3; ++s)
            for (int i = 0; i < 2500; ++i) t.add(s == 2 ? 300 : 100 + 0.5 * s, s == 2 ? 300 : 100);
        const auto scattered = uniform_points(rng, 1500, 1000);
        for (std::size_t i = 0; i < scattered.size(); ++i) t.add(scattered.x[i], scattered.y[i]);
        Points q;
        for (const auto& [x, y] : std::vector<std::pair<double, double>>{
                 {100, 100}, {100.5, 100}, {100.25, 100}, {300, 300}, {300, 300.001},
                 {200, 200}, {99, 100}, {0, 0}})
            q.add(x, y);
        const auto spread = uniform_points(rng, 200, 1000);
        for (std::size_t i = 0; i < spread.size(); ++i) q.add(spread.x[i], spread.y[i]);
        const auto targets = upload(f, t, ++version, true);
        const auto queries = upload(f, q, ++version, false);
        differential(f, queries, targets, all_k, "duplicate stacks");
    }
    if (!small) {
        // Queries far from every target, at growing magnitudes.
        const auto targets = upload(f, uniform_points(rng, 3000, 1), ++version, true);
        Points q;
        for (const double far : {10.0, 1e3, 1e6, 1e9, 1e12, 1e15, 1e100})
            for (const double angle : {0.0, 0.7, 2.1, 3.3, 4.4, 5.9})
                q.add(far * std::cos(angle), far * std::sin(angle));
        const auto queries = upload(f, q, ++version, false);
        differential(f, queries, targets, all_k, "far queries");
    }
    {
        const auto ties = near_ties(rng, small ? 40 : 600);
        const auto targets = upload(f, ties.targets, ++version, true);
        const auto queries = upload(f, ties.queries, ++version, false);
        differential(f, queries, targets, few_k, "UTM near ties");
    }
    for (const auto& [name, points, ks] :
         std::vector<std::tuple<const char*, NearTies, std::vector<uint64_t>>>{
             {"off-grid queries", off_grid_queries(), {1, 10}},
             {"underflowing bounds", underflow(rng), {1, 10}},
             {"window one short of k", one_short(rng), {32, 33}}}) {
        const auto targets = upload(f, points.targets, ++version, true);
        const auto queries = upload(f, points.queries, ++version, false);
        differential(f, queries, targets, ks, name);
    }
    {
        // NULL and EMPTY rows on both sides, nonfinite query coordinates,
        // pairs at and beyond the binary32 maximum, coordinates beyond it.
        const double big = 2e38, beyond = 1e300;
        Points t;
        t.add(0, 0, CUGEO_GEOMETRY_CUDA_NULL);
        t.add(0, 0, CUGEO_GEOMETRY_CUDA_EMPTY);
        for (int i = 0; i < 200; ++i) t.add(uniform(rng, 0, 50), uniform(rng, 0, 50));
        t.add(big, 0);
        t.add(-big, 0);
        t.add(double(FLT_MAX), 0);
        t.add(std::nextafter(double(FLT_MAX), 0), 0);
        t.add(beyond, beyond);
        t.add(-beyond, beyond);
        t.add(0, 0, CUGEO_GEOMETRY_CUDA_NULL);
        t.add(1, 1, CUGEO_GEOMETRY_CUDA_EMPTY);
        Points q;
        q.add(0, 0, CUGEO_GEOMETRY_CUDA_NULL);
        q.add(0, 0, CUGEO_GEOMETRY_CUDA_EMPTY);
        q.add(kNaN, 1);
        q.add(1, kInf);
        q.add(-kInf, -kInf);
        q.add(-big, 0);
        q.add(big, 0);
        q.add(0, 0);
        q.add(25, 25);
        q.add(beyond, beyond);
        q.add(-beyond, -beyond);
        q.add(double(FLT_MAX), double(FLT_MAX));
        for (int i = 0; i < 40; ++i)
            q.add(uniform(rng, -10, 60), uniform(rng, -10, 60), i % 7 == 3 ? CUGEO_GEOMETRY_CUDA_NULL : CUGEO_GEOMETRY_CUDA_NONEMPTY);
        const auto targets = upload(f, t, ++version, true);
        const auto queries = upload(f, q, ++version, false);
        differential(f, queries, targets, few_k, "NULL, EMPTY and nonfinite");
    }
    {
        // Fewer eligible targets than k.
        Points t;
        t.add(0, 0, CUGEO_GEOMETRY_CUDA_NULL);
        for (int i = 0; i < 5; ++i) t.add(i, 2 * i);
        t.add(0, 0, CUGEO_GEOMETRY_CUDA_EMPTY);
        t.add(3e38, 3e38);
        const auto targets = upload(f, t, ++version, true);
        const auto queries = upload(f, uniform_points(rng, 30, 10), ++version, false);
        differential(f, queries, targets, {10, 32, 33, 128}, "fewer eligible than k");
    }
    {
        // A ring of targets around its queries: every leaf lies at the same
        // distance, so each query admits more ranges than it holds in place.
        Points t;
        const int n = 5000;
        for (int i = 0; i < n; ++i)
            t.add(100 * std::cos(6.283185307179586 * i / n), 100 * std::sin(6.283185307179586 * i / n));
        Points q;
        q.add(0, 0);
        q.add(1e-3, -1e-3);
        const auto targets = upload(f, t, ++version, true);
        const auto queries = upload(f, q, ++version, false);
        differential(f, queries, targets, {128}, "ring");
        // Contract: a tile that exhausts its range pool declines to the BVH
        // search with CAPACITY and emits the BVH search's pairs.
        setenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_SPILL_RANGES", "0", 1);
        const auto declined = run(f, queries, targets, 128, nullptr, 1 << 20);
        unsetenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_SPILL_RANGES");
        reports(declined, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY,
                "ring without a spill pool");
        same(declined, run(f, queries, targets, 128, "binary_bvh", 1 << 20),
             "ring without a spill pool");
    }
    if (!small) {
        // Contract: k above 128 and non-Point targets run the BVH search.
        const auto targets = upload(f, uniform_points(rng, 500, 100), ++version, true);
        const auto queries = upload(f, uniform_points(rng, 20, 100), ++version, false);
        reports(run(f, queries, targets, 129, nullptr, 1 << 20),
                CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE, "k 129");
        reports(run(f, queries, targets, 128, nullptr, 1 << 20),
                CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE, "k 128");
        rp::HostRegions regions(id::random_rows(rng, 200), 32611, ++version);
        const auto region_targets = id::upload(f, regions);
        reports(run(f, queries, region_targets, 10, "morton_leaves", 1 << 20),
                CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE,
                "region targets");
        setenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY", "quadtree", 1);
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto request = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
        auto query_info = rp::descriptor<cugeo_geometry_cuda_geometry_info>();
        auto index_info = rp::descriptor<cugeo_geometry_cuda_index_info>();
        rp::call(cugeo_geometry_cuda_geometry_get_info(f.context, queries.geometry.value, &query_info, &diagnostic),
                 diagnostic, "query info");
        rp::call(cugeo_geometry_cuda_index_get_info(targets.index, &index_info, &diagnostic), diagnostic,
                 "index info");
        request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
        request.query_count = queries.rows;
        request.k = 10;
        request.expected_query_identity = query_info.identity;
        request.expected_region_identity = index_info.region_identity;
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_create(
            f.context, queries.geometry.value, targets.index, &request, &cursor, nullptr,
            &diagnostic);
        unsetenv("CUGEO_GEOMETRY_CUDA_TEST_NEAREST_STRATEGY");
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        expect(status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "an unknown forced strategy is CUGEO_GEOMETRY_CUDA_UNSUPPORTED");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool small = argc > 1 && std::strcmp(argv[1], "--small") == 0;
    try {
        run_cases(small);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL %s\n", error.what());
        return 1;
    }
    std::printf("PASS nearest filter-then-refine%s\n", small ? " (small)" : "");
    return 0;
}
