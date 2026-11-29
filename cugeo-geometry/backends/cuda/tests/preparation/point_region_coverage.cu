// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Differential proof for the prepared interior/exterior coverage grids
// (preparation/point_region_coverage.cuh) and their use by the
// warp-cooperative Point-group traversal (fragments/point_region_group.cuh).
//
// Adversarial rows are prepared through cugeo_geometry_cuda_rt_prepare_zones at several grid
// densities. For every (Point, row):
//   * the sole exact evaluator (geometry::step, unpruned or with the proven
//     edge-range skips on multi-million-edge rows) gives the reference
//     location;
//   * a certified coverage cell (Outside/Interior) must equal it;
//   * the group traversal, with and without coverage, under Within,
//     Intersects and CoveredBy, full and tiny continuation budgets, fewer
//     persistent warps than groups (with and without claiming the next group
//     during a walk), a shuffled (wide-envelope) grouping and the whole-domain
//     Morton order (src/device/point_region_order.cu), must report exactly
//     predicate(reference location);
//   * the Morton order puts every present Point before the NULL and EMPTY
//     ones, starts a group at the first of those, and records the present
//     count;
//   * a warp claims the next group during a walk whenever the groups number at
//     least twice the warps, never when they number at most the warps, and a
//     launch parks warps holding a claimed next group.
//
// Rows: holes; a multipolygon of thousands of parts with an island inside a
// lake; horizontal/collinear/repeated/spike edges on cell lines; a bowtie; a
// doubly wound ring; antimeridian-spanning parts; subnormal, huge and far,
// tiny coordinates; a thin sliver; a duplicate row; notches that cut up
// under a certified run inherited from below; empty and NULL rows; and
// a 2,000,000-vertex coastline with lakes.
#include "runtime/query_internal.h"
#include <memory>
#include <stdexcept>
using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::EdgeBounds;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::point_box;
using cugeo_geometry_cuda::geometry::xy;
using cugeo_geometry_cuda::runtime::coverage_cells_per_vertex;
using sx::check;
#include "../../src/fragments/point_region_group.cuh"
#include "../../src/device/point_region_order.h"
#include "sanitizer_budget.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace proof {
using cugeo_geometry_cuda::geometry::CoverageGrid;
using cugeo_geometry_cuda::fragments::PointRegionGroupLane;
using cugeo_geometry_cuda::fragments::PointRegionGroupStorage;
using cugeo_geometry_cuda::fragments::PointRegionGroups;
uint64_t checks = 0;
void expect(bool value, const char* why) {
    ++checks;
    if (!value) throw std::runtime_error(why);
}

using Ring = std::vector<std::pair<double, double>>;
struct Builder {
    std::vector<double> c;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> states, families, dimensions, valid;
    std::vector<int64_t> keys;
    void ring(const Ring& v) {
        for (auto& p : v) c.insert(c.end(), {p.first, p.second, 0, 0});
        c.insert(c.end(), {v[0].first, v[0].second, 0, 0});
        ring_coordinates.push_back(c.size() / 4);
    }
    void part(const Ring& shell, const std::vector<Ring>& holes = {}) {
        ring(shell);
        for (auto& h : holes) ring(h);
        part_rings.push_back(ring_coordinates.size() - 1);
    }
    void row(uint8_t family = 3, uint8_t state = 2) {
        row_parts.push_back(part_rings.size() - 1);
        families.push_back(family);
        states.push_back(state);
        dimensions.push_back(0);
        valid.push_back(1);
        keys.push_back(int64_t(keys.size()));
    }
    cugeo_geometry_cuda_rt_zones view() const {
        return {c.data(), row_parts.data(), part_rings.data(), ring_coordinates.data(),
                states.data(), families.data(), dimensions.data(), keys.data(), valid.data(),
                states.size(), part_rings.size() - 1, ring_coordinates.size() - 1, c.size() / 4,
                {8, 0, 8, 0, 1, 4326}};
    }
};

Ring star(double cx, double cy, double r, uint64_t n, double rough, std::mt19937_64& g,
          bool reverse = false, double snap = 0) {
    std::uniform_real_distribution<double> u(1 - rough, 1.);
    Ring v;
    for (uint64_t i = 0; i < n; ++i) {
        const auto k = reverse ? n - i : i;
        const double t = 2 * M_PI * double(k) / double(n);
        double x = cx + r * u(g) * std::cos(t), y = cy + r * u(g) * std::sin(t);
        if (snap > 0) y = std::round(y / snap) * snap;
        v.push_back({x, y});
    }
    return v;
}
// Correlated radius noise (a smoothed random walk), like a coastline.
Ring coast(double cx, double cy, double r, uint64_t n, std::mt19937_64& g, bool reverse = false) {
    std::normal_distribution<double> normal(0, 1);
    std::vector<double> walk(n);
    double s = 0;
    for (auto& w : walk) w = s += normal(g);
    for (uint64_t i = 0; i < n; ++i) walk[i] -= walk.back() * double(i) / double(n);
    double m = 1e-9;
    for (auto w : walk) m = std::max(m, std::fabs(w));
    Ring v;
    for (uint64_t i = 0; i < n; ++i) {
        const auto k = reverse ? n - 1 - i : i;
        const double t = 2 * M_PI * double(k) / double(n);
        const double rr = r * (1 + .25 * walk[k] / m + .01 * normal(g));
        v.push_back({cx + rr * std::cos(t), cy + rr * std::sin(t)});
    }
    return v;
}
Ring box(double x0, double y0, double x1, double y1, bool reverse = false) {
    Ring v{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
    if (reverse) std::reverse(v.begin() + 1, v.end());
    return v;
}

template <class T>
std::vector<T> fetch(const T* d, uint64_t n) {
    std::vector<T> h(n);
    if (n) check(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
template <class T>
T* put(const std::vector<T>& h) {
    T* d = nullptr;
    check(cudaMalloc(&d, std::max<size_t>(1, h.size()) * sizeof(T)));
    if (!h.empty()) check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// Reference location of every (Point, row); -2 for absent rows or Points.
// Rows with more than `pruned_from` vertices use the proven edge-range skip.
__global__ void reference(RegionView z, const EdgeBounds* blocks, const EdgeBounds* supers,
                          const double* xy, const uint8_t* point_states, uint64_t points,
                          uint64_t pruned_from, int* out) {
    const auto pairs = points * z.rows;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto p = i / z.rows, row = i % z.rows;
        if (z.states[row] != 2 || point_states[p] != 2) {
            out[i] = -2;
            continue;
        }
        const double x = xy[4 * p], y = xy[4 * p + 1];
        cugeo_geometry_cuda::geometry::State s{};
        s.zone = row;
        cugeo_geometry_cuda::geometry::begin_part<false>(s, z.row_parts[row]);
        const auto vertices = z.ring_coordinates[z.part_rings[z.row_parts[row + 1]]] -
                              z.ring_coordinates[z.part_rings[z.row_parts[row]]];
        int l = -1;
        if (vertices > pruned_from) {
            const cugeo_geometry_cuda::geometry::EdgeRangeSkip skip{blocks, point_box(x, y), supers};
            while (l < 0) l = cugeo_geometry_cuda::geometry::step<false>(s, z, x, y, skip);
        } else {
            while (l < 0) l = cugeo_geometry_cuda::geometry::step<false>(s, z, x, y, cugeo_geometry_cuda::geometry::NoSkip{});
        }
        out[i] = l;
    }
}

// Certified coverage location of every (Point, row), -1 when unknown.
__global__ void lookup(cugeo_geometry_cuda_prepared_view view, const double* xy, uint64_t points, int* out) {
    const auto rows = view.regions.rows;
    const auto* bounds = static_cast<const Box*>(view.bounds);
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < points * rows;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto p = i / rows, row = i % rows;
        out[i] = cugeo_geometry_cuda::geometry::coverage_location(view.coverage, row, bounds[row], xy[4 * p],
                                                    xy[4 * p + 1]);
    }
}

struct RecordSink {
    uint8_t* hits;
    uint64_t rows;
    __device__ uint32_t match(const cugeo_geometry_cuda::fragments::LaneWarp&, uint64_t zone, bool hit,
                              const PointRegionGroupLane& lane) {
        if (hit) hits[lane.entry * rows + zone] += 1;
        return 0;
    }
};

template <bool ClaimAhead>
__global__ void traverse(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view, cugeo_geometry_cuda_query_domain domain,
                         uint32_t operation, PointRegionGroupStorage storage,
                         PointRegionGroups groups, uint64_t* next, uint64_t work, uint8_t* hits,
                         unsigned long long* totals, int* pending) {
    const auto warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
    const auto stride = uint64_t(gridDim.x) * blockDim.x / 32;
    for (uint64_t index = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
         index < storage.warps; index += stride) {
        cugeo_geometry_cuda::fragments::PointRegionGroupTotals t;
        RecordSink sink{hits, view.regions.rows};
        const auto step = cugeo_geometry_cuda::fragments::run_point_region_group<ClaimAhead>(
            warp, points, view, domain, operation, groups, next, storage.warps,
            reinterpret_cast<uint64_t*>(totals + 4), work, storage.states + index,
            storage.windings + index * 32 + warp.thread_rank(), t, sink);
        atomicAdd(totals + 0, (unsigned long long)t.edge_visits);
        atomicAdd(totals + 1, (unsigned long long)t.covered);
        atomicAdd(totals + 2, (unsigned long long)t.completed);
        atomicAdd(totals + 3, (unsigned long long)t.matches);
        cugeo_geometry_cuda::fragments::publish_lane_pending(warp, pending, step.holding || !step.exhausted);
    }
}

struct Run {
    std::vector<uint8_t> hits;
    unsigned long long visits = 0, covered = 0, completed = 0, matches = 0, ahead = 0;
    uint64_t parked_ahead = 0;  // launches that parked a warp holding a claimed next group
};

Run group_run(const cugeo_geometry_cuda_prepared_view& view, const cugeo_geometry_cuda_rt_points& points, uint32_t operation,
              uint64_t warps, uint64_t work, const PointRegionGroups& groups, bool claim_ahead) {
    const auto rows = view.regions.rows, n = points.rows;
    const auto lanes = warps * 32;
    void* storage_bytes = nullptr;
    check(cudaMalloc(&storage_bytes, cugeo_geometry_cuda::fragments::point_region_group_storage_bytes(lanes)));
    const auto storage = cugeo_geometry_cuda::fragments::point_region_group_storage(storage_bytes, lanes);
    uint8_t* hits = nullptr;
    uint64_t* next = nullptr;
    unsigned long long* totals = nullptr;
    int* pending = nullptr;
    check(cudaMalloc(&hits, std::max<uint64_t>(1, n * rows)));
    check(cudaMalloc(&next, 8));
    check(cudaMalloc(&totals, 40));
    check(cudaMalloc(&pending, 4));
    check(cudaMemset(hits, 0, std::max<uint64_t>(1, n * rows)));
    check(cudaMemset(next, 0, 8));
    check(cudaMemset(totals, 0, 40));
    cugeo_geometry_cuda::fragments::park_point_region_groups<<<64, 128>>>(storage);
    check(cudaGetLastError());
    const cugeo_geometry_cuda_query_domain domain{0, n, 0, rows, 0, 0};
    Run run;
    const auto blocks = unsigned(std::min<uint64_t>(4096, (lanes + 127) / 128));
    for (uint64_t launch = 0;; ++launch) {
        expect(launch < (uint64_t(1) << 26), "group traversal did not converge");
        check(cudaMemset(pending, 0, 4));
        (claim_ahead ? traverse<true> : traverse<false>)<<<blocks, 128>>>(
            points, view, domain, operation, storage, groups, next, work, hits, totals, pending);
        check(cudaGetLastError());
        int host = 0;
        check(cudaMemcpy(&host, pending, 4, cudaMemcpyDeviceToHost));
        if (claim_ahead && warps <= 64) {
            const auto states = fetch(storage.states, warps);
            run.parked_ahead += std::any_of(states.begin(), states.end(),
                                            [](const auto& s) { return s.ahead != UINT64_MAX; });
        }
        if (!host) break;
    }
    run.hits = fetch(hits, n * rows);
    const auto t = fetch(totals, 5);
    run.visits = t[0];
    run.covered = t[1];
    run.completed = t[2];
    run.matches = t[3];
    run.ahead = t[4];
    cudaFree(storage_bytes);
    cudaFree(hits);
    cudaFree(next);
    cudaFree(totals);
    cudaFree(pending);
    return run;
}

std::unique_ptr<cugeo_geometry_cuda_rt_query_session, decltype(&cugeo_geometry_cuda_rt_release_zones)> prepare(const Builder& b) {
    const auto zones = b.view();
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(UINT64_C(6) << 30), 4096, 128};
    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats stats{};
    if (cugeo_geometry_cuda_rt_prepare_zones(&zones, &options, &raw, &stats)) throw std::runtime_error(cugeo_geometry_cuda_rt_query_error());
    return {raw, cugeo_geometry_cuda_rt_release_zones};
}

struct Totals {
    uint64_t pairs = 0, certified = 0, covered = 0, outside = 0, boundary = 0, interior = 0;
};

// The whole-domain Morton order: its present prefix, and its walk with and
// without claiming ahead, above the guard with a single-unit budget (so
// launches park claimed next groups) and below it.
template <class Graded>
void morton_runs(const cugeo_geometry_cuda_prepared_view& view, const cugeo_geometry_cuda_rt_points& points,
                 const std::vector<uint8_t>& states, const Graded& graded, uint64_t claim_work = 1) {
    const auto n = points.rows;
    uint64_t scratch_bytes = 0;
    check(cudaError_t(cugeo_geometry_cuda_cpp_point_region_order_scratch(n, &scratch_bytes)));
    uint32_t *keys = nullptr, *entries = nullptr;
    uint64_t* words = nullptr;
    void* scratch = nullptr;
    check(cudaMalloc(&keys, 2 * (n + 1) * 4));
    check(cudaMalloc(&entries, 2 * (n + 1) * 4));
    check(cudaMalloc(&words, 16));
    check(cudaMalloc(&scratch, std::max<uint64_t>(1, scratch_bytes)));
    check(cudaMemset(words, 0xff, 16));
    const cugeo_geometry_cuda_query_domain domain{0, n, 0, view.regions.rows, 0, 0};
    PointRegionGroups groups{};
    check(cudaError_t(cugeo_geometry_cuda_cpp_point_region_order(&points, &view, &domain, 0, 32, keys, entries, scratch,
                                                   scratch_bytes, words, words + 1, &groups, nullptr)));
    check(cudaDeviceSynchronize());
    expect(groups.present == words + 1, "the order does not publish its present count");
    const auto counts = fetch(words, 2);
    const auto order = fetch(groups.order, n);
    const auto starts = fetch(groups.starts, counts[0] + 1);
    uint64_t present = 0;
    for (auto state : states) present += state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
    expect(counts[1] == present, "the present count differs from the NONEMPTY Points");
    for (uint64_t i = 0; i < n; ++i)
        expect((states[order[i]] == CUGEO_GEOMETRY_CUDA_NONEMPTY) == (i < present), "a NULL or EMPTY Point precedes a present one");
    expect(present < n && std::binary_search(starts.begin(), starts.end(), uint32_t(present)),
           "the first NULL or EMPTY Point does not start a group");
    const auto lanes_of = [&](uint64_t warps, bool claim_ahead, uint64_t work, uint32_t operation) {
        graded(group_run(view, points, operation, warps, work, groups, claim_ahead), operation,
               view.coverage.grids != nullptr, warps, counts[0], claim_ahead);
    };
    const auto above = std::max<uint64_t>(1, counts[0] / 2);
    expect(above >= 2 && counts[0] >= 2 * above, "too few Morton groups to claim ahead");
    lanes_of(above, true, claim_work, CUGEO_GEOMETRY_CUDA_WITHIN);
    const auto parked = group_run(view, points, CUGEO_GEOMETRY_CUDA_INTERSECTS, 3, 1, groups, true);
    graded(parked, CUGEO_GEOMETRY_CUDA_INTERSECTS, view.coverage.grids != nullptr, 3, counts[0], true);
    expect(parked.parked_ahead > 0, "no launch parked a claimed next group");
    lanes_of(3, false, 17, CUGEO_GEOMETRY_CUDA_INTERSECTS);
    lanes_of(counts[0], true, 1u << 20, CUGEO_GEOMETRY_CUDA_COVERED_BY);
    for (void* p : {(void*)keys, (void*)entries, (void*)words, scratch}) cudaFree(p);
}

void carrier_claim_ahead() {
    const std::array<std::array<double, 4>, 3> rectangles{{
        {0, 0, 32, 32}, {8, 8, 24, 24}, {0, 0, 32, 32}}};
    Builder builder;
    for (const auto& r : rectangles) {
        builder.part(box(r[0], r[1], r[2], r[3]));
        builder.row();
    }
    auto session = prepare(builder);
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    expect(!cugeo_geometry_cuda_cpp_get_prepared_view(session.get(), &view), "carrier prepared view unavailable");
    view.coverage = {};
    constexpr uint64_t stored = 512, rows = 2 * stored + 3;
    std::vector<double> coordinates((stored + 1) * 4);
    std::vector<uint8_t> states(stored + 1, CUGEO_GEOMETRY_CUDA_NULL), dimensions(stored + 1, CUGEO_GEOMETRY_CUDA_XY);
    std::vector<uint64_t> keys(stored + 1, UINT64_MAX);
    std::vector<uint8_t> source_states(rows, CUGEO_GEOMETRY_CUDA_NULL);
    std::vector<std::array<double, 2>> source_xy(rows);
    for (uint64_t i = 0; i < stored; ++i) {
        const auto row = 2 * (i + 1);
        const double x = double(i % 37) - 2, y = double((11 * i) % 37) - 2;
        keys[i] = row * 2;
        states[i] = i % 17 == 0 ? CUGEO_GEOMETRY_CUDA_NULL : i % 23 == 0 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
        coordinates[4 * i] = x;
        coordinates[4 * i + 1] = y;
        source_states[row] = states[i];
        source_xy[row] = {x, y};
    }
    const cugeo_geometry_cuda::geometry::OperandRows mapping{keys.data(), keys.size(), 0};
    expect(mapping.slot(2) != 2, "carrier fixture must map source IDs to different storage slots");
    auto* d_coordinates = put(coordinates);
    auto* d_states = put(states);
    auto* d_dimensions = put(dimensions);
    auto* d_keys = put(keys);
    cugeo_geometry_cuda_rt_points points{d_coordinates, d_states, d_dimensions, rows, {1, 0, 1, 0, 1, 4326}};
    points.operand_rows = {d_keys, keys.size(), 0};
    const auto graded = [&](const Run& run, uint32_t operation, bool, uint64_t warps,
                            uint64_t groups, bool claim_ahead) {
        uint64_t matches = 0;
        for (uint64_t row = 0; row < rows; ++row) {
            for (uint64_t r = 0; r < rectangles.size(); ++r) {
                const auto x = source_xy[row][0], y = source_xy[row][1];
                const auto& rectangle = rectangles[r];
                const bool inside = operation == CUGEO_GEOMETRY_CUDA_WITHIN
                    ? x > rectangle[0] && x < rectangle[2] && y > rectangle[1] && y < rectangle[3]
                    : x >= rectangle[0] && x <= rectangle[2] && y >= rectangle[1] && y <= rectangle[3];
                const bool want = source_states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY && inside;
                expect(run.hits[row * rectangles.size() + r] == uint8_t(want),
                       "carrier classification differs from the independent rectangle model");
                matches += want;
            }
        }
        expect(run.completed == rows && run.matches == matches, "carrier classification omitted rows or matches");
        if (claim_ahead && groups >= 2 * warps)
            expect(run.ahead > 0, "carrier Morton groups did not reach claim-ahead");
        std::cout << "carrier groups=" << groups << " warps=" << warps
                  << " ahead=" << run.ahead << " operation=" << operation << '\n';
    };
    // Consume prefetched coordinates before another launch reloads the lane.
    morton_runs(view, points, source_states, graded, 4096);
    for (void* p : {static_cast<void*>(d_coordinates), static_cast<void*>(d_states),
                   static_cast<void*>(d_dimensions), static_cast<void*>(d_keys)})
        check(cudaFree(p));
}

// Every check for one prepared input and one Point set.
void verify(const char* name, const Builder& b, const std::vector<double>& xy,
            const std::vector<uint8_t>& point_states, uint64_t pruned_from, bool heavy,
            Totals& all) {
    auto session = prepare(b);
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    expect(!cugeo_geometry_cuda_cpp_get_prepared_view(session.get(), &view), "prepared view unavailable");
    const auto rows = view.regions.rows, n = point_states.size();
    auto* d_xy = put(xy);
    auto* d_states = put(point_states);
    const std::vector<uint8_t> dimensions(n, 0);
    auto* d_dimensions = put(dimensions);
    const cugeo_geometry_cuda_rt_points points{d_xy, d_states, d_dimensions, n, {1, 0, 1, 0, 1, 4326}};
    int *d_reference = nullptr, *d_lookup = nullptr;
    check(cudaMalloc(&d_reference, std::max<uint64_t>(1, n * rows) * 4));
    check(cudaMalloc(&d_lookup, std::max<uint64_t>(1, n * rows) * 4));
    reference<<<1024, 128>>>(session->z, session->edges, session->edge_superblocks, d_xy, d_states, n,
                             pruned_from, d_reference);
    check(cudaGetLastError());
    lookup<<<1024, 128>>>(view, d_xy, n, d_lookup);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const auto expected = fetch(d_reference, n * rows);
    const auto certified = fetch(d_lookup, n * rows);
    Totals t;
    for (uint64_t i = 0; i < n * rows; ++i) {
        if (expected[i] >= 0) {
            ++t.pairs;
            ++(expected[i] == 0 ? t.outside : expected[i] == 1 ? t.boundary : t.interior);
        }
        // Absent Points never reach a lookup in the traversal.
        if (certified[i] >= 0 && expected[i] != -2) {
            ++t.certified;
            expect(expected[i] == certified[i], "a certified coverage cell differs from the evaluator");
        }
    }
    expect(view.coverage.grids != nullptr, "no coverage published");
    // The traversal with coverage, without it, and with shuffled groups.
    std::vector<uint32_t> shuffled(n);
    std::iota(shuffled.begin(), shuffled.end(), 0u);
    std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937_64(5));
    auto* d_shuffled = put(shuffled);
    auto bare = view;
    bare.coverage = {};
    const uint64_t full_warps = (n + 31) / 32;
    // Fewer warps than groups run with and without claiming the next group
    // during a walk (the classification claims ahead).
    struct Case {
        uint32_t operation;
        bool covered;
        uint64_t warps, work;
        const uint32_t* order;
        bool claim_ahead;
    };
    std::vector<Case> cases{{CUGEO_GEOMETRY_CUDA_WITHIN, true, full_warps, 1u << 20, nullptr, false},
                            {CUGEO_GEOMETRY_CUDA_WITHIN, false, full_warps, 1u << 20, nullptr, false},
                            {CUGEO_GEOMETRY_CUDA_INTERSECTS, true, full_warps, 1u << 20, nullptr, false},
                            {CUGEO_GEOMETRY_CUDA_COVERED_BY, true, full_warps, 1u << 20, nullptr, false},
                            {CUGEO_GEOMETRY_CUDA_WITHIN, true, 3, 1, nullptr, false},
                            {CUGEO_GEOMETRY_CUDA_WITHIN, true, 3, 1, nullptr, true},
                            {CUGEO_GEOMETRY_CUDA_INTERSECTS, true, 7, 17, d_shuffled, false},
                            {CUGEO_GEOMETRY_CUDA_INTERSECTS, true, 7, 17, d_shuffled, true},
                            {CUGEO_GEOMETRY_CUDA_COVERED_BY, false, 5, 64, d_shuffled, false},
                            {CUGEO_GEOMETRY_CUDA_COVERED_BY, false, 5, 64, d_shuffled, true}};
    if (heavy) cases.resize(4);
    // Every pair as the evaluator decides it, and the claim-ahead guard on
    // both of its deterministic sides: before any warp's first claim-ahead,
    // at most `warps` groups are claimed.
    const auto graded = [&](const Run& run, uint32_t operation, bool covered, uint64_t warps,
                            uint64_t groups, bool claim_ahead) {
        expect(run.completed == n, "group traversal did not complete every Point");
        uint64_t matches = 0;
        for (uint64_t i = 0; i < n * rows; ++i) {
            const bool want = expected[i] >= 0 &&
                              cugeo_geometry_cuda::geometry::predicate(expected[i], operation, CUGEO_GEOMETRY_CUDA_POINT_REGION, 3);
            expect(run.hits[i] <= 1, "a (Point, region) pair was reported twice");
            expect(bool(run.hits[i]) == want, covered ? "coverage traversal differs from the evaluator"
                                                      : "edge-walk traversal differs from the evaluator");
            matches += want;
        }
        expect(run.matches == matches, "traversal match total differs");
        if (!claim_ahead || groups <= warps) expect(!run.ahead, "a warp claimed ahead below the guard");
        if (claim_ahead && groups >= 2 * warps) expect(run.ahead > 0, "no warp claimed ahead above the guard");
        expect(!run.parked_ahead || run.ahead, "a warp parked a next group it never claimed");
    };
    const auto identity_groups = (n + 31) / 32;
    unsigned long long covered_visits = 0, bare_visits = 0;
    for (const auto& c : cases) {
        const auto run = group_run(c.covered ? view : bare, points, c.operation, c.warps, c.work,
                                   {c.order, nullptr, nullptr, nullptr}, c.claim_ahead);
        graded(run, c.operation, c.covered, c.warps, identity_groups, c.claim_ahead);
        expect(c.covered || !run.covered, "a view without coverage resolved a pair by coverage");
        if (c.operation == CUGEO_GEOMETRY_CUDA_WITHIN && c.warps == full_warps) {
            if (c.covered) {
                covered_visits = run.visits;
                t.covered = run.covered;
            } else {
                bare_visits = run.visits;
            }
        }
    }
    if (!heavy) morton_runs(view, points, point_states, graded);
    expect(t.certified > 0 && t.covered > 0, "coverage never certified or resolved a pair");
    expect(covered_visits < bare_visits, "coverage did not reduce edge visits");
    std::cout << "{\"" << name << "\":{\"rows\":" << rows << ",\"points\":" << n << ",\"pairs\":" << t.pairs
              << ",\"outside\":" << t.outside << ",\"boundary\":" << t.boundary << ",\"interior\":" << t.interior
              << ",\"certified_pairs\":" << t.certified << ",\"covered_pairs\":" << t.covered
              << ",\"edge_visits_bare\":" << bare_visits << ",\"edge_visits_covered\":" << covered_visits << "}}\n";
    all.pairs += t.pairs;
    all.certified += t.certified;
    all.covered += t.covered;
    all.boundary += t.boundary;
    for (auto* p : {(void*)d_xy, (void*)d_states, (void*)d_dimensions, (void*)d_reference, (void*)d_lookup,
                    (void*)d_shuffled})
        cudaFree(p);
}

void add_point(std::vector<double>& xy, std::vector<uint8_t>& states, double x, double y, uint8_t state = 2) {
    xy.insert(xy.end(), {x, y, 0, 0});
    states.push_back(state);
}

// Points on every vertex, on edges, around every grid line and envelope side,
// and uniformly over each row's envelope.
void probes(const Builder& b, uint64_t per_row, uint64_t vertex_stride, std::mt19937_64& g,
            std::vector<double>& xy, std::vector<uint8_t>& states) {
    auto session = prepare(b);
    const auto rows = session->z.rows;
    const auto bounds = fetch(session->bounds, rows);
    std::vector<CoverageGrid> grids(rows);
    if (session->coverage.grids) grids = fetch(session->coverage.grids, rows);
    std::uniform_real_distribution<double> u(0, 1);
    for (uint64_t v = 0; v < b.c.size() / 4; v += vertex_stride) add_point(xy, states, b.c[4 * v], b.c[4 * v + 1]);
    for (uint64_t ring = 0; ring + 1 < b.ring_coordinates.size(); ++ring)
        for (auto e = b.ring_coordinates[ring]; e + 1 < b.ring_coordinates[ring + 1]; e += vertex_stride) {
            const double ax = b.c[4 * e], ay = b.c[4 * e + 1], bx = b.c[4 * e + 4], by = b.c[4 * e + 5];
            add_point(xy, states, .5 * (ax + bx), .5 * (ay + by));
            if (ay == by) add_point(xy, states, ax + (bx - ax) * u(g), ay);
        }
    for (uint64_t row = 0; row < rows; ++row) {
        const auto& e = bounds[row];
        if (!(e.xmin <= e.xmax)) continue;
        const double x0 = e.xmin, y0 = e.ymin, w = double(e.xmax) - x0, h = double(e.ymax) - y0;
        const auto any_x = [&] { return x0 - .05 * w + 1.1 * w * u(g); };
        const auto any_y = [&] { return y0 - .05 * h + 1.1 * h * u(g); };
        for (uint64_t k = 0; k < per_row; ++k) add_point(xy, states, any_x(), any_y());
        for (double x : {double(e.xmin), double(e.xmax)})
            for (double d : {-1., 0., 1.}) {
                const double side = d ? std::nextafter(x, d * INFINITY) : x;
                add_point(xy, states, side, any_y());
            }
        const auto& grid = grids[row];
        if (!grid.gx) continue;
        // Grid lines as the lookup rounds them, and their neighbours.
        const auto lines = [&](double origin, float scale, uint32_t count, bool vertical) {
            const uint32_t step = std::max<uint32_t>(1, count / 64);
            for (uint32_t i = 0; i <= count; i += step) {
                const double line = origin + double(i) / double(scale);
                for (double d : {-1., 0., 1.}) {
                    const double at = d ? std::nextafter(line, d * INFINITY) : line;
                    if (vertical) add_point(xy, states, at, any_y());
                    else add_point(xy, states, any_x(), at);
                }
            }
        };
        lines(e.xmin, grid.sx, grid.gx, true);
        lines(e.ymin, grid.sy, grid.gy, false);
        for (int k = 0; k < 64; ++k) {
            const auto i = uint32_t(u(g) * grid.gx), j = uint32_t(u(g) * grid.gy);
            add_point(xy, states, double(e.xmin) + double(i) / double(grid.sx),
                      double(e.ymin) + double(j) / double(grid.sy));
        }
    }
    add_point(xy, states, 0, 0, 1);  // EMPTY
    add_point(xy, states, 0, 0, 0);  // NULL
}

Builder adversarial() {
    std::mt19937_64 g(17);
    Builder b;
    // 0: rough star shell with three holes, Y snapped to a 1/8 lattice.
    b.part(star(0, 0, 100, 3000, .4, g, false, .125),
           {star(-20, 10, 12, 200, .3, g, true, .125), star(25, -15, 9, 100, .2, g, true),
            box(-5, -40, 5, -30, true)});
    b.row();
    // 1: 2,500 parts: a lattice of squares and triangles; one large part with
    // a lake that holds an island part.
    b.part(box(1000, 0, 1200, 200), {box(1050, 50, 1150, 150, true)});
    b.part(box(1090, 90, 1110, 110));
    for (int k = 0; k < 2500; ++k) {
        const double x = 1300 + 4 * (k % 50), y = 4 * (k / 50);
        if (k % 3) b.part(box(x, y, x + 2.5, y + 2.5, k % 2));
        else b.part({{x, y}, {x + 3, y}, {x + 1.5, y + 3}});
    }
    b.row(6);
    // 2: comb: horizontal edges on integer lines, collinear and repeated
    // vertices and a spike.
    {
        Ring v{{2000, 0}, {2010, 0}, {2020, 0}, {2020, 0}, {2040, 0}};
        for (int t = 20; t > 0; --t) {
            v.push_back({2000 + 2 * t, 20});
            v.push_back({2000 + 2 * t - 1, 20});
            v.push_back({2000 + 2 * t - 1, 10});
            v.push_back({2000 + 2 * t - 2, 10});
        }
        v.push_back({2000, 5});
        v.push_back({1990, 5});  // spike out and back
        v.push_back({2000, 5});
        b.part(v);
        b.row();
    }
    // 3: bowtie (self-intersecting shell).
    b.part({{3000, 0}, {3100, 100}, {3100, 0}, {3000, 100}});
    b.row();
    // 4: a ring wound twice around a square (winding number 2).
    b.part({{4000, 0}, {4100, 0}, {4100, 100}, {4000, 100}, {4000, 0}, {4100, 0}, {4100, 100}, {4000, 100}});
    b.row();
    // 5: antimeridian: parts at both ends of the longitude range, and a part
    // crossing 180 in unwrapped longitude.
    b.part(star(175, 60, 4, 500, .3, g));
    b.part(star(-175, 60, 4, 500, .3, g));
    b.part(box(170, 20, 190, 30));
    b.row(6);
    // 6: subnormal coordinates (ineligible), huge coordinates (ineligible)
    // and a tiny polygon far from the origin.
    b.part(box(0, 0, 4e-320, 4e-320));
    b.row();
    b.part(star(1e200, 1e200, 1e199, 64, .3, g));
    b.row();
    b.part(star(1e6, -1e6, 1e-3, 256, .3, g));
    b.row();
    // 9: thin sliver (extreme aspect ratio).
    {
        Ring v;
        for (int k = 0; k <= 2000; ++k) v.push_back({-5000 + 5 * k, 7 + .001 * std::sin(k)});
        for (int k = 2000; k >= 0; --k) v.push_back({-5000 + 5 * k, 7.002 + .001 * std::cos(k)});
        b.part(v);
        b.row();
    }
    // 10: duplicate of row 0.
    std::mt19937_64 again(17);
    b.part(star(0, 0, 100, 3000, .4, again, false, .125),
           {star(-20, 10, 12, 200, .3, again, true, .125), star(25, -15, 9, 100, .2, again, true),
            box(-5, -40, 5, -30, true)});
    b.row();
    // 11: axis-aligned rectangle with edges exactly on grid lines.
    b.part(box(6000, 0, 6016, 16));
    b.row();
    // 12: square shell with two notches that cut up from the bottom and stop
    // below a grid-row border (7 x 7 grid at density 4: rows are 100/7 tall,
    // the notch tips at y = 48 sit 0.64 cells under the border at 57.1).
    // The grid row above holds one long unmarked run whose footprint below
    // is cut by a notch in the middle and by one at the right end, so the
    // run takes its location from the certified cell at its left end.
    b.part({{12000, 0}, {12049, 0}, {12049, 48}, {12051, 48}, {12051, 0}, {12080, 0},
            {12080, 48}, {12083, 48}, {12083, 0}, {12100, 0}, {12100, 100}, {12000, 100}});
    b.row();
    // 13, 14: EMPTY and NULL rows.
    b.row(3, 1);
    b.row(3, 0);
    return b;
}

void adversarial_rows(Totals& all, bool light) {
    std::mt19937_64 g(3);
    const auto b = adversarial();
    std::vector<double> xy;
    std::vector<uint8_t> states;
    probes(b, light ? 300 : 3000, light ? 7 : 1, g, xy, states);
    // Above, inside, beside and on the notch tips of row 12.
    for (double x : {12030., 12049., 12050., 12051., 12065., 12080., 12081.5, 12083., 12090.})
        for (double y : {40., 47.999, 48., 48.001, 52., 56., 57.142857, 60., 70.})
            add_point(xy, states, x, y);
    // Densities from sparse to dense; the default last.
    const std::vector<double> densities =
        light ? std::vector<double>{4.} : std::vector<double>{.25, 1., 16., 4.};
    for (double density : densities) {
        coverage_cells_per_vertex = density;
        verify(density == 4. ? "adversarial_default" : density == .25 ? "adversarial_sparse"
               : density == 1. ? "adversarial_unit" : "adversarial_dense",
               b, xy, states, UINT64_MAX, false, all);
    }
    // Rows whose coverage is ineligible or certify nothing publish no grid.
    coverage_cells_per_vertex = 4.;
    auto session = prepare(b);
    const auto grids = fetch(session->coverage.grids, session->z.rows);
    expect(!grids[6].gx && !grids[7].gx, "rows outside the tame magnitude range published coverage");
    expect(!grids[13].gx && !grids[14].gx, "absent rows published coverage");
    // Row 12 pins the inherited-run case: some grid row j holds a certified
    // run whose footprint in row j - 1 has a marked cell strictly inside it
    // and a certified cell, and the notch interiors stay unknown.
    {
        const auto& grid = grids[12];
        expect(grid.gx == 7 && grid.gy == 7, "notch fixture grid shape changed");
        const auto words = fetch(session->coverage.cells + grid.word, (49 + 15) / 16);
        const auto code = [&](uint32_t i, uint32_t j) {
            const auto c = j * grid.gx + i;
            return (words[c / 16] >> (2 * (c % 16))) & 3u;
        };
        const auto certified = [&](uint32_t code) {
            return code == cugeo_geometry_cuda::geometry::kCoverageOutside || code == cugeo_geometry_cuda::geometry::kCoverageInterior;
        };
        bool pinned = false;
        for (uint32_t j = 1; j < grid.gy; ++j)
            for (uint32_t a = 0; a < grid.gx; ++a) {
                uint32_t b = a;
                while (b < grid.gx && certified(code(b, j))) ++b;
                if (b - a < 3) continue;
                bool cut = false, witness = false;
                for (uint32_t i = a; i < b; ++i) {
                    witness |= certified(code(i, j - 1));
                    cut |= i > a && i + 1 < b && code(i, j - 1) == cugeo_geometry_cuda::geometry::kCoverageUnknown;
                }
                pinned |= cut && witness;
                a = b;
            }
        expect(pinned, "notch fixture no longer pins a run above a cut footprint");
    }
    expect(grids[0].gx && grids[1].gx && grids[5].gx, "large rows published no coverage");
    // Density 0 publishes nothing and the preparation still succeeds.
    coverage_cells_per_vertex = 0.;
    auto bare = prepare(b);
    expect(!bare->coverage.grids, "density 0 published coverage");
    coverage_cells_per_vertex = 4.;
}

// One 2,000,000-vertex coastline with lakes: reference by the proven
// edge-range skips; Points uniform, near the coast and on it.
void huge_coastline(Totals& all) {
    std::mt19937_64 g(29);
    Builder b;
    std::vector<Ring> lakes;
    for (int k = 0; k < 6; ++k)
        lakes.push_back(coast(-20 + 8 * k, 5 * (k % 3) - 5, 2.5, 20000, g, true));
    b.part(coast(0, 0, 60, 2000000, g), lakes);
    b.part(coast(150, 0, 20, 50000, g));
    b.row(6);
    std::vector<double> xy;
    std::vector<uint8_t> states;
    probes(b, 200000, 997, g, xy, states);
    verify("coastline_2m", b, xy, states, 4096, true, all);
}
}  // namespace proof

// --light: the default density on a thinned Point set and no coastline, for
// compute-sanitizer runs.
int main(int argc, char** argv) {
    try {
        const bool light = argc > 1 && std::string(argv[1]) == "--light";
        check(cudaSetDevice(0));
        check(cudaFree(nullptr));
        if (argc == 2 && std::string(argv[1]) == "--carrier-claim-ahead") {
            proof::carrier_claim_ahead();
            return 0;
        }
        proof::Totals all;
        proof::adversarial_rows(all, light);
        if (!light) proof::huge_coastline(all);
        std::cout << "{\"passed\":true,\"assertions\":" << proof::checks << ",\"pairs\":" << all.pairs
                  << ",\"certified_pairs\":" << all.certified << ",\"covered_pairs\":" << all.covered << "}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
