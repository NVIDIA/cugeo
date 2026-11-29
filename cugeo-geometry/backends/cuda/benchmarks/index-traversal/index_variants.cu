// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_index_variants, benchmark-only variants of the
// candidate indexes timed against the BVH, each checked against the BVH's
// pair bag. It compiles the SDK sources (cugeo_geometry_cuda_private_runtime), so
// it drives the public region-pair cursor and the test-only seams together.
//  --build-phases: the packed STR build at n = 2^19, 2^21 and 2^23 F1 boxes,
//    per phase (packed_str_build_testing), each phase beside its floor (the
//    bytes its passes must read and write once, phase_floor_bytes, over the
//    measured copy bandwidth), CUB's pair sort of the keys and values the
//    row level's third sort receives (slice_sort_input) over 64 bits and
//    over the bits those keys need, and cugeo_geometry_cuda_index_prepare of the same
//    boxes. The two sorts must order the values alike, and the leaves the
//    sorted values pack must hold the same row sets as the built tree's.
//    Every timed tree's candidate pairs over 2^16 matched boxes must equal
//    the BVH cursor's ST_Intersects pairs, which for axis-aligned rectangles
//    are the closed box overlaps.
//  --quadtree: the crossing grid's F2 Points shapes under the forced BVH,
//    packed STR, and the quadtree at every leaf in {8, 16, 32, 64, 128} and
//    depth in {8, 12, 16, 20} (overlay_testing::set_overlay_config). Each
//    strategy's pair bag must equal the BVH's; then 5 repetitions in rotated
//    order, each a fresh index with a timed cold and a timed warm cursor, as
//    candidate_cost_rows.cpp times them. Every cursor that builds a quadtree
//    overlay must report (overlay_testing::built_overlay_config) that it
//    built the requested setting.
//  --bvh-visits: per probe, the internal-node and leaf visits of the BVH
//    cursor's walk (next_right, region_pair_cursor.cu) at n in {2^19, 2^21}
//    F1 boxes and q in {2^16, 2^20} matched probes, under ST_Intersects and
//    ST_DWithin at radius 0, replayed over the prepared views with the
//    cursor's tests (bvh_visits): node_reaches against the probe's reach_box
//    at an internal node, and reaches at a leaf's row. Their sum
//    must equal the forced BVH cursor's tree_node_visits, and the leaf
//    visits whose row passes the test its bbox_candidate_pairs; the leaf
//    visits must be two per passing parent of leaves.
//  --smoke: all three at small sizes and two quadtree settings (ctest).
// stdout: VARIANT_RUN key=value lines (cost_cursor::print_run and the copy
// bandwidth), then VARIANT_PHASE, VARIANT_SORT, VARIANT_PREPARE,
// VARIANT_ROW and VARIANT_VISITS CSV lines whose columns their
// VARIANT_COLUMNS line names.
// No timing is asserted.

#include "benchmark_support.cuh"
#include "cost_cursor.hpp"

#include "api/api_internal.hpp"
#include "device/region_pair_reach.cuh"
#include "fragments/prepared_view.h"
#include "geometry/profile_bounds.cuh"
#include "geometry/tree_bounds.cuh"
#include "index/candidate_index.h"
#include "index/packed_str.h"
#include "index/packed_str_build.cuh"
#include "index/quadtree.h"
#include "providers/candidate_strategy.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cost_corpus;
using namespace cost_cursor;
using cugeo_geometry_cuda::index::CandidateBox;
using cugeo_geometry_cuda::index::CandidateStatus;
using Phase = cugeo_geometry_cuda::index::packed_str_build_testing::Phase;
namespace qt = cugeo_geometry_cuda::index::quadtree;
namespace overlay_testing = cugeo_geometry_cuda::cuda_cpp::overlay_testing;
template <class T>
using Buffer = traversal_benchmark::Device<T>;
using traversal_benchmark::batch_storage_bytes;
using traversal_benchmark::candidate_boxes;
using traversal_benchmark::primitive_context;
using traversal_benchmark::release_nothing;
using traversal_benchmark::retain_nothing;
using traversal_benchmark::upload;

constexpr int kReps = 5;

void cuda(cudaError_t status, const char* what) {
    expect(status == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(status));
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// "median,min,max" in milliseconds.
std::string spread(const std::vector<double>& ms) {
    return std::to_string(median(ms)) + ',' +
           std::to_string(*std::min_element(ms.begin(), ms.end())) + ',' +
           std::to_string(*std::max_element(ms.begin(), ms.end()));
}

// Events created before the build, so a mark only records one.
struct Events {
    std::vector<cudaEvent_t> pool = std::vector<cudaEvent_t>(256);
    std::vector<std::pair<Phase, cudaEvent_t>> marks;
    Events() {
        for (auto& event : pool) cuda(cudaEventCreate(&event), "cudaEventCreate");
    }
    ~Events() {
        for (auto event : pool) cudaEventDestroy(event);
    }
};
Events* recording = nullptr;

void record(Phase phase, cudaStream_t stream) {
    auto& marks = recording->marks;
    expect(marks.size() < recording->pool.size(), "the build marked more phases than events");
    const auto event = recording->pool[marks.size()];
    cuda(cudaEventRecord(event, stream), "cudaEventRecord");
    marks.emplace_back(phase, event);
}

constexpr int kPhases = int(Phase::end);
const char* const kPhaseNames[kPhases] = {"validate", "keys", "sort", "pack", "levels", "layout"};

// Bytes each phase's passes read and write once over `rows` active rows,
// `leaves` leaves and `parents` nodes above them, at 8 bytes per key, value
// or row ID, 32 per box and 48 per node:
//  validate: a box read and written, a flag written, then read with an order
//    entry written (88 per row);
//  keys: the x and y keys each read an order entry and a box and write a key
//    and a value, the slice keys read and write one word (128 per row);
//  sort: three pair sorts, each reading and writing a key and a value (96);
//  pack: two order copies, the gather (read two words, write one) and the
//    leaves (an order entry and a box per row, a node per leaf);
//  levels: per child node, the same keys, sorts, copies and gather with
//    nodes for boxes (128 + 96 + 56), its child slot set and sequenced (16)
//    and the parent's read of its ID and box (40), plus a node per parent;
//  layout: per node a read and a write for its position, the renumbered
//    copy and the copy back (48 + 8 + 96 + 96), and per row the renumbered
//    order, its copy back and the published box and row gather (112).
double phase_floor_bytes(int phase, uint64_t rows, uint64_t leaves, uint64_t parents) {
    const double n = double(rows), l = double(leaves), p = double(parents);
    const double children = l + p - 1, nodes = l + p;
    switch (Phase(phase)) {
        case Phase::validate: return 88 * n;
        case Phase::keys: return 128 * n;
        case Phase::sort: return 96 * n;
        case Phase::pack: return 96 * n + 48 * l;
        case Phase::levels: return 336 * children + 48 * p;
        case Phase::layout: return 248 * nodes + 112 * n;
        default: return 0;
    }
}

// The cursor storage and output pages of batch walks over `count` queries,
// sized for `view` and reused by every view of the same row count.
struct BatchBuffers {
    Buffer<uint8_t> storage;
    Buffer<uint64_t> query_out{kRows}, row_out{kRows};
    BatchBuffers(const cugeo_geometry_cuda::index::CandidateIndexView& view, uint64_t count)
        : storage(batch_storage_bytes(view, count)) {}
};

// Every candidate pair (query, row) of `view` over `queries`, sorted; the walk
// runs in `buffers`.
Pairs candidate_pairs(const cugeo_geometry_cuda::index::CandidateIndexView& view,
                      const Buffer<CandidateBox>& queries, BatchBuffers& buffers) {
    using namespace cugeo_geometry_cuda::index;
    expect(batch_storage_bytes(view, queries.count) <= buffers.storage.count,
           "the batch cursor needs more storage than the first build's");
    auto& [storage, query_out, row_out] = buffers;
    CandidateBatchCursor cursor{};
    expect(create_candidate_batch_cursor(view, view.owner, view.generation,
                                         {queries.data, queries.count}, storage.data,
                                         storage.count, nullptr,
                                         &cursor) == CandidateStatus::Success,
           "batch cursor create");
    Pairs out;
    for (auto status = CandidateStatus::Progress; status != CandidateStatus::Done;) {
        uint64_t count = 0;
        status = candidate_batch_cursor_next(&cursor, query_out.data, row_out.data, kRows, &count,
                                             nullptr);
        expect(status == CandidateStatus::Success || status == CandidateStatus::Done ||
                   status == CandidateStatus::Progress,
               "batch cursor next");
        std::vector<uint64_t> q(count), r(count);
        cuda(cudaMemcpy(q.data(), query_out.data, count * 8, cudaMemcpyDeviceToHost), "download");
        cuda(cudaMemcpy(r.data(), row_out.data, count * 8, cudaMemcpyDeviceToHost), "download");
        for (uint64_t i = 0; i < count; ++i) out.emplace_back(q[i], r[i]);
    }
    destroy_candidate_batch_cursor(&cursor, nullptr);
    std::sort(out.begin(), out.end());
    return out;
}

// CUB's pair sort of `keys` and `values` over bits [0, end_bit), with its
// buffers and scratch allocated once. `sort()` restores the input, sorts it and
// returns the sort's milliseconds; `values()` downloads the last sort's values.
class CubSort {
  public:
    CubSort(const Buffer<uint64_t>& keys, const Buffer<uint64_t>& values, uint32_t end_bit)
        : keys_(keys), values_(values), end_bit_(int(end_bit)), k0_(keys.count),
          k1_(keys.count), v0_(keys.count), v1_(keys.count),
          scratch_(scratch_bytes(keys.count, end_bit)) {
        cuda(cudaEventCreate(&start_), "cudaEventCreate");
        cuda(cudaEventCreate(&stop_), "cudaEventCreate");
    }
    CubSort(const CubSort&) = delete;
    CubSort& operator=(const CubSort&) = delete;
    ~CubSort() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

    double sort() {
        const auto n = keys_.count;
        cuda(cudaMemcpy(k0_.data, keys_.data, n * 8, cudaMemcpyDeviceToDevice), "keys");
        cuda(cudaMemcpy(v0_.data, values_.data, n * 8, cudaMemcpyDeviceToDevice), "values");
        k_ = {k0_.data, k1_.data}, v_ = {v0_.data, v1_.data};
        size_t bytes = scratch_.count;
        cuda(cudaEventRecord(start_, nullptr), "cudaEventRecord");
        cuda(cub::DeviceRadixSort::SortPairs(scratch_.data, bytes, k_, v_, n, 0, end_bit_),
             "sort");
        cuda(cudaEventRecord(stop_, nullptr), "cudaEventRecord");
        cuda(cudaEventSynchronize(stop_), "cudaEventSynchronize");
        float elapsed = 0;
        cuda(cudaEventElapsedTime(&elapsed, start_, stop_), "cudaEventElapsedTime");
        return elapsed;
    }

    std::vector<uint64_t> values() {
        std::vector<uint64_t> out(keys_.count);
        cuda(cudaMemcpy(out.data(), v_.Current(), out.size() * 8, cudaMemcpyDeviceToHost),
             "download");
        return out;
    }

  private:
    static size_t scratch_bytes(uint64_t n, uint32_t end_bit) {
        cub::DoubleBuffer<uint64_t> k, v;
        size_t bytes = 0;
        cuda(cub::DeviceRadixSort::SortPairs(nullptr, bytes, k, v, n, 0, int(end_bit)),
             "sort size");
        return bytes;
    }

    const Buffer<uint64_t>& keys_;
    const Buffer<uint64_t>& values_;
    int end_bit_;
    Buffer<uint64_t> k0_, k1_, v0_, v1_;
    Buffer<uint8_t> scratch_;
    cub::DoubleBuffer<uint64_t> k_, v_;
    cudaEvent_t start_ = nullptr, stop_ = nullptr;
};

// packed_str_pack.cu's ordered_double of the center of [low, high].
uint64_t center_key(double low, double high) {
    double center = 0.5 * low + 0.5 * high;
    if (center == 0.0) center = 0.0;
    uint64_t bits = 0;
    std::memcpy(&bits, &center, 8);
    return bits >> 63 ? ~bits : bits ^ (uint64_t{1} << 63);
}

// The keys and values pack_rows passes to the row level's third pair sort
// over `boxes`, all active and in row order: the stable sort by x center
// gives each row its x rank; the stable sort of the x ranks by y center
// gives the values, and each value's slice (value / slice_size) its key.
// `bits`: the fewest bits that hold every slice; `rows`: the row of each x
// rank.
struct SliceSortInput {
    std::vector<uint64_t> keys, values;
    uint32_t bits;
    std::vector<uint64_t> rows;
};
SliceSortInput slice_sort_input(const std::vector<CandidateBox>& boxes) {
    const uint64_t n = boxes.size(), width = cugeo_geometry_cuda::index::packed_str_leaf_capacity;
    std::vector<uint64_t> by_x(n);
    for (uint64_t i = 0; i < n; ++i) by_x[i] = i;
    std::vector<uint64_t> x(n), y(n);
    for (uint64_t i = 0; i < n; ++i)
        x[i] = center_key(boxes[i].xmin, boxes[i].xmax),
        y[i] = center_key(boxes[i].ymin, boxes[i].ymax);
    std::stable_sort(by_x.begin(), by_x.end(), [&](uint64_t a, uint64_t b) { return x[a] < x[b]; });
    SliceSortInput out{{}, std::vector<uint64_t>(n), 1, {}};
    for (uint64_t i = 0; i < n; ++i) out.values[i] = i;
    std::stable_sort(out.values.begin(), out.values.end(),
                     [&](uint64_t a, uint64_t b) { return y[by_x[a]] < y[by_x[b]]; });
    const auto groups = (n + width - 1) / width;
    const auto slices = uint64_t(std::ceil(std::sqrt(static_cast<long double>(groups))));
    const auto slice_size = (n + slices * width - 1) / (slices * width) * width;
    for (const auto value : out.values) out.keys.push_back(value / slice_size);
    while ((uint64_t{1} << out.bits) < slices) ++out.bits;
    out.rows = std::move(by_x);
    return out;
}

// The row set of each leaf of `width` consecutive rows of `ordered`, sorted.
std::vector<std::vector<uint64_t>> leaf_row_sets(const std::vector<uint64_t>& ordered,
                                                 uint64_t width) {
    std::vector<std::vector<uint64_t>> out;
    for (uint64_t i = 0; i < ordered.size(); i += width) {
        out.emplace_back(ordered.begin() + i,
                         ordered.begin() + std::min<uint64_t>(i + width, ordered.size()));
        std::sort(out.back().begin(), out.back().end());
    }
    std::sort(out.begin(), out.end());
    return out;
}

void build_phases(Device& device, const std::vector<uint64_t>& sizes, uint64_t queries) {
    const auto bandwidth = copy_bandwidth(device);
    std::cout << "VARIANT_RUN copy_bandwidth_bytes_per_second=" << bandwidth << '\n'
              << "VARIANT_COLUMNS,phase,n,rep,phase_ms,floor_bytes,floor_ms\n"
              << "VARIANT_COLUMNS,sort,n,end_bit,median_ms,min_ms,max_ms\n"
              << "VARIANT_COLUMNS,prepare,n,median_ms,min_ms,max_ms\n";
    const auto context = primitive_context();
    for (const auto n : sizes) {
        Shape s;
        s.family = "F1", s.n = n, s.q = queries, s.probe = Probe::Matched;
        s.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        const auto d = generate(s);
        const Uploaded up{s, d};
        Pairs expected;
        {
            const auto ix = up.fresh();
            cursor(device, up.c(), ix.l(), ix.right.get(), up.request(ix), "binary_bvh",
                   &expected);
        }
        std::sort(expected.begin(), expected.end());
        expect(!expected.empty(),
               s.name() + ": the BVH emits no pair, so the bags compare nothing");

        std::vector<double> prepare_ms;
        for (int rep = 0; rep <= kReps; ++rep) {
            device.synchronize();
            const auto start = Clock::now();
            auto index = prepare(up.c(), up.right.get(), up.shape.n);
            device.synchronize();
            if (rep)
                prepare_ms.push_back(
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }
        std::cout << "VARIANT_PREPARE," << n << ',' << spread(prepare_ms) << '\n';

        const auto boxes = candidate_boxes(d.right.boxes);
        const auto bounds = upload(boxes);
        const auto probes = upload(candidate_boxes(d.left.boxes));
        cugeo_geometry_cuda::index::PackedStrBuildRequirements needs{};
        expect(cugeo_geometry_cuda::index::packed_str_build_requirements(context, n, &needs) ==
                   CandidateStatus::Success,
               "packed STR requirements");
        expect(n % cugeo_geometry_cuda::index::packed_str_leaf_capacity == 0,
               "n is not a multiple of the leaf capacity, so leaves are not row-aligned");
        std::vector<std::vector<uint64_t>> built_leaves;
        Buffer<uint8_t> retained(needs.retained_bytes), scratch(needs.scratch_bytes);
        std::optional<BatchBuffers> batch;
        Events events;
        recording = &events;
        cugeo_geometry_cuda::index::packed_str_build_testing::phase_mark.store(record);
        for (int rep = 0; rep <= kReps; ++rep) {
            cugeo_geometry_cuda::index::PackedStrIndexStorage storage;
            cugeo_geometry_cuda::index::CandidateBuildTelemetry telemetry{};
            events.marks.clear();
            expect(cugeo_geometry_cuda::index::build_packed_str(
                       context, {bounds.data, nullptr, n, n}, {1, 2, 3, 4}, 5,
                       {retain_nothing, release_nothing, nullptr},
                       {retained.data, retained.count}, {scratch.data, scratch.count}, &storage,
                       &telemetry) == CandidateStatus::Success,
                   "packed STR build");
            expect(!events.marks.empty() && events.marks.back().first == Phase::end,
                   "the build marked no end phase");
            double phase_ms[kPhases]{};
            for (size_t i = 0; i + 1 < events.marks.size(); ++i) {
                float elapsed = 0;
                cuda(cudaEventElapsedTime(&elapsed, events.marks[i].second,
                                          events.marks[i + 1].second),
                     "cudaEventElapsedTime");
                phase_ms[int(events.marks[i].first)] += elapsed;
            }
            if (!batch) batch.emplace(storage.view, probes.count);
            expect(candidate_pairs(storage.view, probes, *batch) == expected,
                   s.name() + ": the packed STR tree's pairs differ from the BVH's");
            if (!rep) {
                const auto& payload = *static_cast<const cugeo_geometry_cuda::index::PackedStrPayload*>(
                    storage.view.strategy_payload);
                std::vector<uint64_t> ordered(payload.active_rows);
                cuda(cudaMemcpy(ordered.data(), payload.ordered_rows, ordered.size() * 8,
                                cudaMemcpyDeviceToHost),
                     "download");
                built_leaves = leaf_row_sets(ordered, payload.leaf_capacity);
                continue;
            }
            for (int p = 0; p < kPhases; ++p) {
                const double floor = phase_floor_bytes(p, n, telemetry.leaves,
                                                       telemetry.nodes - telemetry.leaves);
                std::cout << "VARIANT_PHASE," << kPhaseNames[p] << ',' << n << ',' << rep << ','
                          << phase_ms[p] << ',' << floor << ',' << 1e3 * floor / bandwidth
                          << '\n';
            }
        }
        cugeo_geometry_cuda::index::packed_str_build_testing::phase_mark.store(nullptr);
        recording = nullptr;

        const auto input = slice_sort_input(boxes);
        const auto keys = upload(input.keys), values = upload(input.values);
        const uint32_t widths[2] = {64u, input.bits};
        CubSort full(keys, values, widths[0]), restricted(keys, values, widths[1]);
        CubSort* sorts[2] = {&full, &restricted};
        full.sort(), restricted.sort();
        // The widths alternate which runs first, so drift between repetitions
        // falls on both alike.
        std::vector<double> sort_ms[2];
        for (int rep = 0; rep < kReps; ++rep)
            for (int i = 0; i < 2; ++i) {
                const int w = (i + rep) % 2;
                sort_ms[w].push_back(sorts[w]->sort());
            }
        for (int w = 0; w < 2; ++w)
            std::cout << "VARIANT_SORT," << n << ',' << widths[w] << ',' << spread(sort_ms[w])
                      << '\n';
        const auto first = full.values();
        std::vector<uint64_t> packed;
        for (const auto rank : first) packed.push_back(input.rows[rank]);
        expect(leaf_row_sets(packed, cugeo_geometry_cuda::index::packed_str_leaf_capacity) == built_leaves,
               s.name() + ": the slice keys pack other leaves than the build");
        expect(restricted.values() == first,
               s.name() + ": the slice sort over " + std::to_string(widths[1]) +
                   " bits orders the values unlike the sort over 64");
        std::cout.flush();
    }
}

struct Variant {
    const char* knob;
    cugeo_geometry_cuda_candidate_strategy ran;
    qt::Config config;
};

void quadtree_settings(Device& device, const std::vector<Shape>& shapes,
                       const std::vector<qt::Config>& configs) {
    std::cout << "VARIANT_COLUMNS,row,shape,n,q,strategy,leaf,depth,regime,rep,t_total_ns,"
                 "bbox_candidate_pairs,emitted_pairs\n";
    std::vector<Variant> variants = {{"binary_bvh", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, {}},
                                     {"packed_str", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR, {}}};
    for (const auto& config : configs)
        variants.push_back({"quadtree", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE, config});
    // `builds`: the cursor's index has no overlay yet, so a quadtree cursor
    // builds one.
    const auto run = [&](const Uploaded& up, const Indexes& ix, const Variant& v, bool builds,
                         Pairs* bag) {
        overlay_testing::set_overlay_config(v.config);
        auto out = cursor(device, up.c(), ix.l(), ix.right.get(), up.request(ix), v.knob, bag);
        const auto built = overlay_testing::built_overlay_config();
        overlay_testing::set_overlay_config({0, 0});
        expect(out.telemetry.candidate_strategy == v.ran,
               std::string("forced ") + v.knob + " but the cursor ran " +
                   strategy_name(out.telemetry.candidate_strategy));
        expect(!builds || v.ran != CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE ||
                   (built.max_depth == v.config.max_depth &&
                    built.leaf_capacity == v.config.leaf_capacity),
               "requested quadtree leaf " + std::to_string(v.config.leaf_capacity) + " depth " +
                   std::to_string(v.config.max_depth) + " but the overlay built leaf " +
                   std::to_string(built.leaf_capacity) + " depth " +
                   std::to_string(built.max_depth));
        return out;
    };
    for (const auto& s : shapes) {
        const auto d = generate(s);
        const Uploaded up{s, d};
        Pairs expected;
        for (const auto& v : variants) {
            Pairs bag;
            run(up, up.fresh(), v, true, &bag);
            std::sort(bag.begin(), bag.end());
            if (&v == &variants.front()) {
                expect(!bag.empty(), s.name() + ": the BVH emits no pair");
                expected = std::move(bag);
            } else
                expect(bag == expected,
                       s.name() + ": " + v.knob + " leaf " +
                           std::to_string(v.config.leaf_capacity) + " depth " +
                           std::to_string(v.config.max_depth) +
                           " emits another pair bag than the BVH");
        }
        for (int rep = 0; rep < kReps; ++rep)
            for (size_t i = 0; i < variants.size(); ++i) {
                const auto& v = variants[(i + rep) % variants.size()];
                const auto ix = up.fresh();
                for (const char* regime : {"cold", "warm"}) {
                    const auto r = run(up, ix, v, std::string(regime) == "cold", nullptr);
                    std::cout << "VARIANT_ROW," << s.name() << ',' << s.n << ',' << s.q << ','
                              << v.knob << ',' << v.config.leaf_capacity << ','
                              << v.config.max_depth << ',' << regime << ',' << rep << ','
                              << r.total_ns << ',' << r.telemetry.bbox_candidate_pairs << ','
                              << r.telemetry.emitted_pairs << '\n';
                }
            }
        std::cout.flush();
    }
}

// The prepared view of `handle`, borrowed from its session.
cugeo_geometry_cuda_prepared_view prepared_view_of(cugeo_geometry_cuda_index* handle) {
    auto* index = static_cast<cugeo_geometry_cuda::cuda_cpp::Index*>(handle->state);
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view), view.abi_version = 1;
    expect(!cugeo_geometry_cuda_cpp_get_prepared_view(index->session, &view), "no prepared view");
    return view;
}

// One walk's node visits over every left row with a present box: the BVH's
// warp walk, each lane over the subtree at 2^d + lane (start_walk), counted
// as internal (node < tree_leaves) or leaf visits; `passing`: the leaf
// visits whose row's box passes the test; `parents`: the passing internal
// nodes whose children are leaves, each of which leads to two leaf visits.
struct BvhVisits {
    unsigned long long internal = 0, leaves = 0, passing = 0, parents = 0, left_rows = 0;
};

// One thread per left row replays the lanes' subtrees in turn, testing an
// internal node with node_reaches against the row's reach_box at the root
// box's magnitude and a leaf's row with reaches, the cursor's tests.
__global__ void replay_walk(const cugeo_geometry_cuda::geometry::Box* probes, uint64_t rows,
                            cugeo_geometry_cuda_prepared_view right, cugeo_geometry_cuda::region_pair::Reach reach,
                            uint64_t lanes, BvhVisits* out) {
    using cugeo_geometry_cuda::geometry::Box;
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows || !cugeo_geometry_cuda::geometry::present(probes[i])) return;
    const auto* tree = static_cast<const Box*>(right.tree);
    const auto* bounds = static_cast<const Box*>(right.bounds);
    const auto leaves = right.tree_leaves;
    const auto probe = probes[i];
    const double magnitude =
        reach.dwithin ? cugeo_geometry_cuda::distance::box_magnitude(cugeo_geometry_cuda::distance::bounds_of(
                            cugeo_geometry_cuda::geometry::tree_box(tree, bounds, right.order, leaves, 1)))
                      : 0.;
    const auto box = cugeo_geometry_cuda::region_pair::reach_box(probe, reach, magnitude);
    BvhVisits v;
    for (uint64_t root = lanes; root < 2 * lanes; ++root)
        for (uint64_t node = root; node;) {
            if (node < leaves) {
                ++v.internal;
                if (cugeo_geometry_cuda::region_pair::node_reaches(box, tree[node], reach)) {
                    v.parents += 2 * node >= leaves;
                    node *= 2;
                    continue;
                }
            } else {
                ++v.leaves;
                const auto row = right.order[node - leaves];
                v.passing +=
                    row != UINT64_MAX && cugeo_geometry_cuda::region_pair::reaches(probe, bounds[row], reach);
            }
            while (node != root && (node & 1)) node >>= 1;
            node = node == root ? 0 : node + 1;
        }
    atomicAdd(&out->internal, v.internal);
    atomicAdd(&out->leaves, v.leaves);
    atomicAdd(&out->passing, v.passing);
    atomicAdd(&out->parents, v.parents);
    atomicAdd(&out->left_rows, 1ull);
}

// `counts`: one BvhVisits of device memory the replay clears and accumulates
// into.
BvhVisits bvh_visits(cugeo_geometry_cuda_index* left, cugeo_geometry_cuda_index* right,
                     const cugeo_geometry_cuda_region_pair_request& request, BvhVisits* counts) {
    const auto l = prepared_view_of(left), r = prepared_view_of(right);
    const auto lrows = info_of(left).rows;
    const auto leaves = r.tree_leaves;
    unsigned depth = 0;
    while (depth < 5 && (uint64_t{2} << depth) <= leaves) ++depth;
    const uint64_t lanes = uint64_t{1} << depth;
    cuda(cudaMemset(counts, 0, sizeof(BvhVisits)), "clear");
    cugeo_geometry_cuda_region_pair_predicate predicate{};
    predicate.operation = request.operation, predicate.radius = request.radius;
    replay_walk<<<unsigned((lrows + 127) / 128), 128>>>(
        static_cast<const cugeo_geometry_cuda::geometry::Box*>(l.bounds), lrows, r,
        cugeo_geometry_cuda::region_pair::reach_of(predicate), lanes, counts);
    cuda(cudaGetLastError(), "replay");
    BvhVisits out;
    cuda(cudaMemcpy(&out, counts, sizeof(out), cudaMemcpyDeviceToHost), "download");
    // A lane whose root is a leaf (a one-leaf tree) visits it without a parent.
    const uint64_t root_leaves = lanes >= leaves ? lanes : 0;
    expect(out.leaves == 2 * out.parents + root_leaves * out.left_rows,
           "the replay counted " + std::to_string(out.leaves) + " leaf visits under " +
               std::to_string(out.parents) + " passing parents of leaves");
    return out;
}

void walk_visits(Device& device, const std::vector<uint64_t>& sizes,
                 const std::vector<uint64_t>& probes) {
    std::cout << "VARIANT_COLUMNS,visits,operation,n,q,internal_per_probe,leaf_per_probe,"
                 "tree_node_visits_per_probe\n";
    Buffer<BvhVisits> counts(1);
    for (const auto n : sizes)
        for (const auto q : probes) {
            Shape s;
            s.family = "F1", s.n = n, s.q = q, s.probe = Probe::Matched;
            const auto d = generate(s);
            for (const uint32_t operation : {uint32_t(CUGEO_GEOMETRY_CUDA_INTERSECTS), uint32_t(CUGEO_GEOMETRY_CUDA_DWITHIN)}) {
                s.operation = operation;
                const Uploaded up{s, d};
                const auto ix = up.fresh();
                const auto r =
                    cursor(device, up.c(), ix.l(), ix.right.get(), up.request(ix), "binary_bvh",
                           nullptr);
                expect(r.telemetry.candidate_strategy == CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH,
                       "forced binary_bvh but the cursor ran another");
                const auto v = bvh_visits(ix.l(), ix.right.get(), up.request(ix), counts.data);
                const char* op = operation == CUGEO_GEOMETRY_CUDA_DWITHIN ? "dwithin" : "intersects";
                expect(v.left_rows == q && v.internal + v.leaves == r.telemetry.tree_node_visits,
                       s.name() + ' ' + op + ": the replay visits " +
                           std::to_string(v.internal + v.leaves) + " nodes over " +
                           std::to_string(v.left_rows) + " probes, the cursor " +
                           std::to_string(r.telemetry.tree_node_visits));
                expect(v.passing == r.telemetry.bbox_candidate_pairs,
                       s.name() + ' ' + op + ": " + std::to_string(v.passing) +
                           " replayed leaf visits pass, the cursor reports " +
                           std::to_string(r.telemetry.bbox_candidate_pairs) + " candidates");
                std::cout << "VARIANT_VISITS," << op << ',' << n << ',' << q << ','
                          << double(v.internal) / q << ',' << double(v.leaves) / q << ','
                          << double(r.telemetry.tree_node_visits) / q << '\n';
            }
        }
    std::cout.flush();
}

std::vector<Shape> point_shapes(const std::string& grid_name) {
    std::vector<Shape> out;
    for (const auto& s : grid(grid_name))
        if (s.points && s.operation == CUGEO_GEOMETRY_CUDA_DWITHIN) out.push_back(s);
    return out;
}

std::vector<qt::Config> all_settings() {
    std::vector<qt::Config> out;
    for (const uint32_t depth : {8u, 12u, 16u, 20u})
        for (const uint64_t leaf : {8u, 16u, 32u, 64u, 128u}) out.push_back({depth, leaf});
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        expect(mode == "--build-phases" || mode == "--quadtree" || mode == "--bvh-visits" ||
                   mode == "--smoke",
               "usage: cugeo_geometry_cuda_index_variants --build-phases|--quadtree|--bvh-visits|--smoke");
        Device device;
        cost_cursor::print_run(std::cout, device, "VARIANT_RUN");
        if (mode == "--build-phases")
            build_phases(device, {uint64_t{1} << 19, uint64_t{1} << 21, uint64_t{1} << 23},
                         uint64_t{1} << 16);
        if (mode == "--quadtree")
            quadtree_settings(device, point_shapes("crossing"), all_settings());
        if (mode == "--bvh-visits")
            walk_visits(device, {uint64_t{1} << 19, uint64_t{1} << 21},
                        {uint64_t{1} << 16, uint64_t{1} << 20});
        if (mode == "--smoke") {
            build_phases(device, {uint64_t{1} << 12}, 512);
            quadtree_settings(device, point_shapes("smoke"), {{8, 8}, {20, 128}});
            walk_visits(device, {uint64_t{1} << 12}, {512});
        }
        std::cout << "VARIANT_DONE\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
