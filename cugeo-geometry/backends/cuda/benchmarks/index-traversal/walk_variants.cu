// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cugeo_geometry_cuda_index_walk_fanout<F>, packed STR's batch walk at the
// fanout its target compiles (packed_str_fanout: 4, 8 or 16; leaves hold as
// many rows) against the BVH, for the share of the warm BVH / packed STR
// gap each walk variant accounts for. --rep R runs repetition R: for each
// n in {2^19, 2^21} F1 boxes and q in {2^16, 2^20} matched rectangle
// probes,
//  - WALK_SDK, at fanout 8 only: through libcugeo_geometry_cuda (which walks at
//    fanout 8), ST_DWithin (radius 0) and ST_Intersects under the forced
//    BVH and packed STR in the order R rotates, each a fresh index with a
//    cold and a warm cursor timed as candidate_cost_rows.cpp times them,
//    with the BVH's node visits.
//    Each timed cursor must emit as many pairs as the bag holds, and an
//    untimed warm cursor of each timed request must return the bag; per
//    operation and strategy, an untimed cold cursor on its own fresh index
//    must too;
//  - WALK_FORM: this target's packed STR batch walk in the thread,
//    cooperative and automatic forms in the order R rotates, each from
//    create to its last page drained and synchronized, after one untimed
//    walk, over a tree this target builds;
//  - WALK_REPLAY, at R = 0 only: per probe, over the first 4096 probes, the
//    nodes and rows one walk tests (each a 32-byte box) and its candidates
//    (an 8-byte row), by replaying the walk's tests on the host.
// The on-demand entries index_walk_fanout<F>_rep<R> run R = 0 to 4, each
// through the three fanout targets in an order R rotates, so drift between
// runs spreads over every variant.
// The bag: the BVH cursor's pairs under ST_DWithin at radius 0 and under
// ST_Intersects, which must be equal (for rectangles, the closed box
// overlaps) and nonempty. Every form's candidate pairs must equal it.
// --smoke runs repetition 0 at n = 2^12, q = 512.
// No timing is asserted.

#include "benchmark_support.cuh"
#include "cost_cursor.hpp"

#include "index/candidate_index.h"
#include "index/packed_str.h"
#include "index/packed_str_internal.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cost_corpus;
using namespace cost_cursor;
using namespace cugeo_geometry_cuda::index;
template <class T>
using Buffer = traversal_benchmark::Device<T>;
using traversal_benchmark::batch_storage_bytes;
using traversal_benchmark::candidate_boxes;
using traversal_benchmark::primitive_context;
using traversal_benchmark::release_nothing;
using traversal_benchmark::retain_nothing;
using traversal_benchmark::upload;

void cuda(cudaError_t status, const char* what) {
    expect(status == cudaSuccess, std::string(what) + ": " + cudaGetErrorString(status));
}

template <class T>
std::vector<T> download(const T* device, uint64_t n) {
    std::vector<T> out(n);
    cuda(cudaMemcpy(out.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
}

bool overlaps(const CandidateBox& a, const CandidateBox& b) {
    return a.xmin <= b.xmax && b.xmin <= a.xmax && a.ymin <= b.ymax && b.ymin <= a.ymax;
}

struct Tree {
    Buffer<uint8_t> retained, scratch;
    PackedStrIndexStorage storage;
    const PackedStrPayload& payload() const {
        return *static_cast<const PackedStrPayload*>(storage.view.strategy_payload);
    }
};

void build(const Buffer<CandidateBox>& bounds, Tree* tree) {
    const auto context = primitive_context();
    CandidateBuildTelemetry telemetry{};
    expect(build_packed_str(context, {bounds.data, nullptr, bounds.count, bounds.count},
                            {1, 2, 3, 4}, 5, {retain_nothing, release_nothing, nullptr},
                            {tree->retained.data, tree->retained.count},
                            {tree->scratch.data, tree->scratch.count}, &tree->storage,
                            &telemetry) == CandidateStatus::Success,
           "packed STR build");
}

// The cursor storage and output pages of batch walks of `view` over `count`
// queries, allocated once and shared by every walk form.
struct WalkBuffers {
    Buffer<uint8_t> storage;
    Buffer<uint64_t> query_out{kRows}, row_out{kRows};
    WalkBuffers(const CandidateIndexView& view, uint64_t count)
        : storage(batch_storage_bytes(view, count)) {}
};

// One batch walk of `queries` under `walk` in `buffers`; its sorted pairs into
// `bag` if given. Milliseconds from create to the last page drained and
// synchronized.
double walk_once(const CandidateIndexView& view, const Buffer<CandidateBox>& queries,
                 CandidateBatchWalk walk, WalkBuffers& buffers, Pairs* bag) {
    auto& [storage, query_out, row_out] = buffers;
    cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const auto start = Clock::now();
    CandidateBatchQueries batch{queries.data, queries.count};
    batch.schedule.walk = walk;
    CandidateBatchCursor cursor{};
    expect(create_candidate_batch_cursor(view, view.owner, view.generation, batch, storage.data,
                                         storage.count, nullptr,
                                         &cursor) == CandidateStatus::Success,
           "batch cursor create");
    for (auto status = CandidateStatus::Progress; status != CandidateStatus::Done;) {
        uint64_t count = 0;
        status = candidate_batch_cursor_next(&cursor, query_out.data, row_out.data, kRows, &count,
                                             nullptr);
        expect(status == CandidateStatus::Success || status == CandidateStatus::Done ||
                   status == CandidateStatus::Progress,
               "batch cursor next");
        if (!bag) continue;
        const auto q = download(query_out.data, count), r = download(row_out.data, count);
        for (uint64_t i = 0; i < count; ++i) bag->emplace_back(q[i], r[i]);
    }
    cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    destroy_candidate_batch_cursor(&cursor, nullptr);
    if (bag) std::sort(bag->begin(), bag->end());
    return ms;
}

// Mean nodes, rows and candidates one walk tests per probe, over `probes`.
struct Replay {
    double nodes = 0, rows = 0, candidates = 0;
};
Replay replay(const Tree& tree, const std::vector<CandidateBox>& probes) {
    const auto& p = tree.payload();
    const auto nodes = download(p.nodes, p.node_count);
    const auto bounds = download(p.ordered_bounds, p.active_rows);
    const auto counts = packed_str_detail::tree_shape(p.active_rows).level_counts;
    std::vector<uint64_t> first(counts.size());
    for (size_t h = 1; h < counts.size(); ++h) first[h] = first[h - 1] + counts[h - 1];
    const auto shape = [&](size_t h) {
        const auto below = h ? counts[h - 1] : p.active_rows;
        return PackedStrLevelShape{p.level_partial[h], below - packed_str_fanout * (counts[h] - 1)};
    };
    Replay out;
    for (const auto& box : probes) {
        ++out.nodes;
        if (!overlaps(box, nodes[first.back()].bounds)) continue;
        std::vector<std::pair<size_t, uint64_t>> stack{{counts.size() - 1, 0}};
        while (!stack.empty()) {
            const auto [h, position] = stack.back();
            stack.pop_back();
            const auto start = packed_str_child_start(shape(h), position);
            const auto count = packed_str_child_count(shape(h), position);
            for (uint64_t c = count; c-- > 0;) {
                if (!h) {
                    ++out.rows;
                    out.candidates += overlaps(box, bounds[start + c]);
                } else {
                    ++out.nodes;
                    if (overlaps(box, nodes[first[h - 1] + start + c].bounds))
                        stack.emplace_back(h - 1, start + c);
                }
            }
        }
    }
    const double n = double(probes.size());
    return {out.nodes / n, out.rows / n, out.candidates / n};
}

void measure(Device& device, uint64_t n, uint64_t q, int rep) {
    Shape s;
    s.family = "F1", s.n = n, s.q = q, s.probe = Probe::Matched;
    const auto d = generate(s);
    const char* const knobs[] = {"binary_bvh", "packed_str"};
    Shape shapes[2] = {s, s};
    shapes[0].operation = CUGEO_GEOMETRY_CUDA_DWITHIN, shapes[1].operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    // The pairs of one cursor under `knob`, sorted; fails when it ran another
    // strategy.
    const auto bag_of = [&](const Uploaded& up, const Indexes& ix,
                            const cugeo_geometry_cuda_region_pair_request& request, const char* knob) {
        Pairs bag;
        const auto r = cursor(device, up.c(), ix.l(), ix.right.get(), request, knob, &bag);
        expect(std::string(strategy_name(r.telemetry.candidate_strategy)) == knob,
               std::string("forced ") + knob + " but the cursor ran another");
        std::sort(bag.begin(), bag.end());
        return bag;
    };
    Pairs bags[2];
    for (int o = 0; o < 2; ++o) {
        const Uploaded up{shapes[o], d};
        const auto ix = up.fresh();
        bags[o] = bag_of(up, ix, up.request(ix), "binary_bvh");
    }
    expect(!bags[0].empty(), s.name() + ": the BVH emits no pair");
    expect(bags[0] == bags[1],
           s.name() + ": the BVH's ST_DWithin pairs at radius 0 differ from its ST_Intersects pairs");
    const Pairs& expected = bags[0];
    for (int o = 0; packed_str_fanout == 8 && o < 2; ++o) {
        const Uploaded up{shapes[o], d};
        const std::string op = o == 0 ? "dwithin" : "intersects";
        for (const char* knob : knobs) {
            const auto ix = up.fresh();
            expect(bag_of(up, ix, up.request(ix), knob) == expected,
                   s.name() + ": the cold " + op + ' ' + knob + " cursor's pairs differ from the bag");
        }
        for (int i = 0; i < 2; ++i) {
            const char* knob = knobs[(i + rep) % 2];
            const auto ix = up.fresh();
            const auto request = up.request(ix);
            for (const char* regime : {"cold", "warm"}) {
                const auto r =
                    cursor(device, up.c(), ix.l(), ix.right.get(), request, knob, nullptr);
                expect(std::string(strategy_name(r.telemetry.candidate_strategy)) == knob,
                       std::string("forced ") + knob + " but the cursor ran another");
                expect(r.telemetry.emitted_pairs == expected.size(),
                       s.name() + ": a timed " + op + ' ' + knob + ' ' + regime +
                           " cursor emitted " + std::to_string(r.telemetry.emitted_pairs) +
                           " pairs, the bag holds " + std::to_string(expected.size()));
                std::cout << "WALK_SDK," << op << ',' << n << ',' << q << ',' << knob << ','
                          << regime << ',' << rep << ',' << r.total_ns << ','
                          << r.telemetry.tree_node_visits << ','
                          << r.telemetry.bbox_candidate_pairs << '\n';
            }
            expect(bag_of(up, ix, request, knob) == expected,
                   s.name() + ": a timed " + op + ' ' + knob +
                       " request's warm pairs differ from the bag");
        }
    }
    const auto boxes = candidate_boxes(d.right.boxes), probes = candidate_boxes(d.left.boxes);
    Buffer<CandidateBox> bounds(n), queries(q);
    cuda(cudaMemcpy(bounds.data, boxes.data(), n * sizeof(CandidateBox), cudaMemcpyHostToDevice),
         "upload");
    cuda(cudaMemcpy(queries.data, probes.data(), q * sizeof(CandidateBox), cudaMemcpyHostToDevice),
         "upload");
    PackedStrBuildRequirements needs{};
    expect(packed_str_build_requirements(primitive_context(), n, &needs) ==
               CandidateStatus::Success,
           "packed STR requirements");
    Tree tree{Buffer<uint8_t>(needs.retained_bytes), Buffer<uint8_t>(needs.scratch_bytes), {}};
    build(bounds, &tree);
    const std::pair<const char*, CandidateBatchWalk> forms[] = {
        {"thread", CandidateBatchWalk::Thread},
        {"coop", CandidateBatchWalk::Cooperative},
        {"auto", CandidateBatchWalk::Automatic}};
    WalkBuffers buffers(tree.storage.view, q);
    for (const auto& [name, walk] : forms) {
        Pairs bag;
        walk_once(tree.storage.view, queries, walk, buffers, &bag);
        expect(bag == expected, s.name() + ": the fanout " + std::to_string(packed_str_fanout) +
                                    " " + name + " walk's pairs differ from the BVH's");
    }
    for (int i = 0; i < 3; ++i) {
        const auto& [name, walk] = forms[(i + rep) % 3];
        const double ms = walk_once(tree.storage.view, queries, walk, buffers, nullptr);
        std::cout << "WALK_FORM," << n << ',' << q << ',' << packed_str_fanout << ',' << name << ','
                  << rep << ',' << ms << '\n';
    }
    if (rep) return;
    const auto sample = std::vector<CandidateBox>(
        probes.begin(), probes.begin() + std::min<uint64_t>(q, 4096));
    const auto r = replay(tree, sample);
    std::cout << "WALK_REPLAY," << n << ',' << q << ',' << packed_str_fanout << ',' << r.nodes
              << ',' << r.rows << ',' << r.candidates << ','
              << 32 * (r.nodes + r.rows) + 8 * r.candidates << '\n';
    std::cout.flush();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        const bool smoke = mode == "--smoke" && argc == 2;
        int rep = 0;
        expect(smoke || (mode == "--rep" && argc == 3 &&
                         (rep = std::atoi(argv[2])) >= 0 && std::to_string(rep) == argv[2]),
               "usage: cugeo_geometry_cuda_index_walk_fanout<F> --rep R|--smoke");
        Device device;
        print_run(std::cout, device, "WALK_RUN");
        std::cout << "WALK_RUN fanout=" << packed_str_fanout << '\n'
                  << "WALK_COLUMNS,sdk,operation,n,q,strategy,regime,rep,t_total_ns,"
                     "tree_node_visits,bbox_candidate_pairs\n"
                  << "WALK_COLUMNS,form,n,q,fanout,walk,rep,ms\n"
                  << "WALK_COLUMNS,replay,n,q,fanout,nodes_per_probe,rows_per_probe,"
                     "candidates_per_probe,bytes_per_probe\n";
        if (smoke) measure(device, uint64_t{1} << 12, 512, 0);
        else
            for (const uint64_t n : {uint64_t{1} << 19, uint64_t{1} << 21})
                for (const uint64_t q : {uint64_t{1} << 16, uint64_t{1} << 20})
                    measure(device, n, q, rep);
        std::cout << "WALK_DONE\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
