// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the depths of the region union's noded edges in rows whose depths
// may propagate (region_union_certify.cu), in time linear in the edges
// after one radix sort: the ends of every edge grouped by node (by a hash
// of the node) and sorted around it in exact angular order (a thread per
// small node, one merge sort for the ends of large nodes); the winding
// depth of every sector around a node relative to the sector at angle 0
// (crossing an outgoing end counterclockwise subtracts its curve's weight,
// an incoming end adds it); along each curve,
// the depth right of an edge from the depth right of the previous edge
// through the sectors of the node between them; and one ray per chain of
// good edges (the first edge of each curve and the edge after a bad one)
// with every bad edge, through the segment tree (region_union_depth.cu).
// A good edge's depths are those its own ray would give, and its coincident
// copies are the ends at its start node in its direction, so its result
// direction and reporting copy are the ray's.
// Does not own: the certification of rows and edges or the rays.
#include "region_union_index.cuh"

#include "region_union_stars.cuh"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

struct Propagates {
    Lines runs;
    const uint8_t* row_ok;
    __device__ bool operator()(uint64_t k) const {
        return runs.line_points[k + 1] - runs.line_points[k] >= 2 &&
               row_ok[runs.row_of(k)];
    }
};

// A running sum restarted at flagged elements (no padding bytes: the scan
// copies whole elements).
struct Segmented {
    long long value;
    uint32_t start, unused;
};
struct SegmentedSum {
    __device__ Segmented operator()(const Segmented& a, const Segmented& b) const {
        return {b.start ? b.value : a.value + b.value, a.start | b.start, 0u};
    }
};

struct Weights {
    const uint64_t* run_curve;
    const int8_t* weights;
    __device__ long long delta(const Star& s) const {
        const long long w = weights == nullptr ? 1 : weights[run_curve[s.run()]];
        return s.in() ? w : -w;
    }
};

// Sector sums: element i = the change across end i, restarted at each node.
__global__ void sector_inputs_kernel(const Star* stars, uint64_t count, Weights w,
                                     Segmented* sums) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x)
        sums[i] = {w.delta(stars[i]), uint32_t(i == 0 || !same_node(stars[i - 1], stars[i])),
                   0u};
}

__device__ bool group_start(const Star* stars, uint64_t i) {
    return i == 0 || !same_node(stars[i - 1], stars[i]) ||
           compare_direction<Composition::kWeighted>(stars[i - 1], stars[i]) != 0;
}

// Per run: the sectors either side of its OUT end's direction group
// (before: clockwise of it, its right; after: its left), the sector
// counterclockwise of its IN end's group (its right at its last point), and
// the lowest run of its OUT group (its coincident copies).
__global__ void groups_kernel(const Star* stars, uint64_t count, Weights w,
                              const Segmented* sums, long long* out_before, long long* out_after,
                              long long* in_after, uint64_t* copy_of) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (!group_start(stars, i)) continue;
        uint64_t last = i, lowest = stars[i].run();
        while (last + 1 < count && !group_start(stars, last + 1)) {
            ++last;
            if (stars[last].run() < lowest) lowest = stars[last].run();
        }
        const long long before = sums[i].value - w.delta(stars[i]);
        const long long after = sums[last].value;
        for (uint64_t e = i; e <= last; ++e) {
            const uint64_t run = stars[e].run();
            if (stars[e].in()) {
                in_after[run] = after;
            } else {
                out_before[run] = before;
                out_after[run] = after;
                copy_of[run] = lowest;
            }
        }
    }
}

// Chains: an edge seeds one (a ray) when it starts a curve, is bad, or
// follows a bad edge; else its right depth is the previous edge's plus the
// sectors crossed at their shared node.
__global__ void chains_kernel(const uint64_t* list, uint64_t count, const uint64_t* run_curve,
                              const uint8_t* bad, const long long* out_before,
                              const long long* in_after, Segmented* chain, uint8_t* seeds) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = list[j];
        const bool follows = j > 0 && run_curve[list[j - 1]] == run_curve[k];
        const bool seed = !follows || bad[k] || bad[list[j - 1]];
        seeds[j] = seed;
        chain[j] = {seed ? 0 : out_before[k] - in_after[list[j - 1]], uint32_t(seed), 0u};
    }
}

// Each chain's start value: its seed's ray (seed i at list position at[i]).
__global__ void seed_values_kernel(const uint64_t* at, uint64_t seeds,
                                   const long long* right_depth, Segmented* chain) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < seeds;
         i += uint64_t(gridDim.x) * blockDim.x)
        chain[at[i]].value = right_depth[i];
}

__global__ void directions_kernel(Lines runs, const uint64_t* list, uint64_t count,
                                  const Segmented* chain, const uint8_t* seeds,
                                  const long long* out_before, const long long* out_after,
                                  const uint64_t* copy_of, Rule rule, int8_t* direction,
                                  Observed observed, Failures failure) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t k = list[j];
        if (seeds[j]) continue;  // its ray settled it
        const long long right = chain[j].value;
        const long long left = right - (out_before[k] - out_after[k]);
        settle(rule, runs.row_of(k), k, copy_of[k], left, right, kNone, direction, observed,
               failure);
    }
}

int sector_chunk(const Lines& runs, const uint64_t* list, uint64_t count, Weights w,
                 const Sectors& out, Workspace& ws) {
    const auto stream = ws.stream;
    Scope sectors(ws);
    const uint64_t ends = 2 * count;
    Star* stars = nullptr;
    if (int s = sort_stars(runs, list, count, Composition::kWeighted, sectors, ws, stars)) return s;
    auto* sums = sectors.get<Segmented>(ends);
    sector_inputs_kernel<<<grid(ends, kThreads), kThreads, 0, stream>>>(stars, ends, w, sums);
    ++ws.launches;
    if (int s = segments::inclusive_scan(sums, ends, SegmentedSum{}, ws)) return s;
    groups_kernel<<<grid(ends, kThreads), kThreads, 0, stream>>>(
        stars, ends, w, sums, out.out_before, out.out_after, out.in_after, out.copy_of);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace

int list_propagating(const Lines& runs, const uint8_t* row_ok, uint64_t* list, uint64_t* count,
                     Workspace& ws) {
    if (!runs.lines) return int(cudaMemsetAsync(count, 0, sizeof(uint64_t), ws.stream));
    return segments::select_indices(runs.lines, Propagates{runs, row_ok}, list, count, ws);
}

int sector_depths(const Lines& runs, const uint64_t* run_curve, const int8_t* weights,
                  uint64_t chunk_runs, Scope& scope, Sectors& out) {
    if (!out.count) return 0;
    Workspace& ws = scope.workspace();
    auto* counter = scope.get<uint64_t>(1);
    out.out_before = scope.get<long long>(runs.lines);
    out.out_after = scope.get<long long>(runs.lines);
    out.in_after = scope.get<long long>(runs.lines);
    out.copy_of = scope.get<uint64_t>(runs.lines);
    const Weights w{run_curve, weights};
    for (uint64_t begin = 0; begin < out.count;) {
        uint64_t end = out.count;
        if (out.count - begin > chunk_runs) {
            if (int s = star_chunk_end(runs, out.list, out.count, begin + chunk_runs, counter,
                                        ws, end)) return s;
        }
        if (int s = sector_chunk(runs, out.list + begin, end - begin, w, out, ws)) return s;
        begin = end;
    }
    return 0;
}

int propagate_depths(const Lines& runs, const SegmentIndex& index, const Sectors& sectors,
                     unsigned ray_warps, const uint64_t* run_curve, const int8_t* weights,
                     const Rule& rule, const uint8_t* bad, int8_t* direction,
                     const Observed& observed, Failures failure, Workspace& ws,
                     DepthStats& stats) {
    const uint64_t count = sectors.count;
    if (!count) return 0;
    const auto stream = ws.stream;
    const uint64_t* list = sectors.list;
    Scope scope(ws);
    auto* counter = scope.get<uint64_t>(1);
    auto* chain = scope.get<Segmented>(count);
    auto* seeds = scope.get<uint8_t>(count);
    chains_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(
        list, count, run_curve, bad, sectors.out_before, sectors.in_after, chain, seeds);
    ++ws.launches;
    // The seeds' positions in the list, then their rays.
    auto* seed_at = scope.get<uint64_t>(count);
    uint64_t seed_count = 0;
    const cuda::counting_iterator<uint64_t> first{0};
    if (int s = segments::select_flagged(first, seeds, count, seed_at, counter, ws, seed_count))
        return s;
    stats.propagated = count - seed_count;
    stats.rays = seed_count;
    if (seed_count) {
        Scope rays(ws);
        auto* right_depth = rays.get<long long>(seed_count);
        if (int s = cast_runs(runs, index, list, seed_at, seed_count, ray_warps, run_curve,
                              weights, rule, direction, observed, right_depth, failure, stream,
                              &ws.launches))
            return s;
        seed_values_kernel<<<grid(seed_count, kThreads), kThreads, 0, stream>>>(
            seed_at, seed_count, right_depth, chain);
        ++ws.launches;
        if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    }
    if (int s = segments::inclusive_scan(chain, count, SegmentedSum{}, ws)) return s;
    directions_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(
        runs, list, count, chain, seeds, sectors.out_before, sectors.out_after, sectors.copy_of,
        rule, direction, observed, failure);
    ++ws.launches;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::region_union::detail
