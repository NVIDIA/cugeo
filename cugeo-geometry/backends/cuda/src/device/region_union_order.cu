// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the ordering policies' ring decisions (OrderingPolicy,
// region_union.h): which edge starts each minimal ring and the order of the
// rings, from the maximal and minimal ring links and their cycle labels.
// kEdgeOrder: each ring's least edge, rings in edge order. kReferenceOrder:
// each edge's position along its maximal ring from that ring's least edge (a
// maximal ring starts at its first edge in the graph's edge order), found by
// list ranking (pointer jumping over the predecessors); each minimal ring
// starts at its least position (the maximal ring is walked and a minimal
// ring starts at each edge not yet in one); the starts are sorted by
// (maximal ring, position) with one CUB radix sort.
// Does not own: linking and labelling the rings or writing their points
// (region_union_rings.cu), or the order of parts and holes, which follows
// the ring order through the sort keys (region_union_polygons.cu,
// region_union_holes.cu).
#include "region_union_internal.cuh"

#include <cub/device/device_radix_sort.cuh>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

using segments::thread_count;
using segments::thread_index;

struct LeastEdge {
    const uint64_t* label;
    __device__ bool operator()(uint64_t e) const { return label[e] == e; }
};

// pred[next[e]] = e. Links of a row that failed its linking check may not
// be a permutation: any of the edges linking to one wins, and the row's
// starts are never used.
__global__ void predecessors_kernel(const uint64_t* next, uint64_t count, uint64_t* pred) {
    for (uint64_t e = thread_index(); e < count; e += thread_count()) {
        const uint64_t n = next[e];
        if (n < count) pred[n] = e;
    }
}

// Position 0 at a maximal ring's least edge (or an edge without a
// predecessor), else 1 step back to the predecessor.
__global__ void rank_init_kernel(const uint64_t* pred, const uint64_t* max_label, uint64_t count,
                                 uint64_t* rank, uint64_t* jump) {
    for (uint64_t e = thread_index(); e < count; e += thread_count()) {
        const uint64_t p = pred[e];
        const bool start = max_label[e] == e || p >= count;
        rank[e] = start ? 0 : 1;
        jump[e] = start ? kNone64 : p;
    }
}

__global__ void rank_step_kernel(uint64_t count, const uint64_t* rank, const uint64_t* jump,
                                 uint64_t* rank_out, uint64_t* jump_out) {
    for (uint64_t e = thread_index(); e < count; e += thread_count()) {
        const uint64_t j = jump[e];
        if (j >= count) {
            rank_out[e] = rank[e];
            jump_out[e] = j;
        } else {
            rank_out[e] = rank[e] + rank[j];
            jump_out[e] = jump[j];
        }
    }
}

// first[label] = the least position of the minimal ring labelled `label`.
__global__ void first_position_kernel(const uint64_t* min_label, const uint64_t* position,
                                      uint64_t count, uint64_t* first) {
    for (uint64_t e = thread_index(); e < count; e += thread_count())
        atomicMin(reinterpret_cast<unsigned long long*>(first + min_label[e]),
                  static_cast<unsigned long long>(position[e]));
}

struct WalkStart {
    const uint64_t* min_label;
    const uint64_t* position;
    const uint64_t* first;
    __device__ bool operator()(uint64_t e) const { return position[e] == first[min_label[e]]; }
};

// The maximal ring (its least edge, below 2^31) above the position (below
// 2^31 on a row whose links passed their checks).
__global__ void ring_keys_kernel(const uint64_t* starts, uint64_t rings,
                                 const uint64_t* max_label, const uint64_t* position,
                                 uint64_t* keys) {
    for (uint64_t r = thread_index(); r < rings; r += thread_count()) {
        const uint64_t e = starts[r];
        keys[r] = (max_label[e] << 32) | position[e];
    }
}

// position[e] = e's steps from its maximal ring's least edge along
// next_max, by pointer jumping (as many rounds as cycle_labels).
int maximal_positions(const uint64_t* next_max, const uint64_t* max_label, uint64_t count,
                      uint64_t* position, Workspace& ws) {
    Scope scope(ws);
    auto* pred = scope.get<uint64_t>(count);
    auto* jump = scope.get<uint64_t>(count);
    auto* rank_b = scope.get<uint64_t>(count);
    auto* jump_b = scope.get<uint64_t>(count);
    const auto stream = ws.stream;
    if (auto e = cudaMemsetAsync(pred, 0xff, count * sizeof(uint64_t), stream)) return int(e);
    predecessors_kernel<<<grid(count), kThreads, 0, stream>>>(next_max, count, pred);
    rank_init_kernel<<<grid(count), kThreads, 0, stream>>>(pred, max_label, count, position,
                                                           jump);
    ws.launches += 2;
    bool in_position = true;
    for (uint64_t span = 1; span < count; span *= 2) {
        if (in_position)
            rank_step_kernel<<<grid(count), kThreads, 0, stream>>>(count, position, jump, rank_b,
                                                                   jump_b);
        else
            rank_step_kernel<<<grid(count), kThreads, 0, stream>>>(count, rank_b, jump_b,
                                                                   position, jump);
        ++ws.launches;
        in_position = !in_position;
    }
    if (!in_position)
        if (auto e = cudaMemcpyAsync(position, rank_b, count * sizeof(uint64_t),
                                     cudaMemcpyDeviceToDevice, stream))
            return int(e);
    return int(cudaGetLastError());
}

}  // namespace

int select_ring_starts(OrderingPolicy ordering, const uint64_t* next_max,
                       const uint64_t* max_label, const uint64_t* min_label, uint64_t count,
                       uint64_t* position, uint64_t* starts, uint64_t* ring_count,
                       Workspace& workspace) {
    if (ordering == OrderingPolicy::kEdgeOrder || count == 0)
        return segments::select_indices(count, LeastEdge{min_label}, starts, ring_count,
                                         workspace);
    if (int s = maximal_positions(next_max, max_label, count, position, workspace)) return s;
    Scope scope(workspace);
    auto* first = scope.get<uint64_t>(count);
    if (auto e = cudaMemsetAsync(first, 0xff, count * sizeof(uint64_t), workspace.stream))
        return int(e);
    first_position_kernel<<<grid(count), kThreads, 0, workspace.stream>>>(min_label, position,
                                                                           count, first);
    ++workspace.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    return segments::select_indices(count, WalkStart{min_label, position, first}, starts,
                                    ring_count, workspace);
}

int order_ring_starts(OrderingPolicy ordering, uint64_t* starts, uint64_t ring_count,
                      const uint64_t* max_label, const uint64_t* position, uint64_t count,
                      Workspace& workspace) {
    if (ordering == OrderingPolicy::kEdgeOrder || ring_count < 2) return 0;
    Scope scope(workspace);
    auto* keys = scope.get<uint64_t>(ring_count);
    auto* keys_out = scope.get<uint64_t>(ring_count);
    auto* starts_out = scope.get<uint64_t>(ring_count);
    const auto stream = workspace.stream;
    ring_keys_kernel<<<grid(ring_count), kThreads, 0, stream>>>(starts, ring_count, max_label,
                                                                position, keys);
    ++workspace.launches;
    int end_bit = 33;
    while (end_bit < 64 && (uint64_t(1) << (end_bit - 32)) < count) ++end_bit;
    if (int s = segments::cub_call(workspace, [&](void* temp, size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, keys_out, starts,
                                                   starts_out, int64_t(ring_count), 0, end_bit,
                                                   stream);
        }))
        return s;
    return int(cudaMemcpyAsync(starts, starts_out, ring_count * sizeof(uint64_t),
                               cudaMemcpyDeviceToDevice, stream));
}

}  // namespace cugeo_geometry_cuda::region_union::detail
