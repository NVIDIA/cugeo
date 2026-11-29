// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_union_stars.cuh"

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda/iterator>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

__global__ void boundary_kernel(const uint64_t* list, uint64_t count, Lines runs, uint64_t t,
                                uint64_t* out) {
    const uint64_t next = runs.row_lines[runs.row_of(list[t - 1]) + 1];
    *out = segments::first_at_least(t, count, next, [&](uint64_t i) { return list[i]; });
}

// --- edge ends sorted around their nodes ------------------------------------

// A node's 64-bit hash: its row and coordinates, a zero of either sign as
// +0 (same_node compares them as equal).
__device__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
__device__ uint64_t node_hash(const Star& s) {
    const double x = s.x == 0.0 ? 0.0 : s.x, y = s.y == 0.0 ? 0.0 : s.y;
    uint64_t h = mix64(uint64_t(s.row) + 0x9e3779b97f4a7c15ull);
    h = mix64(h ^ static_cast<uint64_t>(__double_as_longlong(x)));
    return mix64(h ^ static_cast<uint64_t>(__double_as_longlong(y)));
}

__global__ void hash_kernel(Lines runs, const uint64_t* list, uint64_t count, uint64_t* keys,
                            uint32_t* index) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        keys[e] = node_hash(star_of(runs, list, e));
        index[e] = uint32_t(e);
    }
}

__global__ void gather_kernel(Lines runs, const uint64_t* list, const uint32_t* index,
                              uint64_t count, Star* out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x)
        out[i] = star_of(runs, list, index[i]);
}

// Ends of one node at most, sorted by one thread in place.
constexpr uint64_t kSmallNode = 16;

// Per run of equal hashes: its ends sorted in place by StarLess when they
// are at most kSmallNode ends of one node; else every end of the run
// flagged for the shared sort.
template <Composition mode>
__global__ void small_nodes_kernel(Star* stars, const uint64_t* keys, uint64_t count,
                                   uint8_t* big) {
    const StarLess<mode> less;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (i > 0 && keys[i - 1] == keys[i]) continue;
        uint64_t end = i + 1;
        bool one_node = true;
        while (end < count && keys[end] == keys[i]) {
            one_node = one_node && same_node(stars[i], stars[end]);
            ++end;
        }
        if (!one_node || end - i > kSmallNode) {
            for (uint64_t e = i; e < end; ++e) big[e] = 1;
            continue;
        }
        for (uint64_t a = i + 1; a < end; ++a) {
            const Star v = stars[a];
            uint64_t b = a;
            for (; b > i && less(v, stars[b - 1]); --b) stars[b] = stars[b - 1];
            stars[b] = v;
        }
    }
}

// An end of a large (or hash-sharing) node with its hash, for the shared
// sort: by hash, so every run of equal hashes keeps its positions, then by
// StarLess.
struct KeyedStar {
    uint64_t key;
    Star star;
};
template <Composition mode>
struct KeyedLess {
    __device__ bool operator()(const KeyedStar& a, const KeyedStar& b) const {
        if (a.key != b.key) return a.key < b.key;
        return StarLess<mode>{}(a.star, b.star);
    }
};

__global__ void keyed_kernel(const Star* stars, const uint64_t* keys, const uint64_t* at,
                             uint64_t count, KeyedStar* out) {
    for (uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < count;
         t += uint64_t(gridDim.x) * blockDim.x)
        out[t] = {keys[at[t]], stars[at[t]]};
}

__global__ void scatter_kernel(const KeyedStar* in, const uint64_t* at, uint64_t count,
                               Star* stars) {
    for (uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < count;
         t += uint64_t(gridDim.x) * blockDim.x)
        stars[at[t]] = in[t].star;
}

}  // namespace

int star_chunk_end(const Lines& runs, const uint64_t* list, uint64_t count, uint64_t position,
                     uint64_t* word, Workspace& ws, uint64_t& end) {
    boundary_kernel<<<1, 1, 0, ws.stream>>>(list, count, runs, position, word);
    ++ws.launches;
    if (auto error = cudaGetLastError(); error != cudaSuccess) return int(error);
    ws.download(&end, word, sizeof(uint64_t));
    return 0;
}

// The ends of the listed runs (star_of) with each node's ends together, in
// StarLess order within the node (the nodes in hash order, which nothing
// reads: sector sums restart at every node and are kept per run): a radix
// sort of the ends' numbers by node hash, the ends made in that order,
// each small node then sorted by one thread, and the ends of large nodes
// and of nodes that share a hash merge sorted together by (hash,
// StarLess). The sorted ends are allocated in `keep`.
template <Composition mode>
static int sort_stars_impl(const Lines& runs, const uint64_t* list, uint64_t count, Scope& keep,
                            Workspace& ws, Star*& sorted) {
    const auto stream = ws.stream;
    const uint64_t ends = 2 * count;
    sorted = keep.get<Star>(ends);
    Scope scope(ws);
    cub::DoubleBuffer<uint64_t> keys(scope.get<uint64_t>(ends), scope.get<uint64_t>(ends));
    cub::DoubleBuffer<uint32_t> index(scope.get<uint32_t>(ends), scope.get<uint32_t>(ends));
    hash_kernel<<<grid(ends, kThreads), kThreads, 0, stream>>>(runs, list, ends, keys.Current(),
                                                               index.Current());
    ++ws.launches;
    if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, index, int64_t(ends), 0, 64,
                                                   stream);
        }))
        return s;
    gather_kernel<<<grid(ends, kThreads), kThreads, 0, stream>>>(runs, list, index.Current(),
                                                                 ends, sorted);
    ++ws.launches;
    auto* big = scope.get<uint8_t>(ends);
    if (auto e = cudaMemsetAsync(big, 0, ends, stream); e != cudaSuccess) return int(e);
    small_nodes_kernel<mode><<<grid(ends, kThreads), kThreads, 0, stream>>>(sorted, keys.Current(),
                                                                      ends, big);
    ++ws.launches;
    // The free key buffer holds the positions of the flagged ends.
    auto* at = keys.Alternate();
    auto* counter = scope.get<uint64_t>(1);
    uint64_t flagged = 0;
    const cuda::counting_iterator<uint64_t> first{0};
    if (int s = segments::select_flagged(first, big, ends, at, counter, ws, flagged)) return s;
    if (!flagged) return 0;
    Scope shared(ws);
    auto* keyed = shared.get<KeyedStar>(flagged);
    keyed_kernel<<<grid(flagged, kThreads), kThreads, 0, stream>>>(sorted, keys.Current(), at,
                                                                   flagged, keyed);
    ++ws.launches;
    if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceMergeSort::SortKeys(temp, bytes, keyed, int64_t(flagged),
                                                  KeyedLess<mode>{}, stream);
        }))
        return s;
    scatter_kernel<<<grid(flagged, kThreads), kThreads, 0, stream>>>(keyed, at, flagged,
                                                                     sorted);
    ++ws.launches;
    return int(cudaGetLastError());
}

int sort_stars(const Lines& runs, const uint64_t* list, uint64_t count, Composition mode, Scope& keep,
               Workspace& ws, Star*& sorted) {
    if (mode == Composition::kOperandSides)
        return sort_stars_impl<Composition::kOperandSides>(runs, list, count, keep, ws, sorted);
    return sort_stars_impl<Composition::kWeighted>(runs, list, count, keep, ws, sorted);
}

}  // namespace cugeo_geometry_cuda::region_union::detail
