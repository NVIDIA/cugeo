// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the candidate pairs of a segment index (region_union_index.cuh): a
// walk of the row's tree per sorted position counting, then writing, the
// later segments whose boxes meet the position's own (for_each_later_overlap
// order), and the chunk boundaries that bound how many pairs are held at
// once.
// Does not own: the exact tests a pass applies to a pair
// (region_union_{noding,certify}.cu) or the tree.
#include "region_union_index.cuh"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

// counts[i] for positions i < n, counts[n] = 0.
__global__ void count_kernel(Lines lines, SegmentIndex index, const uint8_t* row_ok,
                             uint64_t* counts) {
    const uint32_t n = index.segments;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i <= n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        if (i == n) {
            counts[n] = 0;
            continue;
        }
        const uint64_t row = lines.row_of(lines.line_of[index.leaf_vertex[i]]);
        uint64_t count = 0;
        if (row_ok == nullptr || row_ok[row])
            for_each_later_overlap(index, row, uint32_t(i), index.leaf_box[i],
                                   [&](uint32_t, uint32_t) { ++count; });
        counts[i] = count;
    }
}

__global__ void write_kernel(Lines lines, SegmentIndex index, const uint8_t* row_ok,
                             const uint64_t* offsets, uint32_t begin, uint32_t end,
                             uint2* pairs) {
    const uint64_t base = offsets[begin];
    for (uint64_t i = begin + uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < end;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t at = offsets[i] - base;
        if (offsets[i + 1] == offsets[i]) continue;
        const uint64_t row = lines.row_of(lines.line_of[index.leaf_vertex[i]]);
        if (row_ok != nullptr && !row_ok[row]) continue;
        for_each_later_overlap(index, row, uint32_t(i), index.leaf_box[i],
                               [&](uint32_t, uint32_t u) { pairs[at++] = {uint32_t(i), u}; });
    }
}

// The last end in (begin, n] with offsets[end] - offsets[begin] <=
// chunk_pairs, or begin + 1 when even that exceeds it; and its pair count.
__global__ void chunk_kernel(const uint64_t* offsets, uint32_t n, uint32_t begin,
                             uint64_t chunk_pairs, uint64_t* out) {
    const uint64_t limit = offsets[begin] + chunk_pairs;
    const uint64_t end = begin + 1 + last_at_most(offsets + begin + 1, n - begin, limit);
    out[0] = end;
    out[1] = offsets[end] - offsets[begin];
}

}  // namespace

int count_pairs(const Lines& lines, const SegmentIndex& index, const uint8_t* row_ok,
                uint64_t* counts, cudaStream_t stream, uint64_t* launches) {
    count_kernel<<<grid(uint64_t(index.segments) + 1, kThreads), kThreads, 0, stream>>>(
        lines, index, row_ok, counts);
    ++*launches;
    return int(cudaGetLastError());
}

int write_pairs(const Lines& lines, const SegmentIndex& index, const uint8_t* row_ok,
                const uint64_t* offsets, uint32_t begin, uint32_t end, uint2* pairs,
                cudaStream_t stream, uint64_t* launches) {
    if (end <= begin) return 0;
    write_kernel<<<grid(end - begin, kThreads), kThreads, 0, stream>>>(lines, index, row_ok,
                                                                       offsets, begin, end, pairs);
    ++*launches;
    return int(cudaGetLastError());
}

int pair_chunk(const uint64_t* offsets, uint32_t positions, uint32_t begin,
               uint64_t chunk_pairs, Workspace& ws, uint32_t& end, uint64_t& count) {
    Scope scope(ws);
    auto* out = scope.get<uint64_t>(2);
    chunk_kernel<<<1, 1, 0, ws.stream>>>(offsets, positions, begin, chunk_pairs, out);
    ++ws.launches;
    if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    uint64_t host[2];
    ws.download(host, out, sizeof(host));
    end = uint32_t(host[0]);
    count = host[1];
    return 0;
}

}  // namespace cugeo_geometry_cuda::region_union::detail
