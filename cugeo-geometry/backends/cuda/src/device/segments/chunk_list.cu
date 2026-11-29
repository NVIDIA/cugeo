// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the allocation and the word layout of chunk_list.cuh.
// Does not own: the passes that list items and walk their chunks.
#include "chunk_list.cuh"

namespace cugeo_geometry_cuda::segments {
namespace {

uint32_t bit_width(uint64_t v) {
    uint32_t bits = 0;
    for (; v; v >>= 1) ++bits;
    return bits;
}

}  // namespace

ScopedChunkList::ScopedChunkList(uint64_t capacity, uint64_t points, Workspace& ws)
    : workspace_(ws) {
    // Each listed item has at most one chunk more than its points / 32.
    const uint64_t chunks = points / kChunkPoints + capacity;
    const uint32_t shift = bit_width(chunks);
    if (shift + bit_width(capacity) > 64)
        ws.fail(cudaErrorMemoryAllocation,
                "chunk list: its packed counter of listed items and their chunks cannot hold "
                "the bounds in 64 bits");
    auto* words = static_cast<uint64_t*>(ws.allocate((3 * capacity + 1) * sizeof(uint64_t)));
    list_ = {words, words + capacity, words + 2 * capacity, words + 3 * capacity, capacity,
             chunks, shift};
    if (const auto status = cudaMemsetAsync(list_.word, 0, sizeof(uint64_t), ws.stream)) {
        ws.release(words);
        ws.fail(status, "chunk list: counter initialization failed");
    }
}

}  // namespace cugeo_geometry_cuda::segments
