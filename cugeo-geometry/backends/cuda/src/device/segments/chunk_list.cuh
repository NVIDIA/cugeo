// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: ChunkList, the items of a pass too long for one thread each, split
// into kChunkPoints-point chunks for a warp each: the pass lists every such
// item with its points by one atomic add to a word that counts the listed
// items (high bits) and their chunks (low bits), so each item gets its slot
// and its first chunk together, both ascending in slot order, and a warp
// finds its chunk's item by a search of the first chunks.
// Does not own: which items are long or what a chunk's warp does (the
// passes), or device memory policy (a Workspace).

#include "ring_facts.cuh"
#include "primitives.cuh"

#include <stdint.h>

namespace cugeo_geometry_cuda::segments {

struct ChunkList {
    uint64_t* item = nullptr;         // capacity: the listed items
    uint64_t* points = nullptr;       // capacity: each listed item's points
    uint64_t* first_chunk = nullptr;  // capacity: each listed item's first chunk
    uint64_t* word = nullptr;         // device: listed << shift | their chunks
    uint64_t capacity = 0;            // bounds the items listed
    uint64_t chunks = 0;              // bounds their chunks: a grid size
    uint32_t shift = 0;
};

// A list from the workspace with none listed, for at most `capacity` items
// of at most `points` points in all, which the pass proves (listing more is
// out of bounds), whose memory is released when the owner goes out of
// scope. Construction fails through Workspace::fail with
// cudaErrorMemoryAllocation, a capacity failure, before it allocates, when
// the capacity and the chunk bound do not fit one 64-bit word together (more
// than about 2^37 points), and with the status of the zeroing, after
// releasing what it allocated, when the zeroing cannot be queued.
class ScopedChunkList {
  public:
    ScopedChunkList(uint64_t capacity, uint64_t points, Workspace& workspace);
    ~ScopedChunkList() { workspace_.release(list_.item); }
    ScopedChunkList(const ScopedChunkList&) = delete;
    ScopedChunkList& operator=(const ScopedChunkList&) = delete;
    const ChunkList& list() const { return list_; }

  private:
    Workspace& workspace_;
    ChunkList list_;
};

#ifdef __CUDACC__
__device__ __forceinline__ void list_item(const ChunkList& list, uint64_t item, uint64_t points) {
    const uint64_t add = (uint64_t(1) << list.shift) | chunks_of(points);
    const uint64_t old = atomicAdd(reinterpret_cast<unsigned long long*>(list.word),
                                   static_cast<unsigned long long>(add));
    const uint64_t j = old >> list.shift;
    list.item[j] = item;
    list.points[j] = points;
    list.first_chunk[j] = old & ((uint64_t(1) << list.shift) - 1);
}

// The items listed and their chunks, once the listing pass has ended.
struct Listed {
    uint64_t items, chunks;
};
__device__ __forceinline__ Listed listed(const ChunkList& list) {
    const uint64_t word = *list.word;
    return {word >> list.shift, word & ((uint64_t(1) << list.shift) - 1)};
}

// Chunk c (below the listed chunks) of the listed items: its item and the
// item's points, its item's first chunk, and its first point,
// kChunkPoints * (c - first_chunk).
struct ListedChunk {
    uint64_t item, points, first_chunk, first;
};
__device__ __forceinline__ ListedChunk listed_chunk(const ChunkList& list, const Listed& all,
                                                    uint64_t c) {
    const uint64_t j = last_at_most(list.first_chunk, all.items, c);
    const uint64_t first_chunk = list.first_chunk[j];
    return {list.item[j], list.points[j], first_chunk, kChunkPoints * (c - first_chunk)};
}
#endif

}  // namespace cugeo_geometry_cuda::segments
