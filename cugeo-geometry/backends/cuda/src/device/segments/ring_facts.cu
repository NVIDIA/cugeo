// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the passes of ring_facts.cuh: ring chunks (a scan of their counts),
// a warp per chunk folding its points, a warp per ring folding its chunks
// (and the ring's orientation at its peak), a warp per chunk group, and the
// segmented copy of rings without repeated points.
// Does not own: the facts' meaning to an operation (ring_facts.cuh).
#include "ring_facts.cuh"

#include "primitives.cuh"

namespace cugeo_geometry_cuda::segments {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;

constexpr unsigned kFull = 0xffffffffu;
constexpr int kWarps = kThreads / 32;

using View = RingView;

struct RingPoints {
    View view;
    uint64_t begin;
    __device__ Point operator[](uint64_t i) const { return view.point(begin + i); }
};

__device__ __forceinline__ bool has_nan(Point p) { return isnan(p.x) || isnan(p.y); }

// Full-warp folds (every lane calls them).
__device__ Box warp_box(Box b) {
    for (int o = 16; o; o >>= 1) {
        b = merge(b, Box{__shfl_xor_sync(kFull, b.min_x, o), __shfl_xor_sync(kFull, b.min_y, o),
                         __shfl_xor_sync(kFull, b.max_x, o), __shfl_xor_sync(kFull, b.max_y, o)});
    }
    return b;
}
__device__ Peak warp_peak(Peak p) {
    for (int o = 16; o; o >>= 1) {
        const Peak other{__shfl_xor_sync(kFull, p.y, o), __shfl_xor_sync(kFull, p.x, o),
                         static_cast<uint64_t>(__shfl_xor_sync(
                             kFull, static_cast<unsigned long long>(p.v), o))};
        p = higher_peak(p, other);
    }
    return p;
}

// The longest wanted ring is folded per thread, then per warp (every lane
// of the launch's full warps reaches the fold), one atomic per warp.
__global__ void chunk_count_kernel(View view, uint64_t rings, const uint8_t* wanted,
                                   uint64_t* ring_chunks, unsigned long long* longest) {
    unsigned long long most = 0;
    for (uint64_t r = thread_index(); r < rings; r += thread_count()) {
        if (r == 0) ring_chunks[rings] = 0;
        const uint64_t n = view.end(r) - view.begin(r);
        const bool want = wanted == nullptr || wanted[r];
        ring_chunks[r] = want ? chunks_of(n) : 0;
        if (want && n > most) most = n;
    }
    if (longest == nullptr) return;
    for (int o = 16; o; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(kFull, most, o);
        if (other > most) most = other;
    }
    if ((threadIdx.x & 31) == 0 && most) atomicMax(longest, most);
}

// A warp per chunk: lane l holds the ring's point 32 c + l. The chunk's box
// and NaN flag cover its points and the next chunk's first; its distinct
// count and peak cover the points it owns. Null NaN and distinct arrays
// are not written. `chunks` sizes the arrays; the chunks are the
// total in ring_chunks[rings].
__global__ void chunk_kernel(View view, uint64_t rings, const uint64_t* ring_chunks,
                             uint64_t chunks, Box identity, Box* chunk_box, uint8_t* chunk_nan,
                             uint64_t* chunk_distinct, Peak* chunk_peak) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    const uint64_t total = ring_chunks[rings];
    for (uint64_t chunk = thread_index() >> 5; chunk < total; chunk += warps) {
        if (chunk == 0 && lane == 0 && chunk_distinct) chunk_distinct[chunks] = 0;
        const uint64_t r = last_at_most(ring_chunks, rings + 1, chunk);
        const uint64_t b = view.begin(r), n = view.end(r) - b;
        const uint64_t i = kChunkPoints * (chunk - ring_chunks[r]) + lane;
        const bool owned = i < n;
        Point p{0.0, 0.0};
        Box box = identity;
        bool nan = false;
        if (owned) {
            p = view.point(b + i);
            box = merge(box, point_box(p.x, p.y));
            nan = has_nan(p);
        }
        if (lane == 31 && i + 1 < n) {
            const Point q = view.point(b + i + 1);
            box = merge(box, point_box(q.x, q.y));
            nan = nan || has_nan(q);
        }
        Point prev{__shfl_up_sync(kFull, p.x, 1), __shfl_up_sync(kFull, p.y, 1)};
        if (lane == 0 && owned && i > 0) prev = view.point(b + i - 1);
        const bool keep = owned && (i == 0 || !planar::same(p, prev));
        Peak peak = owned ? peak_of(p, b + i) : no_peak();
        box = warp_box(box);
        nan = __any_sync(kFull, nan);
        const unsigned kept = __popc(__ballot_sync(kFull, keep));
        peak = warp_peak(peak);
        if (lane == 0) {
            chunk_box[chunk] = box;
            if (chunk_nan) chunk_nan[chunk] = nan;
            if (chunk_distinct) chunk_distinct[chunk] = kept;
            chunk_peak[chunk] = peak;
        }
    }
}

// A warp per ring: the fold of its chunks; lane 0 adds the orientation of
// the stored ring at its peak (counterclockwise_from) and its distinct
// points, unless ccw_out is null. A ring without chunks (unwanted, or
// without points) folds nothing.
__global__ void ring_kernel(View view, uint64_t rings, const uint64_t* ring_chunks,
                            const Box* chunk_box, const uint64_t* chunk_distinct,
                            const Peak* chunk_peak, Box identity, Box* box_out,
                            Peak* peak_out, uint8_t* ccw_out, uint64_t* distinct_out) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t r = thread_index() >> 5; r < rings; r += warps) {
        const uint64_t c0 = ring_chunks[r], c1 = ring_chunks[r + 1];
        Box box = identity;
        Peak peak = no_peak();
        if (c1 > c0) {
            for (uint64_t c = c0 + lane; c < c1; c += 32) {
                box = merge(box, chunk_box[c]);
                peak = higher_peak(peak, chunk_peak[c]);
            }
            box = warp_box(box);
            peak = warp_peak(peak);
        }
        if (lane != 0) continue;
        box_out[r] = box;
        peak_out[r] = peak;
        if (ccw_out == nullptr) continue;
        distinct_out[r] = chunk_distinct[c1] - chunk_distinct[c0];
        const uint64_t b = view.begin(r), n = view.end(r) - b;
        ccw_out[r] = c1 > c0 && n >= 4 && counterclockwise_from(RingPoints{view, b}, n, peak, b);
    }
}

__global__ void group_kernel(const Box* chunk_box, const uint8_t* chunk_nan, uint64_t chunks,
                             uint64_t groups, Box identity, Box* group_box, uint8_t* group_nan) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t g = thread_index() >> 5; g < groups; g += warps) {
        const uint64_t c = kGroupChunks * g + lane;
        Box box = identity;
        bool nan = false;
        if (c < chunks) {
            box = chunk_box[c];
            nan = chunk_nan[c];
        }
        box = warp_box(box);
        nan = __any_sync(kFull, nan);
        if (lane == 0) {
            group_box[g] = box;
            group_nan[g] = nan;
        }
    }
}

// Up to two columns' views and facts, by value for the copy kernel.
struct Sources {
    View view[2];
    const uint64_t* ring_chunks[2];
    const uint64_t* chunk_distinct[2];
};

// Element k of a kernel parameter's array: a select, as indexing it by a
// runtime k copies the array to local memory.
template <class T>
__device__ __forceinline__ T pick(const T (&values)[2], uint32_t k) {
    return k ? values[1] : values[0];
}

__global__ void item_chunks_kernel(Sources sources, const CopyItem* items, uint64_t count,
                                   uint64_t* item_chunks) {
    for (uint64_t j = thread_index(); j < count; j += thread_count()) {
        if (j == 0) item_chunks[count] = 0;
        const CopyItem item = items[j];
        const uint64_t* rc = pick(sources.ring_chunks, item.column);
        item_chunks[j] = item.ring == kNoRing ? 0 : rc[item.ring + 1] - rc[item.ring];
    }
}

// A warp per (item, chunk): a kept point's place is the distinct points of
// the ring's earlier chunks and of the chunk's earlier lanes.
__global__ void copy_kernel(Sources sources, const CopyItem* items, uint64_t count,
                            const uint64_t* item_chunks, double* xy) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t warps = thread_count() >> 5;
    const uint64_t total = item_chunks[count];
    for (uint64_t w = thread_index() >> 5; w < total; w += warps) {
        const uint64_t j = last_at_most(item_chunks, count + 1, w);
        const CopyItem item = items[j];
        const View view = pick(sources.view, item.column);
        const uint64_t first = pick(sources.ring_chunks, item.column)[item.ring];
        const uint64_t local = w - item_chunks[j];
        const uint64_t b = view.begin(item.ring), n = view.end(item.ring) - b;
        const uint64_t i = kChunkPoints * local + lane;
        const bool owned = i < n;
        Point p{0.0, 0.0};
        if (owned) p = view.point(b + i);
        Point prev{__shfl_up_sync(kFull, p.x, 1), __shfl_up_sync(kFull, p.y, 1)};
        if (lane == 0 && owned && i > 0) prev = view.point(b + i - 1);
        const bool keep = owned && (i == 0 || !planar::same(p, prev));
        const unsigned kept = __ballot_sync(kFull, keep);
        if (!keep) continue;
        const uint64_t* distinct = pick(sources.chunk_distinct, item.column);
        const uint64_t rank = distinct[first + local] - distinct[first] +
                              __popc(kept & ((1u << lane) - 1u));
        xy[2 * (item.out + rank)] = p.x;
        xy[2 * (item.out + rank) + 1] = p.y;
    }
}

}  // namespace

int ring_chunks(const RingColumn& column, const uint8_t* wanted, RingFacts& facts, Workspace& ws,
                uint64_t* launches, uint64_t* longest) {
    facts = RingFacts{};
    if (column.stride < 2) return int(cudaErrorInvalidValue);
    const uint64_t rings = column.rings;
    facts.rings = rings;
    auto get = [&](uint64_t bytes) { return ws.allocate(bytes ? bytes : 1); };
    facts.box = static_cast<Box*>(get(rings * sizeof(Box)));
    facts.peak = static_cast<Peak*>(get(rings * sizeof(Peak)));
    facts.ring_chunks = static_cast<uint64_t*>(get((rings + 1) * sizeof(uint64_t)));
    if (rings == 0) return int(cudaMemsetAsync(facts.ring_chunks, 0, sizeof(uint64_t), ws.stream));
    chunk_count_kernel<<<grid(rings), kThreads, 0, ws.stream>>>(
        view_of(column), rings, wanted, facts.ring_chunks,
        reinterpret_cast<unsigned long long*>(longest));
    ++*launches;
    int status = int(cudaGetLastError());
    if (status == 0) status = exclusive_sum(facts.ring_chunks, rings + 1, ws);
    return status;
}

int ring_chunk_facts(const RingColumn& column, const Box& identity, RingFacts& facts,
                     Workspace& ws, uint64_t* launches, Extent extent) {
    if (column.stride < 2) return int(cudaErrorInvalidValue);
    const uint64_t rings = facts.rings;
    if (rings == 0) return 0;
    const View view = view_of(column);
    auto get = [&](uint64_t bytes) { return ws.allocate(bytes ? bytes : 1); };
    int status = 0;
    const uint64_t chunks = facts.chunks;
    const bool all = extent == Extent::kAll;
    facts.chunk_box = static_cast<Box*>(get(chunks * sizeof(Box)));
    auto* chunk_peak = static_cast<Peak*>(get(chunks * sizeof(Peak)));
    if (all) {
        facts.ccw = static_cast<uint8_t*>(get(rings));
        facts.distinct = static_cast<uint64_t*>(get(rings * sizeof(uint64_t)));
        facts.groups = (chunks + kGroupChunks - 1) / kGroupChunks;
        facts.chunk_nan = static_cast<uint8_t*>(get(chunks));
        facts.chunk_distinct = static_cast<uint64_t*>(get((chunks + 1) * sizeof(uint64_t)));
        facts.group_box = static_cast<Box*>(get(facts.groups * sizeof(Box)));
        facts.group_nan = static_cast<uint8_t*>(get(facts.groups));
    }
    if (chunks) {
        chunk_kernel<<<grid(chunks, kWarps), kThreads, 0, ws.stream>>>(
            view, rings, facts.ring_chunks, chunks, identity, facts.chunk_box, facts.chunk_nan,
            facts.chunk_distinct, chunk_peak);
        ++*launches;
        status = int(cudaGetLastError());
    } else if (all) {
        status = int(cudaMemsetAsync(facts.chunk_distinct, 0, sizeof(uint64_t), ws.stream));
    }
    if (status == 0 && all) status = exclusive_sum(facts.chunk_distinct, chunks + 1, ws);
    if (status == 0) {
        ring_kernel<<<grid(rings, kWarps), kThreads, 0, ws.stream>>>(
            view, rings, facts.ring_chunks, facts.chunk_box, facts.chunk_distinct, chunk_peak,
            identity, facts.box, facts.peak, facts.ccw, facts.distinct);
        ++*launches;
        status = int(cudaGetLastError());
    }
    if (status == 0 && facts.groups) {
        group_kernel<<<grid(facts.groups, kWarps), kThreads, 0, ws.stream>>>(
            facts.chunk_box, facts.chunk_nan, chunks, facts.groups, identity, facts.group_box,
            facts.group_nan);
        ++*launches;
        status = int(cudaGetLastError());
    }
    ws.release(chunk_peak);
    if (!all) {
        ws.release(facts.chunk_box);
        facts.chunk_box = nullptr;
    }
    return status;
}

void release(RingFacts& facts, Workspace& ws) {
    for (void* p : {static_cast<void*>(facts.box), static_cast<void*>(facts.peak),
                    static_cast<void*>(facts.ccw), static_cast<void*>(facts.distinct),
                    static_cast<void*>(facts.ring_chunks), static_cast<void*>(facts.chunk_box),
                    static_cast<void*>(facts.chunk_nan), static_cast<void*>(facts.chunk_distinct),
                    static_cast<void*>(facts.group_box), static_cast<void*>(facts.group_nan)})
        if (p != nullptr) ws.release(p);
    facts = RingFacts{};
}

int copy_distinct(const ColumnPair& columns, const CopyItem* items, uint64_t count, double* xy,
                  Workspace& ws, uint64_t* launches) {
    if (count == 0) return 0;
    Sources sources{};
    for (int k = 0; k < 2; ++k) {
        sources.view[k] = view_of(columns.column[k]);
        sources.ring_chunks[k] = columns.facts[k].ring_chunks;
        sources.chunk_distinct[k] = columns.facts[k].chunk_distinct;
    }
    auto* item_chunks = static_cast<uint64_t*>(ws.allocate((count + 1) * sizeof(uint64_t)));
    item_chunks_kernel<<<grid(count), kThreads, 0, ws.stream>>>(sources, items, count,
                                                               item_chunks);
    ++*launches;
    int status = int(cudaGetLastError());
    // The items' chunk total stays on the device: the grid is sized from the
    // columns' chunks (an estimate; the grid-stride loop covers any total,
    // also a ring that several items copy, and none).
    const uint64_t chunks = columns.facts[0].chunks + columns.facts[1].chunks;
    if (status == 0) status = exclusive_sum(item_chunks, count + 1, ws);
    if (status == 0) {
        copy_kernel<<<grid(chunks > count ? chunks : count, kWarps), kThreads, 0, ws.stream>>>(
            sources, items, count, item_chunks, xy);
        ++*launches;
        status = int(cudaGetLastError());
    }
    ws.release(item_chunks);
    return status;
}

}  // namespace cugeo_geometry_cuda::segments
