// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "convex_hulls.h"

#include "../../geometry/monotone_hull.cuh"
#include "primitives.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/version.cuh>

static_assert(CUB_VERSION >= 300300 && CUB_VERSION < 400000,
              "the convex hull pass requires CCCL >=3.3,<4");
#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "The convex hull pass forbids CUB debug synchronization"
#endif

namespace cugeo_geometry_cuda::segments {
namespace {

namespace monotone_hull = cugeo_geometry_cuda::geometry::monotone_hull;

constexpr uint64_t kAlignment = 256;

struct Coordinates {
    const double* xs;
    const double* ys;
    __device__ double x(uint64_t position) const { return xs[position]; }
    __device__ double y(uint64_t position) const { return ys[position]; }
};

// A block's lower and upper chain lengths.
struct Lengths {
    uint64_t lower, upper;
};

// A merge keeps chain[0, keep) of its left block and chain[skip, length)
// of its right block.
struct Cut {
    uint64_t lower_keep, lower_skip, upper_keep, upper_skip;
};

// Items and chunks: of one segment, or summed over segments.
struct Span {
    uint64_t items, chunks;
};

struct SpanSum {
    __host__ __device__ Span operator()(const Span& a, const Span& b) const {
        return {a.items + b.items, a.chunks + b.chunks};
    }
};

// The segments that merge at a level: the first `segments` of the merge
// order, holding `span` items and chunks.
struct Active {
    uint64_t segments;
    Span span;
};

// Chunk c of a segment is its positions [c * chunk, (c + 1) * chunk); at
// merge level l a block is 2^l consecutive chunks, its chains stored from
// its first position in the buffers of parity l % 2 and its lengths and
// distinct count at its first chunk. A segment of k chunks merges at the
// levels l with 2^l < k, so its chains end in parity levels(k) % 2. The
// merge order lists the segments by that level count, most first, so the
// segments merging at a level are a prefix of it; spans[i] is the items
// and chunks of the order's segments before the i-th.
struct Work {
    const double* x;
    const double* y;
    const uint64_t* begins;
    const uint64_t* ends;
    uint64_t segments;
    uint64_t items;
    uint64_t chunk;
    uint64_t* lower[2];
    uint64_t* upper[2];
    uint64_t* chunk_offsets;
    Lengths* lengths[2];
    Cut* cuts;
    uint64_t* distinct;
    monotone_hull::RingOrder* orders;
    uint8_t* merge_levels[2];
    uint64_t* merge_order[2];
    Span* spans;
    Active* active;
    uint64_t* ring;
    HullCounts* counts;

    __device__ Coordinates points() const { return {x, y}; }
    __device__ uint64_t chunks(uint64_t segment) const {
        return chunk_offsets[segment + 1] - chunk_offsets[segment];
    }
    // The index in the merge order of the segment holding the t-th item
    // (Chunks false) or chunk (Chunks true) of the order's first `count`.
    template <bool Chunks>
    __device__ uint64_t ordered_at(uint64_t count, uint64_t t) const {
        return first_at_least(0, count, t + 1, [&](uint64_t i) {
                   return Chunks ? spans[i].chunks : spans[i].items;
               }) -
               1;
    }
};

__host__ __device__ uint64_t levels(uint64_t chunks) {
    uint64_t level = 0;
    while (level < 64 && (uint64_t(1) << level) < chunks) ++level;
    return level;
}

// The merge order's keys and values: each segment's level count and index.
__global__ void merge_keys(Work w) {
    for (uint64_t s = thread_index(); s < w.segments; s += thread_count()) {
        w.merge_levels[0][s] = uint8_t(levels(w.chunks(s)));
        w.merge_order[0][s] = s;
    }
}

// Each segment's span in the merge order, then spans[segments] zero, for
// the exclusive scan.
__global__ void merge_spans(Work w, const uint64_t* order) {
    for (uint64_t i = thread_index(); i <= w.segments; i += thread_count()) {
        if (i == w.segments) {
            w.spans[i] = {0, 0};
            continue;
        }
        const uint64_t s = order[i];
        w.spans[i] = {w.ends[s] - w.begins[s], w.chunks(s)};
    }
}

// One thread per level below `merges`: the segments that merge at it,
// those whose level count exceeds it.
__global__ void merge_active(Work w, const uint8_t* levels_sorted, uint64_t merges) {
    for (uint64_t level = thread_index(); level < merges; level += thread_count()) {
        const uint64_t count = first_at_least(0, w.segments, 1, [&](uint64_t i) {
            return levels_sorted[i] > level ? uint64_t(0) : uint64_t(1);
        });
        w.active[level] = {count, w.spans[count]};
    }
}

__global__ void chunk_counts(Work w) {
    for (uint64_t s = thread_index(); s <= w.segments; s += thread_count()) {
        if (s == w.segments) {
            w.chunk_offsets[s] = 0;
            continue;
        }
        const uint64_t n = w.ends[s] - w.begins[s];
        w.chunk_offsets[s] = n / w.chunk + (n % w.chunk != 0);
        if (n == 0) w.counts[s] = {0, 0, 0};
    }
}

// One thread per chunk: its lower and upper chains. A segment of one chunk
// is finished here: its ring and counts.
__global__ void chunk_chains(Work w) {
    const auto p = w.points();
    const uint64_t total = w.chunk_offsets[w.segments];
    for (uint64_t g = thread_index(); g < total; g += thread_count()) {
        const uint64_t s = last_at_most(w.chunk_offsets, w.segments, g);
        const uint64_t first = w.begins[s];
        const uint64_t begin = first + (g - w.chunk_offsets[s]) * w.chunk;
        const uint64_t end = w.ends[s] - begin < w.chunk ? w.ends[s] : begin + w.chunk;
        uint64_t distinct = 0;
        auto* lower = w.lower[0] + begin;
        auto* upper = w.upper[0] + begin;
        const uint64_t m = monotone_hull::half_chain<1>(p, first, begin, end, lower, &distinct);
        const uint64_t r = monotone_hull::half_chain<-1>(p, first, begin, end, upper, &distinct);
        w.lengths[0][g] = {m, r};
        w.distinct[g] = distinct;
        if (w.chunks(s) != 1) continue;
        const monotone_hull::RingOrder order{monotone_hull::lowest(p, lower, m), m, r};
        order.write(lower, upper, w.ring + first + s);
        w.counts[s] = {order.vertices(), distinct, order.lower_slot(0)};
    }
}

// One warp per block of a merging segment that starts a pair at level
// `level`: the cuts of the
// merge of the pair's chains, the merged lengths and distinct count. A last
// block without a partner keeps its chains.
__global__ void merge_bridges(Work w, uint64_t level) {
    const auto p = w.points();
    const unsigned lane = threadIdx.x & 31;
    const uint64_t width = uint64_t(1) << level, in = level & 1, out = in ^ 1;
    const Active active = w.active[level];
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t t = thread_index() >> 5; t < active.span.chunks; t += warps) {
        const uint64_t i = w.ordered_at<true>(active.segments, t);
        const uint64_t s = w.merge_order[1][i];
        const uint64_t c = t - w.spans[i].chunks, k = w.chunks(s);
        if (c % (2 * width) != 0) continue;
        const uint64_t g = w.chunk_offsets[s] + c;
        const Lengths a = w.lengths[in][g];
        if (c + width >= k) {
            if (lane == 0) {
                w.cuts[g] = {a.lower, 0, a.upper, 0};
                w.lengths[out][g] = a;
            }
            continue;
        }
        const uint64_t start_a = w.begins[s] + c * w.chunk;
        const uint64_t start_b = start_a + width * w.chunk;
        const Lengths b = w.lengths[in][g + width];
        Cut cut{};
        monotone_hull::warp_bridge<1>(p, w.lower[in] + start_a, a.lower, w.lower[in] + start_b,
                                      b.lower, lane, &cut.lower_keep, &cut.lower_skip);
        monotone_hull::warp_bridge<-1>(p, w.upper[in] + start_a, a.upper, w.upper[in] + start_b,
                                       b.upper, lane, &cut.upper_keep, &cut.upper_skip);
        if (lane != 0) continue;
        w.cuts[g] = cut;
        w.lengths[out][g] = {cut.lower_keep + b.lower - cut.lower_skip,
                             cut.upper_keep + b.upper - cut.upper_skip};
        w.distinct[g] += w.distinct[g + width];
    }
}

// One thread per position of a merging segment: moves what a merge at
// `level` keeps into the other parity, the right block's kept chain after
// the left block's.
__global__ void merge_copy(Work w, uint64_t level) {
    const uint64_t width = uint64_t(1) << level, in = level & 1, out = in ^ 1;
    const Active active = w.active[level];
    for (uint64_t t = thread_index(); t < active.span.items; t += thread_count()) {
        const uint64_t i = w.ordered_at<false>(active.segments, t);
        const uint64_t s = w.merge_order[1][i];
        const uint64_t position = w.begins[s] + (t - w.spans[i].items);
        const uint64_t c = (position - w.begins[s]) / w.chunk;
        const uint64_t left = c - c % (2 * width);
        const uint64_t g = w.chunk_offsets[s] + left;
        const uint64_t start_a = w.begins[s] + left * w.chunk;
        const Cut cut = w.cuts[g];
        if (c < left + width) {
            const uint64_t i = position - start_a;
            if (i < cut.lower_keep) w.lower[out][position] = w.lower[in][position];
            if (i < cut.upper_keep) w.upper[out][position] = w.upper[in][position];
            continue;
        }
        const uint64_t j = position - (start_a + width * w.chunk);
        const Lengths b = w.lengths[in][g + width];
        if (j >= cut.lower_skip && j < b.lower)
            w.lower[out][start_a + cut.lower_keep + j - cut.lower_skip] = w.lower[in][position];
        if (j >= cut.upper_skip && j < b.upper)
            w.upper[out][start_a + cut.upper_keep + j - cut.upper_skip] = w.upper[in][position];
    }
}

// One thread per segment of more than one chunk: its counts, lowest vertex
// and the ring's closing slot.
__global__ void merged_finals(Work w) {
    const auto p = w.points();
    const uint64_t merged = w.active[0].segments;
    for (uint64_t i = thread_index(); i < merged; i += thread_count()) {
        const uint64_t s = w.merge_order[1][i], k = w.chunks(s);
        const uint64_t parity = levels(k) & 1, g = w.chunk_offsets[s];
        const Lengths length = w.lengths[parity][g];
        const auto* lower = w.lower[parity] + w.begins[s];
        const monotone_hull::RingOrder order{monotone_hull::lowest(p, lower, length.lower),
                                             length.lower, length.upper};
        const uint64_t vertices = order.vertices();
        w.orders[s] = order;
        w.counts[s] = {vertices, w.distinct[g], order.lower_slot(0)};
        if (vertices >= 3) w.ring[w.begins[s] + s + vertices] = lower[order.low];
    }
}

// One thread per position of a segment of more than one chunk: the ring
// slots of its lower and upper chain vertices.
__global__ void merged_rings(Work w) {
    const Active active = w.active[0];
    for (uint64_t t = thread_index(); t < active.span.items; t += thread_count()) {
        const uint64_t o = w.ordered_at<false>(active.segments, t);
        const uint64_t s = w.merge_order[1][o];
        const uint64_t position = w.begins[s] + (t - w.spans[o].items);
        const uint64_t parity = levels(w.chunks(s)) & 1, i = position - w.begins[s];
        const monotone_hull::RingOrder order = w.orders[s];
        auto* ring = w.ring + w.begins[s] + s;
        if (i < order.lower) ring[order.lower_slot(i)] = w.lower[parity][position];
        if (i >= 1 && i + 1 < order.upper) ring[order.upper_slot(i)] = w.upper[parity][position];
    }
}

// Byte offsets of the scratch parts.
struct Parts {
    uint64_t chains, chunk_offsets, lengths, cuts, distinct, orders, merge_levels, merge_order,
        spans, active, temp, temp_bytes, bytes;
};

bool add(uint64_t& value, uint64_t more) {
    if (value > UINT64_MAX - more) return false;
    value += more;
    return true;
}

bool mul(uint64_t a, uint64_t b, uint64_t& value) {
    if (a && b > UINT64_MAX / a) return false;
    value = a * b;
    return true;
}

// Appends `count` items of `size` bytes at the next aligned offset.
bool slot(uint64_t& bytes, uint64_t count, uint64_t size, uint64_t& offset) {
    uint64_t extent = 0;
    if (!mul(count, size, extent) || !add(bytes, (kAlignment - bytes % kAlignment) % kAlignment))
        return false;
    offset = bytes;
    return add(bytes, extent);
}

int parts_of(uint64_t items, uint64_t segments, uint64_t chunk, Parts* parts) {
    if (chunk == 0 || segments >= uint64_t(INT64_MAX)) return cudaErrorInvalidValue;
    size_t temp = 0, sort = 0, scan = 0;
    if (const auto status = cub::DeviceScan::ExclusiveSum(
            nullptr, temp, static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
            int64_t(segments + 1)))
        return int(status);
    cub::DoubleBuffer<uint8_t> keys(nullptr, nullptr);
    cub::DoubleBuffer<uint64_t> values(nullptr, nullptr);
    if (const auto status = cub::DeviceRadixSort::SortPairsDescending(
            nullptr, sort, keys, values, int64_t(segments), 0, 8))
        return int(status);
    if (const auto status = cub::DeviceScan::ExclusiveScan(
            nullptr, scan, static_cast<Span*>(nullptr), static_cast<Span*>(nullptr), SpanSum{},
            Span{0, 0}, int64_t(segments + 1)))
        return int(status);
    temp = temp > sort ? temp : sort;
    temp = temp > scan ? temp : scan;
    uint64_t chunks = items / chunk;
    if (!add(chunks, segments)) return -1;
    Parts r{};
    uint64_t bytes = 0;
    if (!slot(bytes, items, 4 * sizeof(uint64_t), r.chains) ||
        !slot(bytes, segments + 1, sizeof(uint64_t), r.chunk_offsets) ||
        !slot(bytes, chunks, 2 * sizeof(Lengths), r.lengths) ||
        !slot(bytes, chunks, sizeof(Cut), r.cuts) ||
        !slot(bytes, chunks, sizeof(uint64_t), r.distinct) ||
        !slot(bytes, segments, sizeof(monotone_hull::RingOrder), r.orders) ||
        !slot(bytes, segments, 2, r.merge_levels) ||
        !slot(bytes, segments, 2 * sizeof(uint64_t), r.merge_order) ||
        !slot(bytes, segments + 1, sizeof(Span), r.spans) ||
        !slot(bytes, 64, sizeof(Active), r.active) || !slot(bytes, temp, 1, r.temp))
        return -1;
    r.temp_bytes = temp;
    r.bytes = bytes;
    *parts = r;
    return 0;
}

}  // namespace

int hull_chunk(uint64_t* chunk) {
    int device = 0, warp = 0;
    if (const auto status = cudaGetDevice(&device)) return int(status);
    if (const auto status = cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, device))
        return int(status);
    if (warp <= 0) return int(cudaErrorInvalidConfiguration);
    *chunk = uint64_t(warp);
    return 0;
}

int convex_hulls_scratch(uint64_t items, uint64_t segments, uint64_t chunk, uint64_t* bytes) {
    Parts parts{};
    if (const int status = parts_of(items, segments, chunk, &parts)) return status;
    *bytes = parts.bytes;
    return 0;
}

int convex_hulls(const double* x, const double* y, const uint64_t* begins, const uint64_t* ends,
                 uint64_t segments, uint64_t items, uint64_t longest, uint64_t chunk,
                 uint64_t* ring, HullCounts* counts, void* scratch, uint64_t scratch_bytes,
                 cudaStream_t stream, uint64_t* launches, uint64_t* primitive_calls) {
    if (segments == 0) return 0;
    Parts parts{};
    if (const int status = parts_of(items, segments, chunk, &parts)) return status;
    if (scratch_bytes < parts.bytes || !scratch) return int(cudaErrorInvalidValue);
    auto* base = static_cast<uint8_t*>(scratch);
    auto* chains = reinterpret_cast<uint64_t*>(base + parts.chains);
    auto* lengths = reinterpret_cast<Lengths*>(base + parts.lengths);
    const uint64_t chunks = items / chunk + segments;
    Work w{x,
           y,
           begins,
           ends,
           segments,
           items,
           chunk,
           {chains, chains + items},
           {chains + 2 * items, chains + 3 * items},
           reinterpret_cast<uint64_t*>(base + parts.chunk_offsets),
           {lengths, lengths + chunks},
           reinterpret_cast<Cut*>(base + parts.cuts),
           reinterpret_cast<uint64_t*>(base + parts.distinct),
           reinterpret_cast<monotone_hull::RingOrder*>(base + parts.orders),
           {base + parts.merge_levels, base + parts.merge_levels + segments},
           {reinterpret_cast<uint64_t*>(base + parts.merge_order),
            reinterpret_cast<uint64_t*>(base + parts.merge_order) + segments},
           reinterpret_cast<Span*>(base + parts.spans),
           reinterpret_cast<Active*>(base + parts.active),
           ring,
           counts};
    chunk_counts<<<grid(segments + 1), kThreads, 0, stream>>>(w);
    ++*launches;
    if (const auto status = cudaGetLastError()) return int(status);
    size_t temp = parts.temp_bytes;
    if (const auto status = cub::DeviceScan::ExclusiveSum(base + parts.temp, temp, w.chunk_offsets,
                                                          w.chunk_offsets, int64_t(segments + 1),
                                                          stream))
        return int(status);
    ++*primitive_calls;
    chunk_chains<<<grid(chunks), kThreads, 0, stream>>>(w);
    ++*launches;
    if (const auto status = cudaGetLastError()) return int(status);
    const uint64_t merges = levels(longest / chunk + (longest % chunk != 0));
    if (merges == 0) return 0;
    merge_keys<<<grid(segments), kThreads, 0, stream>>>(w);
    ++*launches;
    if (const auto status = cudaGetLastError()) return int(status);
    cub::DoubleBuffer<uint8_t> keys(w.merge_levels[0], w.merge_levels[1]);
    cub::DoubleBuffer<uint64_t> values(w.merge_order[0], w.merge_order[1]);
    temp = parts.temp_bytes;
    if (const auto status = cub::DeviceRadixSort::SortPairsDescending(
            base + parts.temp, temp, keys, values, int64_t(segments), 0, 8, stream))
        return int(status);
    ++*primitive_calls;
    // The kernels read the order from merge_order[1] and merge_levels[1].
    if (values.selector == 0) {
        if (const auto status = cudaMemcpyAsync(w.merge_order[1], values.Current(),
                                                segments * sizeof(uint64_t),
                                                cudaMemcpyDeviceToDevice, stream))
            return int(status);
        if (const auto status = cudaMemcpyAsync(w.merge_levels[1], keys.Current(), segments,
                                                cudaMemcpyDeviceToDevice, stream))
            return int(status);
    }
    merge_spans<<<grid(segments + 1), kThreads, 0, stream>>>(w, w.merge_order[1]);
    ++*launches;
    if (const auto status = cudaGetLastError()) return int(status);
    temp = parts.temp_bytes;
    if (const auto status = cub::DeviceScan::ExclusiveScan(base + parts.temp, temp, w.spans,
                                                           w.spans, SpanSum{}, Span{0, 0},
                                                           int64_t(segments + 1), stream))
        return int(status);
    ++*primitive_calls;
    merge_active<<<1, 64, 0, stream>>>(w, w.merge_levels[1], merges);
    ++*launches;
    if (const auto status = cudaGetLastError()) return int(status);
    for (uint64_t level = 0; level < merges; ++level) {
        merge_bridges<<<grid(chunks, kThreads / 32), kThreads, 0, stream>>>(w, level);
        merge_copy<<<grid(items), kThreads, 0, stream>>>(w, level);
        *launches += 2;
        if (const auto status = cudaGetLastError()) return int(status);
    }
    merged_finals<<<grid(segments), kThreads, 0, stream>>>(w);
    merged_rings<<<grid(items), kThreads, 0, stream>>>(w);
    *launches += 2;
    return int(cudaGetLastError());
}

}  // namespace cugeo_geometry_cuda::segments
