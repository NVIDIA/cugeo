// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the region-pair passes besides the overlap: the selection's
// distinct source rows (CUB radix sort and unique, or a slot per row), each
// measured once: a warp per ring of the measured rows, then a thread per row
// folds its rings (geometry/region_row_measure.cuh), and the scan that
// validates every pair and writes its row ids, source areas and validities.
// Does not own: span and owner validation, allocation or the overlap areas
// (providers/region_pair_area.cpp composes the overlay operation's
// intersection_areas).

#include "region_pair_area.h"

#include "../geometry/region_row_measure.cuh"
#include "../geometry/region_view.cuh"
#include "segments/primitives.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/std/algorithm>

namespace cugeo_geometry_cuda::pair_area {
namespace {

using geometry::RegionView;
using geometry::RingArea;
using segments::kThreads;
using segments::thread_count;
using segments::thread_index;

__device__ bool measurable(const RegionView& regions, uint64_t row) {
    return row < regions.rows && regions.states[regions.operand_rows.slot(row)] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
}

// A selected row's cache key: the row, clamped to its side's row count (so
// every invalid row of a side shares one key), and, unless both sides are
// one geometry, its side.
__device__ uint64_t row_key(uint64_t row, uint64_t limit, unsigned side) {
    return ((row < limit ? row : limit) << 1) | side;
}

__global__ void keys_kernel(const uint64_t* left_rows, const uint64_t* right_rows,
                            uint64_t count, uint64_t left_limit, uint64_t right_limit,
                            unsigned right_side, uint64_t* keys) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        keys[i] = row_key(left_rows[i], left_limit, 0);
        keys[count + i] = row_key(right_rows[i], right_limit, right_side);
    }
}

// Where a selected row's area lives. Sparse (`distinct` set): one slot per
// distinct selected key, found by binary search. Dense: one slot per row of
// each side (the right side's after the left's), `needed` marking the
// selected rows. A call uses whichever layout is smaller.
struct RowCache {
    const uint64_t* distinct;        // sparse: sorted distinct keys
    const uint64_t* distinct_count;  // sparse
    uint8_t* needed;                 // dense
    uint64_t rows;                   // dense slots
    uint64_t right_offset;           // dense: the first right-side slot
    double* areas;

    __device__ uint64_t slots() const { return distinct ? *distinct_count : rows; }
    __device__ bool selected(uint64_t slot) const { return distinct || needed[slot]; }
    __device__ uint64_t key(uint64_t slot) const {
        if (distinct) return distinct[slot];
        return slot < right_offset ? slot << 1 : ((slot - right_offset) << 1) | 1;
    }
    __device__ uint64_t slot(uint64_t key) const {
        if (!distinct) return (key >> 1) + ((key & 1) ? right_offset : 0);
        return uint64_t(cuda::std::lower_bound(distinct, distinct + *distinct_count, key) -
                        distinct);
    }
};

// Dense layout: marks the measurable selected rows.
__global__ void mark_kernel(RegionView left, RegionView right, const uint64_t* left_rows,
                            const uint64_t* right_rows, uint64_t count, unsigned right_side,
                            RowCache cache) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const uint64_t a = left_rows[i], b = right_rows[i];
        if (measurable(left, a)) cache.needed[cache.slot(a << 1)] = 1;
        if (measurable(right, b)) cache.needed[cache.slot((b << 1) | right_side)] = 1;
    }
}

// starts[slot] = the ring count of the measurable row selected in `slot`
// (else 0) for every slot up to `bound`, the slots the layout holds.
__global__ void ring_counts_kernel(RegionView left, RegionView right, RowCache cache,
                                   uint64_t bound, uint64_t* starts) {
    const uint64_t slots = cache.slots();
    for (uint64_t slot = thread_index(); slot <= bound; slot += thread_count()) {
        uint64_t count = 0;
        if (slot < slots && cache.selected(slot)) {
            const uint64_t key = cache.key(slot);
            const RegionView& regions = (key & 1) ? right : left;
            if (measurable(regions, key >> 1)) {
                const auto rings = geometry::area_rings(regions, key >> 1);
                count = rings.end - rings.begin;
            }
        }
        starts[slot] = count;
    }
}

// ring_area[i] = the area of the measured ring at position i of the scanned
// starts, a warp per ring.
__global__ void __launch_bounds__(kThreads, 6) ring_areas_kernel(RegionView left, RegionView right, RowCache cache, const uint64_t* starts, uint64_t bound, RingArea* ring_area) {
    const unsigned lane = threadIdx.x & 31;
    const uint64_t total = starts[bound];
    const uint64_t warps = thread_count() >> 5;
    for (uint64_t i = thread_index() >> 5; i < total; i += warps) {
        const uint64_t slot = segments::last_at_most(starts, bound, i);
        const uint64_t key = cache.key(slot);
        const RegionView& regions = (key & 1) ? right : left;
        const uint64_t ring = geometry::area_rings(regions, key >> 1).begin + (i - starts[slot]);
        const RingArea area = geometry::warp_region_ring_area(regions, ring, lane);
        if (lane == 0) ring_area[i] = area;
    }
}

// A thread per measurable selected row folds its rings' areas.
__global__ void measure_kernel(RegionView left, RegionView right, RowCache cache,
                               const uint64_t* starts, const RingArea* ring_area) {
    const uint64_t slots = cache.slots();
    for (uint64_t slot = thread_index(); slot < slots; slot += thread_count()) {
        if (!cache.selected(slot)) continue;
        const uint64_t key = cache.key(slot);
        const RegionView& regions = (key & 1) ? right : left;
        if (!measurable(regions, key >> 1)) continue;
        cache.areas[slot] = geometry::row_area(regions, key >> 1, ring_area + starts[slot]);
    }
}

__device__ void record(uint64_t* fault, uint64_t position, FaultKind kind) {
    atomicMin(reinterpret_cast<unsigned long long*>(fault),
              static_cast<unsigned long long>((position << 2) | kind));
}

__global__ void scan_kernel(RegionView left, RegionView right, const uint64_t* left_rows,
                            const uint64_t* right_rows, uint64_t count, unsigned right_side,
                            RowCache cache, Columns out, uint64_t* fault, bool areas_only,
                            int32_t left_srid,int32_t right_srid) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const uint64_t a = left_rows[i], b = right_rows[i];
        out.left_rows[i] = a;
        out.right_rows[i] = b;
        out.overlap[i] = 0.0;
        if (a >= left.rows) {
            record(fault, i, kInvalidLeft);
            continue;
        }
        if (b >= right.rows) {
            record(fault, i, kInvalidRight);
            continue;
        }
        const bool left_present = left.states[left.operand_rows.slot(a)] != CUGEO_GEOMETRY_CUDA_NULL;
        const bool right_present = right.states[right.operand_rows.slot(b)] != CUGEO_GEOMETRY_CUDA_NULL;
        out.area1[i] = measurable(left, a) ? cache.areas[cache.slot(a << 1)] : 0.0;
        out.area2[i] = measurable(right, b) ? cache.areas[cache.slot((b << 1) | right_side)] : 0.0;
        out.area1_validity[i] = left_present;
        out.area2_validity[i] = right_present;
        out.overlap_validity[i] = !areas_only && left_present && right_present;
        // Unary areas need no overlay and no common SRID.
        if (!areas_only && left_present && right_present && (left.row_srid ? left.row_srid[left.operand_rows.slot(a)] : left_srid)!=(right.row_srid ? right.row_srid[right.operand_rows.slot(b)] : right_srid))
            record(fault, i, kCrsMismatch);
    }
}

// The workspace (segments/primitives.cuh) of a select that runs in a given
// temporary-storage slot. With no slot it only sizes: `needed` is the bytes
// the select asks for, and the select does not run. A select that asks for
// more than `capacity` does not run either, which the caller sees as
// needed > capacity.
struct SlotWorkspace {
    void* slot = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
    size_t needed = 0;
    uint64_t primitive_calls = 0;

    void* allocate(uint64_t bytes) {
        if (bytes > needed) needed = bytes;
        return bytes <= capacity ? slot : nullptr;
    }
    void release(void*) {}
};

// The row cache's carve-up of its scratch. Sparse: every selected key, the
// same keys sorted, the distinct count, one area per distinct key (the
// distinct keys overwrite the unsorted ones). Dense: a flag and an area per
// row. Both then hold the ring starts (one per slot and the total), an area
// per ring of the measured sides and CUB's temporary storage.
struct CacheLayout {
    bool dense = false;
    uint64_t keys = 0, sorted = 0, distinct_count = 0, needed = 0, cache = 0, starts = 0,
             ring_area = 0, temp = 0;
    uint64_t bytes = 0, slots = 0;
    size_t temp_bytes = 0;
};

bool checked_add(uint64_t a, uint64_t b, uint64_t& r) { return !__builtin_add_overflow(a, b, &r); }
bool checked_mul(uint64_t a, uint64_t b, uint64_t& r) { return !__builtin_mul_overflow(a, b, &r); }

// Appends `count` items of `size` bytes at an `align`ed offset.
bool slot(uint64_t count, uint64_t size, uint64_t align, uint64_t& total, uint64_t& offset) {
    uint64_t padded = 0, bytes = 0;
    if (!checked_add(total, align - 1, padded)) return false;
    offset = padded / align * align;
    return checked_mul(count, size, bytes) && checked_add(offset, bytes, total);
}

// The largest row count a key clamps to.
uint64_t key_limit(const Pairs& p) { return p.left.rows > p.right.rows ? p.left.rows : p.right.rows; }
// The rows of both sides (one side for a self pair).
uint64_t side_rows(const Pairs& p) { return p.self ? p.left.rows : p.left.rows + p.right.rows; }

// Radix bits that cover every key row_key() forms under `limit`.
int key_bits(uint64_t limit) {
    int bits = 1;
    while (bits < 64 && ((limit << 1) | 1) >> bits) ++bits;
    return bits;
}

// The ring starts, ring areas and CUB temporary storage of a layout of
// `layout.slots` slots, after its other slots.
bool ring_slots(uint64_t rings, size_t temp_bytes, uint64_t& total, CacheLayout& layout) {
    layout.temp_bytes = temp_bytes;
    return slot(layout.slots + 1, 8, 8, total, layout.starts) &&
           slot(rings ? rings : 1, sizeof(RingArea), alignof(RingArea), total,
                layout.ring_area) &&
           slot(temp_bytes, 1, 256, total, layout.temp);
}

size_t scan_bytes(uint64_t slots, cudaError_t& status) {
    size_t bytes = 0;
    if (status == cudaSuccess)
        status = cub::DeviceScan::ExclusiveSum(nullptr, bytes, (uint64_t*)nullptr,
                                               (uint64_t*)nullptr, int64_t(slots + 1));
    return bytes;
}

// Distinct keys are at most every row plus each side's one invalid-row key.
int cache_layout(const Pairs& p, CacheLayout& layout) {
    uint64_t keys = 0, distinct = 0, rings = 0;
    const uint64_t rows = side_rows(p);
    if (p.count > kPositionLimit || !checked_mul(p.count, 2, keys) ||
        !checked_add(rows, 2, distinct) ||
        !checked_add(p.left.rings, p.self ? 0 : p.right.rings, rings))
        return kCacheOverflow;
    if (distinct > keys) distinct = keys;
    const auto items = int64_t(keys);
    size_t sort_bytes = 0;
    SlotWorkspace unique;
    auto status = cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, (uint64_t*)nullptr,
                                                 (uint64_t*)nullptr, items, 0,
                                                 key_bits(key_limit(p)));
    if (status == cudaSuccess)
        status = cudaError_t(segments::select_unique((const uint64_t*)nullptr, keys,
                                                     (uint64_t*)nullptr, (uint64_t*)nullptr,
                                                     unique));
    const size_t sparse_scan = scan_bytes(keys, status);
    const size_t dense_scan = scan_bytes(rows, status);
    if (status != cudaSuccess) return int(status);
    size_t temp_bytes = sort_bytes > unique.needed ? sort_bytes : unique.needed;
    if (sparse_scan > temp_bytes) temp_bytes = sparse_scan;
    uint64_t total = 0;
    layout.slots = keys;
    if (!slot(keys, 8, 8, total, layout.keys) || !slot(keys, 8, 8, total, layout.sorted) ||
        !slot(1, 8, 8, total, layout.distinct_count) ||
        !slot(distinct, 8, 8, total, layout.cache) ||
        !ring_slots(rings, temp_bytes, total, layout))
        return kCacheOverflow;
    layout.bytes = total;
    CacheLayout table;
    table.dense = true;
    table.slots = rows;
    uint64_t dense = 0;
    if (slot(rows, 1, 1, dense, table.needed) && slot(rows, 8, 8, dense, table.cache) &&
        ring_slots(rings, dense_scan, dense, table) && dense <= total) {
        table.bytes = dense;
        layout = table;
    }
    return 0;
}

}  // namespace

int cache_bytes(const Pairs& pairs, uint64_t* bytes) {
    CacheLayout layout;
    const int status = cache_layout(pairs, layout);
    if (status == 0) *bytes = layout.bytes;
    return status;
}

int scan(const Pairs& p, void* cache, uint64_t cache_bytes, const Columns& out, uint64_t* fault,
         bool areas_only, cudaStream_t stream, uint64_t* launches) {
    if (!p.count) return 0;
    CacheLayout layout;
    if (const int status = cache_layout(p, layout)) return status;
    if (cache_bytes < layout.bytes) return int(cudaErrorInvalidValue);
    auto* base = static_cast<uint8_t*>(cache);
    const RegionView left(p.left), right(p.right);
    // A self pair shares its keys between sides, so a row selected on
    // either side is measured once.
    const unsigned right_side = p.self ? 0u : 1u;
    RowCache rows{};
    rows.areas = reinterpret_cast<double*>(base + layout.cache);
    uint64_t slots = 0;
    if (layout.dense) {
        rows.needed = base + layout.needed;
        rows.rows = side_rows(p);
        rows.right_offset = right_side ? p.left.rows : rows.rows;
        slots = rows.rows;
        if (const auto status = cudaMemsetAsync(rows.needed, 0, rows.rows, stream))
            return int(status);
        mark_kernel<<<segments::grid(p.count), kThreads, 0, stream>>>(
            left, right, p.left_rows, p.right_rows, p.count, right_side, rows);
        ++*launches;
    } else {
        auto* keys = reinterpret_cast<uint64_t*>(base + layout.keys);
        auto* sorted = reinterpret_cast<uint64_t*>(base + layout.sorted);
        auto* distinct_count = reinterpret_cast<uint64_t*>(base + layout.distinct_count);
        auto* temp = base + layout.temp;
        const auto items = int64_t(p.count * 2);
        slots = p.count * 2;
        keys_kernel<<<segments::grid(p.count), kThreads, 0, stream>>>(
            p.left_rows, p.right_rows, p.count, p.left.rows, p.right.rows, right_side, keys);
        ++*launches;
        auto temp_bytes = layout.temp_bytes;
        auto status = cub::DeviceRadixSort::SortKeys(temp, temp_bytes, keys, sorted, items, 0,
                                                     key_bits(key_limit(p)), stream);
        if (status == cudaSuccess) {
            SlotWorkspace unique{temp, layout.temp_bytes, stream};
            status = cudaError_t(segments::select_unique(sorted, p.count * 2, keys,
                                                         distinct_count, unique));
            if (status == cudaSuccess && unique.needed > unique.capacity)
                status = cudaErrorInvalidValue;
        }
        if (status != cudaSuccess) return int(status);
        rows.distinct = keys;
        rows.distinct_count = distinct_count;
    }
    auto* starts = reinterpret_cast<uint64_t*>(base + layout.starts);
    auto* ring_area = reinterpret_cast<RingArea*>(base + layout.ring_area);
    const uint64_t rings = p.left.rings + (p.self ? 0 : p.right.rings);
    ring_counts_kernel<<<segments::grid(layout.slots + 1), kThreads, 0, stream>>>(
        left, right, rows, layout.slots, starts);
    auto temp_bytes = layout.temp_bytes;
    if (const auto status = cub::DeviceScan::ExclusiveSum(base + layout.temp, temp_bytes, starts,
                                                          starts, int64_t(layout.slots + 1),
                                                          stream))
        return int(status);
    ring_areas_kernel<<<segments::grid(32 * rings), kThreads, 0, stream>>>(
        left, right, rows, starts, layout.slots, ring_area);
    measure_kernel<<<segments::grid(slots), kThreads, 0, stream>>>(left, right, rows, starts,
                                                                 ring_area);
    scan_kernel<<<segments::grid(p.count), kThreads, 0, stream>>>(
        left, right, p.left_rows, p.right_rows, p.count, right_side, rows, out, fault, areas_only,
        p.left_srid,p.right_srid);
    *launches += 4;
    return int(cudaGetLastError());
}

int ready() {
    cudaFuncAttributes attributes{};
    for (const void* kernel :
         {(const void*)keys_kernel, (const void*)mark_kernel, (const void*)ring_counts_kernel,
          (const void*)ring_areas_kernel, (const void*)measure_kernel, (const void*)scan_kernel}) {
        if (const auto status = cudaFuncGetAttributes(&attributes, kernel)) return int(status);
    }
    return 0;
}

}  // namespace cugeo_geometry_cuda::pair_area
