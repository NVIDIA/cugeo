// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_order.h"

#include "../geometry/tree_bounds.cuh"
#include "../geometry/morton_code.h"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

#include <algorithm>

namespace {

constexpr unsigned kThreads = 256;
// 16 quadtree levels: 32-bit Morton keys, two bits per level.
constexpr uint32_t kDepth = 16;

unsigned blocks(uint64_t count) {
    const auto value = count / kThreads + (count % kThreads != 0);
    return static_cast<unsigned>(value > 65535 ? 65535 : value);
}

// 16 bits per axis of a Point's position inside the root box. fp32
// quantization keeps the key off the binary64 pipe; it only has to be
// monotone, because the order never affects results.
__device__ __forceinline__ uint32_t quantize(double value, float minimum,
                                             float scale) {
    const auto cell = (float(value) - minimum) * scale;
    return cell >= 0.f ? static_cast<uint32_t>(fminf(cell, 65535.f)) : 0u;
}

__global__ void morton_keys(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view,
                            uint64_t begin, uint64_t count,
                            uint64_t entry_base, uint32_t* keys,
                            uint32_t* entries) {
    // Root: the prepared BVH root box (union of every region envelope).
    const auto root = cugeo_geometry_cuda::geometry::tree_box(
        static_cast<const cugeo_geometry_cuda::geometry::Box*>(view.tree),
        static_cast<const cugeo_geometry_cuda::geometry::Box*>(view.bounds), view.order,
        view.tree_leaves, 1);
    const auto width = root.xmax - root.xmin, height = root.ymax - root.ymin;
    const float x_scale = width > 0.f && isfinite(width) ? 65536.f / width : 0.f;
    const float y_scale =
        height > 0.f && isfinite(height) ? 65536.f / height : 0.f;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const auto point = begin + i;
        uint32_t key = UINT32_MAX;
        // A present Point in the root's last cell takes the cell beside it,
        // so the NULL and EMPTY key sorts after every present Point.
        const auto slot = points.operand_rows.slot(point);
        if (points.states[slot] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
            key = static_cast<uint32_t>(min(
                cugeo_geometry_cuda::geometry::morton_code::encode(
                    quantize(points.coordinates[4 * slot], root.xmin,
                             x_scale),
                    quantize(points.coordinates[4 * slot + 1], root.ymin,
                             y_scale)),
                uint64_t(UINT32_MAX - 1)));
        keys[i] = key;
        entries[i] = static_cast<uint32_t>(entry_base + i);
    }
}

// Common quadtree levels of sorted keys j and j + capacity. Cell c at level
// L holds more than `capacity` Points iff some window [j, j + capacity]
// inside it has shared[j] >= L, because sorted cells are contiguous.
__global__ void shared_levels(const uint32_t* keys, uint64_t count,
                              uint64_t capacity, uint8_t* shared) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         j + capacity < count; j += stride) {
        const auto difference = keys[j] ^ keys[j + capacity];
        shared[j] = difference ? uint8_t(__clz(difference) / 2)
                               : uint8_t(kDepth);
    }
}

// Position i starts a group iff it starts its leaf: the coarsest cell with
// at most `capacity` Points, one level below the deepest overfull cell
// containing it (the maximum shared level over the windows containing i). A
// still overfull depth-16 cell restarts every `capacity` positions. The first
// NULL or EMPTY Point also starts a group, and its position (the number of
// present Points; `count` when there is no NULL or EMPTY Point) is written to
// `present` when it is non-null.
__global__ void leaf_starts(const uint32_t* keys, uint64_t count,
                            uint64_t capacity, const uint8_t* shared,
                            uint8_t* flags, uint64_t* present) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const bool absent = keys[i] == UINT32_MAX;
        const bool first_absent =
            absent && (i == 0 || keys[i - 1] != UINT32_MAX);
        if (present && first_absent) *present = i;
        if (present && !absent && i == count - 1) *present = count;
        bool start = i == 0 || first_absent;
        if (!start && count > capacity) {
            const auto first = i >= capacity ? i - capacity : 0;
            const auto last =
                i < count - capacity - 1 ? i : count - capacity - 1;
            uint32_t overfull = 0;
            for (auto j = first; j <= last; ++j)
                overfull = max(overfull, uint32_t(shared[j]));
            if (overfull >= kDepth) {
                start = keys[i] != keys[i - 1] || i % capacity == 0;
            } else {
                const auto shift = 2 * (kDepth - overfull - 1);
                start = (keys[i] >> shift) != (keys[i - 1] >> shift);
            }
        }
        flags[i] = start;
    }
}

__global__ void close_starts(uint32_t* starts, const uint64_t* groups,
                             uint64_t count) {
    if (!blockIdx.x && !threadIdx.x)
        starts[*groups] = static_cast<uint32_t>(count);
}

__global__ void append_page(const uint32_t* page_order,
                            const uint32_t* page_starts,
                            const uint64_t* page_groups, uint64_t begin,
                            uint64_t count, uint32_t* order, uint32_t* starts,
                            const uint64_t* groups) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    const auto first = *groups, added = *page_groups;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        order[begin + i] = static_cast<uint32_t>(page_order[i] + begin);
        if (i < added)
            starts[first + i] = static_cast<uint32_t>(page_starts[i] + begin);
    }
}

// Runs after append_page in stream order, so no reader of *groups races it.
__global__ void advance_groups(const uint64_t* page_groups, uint64_t end,
                               uint32_t* starts, uint64_t* groups) {
    if (!blockIdx.x && !threadIdx.x) {
        *groups += *page_groups;
        starts[*groups] = static_cast<uint32_t>(end);
    }
}

cudaError_t sort(void* scratch, size_t& bytes, uint32_t* keys,
                 uint32_t* entries, uint64_t count, bool* flipped,
                 cudaStream_t stream) {
    // Halves hold count + 1 words so either spare half can take the group
    // starts and their closing sentinel.
    cub::DoubleBuffer<uint32_t> key_buffer(keys, keys + count + 1);
    cub::DoubleBuffer<uint32_t> entry_buffer(entries, entries + count + 1);
    const auto status = cub::DeviceRadixSort::SortPairs(
        scratch, bytes, key_buffer, entry_buffer,
        static_cast<int64_t>(count), 0, 2 * kDepth, stream);
    if (flipped) *flipped = key_buffer.selector != 0;
    return status;
}

cudaError_t select(void* scratch, size_t& bytes, const uint8_t* flags,
                   uint32_t* starts, uint64_t* groups, uint64_t count,
                   cudaStream_t stream) {
    return cub::DeviceSelect::Flagged(
        scratch, bytes, thrust::counting_iterator<uint32_t>(0), flags,
        starts, groups, static_cast<int64_t>(count), stream);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_region_order_scratch(uint64_t point_count,
                                                    uint64_t* bytes) {
    if (!bytes || point_count >= UINT32_MAX) return cudaErrorInvalidValue;
    size_t sort_bytes = 0, select_bytes = 0;
    if (const auto status = sort(nullptr, sort_bytes, nullptr, nullptr,
                                 point_count, nullptr, nullptr))
        return status;
    if (const auto status = select(nullptr, select_bytes, nullptr, nullptr,
                                   nullptr, point_count, nullptr))
        return status;
    *bytes = std::max(sort_bytes, select_bytes);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_order(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const cugeo_geometry_cuda_query_domain* domain, uint64_t entry_base, uint32_t capacity,
    uint32_t* keys, uint32_t* entries, void* scratch, uint64_t scratch_bytes,
    uint64_t* groups, uint64_t* present,
    cugeo_geometry_cuda::fragments::PointRegionGroups* out, void* stream) {
    if (!points || !view || !domain || !out || !groups ||
        domain->point_count >= UINT32_MAX || entry_base >= UINT32_MAX ||
        entry_base + domain->point_count >= UINT32_MAX || !capacity ||
        capacity > cugeo_geometry_cuda::fragments::kPointRegionGroupSize)
        return cudaErrorInvalidValue;
    *out = {};
    const auto count = domain->point_count;
    if (!count) return 0;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    morton_keys<<<blocks(count), kThreads, 0, cuda_stream>>>(
        *points, *view, domain->point_begin, count, entry_base, keys,
        entries);
    if (const auto status = cudaGetLastError()) return status;
    bool flipped = false;
    size_t bytes = scratch_bytes;
    if (const auto status = sort(scratch, bytes, keys, entries, count,
                                 &flipped, cuda_stream))
        return status;
    const auto half = count + 1;
    const auto* sorted_keys = flipped ? keys + half : keys;
    auto* starts = flipped ? keys : keys + half;
    const auto* order = flipped ? entries + half : entries;
    auto* shared = reinterpret_cast<uint8_t*>(flipped ? entries : entries + half);
    auto* flags = shared + count;
    shared_levels<<<blocks(count), kThreads, 0, cuda_stream>>>(
        sorted_keys, count, capacity, shared);
    leaf_starts<<<blocks(count), kThreads, 0, cuda_stream>>>(
        sorted_keys, count, capacity, shared, flags, present);
    if (const auto status = cudaGetLastError()) return status;
    bytes = scratch_bytes;
    if (const auto status =
            select(scratch, bytes, flags, starts, groups, count, cuda_stream))
        return status;
    close_starts<<<1, 1, 0, cuda_stream>>>(starts, groups, count);
    if (const auto status = cudaGetLastError()) return status;
    *out = {order, starts, groups, present};
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_order_append(
    const cugeo_geometry_cuda::fragments::PointRegionGroups* page, uint64_t page_begin,
    uint64_t page_count, uint32_t* order, uint32_t* starts, uint64_t* groups,
    void* stream) {
    if (!page || !page->order || !page->starts || !page->count || !order ||
        !starts || !groups || !page_count ||
        page_begin + page_count >= UINT32_MAX)
        return cudaErrorInvalidValue;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    append_page<<<blocks(page_count), kThreads, 0, cuda_stream>>>(
        page->order, page->starts, page->count, page_begin, page_count, order,
        starts, groups);
    if (const auto status = cudaGetLastError()) return status;
    advance_groups<<<1, 1, 0, cuda_stream>>>(page->count,
                                             page_begin + page_count, starts,
                                             groups);
    return cudaGetLastError();
}
