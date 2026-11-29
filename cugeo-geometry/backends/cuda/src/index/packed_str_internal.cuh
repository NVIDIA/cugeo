// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the helpers shared by the packed STR translation units: the
// immutable publication and its references, size arithmetic and tree shape,
// span and pointer checks, the box overlap test, and declarations of the
// view check, cursor drain, cursor grid width, lifetime hooks
// (packed_str_cursor.cu) and batch operations (packed_str_batch.cu).
// Does not own: build-only helpers (packed_str_build.cuh) or any kernel.

#include "cuda_identity.h"
#include "packed_str.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cugeo_geometry_cuda::index::packed_str_detail {

constexpr std::uint64_t alignment = packed_str_slot_alignment;

struct PackedStrPublication {
    // One base reference belongs to PackedStrIndexStorage. CandidateCursor's
    // common lifetime hooks add references to this same immutable publication,
    // so destroying the external handle cannot invalidate cursor metadata.
    std::atomic<std::uint64_t> references{1};
    PackedStrOwnerOps owner{};
    PackedStrPayload payload{};
};

inline bool retain_publication(PackedStrPublication* publication) noexcept {
    if (!publication) return false;
    auto references = publication->references.load(std::memory_order_acquire);
    while (references && references != UINT64_MAX) {
        if (publication->references.compare_exchange_weak(
                references, references + 1, std::memory_order_acq_rel,
                std::memory_order_acquire))
            return true;
    }
    return false;
}

inline void release_publication(PackedStrPublication* publication) noexcept {
    if (!publication) return;
    if (publication->references.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        publication->owner.release(publication->owner.state);
        delete publication;
    }
}

struct Layout {
    std::uint64_t bytes = 0;

    std::uint64_t slot(std::uint64_t size) {
        if (!size) return 0;
        if (bytes > UINT64_MAX - (alignment - 1))
            throw std::overflow_error("packed STR layout overflow");
        const auto offset = (bytes + alignment - 1) / alignment * alignment;
        if (size > UINT64_MAX - offset)
            throw std::overflow_error("packed STR layout overflow");
        bytes = offset + size;
        return offset;
    }
};

inline std::uint64_t multiply(std::uint64_t a, std::uint64_t b) {
    if (b && a > UINT64_MAX / b)
        throw std::overflow_error("packed STR size overflow");
    return a * b;
}

inline std::uint64_t divide_up(std::uint64_t value, std::uint64_t divisor) {
    return value / divisor + (value % divisor != 0);
}

struct TreeShape {
    std::uint64_t leaves = 0;
    std::uint64_t nodes = 0;
    std::uint64_t depth = 0;
    std::uint64_t stack_slots = 0;
    std::vector<std::uint64_t> level_counts;
};

inline TreeShape tree_shape(std::uint64_t rows) {
    TreeShape result{};
    if (!rows) return result;
    result.leaves = divide_up(rows, packed_str_leaf_capacity);
    packed_str_for_each_level_count(rows, [&](std::uint64_t count) {
        result.level_counts.push_back(count);
        if (result.nodes > UINT64_MAX - count)
            throw std::overflow_error("packed STR node count overflow");
        result.nodes += count;
        ++result.depth;
    });
    result.stack_slots = 1 +
        multiply(packed_str_fanout - 1, result.depth - 1);
    return result;
}

template <class T>
T* at(cugeo_geometry_cuda_primitive_span span, std::uint64_t offset) {
    return span.data
               ? reinterpret_cast<T*>(static_cast<std::uint8_t*>(span.data) +
                                      offset)
               : nullptr;
}

inline bool aligned_pointer(const void* pointer, std::uint64_t align) {
    return !pointer || reinterpret_cast<std::uintptr_t>(pointer) % align == 0;
}

inline bool device_pointer(const void* pointer, std::int32_t expected_device) {
    if (!pointer) return false;
    cudaPointerAttributes attributes{};
    return cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess &&
           attributes.type == cudaMemoryTypeDevice &&
           attributes.device == expected_device;
}

inline bool overlap(cugeo_geometry_cuda_primitive_span a, cugeo_geometry_cuda_primitive_span b) {
    if (!a.bytes || !b.bytes) return false;
    const auto aa = reinterpret_cast<std::uintptr_t>(a.data);
    const auto bb = reinterpret_cast<std::uintptr_t>(b.data);
    // Treat an unrepresentable span as malformed/overlapping; never allow the
    // uintptr addition below to wrap into an apparently disjoint interval.
    if (!aa || !bb || a.bytes > UINTPTR_MAX - aa ||
        b.bytes > UINTPTR_MAX - bb)
        return true;
    return aa < bb + b.bytes && bb < aa + a.bytes;
}

__device__ inline bool present(CandidateBox box) {
    return box.xmin <= box.xmax && box.ymin <= box.ymax;
}

__device__ inline bool overlaps(CandidateBox a, CandidateBox b) {
    return present(a) && present(b) && a.xmin <= b.xmax &&
           a.xmax >= b.xmin && a.ymin <= b.ymax && a.ymax >= b.ymin;
}

// The view check and cursor drain shared by the single-query and batch
// cursors.
bool valid_view(const CandidateIndexView& view);
void destroy(const CandidateIndexView& view, void*, std::uint64_t,
             void* stream_value) noexcept;

// CTAs of the widest single-query cursor page the current device, `device`,
// can launch, in `ctas`: at most 16 and the device's co-resident limit, 1
// without cooperative launch. The build records it in
// PackedStrPayload::cursor_ctas. A failed device or occupancy query that
// leaves the context usable is consumed, so no error stays pending on the
// calling thread, and gives 1 and Success. A sticky error gives DeviceError
// and stays pending, as CUDA keeps a sticky error until the context is
// destroyed.
CandidateStatus cursor_grid_ctas(std::int32_t device,
                                 std::uint32_t* ctas) noexcept;

// Lifetime hooks of every published view.
extern const CandidateViewLifetime lifetime;
// The many-query batch operations installed in the cursor operations table.
extern const CandidateBatchOperations batch_operations;

}  // namespace cugeo_geometry_cuda::index::packed_str_detail
