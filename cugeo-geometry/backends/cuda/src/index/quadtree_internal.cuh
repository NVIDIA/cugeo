// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the helpers shared by the quadtree translation units: overflow-checked
// size arithmetic, the candidate-view checks and the cursor window (defined
// in quadtree_cursor.cu), the windowed code search and the batch operations
// table (defined in quadtree_batch.cu).
// Does not own: the device tree model (quadtree.cuh), the build
// (quadtree_build.cu), the cursors (quadtree_cursor.cu, quadtree_batch.cu).

#include "quadtree.h"
#include "quadtree.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::index::quadtree {

inline bool checked_add(uint64_t lhs, uint64_t rhs, uint64_t* out) noexcept {
    if (!out || lhs > UINT64_MAX - rhs) return false;
    *out = lhs + rhs;
    return true;
}

inline bool checked_mul(uint64_t lhs, uint64_t rhs, uint64_t* out) noexcept {
    if (!out || (rhs && lhs > UINT64_MAX / rhs)) return false;
    *out = lhs * rhs;
    return true;
}

// Candidate-view checks shared by the single-query and batch cursors.
DeviceView device_view(const CandidateIndexView& view) noexcept;
bool valid_payload(const CandidateIndexView& view) noexcept;
bool device_allocation(const void* pointer) noexcept;

// CTAs of the widest single-query cursor page `device` can launch, in
// `ctas` (cursor_grid_detail::cursor_window_ctas over the cursor's kernel):
// 1 to 16. False on a sticky CUDA error, which stays pending.
bool cursor_window_ctas(int32_t device, uint32_t* ctas) noexcept;

__device__ inline uint64_t first_at_least(const uint64_t* codes, uint64_t begin,
                                          uint64_t end, uint64_t needle) {
    return begin + lower_bound(codes + begin, end - begin, needle);
}

// The many-query batch operations installed in the cursor operations table.
extern const CandidateBatchOperations batch_operations;

}  // namespace cugeo_geometry_cuda::index::quadtree
