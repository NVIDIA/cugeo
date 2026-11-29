// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the Morton leaf overlay a prepared index of Point rows retains for
// the nearest cursor's filter-then-refine (contracts/point-region-nearest.md,
// "Filter then refine"): its admission, build, charge and retention.
// Does not own: the kernels (device/nearest_leaves.h) or the strategy choice
// (point_region_nearest_cursor.cpp).

#include "cuda_cpp_internal.hpp"

namespace cugeo_geometry_cuda::cuda_cpp {

// The overlay of `index`, built on its first call from the `present`
// NONEMPTY rows of its prepared `view` and retained, charged to the context,
// until the index is released. Null when the overlay and its build scratch
// do not fit the context's room, or their allocation is refused for
// capacity: a resource-limit decline that keeps nothing. Cancellation and
// device errors propagate.
const NearestLeavesOverlay* nearest_leaves(Context* c, Index* index,
                                           const cugeo_geometry_cuda_prepared_view& view, uint64_t present,
                                           void* cancel, cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
