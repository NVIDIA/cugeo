// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../primitives/cccl_policy.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::fragments {

// Per-thread pair-page slot reservation and Point claims for persistent-lane
// cursors. Both run inside data-dependent traversal loops, where lanes of one
// warp arrive at different times, so warp-aggregated collectives are not
// sound here (see device/warp_aggregate.cuh); each call is one relaxed load
// plus at most one atomicAdd.
//
// The relaxed pre-check makes a full page (or an exhausted domain) cost a
// load rather than an atomic: most resident lanes on a full page hold a
// pending pair and retry every launch. The counter can still overshoot the
// limit by concurrent reservations; every value below the limit is returned
// to exactly one thread, and the provider clamps the page length.
__device__ __forceinline__ uint64_t reserve_below(uint64_t* counter,
                                                  uint64_t limit) {
    if (cugeo_geometry_cuda::cccl::atomic_ref(counter).load(cuda::std::memory_order_relaxed) >=
        limit)
        return UINT64_MAX;
    const auto slot = cugeo_geometry_cuda::cccl::atomic_ref(counter).fetch_add(
        1, cuda::std::memory_order_relaxed);
    return slot < limit ? slot : UINT64_MAX;
}

}  // namespace cugeo_geometry_cuda::fragments
