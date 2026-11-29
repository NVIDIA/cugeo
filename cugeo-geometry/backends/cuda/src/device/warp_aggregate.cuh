// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// All 32 lanes must reach each call together, including false/zero lanes;
// block size must be divisible by 32. Divergent loops need per-thread atomics.
// Each call reconverges at a warp collective before the next publication.
// cub::WarpReduce lacks the per-lane rank needed by claim.

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "../primitives/cccl_policy.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::warp {

namespace cg = cooperative_groups;

using Warp = cg::thread_block_tile<32>;

__device__ __forceinline__ Warp full_warp() {
    return cg::tiled_partition<32>(cg::this_thread_block());
}

// Reserves one slot per participating thread with a single atomic and returns
// this thread's slot (unspecified for non-participants). The slots of one
// call form exactly [base, base + participants), assigned in lane order.
template <typename Counter>
__device__ __forceinline__ unsigned long long claim(const Warp& warp,
                                                    Counter* counter,
                                                    bool participate) {
    static_assert(sizeof(Counter) == sizeof(std::uint64_t),
                  "warp-aggregated counters must be 64-bit");
    static_assert(static_cast<Counter>(-1) > static_cast<Counter>(0),
                  "warp-aggregated counters must be unsigned");
    const unsigned ballot = warp.ballot(participate);
    Counter base = 0;
    if (ballot && !warp.thread_rank())
        base = cugeo_geometry_cuda::cccl::atomic_ref(counter).fetch_add(
            static_cast<Counter>(__popc(ballot)),
            cuda::std::memory_order_relaxed);
    base = warp.shfl(base, 0);
    const unsigned below = ballot & ((1u << warp.thread_rank()) - 1u);
    return static_cast<unsigned long long>(base) +
           static_cast<unsigned long long>(__popc(below));
}

// Adds one per participating thread with at most one atomic per warp.
template <typename Counter>
__device__ __forceinline__ void increment(const Warp& warp, Counter* counter,
                                          bool participate) {
    (void)claim(warp, counter, participate);
}

// Adds the per-thread `value`s with at most one atomic per warp; a zero warp
// total performs no atomic. The caller proves the 32-lane sum cannot wrap.
// With `error` non-null, a wrap of the published global total is detected
// exactly (the update that crosses UINT64_MAX observes a prior value above
// UINT64_MAX - total) and recorded as error 2.
template <typename Counter>
__device__ __forceinline__ void add(const Warp& warp, Counter* counter,
                                    unsigned long long value,
                                    int* error = nullptr) {
    static_assert(sizeof(Counter) == sizeof(std::uint64_t),
                  "warp-aggregated counters must be 64-bit");
    const auto total =
        cg::reduce(warp, value, cg::plus<unsigned long long>());
    if (!warp.thread_rank() && total) {
        const auto old = cugeo_geometry_cuda::cccl::atomic_ref(counter).fetch_add(
            static_cast<Counter>(total), cuda::std::memory_order_relaxed);
        if (error && static_cast<unsigned long long>(old) > ~0ull - total)
            atomicExch(error, 2);
    }
    warp.sync();
}

// Publishes a monotone "some thread still owes work" flag: at most one store
// per warp, and only if some lane asserts `predicate`. The flag is only ever
// set to 1 and is read by the host between launches.
__device__ __forceinline__ void publish_flag(const Warp& warp, int* flag,
                                             bool predicate) {
    if (warp.any(predicate) && !warp.thread_rank())
        cugeo_geometry_cuda::cccl::atomic_ref(flag).store(1, cuda::std::memory_order_relaxed);
    warp.sync();
}

}  // namespace cugeo_geometry_cuda::warp
