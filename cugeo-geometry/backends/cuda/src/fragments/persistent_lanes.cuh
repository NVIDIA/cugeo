// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "kernel_residency.cuh"
#include "pair_slots.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace cugeo_geometry_cuda::fragments {

// This loop is divergent: only per-thread atomics are valid inside it.
// Full-warp publication collectives must follow its return.
struct PersistentLaneStep {
    // The lane observed the end of the claim domain during this launch.
    bool exhausted;
    // A live Point returned before spending the offered budget. Pair
    // cursors treat this as page backpressure; sinks that never defer treat
    // it as a traversal fault.
    bool stalled;
};

// `start(entry, state)` initializes `state` for the claimed entry (it may
// complete immediately, for example a NULL or EMPTY Point). `advance(budget,
// state)` runs the exact traversal for at most `budget` work units and
// returns the units it debited. `completed` counts Points that reach done
// during this call, each exactly once.
template <class State, class Start, class Advance>
__device__ __forceinline__ PersistentLaneStep run_persistent_lane(
    State& state, uint64_t* next, uint64_t limit, uint64_t work,
    Start&& start, Advance&& advance, uint64_t& completed) {
    uint64_t budget = work;
    while (budget) {
        if (state.done) {
            const auto claimed = reserve_below(next, limit);
            if (claimed == UINT64_MAX) return {true, false};
            --budget;
            start(claimed, state);
            if (state.done) ++completed;
            continue;
        }
        const uint64_t used = advance(budget, state);
        if (state.done)
            ++completed;
        else if (used < budget)
            return {false, true};
        budget -= used < budget ? used : budget;
    }
    return {false, false};
}

// Warp-uniform publication for lane kernels. Every lane kernel walks its
// lanes with a warp-uniform grid stride, so all 32 threads of a warp reach
// these calls together; lanes past the end contribute zero/false.
using LaneWarp = cooperative_groups::thread_block_tile<32>;

// One relaxed fetch_add per call. A same-address CAS loop per warp
// serializes every resident warp of a launch on the counter; instead a wrap
// is detected exactly from the returned prior value (the counter is then
// meaningless, and error 2 -- the checked-overflow code -- fails the
// operation).
__device__ __forceinline__ void add_exact(uint64_t* destination,
                                          uint64_t value, int* error) {
    const auto prior = cugeo_geometry_cuda::cccl::atomic_ref(destination)
                           .fetch_add(value, cuda::std::memory_order_relaxed);
    if (prior > UINT64_MAX - value)
        cugeo_geometry_cuda::cccl::atomic_ref(error).store(2,
                                             cuda::std::memory_order_relaxed);
}

// Publishes the warp's lane-local totals with one atomic when every lane
// proves the 32-lane sum cannot wrap; otherwise each lane publishes its own
// exact value.
__device__ __forceinline__ void publish_lane_total(const LaneWarp& warp,
                                                   uint64_t* destination,
                                                   uint64_t local,
                                                   int* error) {
    const auto safe_lanes = cooperative_groups::reduce(
        warp, unsigned(local <= UINT64_MAX / warp.size()),
        cooperative_groups::plus<unsigned>());
    if (safe_lanes == warp.size()) {
        const auto total = cooperative_groups::reduce(
            warp, local, cooperative_groups::plus<uint64_t>());
        if (!warp.thread_rank() && total) add_exact(destination, total, error);
    } else if (local) {
        add_exact(destination, local, error);
    }
}

__device__ __forceinline__ void publish_lane_pending(const LaneWarp& warp,
                                                     int* flag,
                                                     bool pending) {
    if (warp.any(pending) && !warp.thread_rank())
        cugeo_geometry_cuda::cccl::atomic_ref(flag).store(1, cuda::std::memory_order_relaxed);
}

// Parks every lane on an idle, already-complete state so the first launch
// claims fresh Points.
template <class State>
__global__ void park_persistent_lanes(State* states, uint64_t lanes) {
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < lanes; i += stride) {
        State idle{};
        idle.done = 1;
        states[i] = idle;
    }
}

// Folds one lane kernel's resident-thread capacity (SMs x resident blocks x
// block size) into `*lanes` as a running minimum, so a provider sizes its
// persistent lanes for the least-occupant of the kernels it may launch.
template <class Kernel>
int fold_resident_lanes(Kernel kernel, unsigned threads, uint64_t* lanes) {
    int device = 0, multiprocessors = 0, per_multiprocessor = 0;
    if (const auto status = cudaGetDevice(&device)) return status;
    if (const auto status = cudaDeviceGetAttribute(
            &multiprocessors, cudaDevAttrMultiProcessorCount, device))
        return status;
    if (const auto status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_multiprocessor, kernel, int(threads), 0))
        return status;
    const auto resident =
        uint64_t(multiprocessors) * uint64_t(per_multiprocessor) * threads;
    if (resident < *lanes) *lanes = resident;
    return 0;
}

// The same for a kernel with residency variants: the capacity of the variant
// `residency` launches on the current device.
template <class Kernel, unsigned Count>
int fold_resident_lanes(KernelResidency<Kernel, Count>& residency, uint64_t* lanes) {
    typename KernelResidency<Kernel, Count>::Launch launch{};
    if (const auto status = residency.launch(launch)) return status;
    const auto resident = launch.resident_blocks * residency.threads();
    if (resident < *lanes) *lanes = resident;
    return 0;
}

}  // namespace cugeo_geometry_cuda::fragments
