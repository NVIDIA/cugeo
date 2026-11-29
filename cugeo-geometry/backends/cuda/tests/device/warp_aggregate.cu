// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Every collective requires all 32 lanes; exhausted lanes contribute
// false/zero instead of bypassing publication.

#include "src/device/warp_aggregate.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace warp = cugeo_geometry_cuda::warp;
namespace cg = cooperative_groups;

void expect(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void checked(cudaError_t status, const char* message) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " +
                                 cudaGetErrorString(status));
}

__device__ __forceinline__ bool participates(unsigned pattern, unsigned index) {
    const auto lane = index & 31u;
    switch (pattern) {
        case 0: return true;
        case 1: return lane == 7u;
        case 2: return (lane & 1u) == 0u;
        case 3: return lane < 16u;
        case 4: return false;
        case 5: return (lane % 3u) == 0u;
        case 6: return lane >= 29u;
        default: return (index % 7u) != 0u;
    }
}

__global__ void increment_kernel(unsigned pattern, uint64_t count,
                                 uint64_t* counter) {
    const auto tile = warp::full_warp();
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x -
                         tile.thread_rank();
         base < count; base += uint64_t(gridDim.x) * blockDim.x) {
        const auto i = base + tile.thread_rank();
        warp::increment(tile, counter,
                        i < count && participates(pattern, unsigned(i)));
    }
}

__global__ void claim_kernel(unsigned pattern, uint64_t count,
                             uint64_t* counter, uint64_t* slots) {
    const auto tile = warp::full_warp();
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x -
                         tile.thread_rank();
         base < count; base += uint64_t(gridDim.x) * blockDim.x) {
        const auto i = base + tile.thread_rank();
        const bool in = i < count && participates(pattern, unsigned(i));
        const auto slot = warp::claim(tile, counter, in);
        if (in) slots[i] = slot;
    }
}

// Persistent-lane shape: lane i makes (i % 13) claims, one per iteration of a
// data-dependent loop. The loop runs warp-uniformly to the warp's maximum
// trip count and finished lanes pass `false`.
__global__ void ragged_claim_kernel(uint64_t count, uint64_t* counter,
                                    uint64_t* slots) {
    const auto tile = warp::full_warp();
    const auto i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned trips = i < count ? unsigned(i % 13) : 0u;
    const unsigned warp_trips =
        cg::reduce(tile, trips, cg::greater<unsigned>());
    for (unsigned t = 0; t < warp_trips; ++t) {
        const bool in = t < trips;
        const auto slot = warp::claim(tile, counter, in);
        if (in) slots[i * 13 + t] = slot;
    }
}

__global__ void add_kernel(unsigned pattern, uint64_t count,
                           uint64_t* counter) {
    uint64_t value = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x)
        if (participates(pattern, unsigned(i))) value += i + 1;
    // Every thread reaches this point, as the deferred shape requires.
    warp::add(warp::full_warp(), counter, value);
}

__global__ void checked_add_kernel(uint64_t* counter, uint64_t value,
                                   int* error) {
    warp::add(warp::full_warp(), counter, threadIdx.x ? 0 : value, error);
}

__global__ void flag_kernel(unsigned pattern, uint64_t count, int* flag) {
    bool asserted = false;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x)
        asserted |= participates(pattern, unsigned(i));
    warp::publish_flag(warp::full_warp(), flag, asserted);
}

constexpr unsigned kThreads = 128;
constexpr uint64_t kCount = 4096 - 5;
constexpr unsigned kBlocks = unsigned((kCount + kThreads - 1) / kThreads);

uint64_t expected_participants(unsigned pattern) {
    uint64_t total = 0;
    for (uint64_t i = 0; i < kCount; ++i) {
        const auto lane = unsigned(i) & 31u;
        bool in = false;
        switch (pattern) {
            case 0: in = true; break;
            case 1: in = lane == 7u; break;
            case 2: in = (lane & 1u) == 0u; break;
            case 3: in = lane < 16u; break;
            case 4: in = false; break;
            case 5: in = (lane % 3u) == 0u; break;
            case 6: in = lane >= 29u; break;
            default: in = (unsigned(i) % 7u) != 0u; break;
        }
        if (in) ++total;
    }
    return total;
}

uint64_t expected_sum(unsigned pattern) {
    uint64_t total = 0;
    for (uint64_t i = 0; i < kCount; ++i) {
        const auto lane = unsigned(i) & 31u;
        bool in = false;
        switch (pattern) {
            case 0: in = true; break;
            case 1: in = lane == 7u; break;
            case 2: in = (lane & 1u) == 0u; break;
            case 3: in = lane < 16u; break;
            case 4: in = false; break;
            case 5: in = (lane % 3u) == 0u; break;
            case 6: in = lane >= 29u; break;
            default: in = (unsigned(i) % 7u) != 0u; break;
        }
        if (in) total += i + 1;
    }
    return total;
}

void aggregated_increment_matches_thread_counts() {
    uint64_t* counter = nullptr;
    checked(cudaMalloc(&counter, sizeof(uint64_t)), "counter allocation");
    for (unsigned pattern = 0; pattern < 8; ++pattern) {
        // A nonzero seed proves the primitive adds to, and does not overwrite,
        // the existing value -- these counters accumulate across launches.
        const uint64_t seed = 1000 + pattern;
        checked(cudaMemcpy(counter, &seed, sizeof(uint64_t),
                           cudaMemcpyHostToDevice),
                "counter seed");
        increment_kernel<<<kBlocks, kThreads>>>(pattern, kCount, counter);
        checked(cudaDeviceSynchronize(), "increment launch");
        uint64_t observed = 0;
        checked(cudaMemcpy(&observed, counter, sizeof(uint64_t),
                           cudaMemcpyDeviceToHost),
                "counter readback");
        expect(observed == seed + expected_participants(pattern),
               "warp::increment publishes one per participating thread");
    }
    checked(cudaFree(counter), "counter release");
}

void claimed_slots_are_unique_and_contiguous() {
    uint64_t* counter = nullptr;
    uint64_t* slots = nullptr;
    checked(cudaMalloc(&counter, sizeof(uint64_t)), "counter allocation");
    checked(cudaMalloc(&slots, kCount * sizeof(uint64_t)), "slot allocation");
    std::vector<uint64_t> host(kCount);
    for (unsigned pattern = 0; pattern < 8; ++pattern) {
        const uint64_t seed = 17 * (pattern + 1);
        checked(cudaMemcpy(counter, &seed, sizeof(uint64_t),
                           cudaMemcpyHostToDevice),
                "counter seed");
        checked(cudaMemset(slots, 0xff, kCount * sizeof(uint64_t)),
                "slot fill");
        claim_kernel<<<kBlocks, kThreads>>>(pattern, kCount, counter, slots);
        checked(cudaDeviceSynchronize(), "claim launch");
        uint64_t observed = 0;
        checked(cudaMemcpy(&observed, counter, sizeof(uint64_t),
                           cudaMemcpyDeviceToHost),
                "counter readback");
        const auto participants = expected_participants(pattern);
        expect(observed == seed + participants,
               "warp::claim publishes the same total as warp::increment");

        checked(cudaMemcpy(host.data(), slots, kCount * sizeof(uint64_t),
                           cudaMemcpyDeviceToHost),
                "slot readback");
        std::vector<uint64_t> claimed;
        claimed.reserve(participants);
        for (auto value : host)
            if (value != UINT64_MAX) claimed.push_back(value);
        expect(claimed.size() == participants,
               "every participating thread receives a slot");
        std::sort(claimed.begin(), claimed.end());
        for (size_t i = 0; i < claimed.size(); ++i)
            expect(claimed[i] == seed + i,
                   "claimed slots are unique and exactly cover the reserved "
                   "range, including across split warps");
    }
    checked(cudaFree(slots), "slot release");
    checked(cudaFree(counter), "counter release");
}

void deferred_add_publishes_the_exact_sum() {
    uint64_t* counter = nullptr;
    checked(cudaMalloc(&counter, sizeof(uint64_t)), "counter allocation");
    for (unsigned pattern = 0; pattern < 8; ++pattern) {
        const uint64_t seed = 5;
        checked(cudaMemcpy(counter, &seed, sizeof(uint64_t),
                           cudaMemcpyHostToDevice),
                "counter seed");
        add_kernel<<<kBlocks, kThreads>>>(pattern, kCount, counter);
        checked(cudaDeviceSynchronize(), "add launch");
        uint64_t observed = 0;
        checked(cudaMemcpy(&observed, counter, sizeof(uint64_t),
                           cudaMemcpyDeviceToHost),
                "counter readback");
        expect(observed == seed + expected_sum(pattern),
               "warp::add publishes the exact per-thread sum");
        // Pattern 4 has no participant at all, so the accumulated value is
        // zero everywhere and the primitive must publish nothing.
        if (pattern == 4)
            expect(observed == seed, "an all-zero launch publishes nothing");
    }
    checked(cudaFree(counter), "counter release");
}

void published_flag_tracks_any_asserted_thread() {
    int* flag = nullptr;
    checked(cudaMalloc(&flag, sizeof(int)), "flag allocation");
    for (unsigned pattern = 0; pattern < 8; ++pattern) {
        checked(cudaMemset(flag, 0, sizeof(int)), "flag reset");
        flag_kernel<<<kBlocks, kThreads>>>(pattern, kCount, flag);
        checked(cudaDeviceSynchronize(), "flag launch");
        int observed = -1;
        checked(cudaMemcpy(&observed, flag, sizeof(int), cudaMemcpyDeviceToHost),
                "flag readback");
        const bool any = expected_participants(pattern) != 0;
        expect(observed == (any ? 1 : 0),
               "warp::publish_flag sets the flag iff some thread asserts it");

        // The flag is monotone: a launch with no asserting thread must not
        // clear a flag an earlier launch set.
        const int preset = 1;
        checked(cudaMemcpy(flag, &preset, sizeof(int), cudaMemcpyHostToDevice),
                "flag preset");
        flag_kernel<<<kBlocks, kThreads>>>(4, kCount, flag);
        checked(cudaDeviceSynchronize(), "monotone launch");
        checked(cudaMemcpy(&observed, flag, sizeof(int), cudaMemcpyDeviceToHost),
                "flag readback");
        expect(observed == 1, "warp::publish_flag never clears the flag");
    }
    checked(cudaFree(flag), "flag release");
}

void ragged_claims_are_unique_and_contiguous() {
    uint64_t* counter = nullptr;
    uint64_t* slots = nullptr;
    const uint64_t cells = kCount * 13;
    checked(cudaMalloc(&counter, sizeof(uint64_t)), "counter allocation");
    checked(cudaMalloc(&slots, cells * sizeof(uint64_t)), "slot allocation");
    const uint64_t seed = 99;
    checked(cudaMemcpy(counter, &seed, sizeof(uint64_t), cudaMemcpyHostToDevice),
            "counter seed");
    checked(cudaMemset(slots, 0xff, cells * sizeof(uint64_t)), "slot fill");
    ragged_claim_kernel<<<kBlocks, kThreads>>>(kCount, counter, slots);
    checked(cudaDeviceSynchronize(), "ragged claim launch");
    uint64_t participants = 0;
    for (uint64_t i = 0; i < kCount; ++i) participants += i % 13;
    uint64_t observed = 0;
    checked(cudaMemcpy(&observed, counter, sizeof(uint64_t),
                       cudaMemcpyDeviceToHost),
            "counter readback");
    expect(observed == seed + participants,
           "ragged claims publish one per participating iteration");
    std::vector<uint64_t> host(cells);
    checked(cudaMemcpy(host.data(), slots, cells * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost),
            "slot readback");
    std::vector<uint64_t> claimed;
    for (uint64_t i = 0; i < kCount; ++i)
        for (uint64_t t = 0; t < 13; ++t) {
            const auto v = host[i * 13 + t];
            expect((t < i % 13) == (v != UINT64_MAX),
                   "exactly the participating iterations receive slots");
            if (v != UINT64_MAX) claimed.push_back(v);
        }
    std::sort(claimed.begin(), claimed.end());
    for (size_t i = 0; i < claimed.size(); ++i)
        expect(claimed[i] == seed + i,
               "ragged claims are unique and cover the reserved range");
    checked(cudaFree(slots), "slot release");
    checked(cudaFree(counter), "counter release");
}

void checked_add_detects_wrap() {
    uint64_t* counter = nullptr;
    int* error = nullptr;
    checked(cudaMalloc(&counter, sizeof(uint64_t)), "counter allocation");
    checked(cudaMalloc(&error, sizeof(int)), "error allocation");
    for (const uint64_t start : {UINT64_MAX - 10, UINT64_MAX - 3}) {
        checked(cudaMemcpy(counter, &start, sizeof(uint64_t),
                           cudaMemcpyHostToDevice),
                "counter seed");
        checked(cudaMemset(error, 0, sizeof(int)), "error reset");
        checked_add_kernel<<<1, 32>>>(counter, 5, error);
        checked(cudaDeviceSynchronize(), "checked add launch");
        int observed = -1;
        checked(cudaMemcpy(&observed, error, sizeof(int), cudaMemcpyDeviceToHost),
                "error readback");
        expect(observed == (start == UINT64_MAX - 3 ? 2 : 0),
               "warp::add reports exactly the wrapping update");
    }
    checked(cudaFree(error), "error release");
    checked(cudaFree(counter), "counter release");
}

}  // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) {
            std::cerr << "warp_aggregate_contracts: no CUDA device\n";
            return 77;
        }
        aggregated_increment_matches_thread_counts();
        claimed_slots_are_unique_and_contiguous();
        deferred_add_publishes_the_exact_sum();
        published_flag_tracks_any_asserted_thread();
        ragged_claims_are_unique_and_contiguous();
        checked_add_detects_wrap();
    } catch (const std::exception& error) {
        std::cerr << "warp_aggregate_contracts: " << error.what() << "\n";
        return 1;
    }
    std::cout << "warp_aggregate_contracts: ok\n";
    return 0;
}
