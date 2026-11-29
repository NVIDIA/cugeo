// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Contracts of the residency-variant choice (src/fragments/kernel_residency.cuh):
// the rule on stated measures (the least local memory, then the most resident
// blocks, then the first listed, over exactly `count` measures), and on the
// device that the Launch names the variant the rule picks from that device's
// own attributes, with that variant's resident blocks, the same from every
// host thread, and that fold_resident_lanes sizes lanes from that variant.
// Its two variants hold 80 live 64-bit values per thread: one block per SM
// keeps them in registers, two spill them, and two fit per SM.
#include "fragments/kernel_residency.cuh"
#include "fragments/persistent_lanes.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using cugeo_geometry_cuda::fragments::ResidencyMeasure;
using cugeo_geometry_cuda::fragments::prefer_residency;

constexpr unsigned kThreads = 256;
constexpr int kLive = 80;

void expect(bool v, const char* why) {
    if (!v) throw std::runtime_error(why);
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

__host__ __device__ uint64_t mix(const uint64_t* in, uint64_t i, uint64_t n) {
    uint64_t v[kLive];
#pragma unroll
    for (int k = 0; k < kLive; ++k) v[k] = in[(i + k) % n];
    uint64_t acc = i;
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int k = 0; k < kLive; ++k)
            acc = acc * 0x9e3779b97f4a7c15ull + (v[(k + 7 * r) % kLive] ^ uint64_t(r));
    return acc;
}

template <int Blocks>
__global__ void __launch_bounds__(kThreads, Blocks)
    pressure(const uint64_t* in, uint64_t* out, uint64_t n) {
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = mix(in, i, n);
}

using Pressure = void (*)(const uint64_t*, uint64_t*, uint64_t);
constexpr Pressure kVariants[] = {pressure<1>, pressure<2>};

void rule_on_stated_measures() {
    const ResidencyMeasure spill[] = {{0, 1}, {64, 4}};
    expect(prefer_residency(spill, 2) == 0, "more local memory loses to less, before resident blocks");
    const ResidencyMeasure spill_first[] = {{96, 2}, {32, 1}, {32, 1}};
    expect(prefer_residency(spill_first, 3) == 1, "the least local memory wins before warps");
    const ResidencyMeasure warps[] = {{0, 2}, {0, 3}};
    expect(prefer_residency(warps, 2) == 1, "with equal local memory the most resident blocks win");
    const ResidencyMeasure framed[] = {{16, 4}, {16, 2}};
    expect(prefer_residency(framed, 2) == 0, "equal nonzero local memory falls to resident blocks");
    const ResidencyMeasure tie[] = {{0, 3}, {0, 3}};
    expect(prefer_residency(tie, 2) == 0, "a tie keeps the variant listed first");
    const ResidencyMeasure one[] = {{8, 0}};
    expect(prefer_residency(one, 1) == 0, "a single variant is chosen");
    // A sentinel past `count` that would win on either rule if it were read.
    const ResidencyMeasure past_least[] = {{8, 1}, {8, 2}, {0, 9}};
    expect(prefer_residency(past_least, 2) == 1, "the least local memory is over `count` measures");
    const ResidencyMeasure past_blocks[] = {{8, 1}, {8, 2}, {8, 9}};
    expect(prefer_residency(past_blocks, 2) == 1, "the most resident blocks are over `count` measures");
}

ResidencyMeasure measured(Pressure kernel) {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, kernel), "attributes");
    int blocks = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, int(kThreads), 0),
          "occupancy");
    return {attributes.localSizeBytes, blocks};
}

void launch_matches_device() {
    const ResidencyMeasure measures[] = {measured(kVariants[0]), measured(kVariants[1])};
    expect(measures[1].local_bytes > measures[0].local_bytes,
           "the two-block variant spills on this device");
    expect(measures[1].blocks_per_multiprocessor > measures[0].blocks_per_multiprocessor,
           "the two-block variant fits more blocks on this device");
    int device = 0, multiprocessors = 0;
    check(cudaGetDevice(&device), "device");
    check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device), "SMs");

    cugeo_geometry_cuda::fragments::KernelResidency<Pressure, 2> residency(kVariants, kThreads);
    std::vector<decltype(residency)::Launch> launches(8);
    std::vector<int> statuses(launches.size());
    std::vector<std::thread> threads;
    for (size_t i = 0; i < launches.size(); ++i)
        threads.emplace_back([&, i] {
            const auto status = cudaSetDevice(device);
            statuses[i] = status ? int(status) : residency.launch(launches[i]);
        });
    for (auto& thread : threads) thread.join();
    for (size_t i = 0; i < launches.size(); ++i) {
        expect(!statuses[i], "the choice succeeds on every host thread");
        expect(launches[i].kernel == kVariants[0], "the variant without spills is launched");
        expect(launches[i].resident_blocks ==
                   uint64_t(multiprocessors) * uint64_t(measures[0].blocks_per_multiprocessor),
               "resident blocks are those of the launched variant");
    }
    const uint64_t wave =
        uint64_t(multiprocessors) * uint64_t(measures[0].blocks_per_multiprocessor) * kThreads;
    uint64_t lanes = UINT64_MAX;
    check(cudaError_t(cugeo_geometry_cuda::fragments::fold_resident_lanes(residency, &lanes)), "fold");
    expect(lanes == wave, "lanes are one wave of the launched variant");
    lanes = wave - 1;
    check(cudaError_t(cugeo_geometry_cuda::fragments::fold_resident_lanes(residency, &lanes)), "fold");
    expect(lanes == wave - 1, "folding keeps a smaller lane count");

    const auto launch = launches[0];
    expect(residency.grid(launch, 0) == 1, "zero work keeps a sentinel block");
    expect(residency.grid(launch, 1) == 1, "one item uses one block");
    expect(residency.grid(launch, kThreads) == 1, "a full block needs no extra block");
    expect(residency.grid(launch, kThreads + 1) == 2, "a partial tail needs another block");
    expect(residency.grid(launch, UINT64_MAX) == launch.resident_blocks,
           "the largest item count clips without overflowing the ceiling");
    const uint64_t n = 3 * launch.resident_blocks * kThreads + 5;
    std::vector<uint64_t> input(n), output(n);
    for (uint64_t i = 0; i < n; ++i) input[i] = i * 2654435761ull ^ (i >> 3);
    uint64_t *in = nullptr, *out = nullptr;
    check(cudaMalloc(&in, n * sizeof(uint64_t)), "malloc");
    check(cudaMalloc(&out, n * sizeof(uint64_t)), "malloc");
    check(cudaMemcpy(in, input.data(), n * sizeof(uint64_t), cudaMemcpyHostToDevice), "upload");
    launch.kernel<<<unsigned(launch.resident_blocks), kThreads>>>(in, out, n);
    check(cudaGetLastError(), "launch");
    check(cudaMemcpy(output.data(), out, n * sizeof(uint64_t), cudaMemcpyDeviceToHost), "download");
    check(cudaFree(in), "free");
    check(cudaFree(out), "free");
    for (uint64_t i = 0; i < n; ++i)
        expect(output[i] == mix(input.data(), i, n), "the launched grid covers every item");
}

}  // namespace

int main() {
    try {
        rule_on_stated_measures();
        launch_matches_device();
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << "\n";
        return 1;
    }
    std::cout << "residency rule and device launch pass\n";
    return 0;
}
