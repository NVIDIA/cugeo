// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device pass of cugeo_geometry_cuda_cpp_count_empty_parts (empty_parts.h).
#include "empty_parts.h"

#include "../geometry/region_layout.h"

#include <algorithm>
#include <cuda_runtime.h>

namespace {

// A kernel rather than cub::DeviceReduce: the sum lands in the caller's
// readback word and needs no temporary storage from the producer's allocator.
// Each warp adds its lanes' sum once; blockDim.x is a multiple of 32, so
// every warp is full when the grid-stride loop ends.
__global__ void count_ringless(const uint64_t* part_rings, uint64_t parts, const uint64_t* bound,
                               unsigned long long* count) {
    if (bound && *bound < parts) parts = *bound;
    unsigned long long ringless = 0;
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < parts;
         p += uint64_t(gridDim.x) * blockDim.x)
        ringless += cugeo_geometry_cuda::geometry::ringless_part(part_rings, p);
    for (int offset = 16; offset; offset /= 2) ringless += __shfl_down_sync(0xffffffffu, ringless, offset);
    if ((threadIdx.x & 31) == 0 && ringless) atomicAdd(count, ringless);
}

// The block size the occupancy query chooses for count_ringless, in whole
// warps, and the grid that fills the device's SMs once at that size,
// clipped to the blocks `parts` needs.
cudaError_t launch_shape(uint64_t parts, unsigned& grid, unsigned& block) {
    int device = 0, sms = 0, minimum_grid = 0, threads = 0, per_sm = 0;
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess)
        status = cudaOccupancyMaxPotentialBlockSize(&minimum_grid, &threads, count_ringless, 0, 0);
    threads = std::max(32, threads / 32 * 32);
    if (status == cudaSuccess)
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, count_ringless, threads, 0);
    if (status != cudaSuccess) return status;
    block = unsigned(threads);
    const uint64_t resident = std::max<uint64_t>(1, uint64_t(sms) * uint64_t(per_sm));
    const uint64_t needed = parts / block + (parts % block != 0);
    grid = unsigned(std::min(resident, std::max<uint64_t>(needed, 1)));
    return cudaSuccess;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_count_empty_parts(const uint64_t* part_rings, uint64_t parts,
                                           const uint64_t* bound, uint64_t* count, void* stream,
                                           uint64_t* launches) {
    if (!count || (parts && !part_rings)) return int(cudaErrorInvalidValue);
    const auto s = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(count, 0, sizeof(*count), s);
    if (status != cudaSuccess || !parts) return int(status);
    unsigned grid = 0, block = 0;
    status = launch_shape(parts, grid, block);
    if (status != cudaSuccess) return int(status);
    count_ringless<<<grid, block, 0, s>>>(part_rings, parts, bound,
                                          reinterpret_cast<unsigned long long*>(count));
    ++*launches;
    return int(cudaGetLastError());
}

extern "C" int cugeo_geometry_cuda_cpp_empty_parts_ready() {
    cudaFuncAttributes attributes{};
    const auto status = cudaFuncGetAttributes(&attributes, count_ringless);
    if (status != cudaSuccess) return int(status);
    return attributes.localSizeBytes ? int(cudaErrorNotSupported) : int(cudaSuccess);
}
