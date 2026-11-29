// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/geometry/proximity_morton.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

__global__ void quantize_extremes(uint32_t* output) {
    if (blockIdx.x || threadIdx.x) return;
    const double lower = -double(FLT_MAX);
    const double upper = double(FLT_MAX);
    const double near_upper = nextafter(upper, lower);
    const double near_lower = nextafter(lower, upper);
    output[0] = cugeo_geometry_cuda::proximity_morton::quantize_up(
        near_upper, lower, upper);
    output[1] = cugeo_geometry_cuda::proximity_morton::quantize_down(
        near_upper, lower, upper);
    output[2] = cugeo_geometry_cuda::proximity_morton::quantize_up(
        near_lower, lower, upper);
    output[3] = cugeo_geometry_cuda::proximity_morton::quantize_down(
        near_lower, lower, upper);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) std::abort();
}

}  // namespace

int main() {
    uint32_t* device = nullptr;
    check(cudaMalloc(&device, 4 * sizeof(uint32_t)));
    quantize_extremes<<<1, 1>>>(device);
    check(cudaGetLastError());
    uint32_t host[4]{};
    check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    check(cudaFree(device));

    // Directed arithmetic can make the pre-clamp fraction just greater than
    // one.  The device contract clamps before integer conversion, so neither
    // extreme relies on implementation-defined out-of-range casts.
    if (host[0] != UINT32_MAX || host[1] > host[0] || host[2] < host[3] ||
        host[3] != 0)
        return 1;
    return 0;
}
