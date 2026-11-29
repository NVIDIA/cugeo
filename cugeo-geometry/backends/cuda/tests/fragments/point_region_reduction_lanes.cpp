// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Contract of cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes and
// cugeo_geometry_cuda_cpp_point_region_reduction_wave (src/device/point_region_reduction.h):
// one wave (SMs x resident blocks x block size) of the least-occupant step
// kernel of the operation, and of the step kernel step() launches, where the
// DWithin group kernel is the residency variant step() launches. The test
// links the SDK's own compilation of the reduction and measures each wave
// here from the CUDA occupancy API.
#include "device/point_region_reduction.h"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void expect(bool v, const char* why) {
    if (!v) throw std::runtime_error(why);
}

void check(int status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(cudaError_t(status)));
}

uint64_t wave(const void* kernel, unsigned threads) {
    int device = 0, multiprocessors = 0, blocks = 0;
    check(cudaGetDevice(&device), "device");
    check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device),
          "SMs");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, int(threads), 0),
          "occupancy");
    return uint64_t(multiprocessors) * uint64_t(blocks) * threads;
}

uint64_t resident_lanes(uint32_t operation) {
    uint64_t lanes = 0;
    check(cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes(operation, &lanes), "resident lanes");
    return lanes;
}

uint64_t launched_wave(uint32_t operation, bool proximity_groups) {
    uint64_t lanes = 0;
    check(cugeo_geometry_cuda_cpp_point_region_reduction_wave(operation, proximity_groups, &lanes), "wave");
    return lanes;
}

}  // namespace

int main() {
    try {
        cugeo_geometry_cuda_point_region_reduction_step_kernels kernels{};
        check(cugeo_geometry_cuda_cpp_point_region_reduction_step_kernels(&kernels), "step kernels");
        const auto groups = wave(kernels.proximity_groups, kernels.threads);
        const auto lanes = wave(kernels.proximity_lanes, kernels.threads);
        std::cout << "DWithin waves: launched group variant " << groups << ", lane kernel "
                  << lanes << "\n";
        expect(resident_lanes(CUGEO_GEOMETRY_CUDA_DWITHIN) == std::min(groups, lanes),
               "DWithin lanes are one wave of its least-occupant kernel, the launched group "
               "variant included");
        expect(resident_lanes(CUGEO_GEOMETRY_CUDA_INTERSECTS) == wave(kernels.groups, kernels.threads),
               "topology lanes are one wave of the group kernel");
        expect(launched_wave(CUGEO_GEOMETRY_CUDA_DWITHIN, true) == groups,
               "DWithin Point groups launch the group variant");
        expect(launched_wave(CUGEO_GEOMETRY_CUDA_DWITHIN, false) == lanes,
               "per-Point DWithin launches the lane kernel");
        for (const bool proximity_groups : {false, true})
            expect(launched_wave(CUGEO_GEOMETRY_CUDA_INTERSECTS, proximity_groups) ==
                       wave(kernels.groups, kernels.threads),
                   "topology launches the group kernel");
        expect(cugeo_geometry_cuda_cpp_point_region_reduction_wave(CUGEO_GEOMETRY_CUDA_DWITHIN, true, nullptr) ==
                   cudaErrorInvalidValue,
               "a null wave output is refused");
        expect(cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes(CUGEO_GEOMETRY_CUDA_DWITHIN, nullptr) ==
                   cudaErrorInvalidValue,
               "a null output is refused");
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << "\n";
        return 1;
    }
    std::cout << "point-region reduction resident lanes pass\n";
    return 0;
}
