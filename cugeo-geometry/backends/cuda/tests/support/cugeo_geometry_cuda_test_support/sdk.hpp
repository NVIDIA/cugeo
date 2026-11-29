// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Device allocations are outside context accounting. cudaFree may synchronize;
// every queued use must finish before the owner leaves scope. C++17/CUDA runtime required.
#include "cugeo/geometry/cuda/api.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo::geometry::cuda::test_support {

struct Device {
    void* pointer = nullptr;

    explicit Device(std::size_t bytes) {
        if (!bytes) return;
        const cudaError_t status = cudaMalloc(&pointer, bytes);
        if (status == cudaSuccess) return;
        pointer = nullptr;
        cudaGetLastError();
        throw std::runtime_error("cudaMalloc of " + std::to_string(bytes) + " bytes: " +
                                 cudaGetErrorName(status) + ": " + cudaGetErrorString(status));
    }
    ~Device() {
        if (pointer) cudaFree(pointer);
    }
    Device(Device&& other) noexcept : pointer(std::exchange(other.pointer, nullptr)) {}
    Device& operator=(Device&& other) noexcept {
        if (this != &other) {
            if (pointer) cudaFree(pointer);
            pointer = std::exchange(other.pointer, nullptr);
        }
        return *this;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

inline cugeo_geometry_cuda_memory_info memory(cugeo_geometry_cuda_context* context) {
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic), diagnostic);
    return info;
}

inline cugeo_geometry_cuda_memory_info memory(const cugeo::geometry::cuda::context& context) {
    return memory(context.get());
}

inline cugeo_geometry_cuda_context_options options() {
    auto value = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.owned_device_bytes = 512ull << 20;
    value.host_output_bytes = 1ull << 20;
    value.output_rows = 1024;
    value.point_tile = 3;
    value.work_per_launch = 7;
    return value;
}

}  // namespace cugeo::geometry::cuda::test_support
