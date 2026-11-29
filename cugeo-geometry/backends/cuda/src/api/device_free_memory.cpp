// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_internal.hpp"
#include "../runtime/device_free_memory.hpp"
#include "../runtime/host_meminfo.hpp"

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_device_free_memory_get(cugeo_geometry_cuda_device_free_memory* out, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        output_descriptor(out);
        cugeo_geometry_cuda::runtime::FreeMemory memory;
        if (const auto status = cugeo_geometry_cuda::runtime::read_free_memory(memory); status != CUDA_SUCCESS) {
            const char* message = nullptr;
            cuGetErrorString(status, &message);
            require(false, status == CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                    message ? message : "device free memory");
        }
        out->integrated = memory.integrated ? 1 : 0;
        out->reserved0 = 0;
        out->driver_free_bytes = memory.driver_free;
        out->driver_total_bytes = memory.driver_total;
        out->allocatable_bytes = memory.allocatable;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_host_memory_get(cugeo_geometry_cuda_host_memory* out, cugeo_geometry_cuda_diagnostic* d) {
    return boundary(d, [&]() -> cugeo_geometry_cuda_status {
        output_descriptor(out);
        const auto meminfo = cugeo_geometry_cuda::runtime::read_host_meminfo();
        require(meminfo.has_value(), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "/proc/meminfo reports no MemTotal and MemAvailable");
        out->total_bytes = meminfo->total;
        out->available_bytes = meminfo->available;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    });
}
