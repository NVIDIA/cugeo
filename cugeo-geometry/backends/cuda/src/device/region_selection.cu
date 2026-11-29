// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_selection.h"

#include "../primitives/cccl_policy.cuh"

#include <cub/device/device_for.cuh>
#include <cuda_runtime.h>

namespace {

// One selected position per invocation. Duplicate selections store the same
// byte value, so their order is irrelevant; an out-of-range row writes nothing
// and lowers the control word to the earliest offending position.
struct Scatter {
    const uint64_t* rows;
    uint64_t extent;
    uint8_t* mask;
    cugeo_geometry_cuda_region_selection_control* control;

    __device__ void operator()(uint64_t position) const {
        const auto row = rows[position];
        if (row < extent) {
            mask[row] = 1;
            return;
        }
        cugeo_geometry_cuda::cccl::atomic_ref(&control->invalid_selection_position)
            .fetch_min(position, cuda::std::memory_order_relaxed);
    }
};

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_selection(
    const uint64_t* rows, uint64_t count, uint64_t extent, uint8_t* mask,
    uint8_t* validity, cugeo_geometry_cuda_region_selection_control* control, void* stream) {
    if (!control || (count && !rows) || (extent && (!mask || !validity)))
        return cudaErrorInvalidValue;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(control, 0xff, sizeof(*control), cuda_stream);
    if (status == cudaSuccess && extent)
        status = cudaMemsetAsync(mask, 0, extent, cuda_stream);
    if (status == cudaSuccess && extent)
        status = cudaMemsetAsync(validity, 1, extent, cuda_stream);
    if (status != cudaSuccess || !count) return status;
    return cub::DeviceFor::Bulk(count, Scatter{rows, extent, mask, control},
                                cuda_stream);
}
