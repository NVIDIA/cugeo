// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_gather.h"

#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace {

__global__ void gather(cugeo_geometry_cuda_rt_points points, const uint64_t* rows,
                       uint64_t count, double* x, double* y,
                       uint8_t* validity,
                       cugeo_geometry_cuda_point_gather_control* control) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = rows[i];
        if (row >= points.rows) {
            atomicMin(reinterpret_cast<unsigned long long*>(
                          &control->invalid_selection_position),
                      static_cast<unsigned long long>(i));
            x[i] = 0.0;
            y[i] = 0.0;
            validity[i] = 0;
            continue;
        }
        const bool present = points.states[points.operand_rows.slot(row)] == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        validity[i] = present ? 1 : 0;
        x[i] = present ? points.coordinates[4 * points.operand_rows.slot(row)] : 0.0;
        y[i] = present ? points.coordinates[4 * points.operand_rows.slot(row) + 1] : 0.0;
    }
}

unsigned blocks(uint64_t rows) {
    return static_cast<unsigned>(
        std::max<uint64_t>(1, std::min<uint64_t>(65535, (rows + 127) / 128)));
}

bool points_present(const cugeo_geometry_cuda_rt_points& points) {
    return !points.rows ||
           (points.coordinates && points.states && points.dimensions);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_gather_ready() {
    cudaFuncAttributes attributes{};
    const auto status = cudaFuncGetAttributes(&attributes, gather);
    if (status != cudaSuccess || attributes.localSizeBytes)
        return status ? int(status) : int(cudaErrorInvalidConfiguration);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_gather(
    const cugeo_geometry_cuda_rt_points* points, const uint64_t* rows, uint64_t count,
    double* x, double* y, uint8_t* validity,
    cugeo_geometry_cuda_point_gather_control* control, void* stream) {
    if (!points || !control || !points_present(*points) ||
        (count && (!rows || !x || !y || !validity)))
        return cudaErrorInvalidValue;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(control, 0xff, sizeof(*control), cuda_stream);
    if (status != cudaSuccess || !count) return status;
    gather<<<blocks(count), 128, 0, cuda_stream>>>(
        *points, rows, count, x, y, validity, control);
    return cudaGetLastError();
}
