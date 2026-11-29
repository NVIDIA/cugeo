// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the device passes of the region-layout view of a Point geometry
// (point_regions.h): a CUB exclusive count of NONEMPTY rows and one gather
// that also finds the first NONEMPTY row with non-finite XY.
#include "point_regions.h"

#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace {

constexpr unsigned kThreads = 256;

unsigned blocks(uint64_t items) {
    const uint64_t wanted = (items + kThreads - 1) / kThreads;
    return unsigned(wanted < (1u << 20) ? (wanted ? wanted : 1) : (1u << 20));
}

// 1 for a NONEMPTY row, 0 for others and for the one-past-the-end slot.
struct Present {
    const uint8_t* states;
    uint64_t rows;
    __host__ __device__ uint64_t operator()(uint64_t row) const {
        return row < rows && states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY ? 1 : 0;
    }
};

__global__ void gather(cugeo_geometry_cuda_rt_points points, const uint64_t* row_parts, uint64_t* sequence,
                       uint8_t* families, double* coordinates, const uint8_t* selected,
                       unsigned long long* nonfinite_row) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r <= points.rows;
         r += uint64_t(gridDim.x) * blockDim.x) {
        sequence[r] = r;
        if (r == points.rows) continue;
        families[r] = 1;
        if (points.states[r] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        if ((!selected || selected[r]) &&
            (!isfinite(points.coordinates[4 * r]) || !isfinite(points.coordinates[4 * r + 1])))
            atomicMin(nonfinite_row, static_cast<unsigned long long>(r));
        const auto v = row_parts[r];
        for (int slot = 0; slot < 4; ++slot)
            coordinates[4 * v + slot] = points.coordinates[4 * r + slot];
    }
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_regions_scratch(uint64_t rows, size_t* bytes) {
    if (!bytes || rows >= uint64_t(INT64_MAX)) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto present = thrust::make_transform_iterator(
        thrust::counting_iterator<uint64_t>(0), Present{nullptr, rows});
    *bytes = 0;
    const auto status = cub::DeviceScan::ExclusiveSum(nullptr, *bytes, present,
                                                      static_cast<uint64_t*>(nullptr),
                                                      int64_t(rows + 1));
    if (*bytes == 0) *bytes = 1;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_point_regions(const cugeo_geometry_cuda_rt_points* points, uint64_t* row_parts,
                                       uint64_t* sequence, uint8_t* families,
                                       double* coordinates, const uint8_t* selected,
                                       uint64_t* nonfinite_row, void* scratch, size_t scratch_bytes,
                                       void* stream) {
    if (!points || !row_parts || !sequence || !nonfinite_row ||
        (points->rows && (!families || !scratch)))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto present = thrust::make_transform_iterator(
        thrust::counting_iterator<uint64_t>(0), Present{points->states, points->rows});
    auto bytes = scratch_bytes;
    auto status = cub::DeviceScan::ExclusiveSum(scratch, bytes, present, row_parts,
                                                int64_t(points->rows + 1), cuda_stream);
    if (status != cudaSuccess) return int(status);
    status = cudaMemsetAsync(nonfinite_row, 0xff, sizeof(*nonfinite_row), cuda_stream);
    if (status != cudaSuccess) return int(status);
    gather<<<blocks(points->rows + 1), kThreads, 0, cuda_stream>>>(
        *points, row_parts, sequence, families, coordinates, selected,
        reinterpret_cast<unsigned long long*>(nonfinite_row));
    return int(cudaGetLastError());
}
