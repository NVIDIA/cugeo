// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geography_cast.h"
#include "../geometry/geography_normalize.cuh"
#include <cub/device/device_for.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
__device__ void position(const double* input, double* output, uint8_t dimension) {
    double longitude = input[0], latitude = input[1];
    cugeo_geometry_cuda::geography::normalize_xy(longitude, latitude);
    output[0] = longitude;
    output[1] = latitude;
    output[2] = (dimension & 1) ? input[2] : CUDART_NAN;
    output[3] = (dimension & 2) ? input[3] : CUDART_NAN;
}

struct Point {
    cugeo_geometry_cuda_geometry_desc input;
    double* output;
    __device__ void operator()(uint64_t row) const {
        auto* coordinates = output + 4 * row;
        if (input.states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
            position(input.coordinates + 4 * row, coordinates, input.dimensions[row]);
        else
            for (int axis = 0; axis < 4; ++axis) coordinates[axis] = CUDART_NAN;
    }
};

struct Vertex {
    cugeo_geometry_cuda_geometry_desc input;
    double* output;
    __device__ void operator()(uint64_t vertex) const {
        uint64_t first = 0, last = input.rows;
        while (first < last) {
            auto const middle = first + (last - first) / 2;
            auto const end = input.ring_coordinates[input.part_rings[input.row_parts[middle + 1]]];
            if (end <= vertex) first = middle + 1;
            else last = middle;
        }
        position(input.coordinates + 4 * vertex, output + 4 * vertex, input.dimensions[first]);
    }
};
}

int cugeo_geometry_cuda_geography_cast_coordinates(const cugeo_geometry_cuda_geometry_desc& input, double* coordinates,
                                     void* stream, uint64_t* launches) noexcept {
    const auto count = input.kind == CUGEO_GEOMETRY_CUDA_POINT ? input.rows : input.vertices;
    if (!count) return cudaSuccess;
    ++*launches;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    return input.kind == CUGEO_GEOMETRY_CUDA_POINT
        ? cub::DeviceFor::Bulk(count, Point{input, coordinates}, cuda_stream)
        : cub::DeviceFor::Bulk(count, Vertex{input, coordinates}, cuda_stream);
}
