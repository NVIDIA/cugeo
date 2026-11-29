// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_pair_metric.h"

#include "warp_aggregate.cuh"
#include "../geometry/proximity.cuh"
#include "../geometry/segment_length.cuh"
#include "../geometry/sphere.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace {

namespace warp = cugeo_geometry_cuda::warp;

// Counters accumulate in registers and publish once per warp after the
// grid-stride loop, where every thread of the (128-thread) block arrives with
// no early return; see warp_aggregate.cuh's warp-uniform contract.
__global__ void preflight_present_pairs(cugeo_geometry_cuda_rt_points left, cugeo_geometry_cuda_rt_points right,
                                        uint64_t first_row,
                                        uint64_t row_count, bool geography,
                                        cugeo_geometry_cuda_point_pair_metric_preflight* output) {
    uint64_t present = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < row_count; i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = first_row + i;
        if (left.states[left.operand_rows.slot(row)]!=CUGEO_GEOMETRY_CUDA_NULL &&
            right.states[right.operand_rows.slot(row)]!=CUGEO_GEOMETRY_CUDA_NULL) {
            ++present;
            const auto label=[geography](int32_t srid) { return geography && srid==0 ? 4326 : srid; };
            const auto l=label(left.row_srid ? left.row_srid[left.operand_rows.slot(row)] : left.identity.srid);
            const auto r=label(right.row_srid ? right.row_srid[right.operand_rows.slot(row)] : right.identity.srid);
            if (geography ? l!=4326 || r!=4326 : l!=r)
                atomicMin(reinterpret_cast<unsigned long long*>(&output->first_rejected),row);
        }
    }
    warp::add(warp::full_warp(), &output->present_pairs, present);
}

__global__ void evaluate(cugeo_geometry_cuda_rt_points left, cugeo_geometry_cuda_rt_points right, uint64_t first_row,
                         uint64_t row_count, uint64_t* source_rows,
                         double* distances, uint8_t* validity,
                         cugeo_geometry_cuda_point_pair_metric_control* control, uint32_t flags) {
    uint64_t scanned = 0, null_rows = 0, valid_rows = 0, empty_rows = 0,
             evaluated = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < row_count; i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = first_row + i;
        source_rows[i] = row;
        distances[i] = 0.0;
        const auto left_state = left.states[left.operand_rows.slot(row)];
        const auto right_state = right.states[right.operand_rows.slot(row)];
        ++scanned;
        if (left_state == CUGEO_GEOMETRY_CUDA_NULL || right_state == CUGEO_GEOMETRY_CUDA_NULL) {
            validity[i] = 0;
            ++null_rows;
            continue;
        }
        validity[i] = 1;
        ++valid_rows;
        if (left_state == CUGEO_GEOMETRY_CUDA_EMPTY || right_state == CUGEO_GEOMETRY_CUDA_EMPTY) {
            ++empty_rows;
            continue;
        }
        ++evaluated;
        double lx = left.coordinates[4 * left.operand_rows.slot(row)];
        double ly = left.coordinates[4 * left.operand_rows.slot(row) + 1];
        double rx = right.coordinates[4 * right.operand_rows.slot(row)];
        double ry = right.coordinates[4 * right.operand_rows.slot(row) + 1];
        if (flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY) {
            cugeo_geometry_cuda::geometry::geography_coordinates(lx, ly);
            cugeo_geometry_cuda::geometry::geography_coordinates(rx, ry);
        }
        double metric = cugeo_geometry_cuda::proximity::initial_distance;
        if (flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE)
            cugeo_geometry_cuda::proximity::point_metric(metric, lx, ly, rx, ry);
        else if (flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE)
            metric = cugeo_geometry_cuda::geometry::sphere_central_angle(lx, ly, rx, ry);
        else metric = cugeo_geometry_cuda::geometry::segment_length(lx, ly, rx, ry);
        distances[i] = metric;
    }
    const auto tile = warp::full_warp();
    warp::add(tile, &control->scanned_rows, scanned);
    warp::add(tile, &control->null_rows, null_rows);
    warp::add(tile, &control->invalid_rows, null_rows);
    warp::add(tile, &control->valid_rows, valid_rows);
    warp::add(tile, &control->empty_rows, empty_rows);
    warp::add(tile, &control->evaluated_rows, evaluated);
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

extern "C" int cugeo_geometry_cuda_cpp_point_pair_metric_ready() {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, preflight_present_pairs);
    if (status != cudaSuccess || attributes.localSizeBytes)
        return status ? int(status) : int(cudaErrorInvalidConfiguration);
    status = cudaFuncGetAttributes(&attributes, evaluate);
    if (status != cudaSuccess || attributes.localSizeBytes)
        return status ? int(status) : int(cudaErrorInvalidConfiguration);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_pair_metric_preflight(
    const cugeo_geometry_cuda_rt_points* left, const cugeo_geometry_cuda_rt_points* right, uint64_t first_row,
    uint64_t row_count, uint32_t flags, cugeo_geometry_cuda_point_pair_metric_preflight* output, void* stream) {
    if (!left || !right || !output || (left->rows && !left->states) ||
        (right->rows && !right->states) || left->rows != right->rows ||
        first_row > left->rows || row_count > left->rows - first_row)
        return cudaErrorInvalidValue;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(output, 0, sizeof(*output),
                                  cuda_stream);
    if (status==cudaSuccess) status=cudaMemsetAsync(&output->first_rejected,0xff,sizeof(output->first_rejected),cuda_stream);
    if (status != cudaSuccess || !row_count) return status;
    preflight_present_pairs<<<blocks(row_count), 128, 0, cuda_stream>>>(
        *left, *right, first_row, row_count, (flags & CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY) != 0,
        output);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_pair_metric_evaluate(const cugeo_geometry_cuda_rt_points *left, const cugeo_geometry_cuda_rt_points *right,
                                                    uint64_t first_row, uint64_t row_count,
                                                    uint64_t *source_rows, double *distances,
                                                    uint8_t *validity,
                                                    cugeo_geometry_cuda_point_pair_metric_control *control,
                                                    uint32_t flags, bool reset, void *stream) {
    if (!left || !right || !control || !points_present(*left) ||
        !points_present(*right) || left->rows != right->rows ||
        first_row > left->rows || row_count > left->rows - first_row ||
        (row_count && (!source_rows || !distances || !validity)))
        return cudaErrorInvalidValue;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = reset ? cudaMemsetAsync(control, 0, sizeof(*control), cuda_stream) : cudaSuccess;
    if (status != cudaSuccess || !row_count) return status;
    evaluate<<<blocks(row_count), 128, 0, cuda_stream>>>(
        *left, *right, first_row, row_count, source_rows, distances, validity,
        control, flags);
    return cudaGetLastError();
}
