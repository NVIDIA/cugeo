// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_metric_filter.h"

#include "../geometry/proximity.cuh"
#include "warp_aggregate.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace {

namespace warp = cugeo_geometry_cuda::warp;

// Counters accumulate in registers and publish once per warp after the loop;
// every thread of the 128-thread block reaches that point. Output slots use
// a warp-uniform loop so the claim below is reached by all 32 lanes together
// (warp_aggregate.cuh contract); lanes past the end claim nothing.
__global__ void preflight_rows(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_rt_points literal, uint64_t literal_row, uint64_t first_row,
                               uint64_t row_count,
                               cugeo_geometry_cuda_point_metric_preflight* output) {
    uint64_t present = 0, nonempty = 0;
    const bool literal_present=literal.states[literal.operand_rows.slot(literal_row)]!=CUGEO_GEOMETRY_CUDA_NULL;
    const auto literal_label=literal_present && literal.row_srid ? literal.row_srid[literal.operand_rows.slot(literal_row)] : literal.identity.srid;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < row_count; i += uint64_t(gridDim.x) * blockDim.x) {
        const auto state = points.states[points.operand_rows.slot(first_row + i)];
        present += state != CUGEO_GEOMETRY_CUDA_NULL;
        nonempty += state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        if (state!=CUGEO_GEOMETRY_CUDA_NULL && literal_present) {
            const auto label=points.row_srid ? points.row_srid[points.operand_rows.slot(first_row+i)] : points.identity.srid;
            if (label!=literal_label)
                atomicMin(reinterpret_cast<unsigned long long*>(&output->first_mixed),first_row+i);
        }
    }
    const auto tile = warp::full_warp();
    warp::add(tile, &output->present_rows, present);
    warp::add(tile, &output->nonempty_rows, nonempty);
}

__global__ void evaluate(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_rt_points literal,
                         uint64_t literal_row, uint64_t first_row,
                         uint64_t row_count, double radius,
                         uint64_t* source_rows, double* distances,
                         cugeo_geometry_cuda_point_metric_control* control) {
    const double qx = literal.coordinates[4 * literal.operand_rows.slot(literal_row)];
    const double qy = literal.coordinates[4 * literal.operand_rows.slot(literal_row) + 1];
    const auto tile = warp::full_warp();
    uint64_t scanned = 0, null_rows = 0, empty_rows = 0, evaluated = 0,
             sentinel = 0;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t base = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x -
                         tile.thread_rank();
         base < row_count; base += stride) {
        const auto i = base + tile.thread_rank();
        const auto row = first_row + i;
        bool emit = false;
        double distance = cugeo_geometry_cuda::proximity::initial_distance;
        if (i < row_count) {
            ++scanned;
            const auto state = points.states[points.operand_rows.slot(row)];
            if (state == CUGEO_GEOMETRY_CUDA_NULL) {
                ++null_rows;
            } else if (state == CUGEO_GEOMETRY_CUDA_EMPTY) {
                ++empty_rows;
            } else {
                ++evaluated;
                cugeo_geometry_cuda::proximity::point_metric(
                    distance, points.coordinates[4 * points.operand_rows.slot(row)],
                    points.coordinates[4 * points.operand_rows.slot(row) + 1], qx, qy);
                if (distance == cugeo_geometry_cuda::proximity::initial_distance)
                    ++sentinel;
                else
                    emit = radius >= distance;
            }
        }
        // Slot order within a page stays unspecified (api.h: "Pair order
        // within a page is unspecified; source row IDs retain identity").
        const auto slot = warp::claim(tile, &control->output_count, emit);
        if (emit) {
            source_rows[slot] = row;
            distances[slot] = distance;
        }
    }
    warp::add(tile, &control->scanned_rows, scanned);
    warp::add(tile, &control->null_rows, null_rows);
    warp::add(tile, &control->empty_rows, empty_rows);
    warp::add(tile, &control->evaluated_rows, evaluated);
    warp::add(tile, &control->sentinel_rows, sentinel);
}

unsigned blocks(uint64_t rows) {
    return static_cast<unsigned>(
        std::max<uint64_t>(1, std::min<uint64_t>(65535, (rows + 127) / 128)));
}

bool points_present(const cugeo_geometry_cuda_rt_points& points) {
    return (!points.rows ||
            (points.coordinates && points.states && points.dimensions));
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_metric_filter_ready() {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, preflight_rows);
    if (status != cudaSuccess || attributes.localSizeBytes) return status ? int(status) : int(cudaErrorInvalidConfiguration);
    status = cudaFuncGetAttributes(&attributes, evaluate);
    if (status != cudaSuccess || attributes.localSizeBytes) return status ? int(status) : int(cudaErrorInvalidConfiguration);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_metric_preflight(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_rt_points* literal, uint64_t literal_row,
    uint64_t first_row, uint64_t row_count,
    cugeo_geometry_cuda_point_metric_preflight* output, void* stream) {
    if (!points || !literal || !output || (points->rows && !points->states) ||
        (literal->rows && !literal->states) || literal_row>=literal->rows || first_row>points->rows ||
        row_count > points->rows - first_row)
        return cudaErrorInvalidValue;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(output, 0, sizeof(*output), cuda_stream);
    if (status==cudaSuccess) status=cudaMemsetAsync(&output->first_mixed,0xff,sizeof(output->first_mixed),cuda_stream);
    if (status != cudaSuccess || !row_count) return status;
    preflight_rows<<<blocks(row_count), 128, 0, cuda_stream>>>(
        *points, *literal, literal_row, first_row, row_count, output);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_metric_filter(const cugeo_geometry_cuda_rt_points *points, const cugeo_geometry_cuda_rt_points *literal,
                                             uint64_t literal_row, uint64_t first_row, uint64_t row_count,
                                             double radius, uint64_t *source_rows, double *distances,
                                             cugeo_geometry_cuda_point_metric_control *control, bool reset, void *stream) {
    if (!points || !literal || !control || !points_present(*points) ||
        !points_present(*literal) || literal_row >= literal->rows ||
        first_row > points->rows || row_count > points->rows - first_row ||
        (row_count && (!source_rows || !distances)))
        return cudaErrorInvalidValue;
    auto* cuda_stream = static_cast<cudaStream_t>(stream);
    auto status = reset ? cudaMemsetAsync(control, 0, sizeof(*control), cuda_stream) : cudaSuccess;
    if (status != cudaSuccess || !row_count) return status;
    evaluate<<<blocks(row_count), 128, 0, cuda_stream>>>(
        *points, *literal, literal_row, first_row, row_count, radius,
        source_rows, distances, control);
    return cudaGetLastError();
}
