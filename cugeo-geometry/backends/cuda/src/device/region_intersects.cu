// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_intersects.h"

#include "../geometry/profile_bounds.cuh"
#include "../geometry/region_region.cuh"
#include "../geometry/region_row_measure.cuh"
#include "warp_aggregate.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace {

namespace warp = cugeo_geometry_cuda::warp;

using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::region_region::OrientationSupport;

__device__ void set_error(cugeo_geometry_cuda_region_intersects_control* control,
                          uint32_t error,
                          uint64_t row) {
    // Error kind and row are one logical fact. Only the thread that publishes
    // the first kind may publish its row; later heterogeneous failures must not
    // rewrite half of the pair.
    if (atomicCAS(&control->error, CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK, error) ==
        CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK)
        control->error_row = row;
}

__device__ Box box_of(const cugeo_geometry_cuda::geometry::RowBounds& b) {
    if (!(b.min_x <= b.max_x)) return cugeo_geometry_cuda::geometry::empty_box();
    return cugeo_geometry_cuda::geometry::merge(cugeo_geometry_cuda::geometry::point_box(b.min_x, b.min_y),
                                  cugeo_geometry_cuda::geometry::point_box(b.max_x, b.max_y));
}

// One warp: the literal's checks and the outward box of its shell.
__global__ void validate_literal(RegionView literal,
                                 uint64_t literal_row,
                                 cugeo_geometry_cuda_region_intersects_control* control) {
    if (blockIdx.x || threadIdx.x >= 32) return;
    if (literal.states[literal.operand_rows.slot(literal_row)] != CUGEO_GEOMETRY_CUDA_NONEMPTY ||
        literal.families[literal.operand_rows.slot(literal_row)] != 3 || literal.dimensions[literal.operand_rows.slot(literal_row)] != CUGEO_GEOMETRY_CUDA_XY ||
        literal.row_parts[literal.operand_rows.offset(literal_row, true)] - literal.row_parts[literal.operand_rows.offset(literal_row, false)] != 1) {
        if (threadIdx.x == 0)
            set_error(control, CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_LITERAL, literal_row);
        return;
    }
    const auto box = box_of(cugeo_geometry_cuda::geometry::warp_row_bounds(literal, literal_row, threadIdx.x));
    if (threadIdx.x) return;
    control->literal_holed = !cugeo_geometry_cuda::geometry::unholed(literal, literal_row);
    control->literal_shell[0] = box.xmin;
    control->literal_shell[1] = box.ymin;
    control->literal_shell[2] = box.xmax;
    control->literal_shell[3] = box.ymax;
}

__global__ void validate_rows(RegionView rows,
                              uint64_t first_row,
                              uint64_t row_count,
                              bool same_crs,
                              uint64_t* source_rows,
                              uint8_t* mask,
                              cugeo_geometry_cuda_region_intersects_control* control) {
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < row_count; index += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t row = first_row + index;
        if (source_rows) source_rows[index] = row;
        mask[index] = 0;
        const auto state = rows.states[rows.operand_rows.slot(row)];
        if (state > CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            set_error(control, CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_BAD_STATE, row);
            continue;
        }
        // Every family of the region layout: region_region::intersects
        // handles Point (mixed column) and LineString rows exactly.
        const auto family = rows.families[rows.operand_rows.slot(row)];
        if ((family != 1 && family != 2 && family != 3 && family != 6) ||
            rows.dimensions[rows.operand_rows.slot(row)] != CUGEO_GEOMETRY_CUDA_XY) {
            set_error(control, CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_ROW, row);
            continue;
        }
        // Intersects is strict: a NULL operand produces NULL (and therefore
        // fails WHERE) before CRS comparison. Empty and nonempty present rows
        // still require matching CRS.
        if (state != CUGEO_GEOMETRY_CUDA_NULL && !same_crs)
            set_error(control, CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_CRS_MISMATCH, row);
    }
}

__global__ void evaluate(RegionView literal,
                         RegionView rows,
                         uint64_t literal_row,
                         uint64_t first_row,
                         uint64_t row_count,
                         uint8_t* mask,
                         cugeo_geometry_cuda_region_intersects_control* control) {
    // No early return: every thread reaches the warp publication below
    // (warp_aggregate.cuh warp-uniform contract). A thread that observes a
    // prior error simply evaluates no rows.
    const bool failed =
        atomicAdd(&control->error, 0u) != CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_OK;
    const bool literal_holed = control->literal_holed != 0;
    const Box literal_shell{control->literal_shell[0], control->literal_shell[1],
                            control->literal_shell[2], control->literal_shell[3]};
    uint64_t processed = 0, refinement = 0, selected_rows = 0;
    for (uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         !failed && index < row_count;
         index += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t row = first_row + index;
        ++processed;
        if (rows.states[rows.operand_rows.slot(row)] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        // Without a hole on either side each shell box covers its row, so
        // the exact test below decides every pair the boxes would reject.
        // The shell scan is O(V_row) against the exact test's
        // O(V_literal * V_row), on the same thread.
        if ((literal_holed || !cugeo_geometry_cuda::geometry::unholed(rows, row)) &&
            !cugeo_geometry_cuda::geometry::overlaps(literal_shell,
                                       box_of(cugeo_geometry_cuda::geometry::thread_row_bounds(rows, row))))
            continue;
        ++refinement;
        auto support = OrientationSupport::supported;
        const bool selected = cugeo_geometry_cuda::geometry::region_region::intersects(
            literal, literal_row, rows, row, support);
        if (support != OrientationSupport::supported) {
            set_error(control, CUGEO_GEOMETRY_CUDA_REGION_INTERSECTS_UNSUPPORTED_NUMERIC, row);
            continue;
        }
        mask[index] = selected ? 1 : 0;
        if (selected) ++selected_rows;
    }
    const auto tile = warp::full_warp();
    warp::add(tile, &control->processed_rows, processed);
    warp::add(tile, &control->refinement_rows, refinement);
    warp::add(tile, &control->selected_rows, selected_rows);
}

unsigned blocks(uint64_t rows) {
    // Grid-stride kernels below have no dependency on a bounded grid size
    // (validate_rows/evaluate loop over [first_row, first_row+row_count) with
    // no cross-block state other than `control`, which is accessed only via
    // atomics/atomicCAS). Match the 65535 cap used by point_metric_filter.cu
    // and point_pair_metric.cu instead of the previous 256, which limited
    // occupancy to 32K threads on parts with >100 SMs.
    return static_cast<unsigned>(std::max<uint64_t>(1, std::min<uint64_t>(65535, (rows + 127) / 128)));
}

int assurance(const cugeo_geometry_cuda_rt_identity& identity) {
    if (identity.assurance > CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID ||
        (identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID &&
         (identity.hi != identity.assurance_hi || identity.lo != identity.assurance_lo))) {
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    }
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

bool topology_present(const RegionView& regions) {
    return (!regions.vertices || regions.coordinates) &&
           (!regions.rows ||
            (regions.row_parts && regions.states && regions.families &&
             regions.dimensions)) &&
           (!regions.parts || regions.part_rings) &&
           (!regions.rings || regions.ring_coordinates) &&
           (regions.coordinate_stride == 2 || regions.coordinate_stride == 4);
}

int failure_status(cudaError_t status) {
    return status == cudaErrorMemoryAllocation ? CUGEO_GEOMETRY_CUDA_CAPACITY : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_intersects_ready() {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, validate_literal);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, validate_rows);
    if (status != cudaSuccess) return int(status);
    status = cudaFuncGetAttributes(&attributes, evaluate);
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_region_intersects_launch(
    const cugeo_geometry_cuda::geometry::ZonesView* literal,
    const cugeo_geometry_cuda::geometry::ZonesView* rows,
    const cugeo_geometry_cuda_region_intersects_request* request,
    uint64_t* source_rows,
    uint8_t* selection_mask,
    cugeo_geometry_cuda_region_intersects_control* control,
    void* stream) {
    if (!literal || !rows || !request || !control ||
        (request->row_count && !selection_mask) ||
        !topology_present(*literal) || !topology_present(*rows) ||
        request->literal_row >= literal->rows || request->first_row > rows->rows ||
        request->row_count > rows->rows - request->first_row) {
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    }
    int status = assurance(literal->identity);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
    status = assurance(rows->identity);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) return status;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    auto cuda_status = cudaMemsetAsync(control, 0, sizeof(*control), cuda_stream);
    if (cuda_status != cudaSuccess) return failure_status(cuda_status);
    cuda_status = cudaMemsetAsync(&control->error_row, 0xff, sizeof(control->error_row),
                                  cuda_stream);
    if (cuda_status != cudaSuccess) return failure_status(cuda_status);
    validate_literal<<<1, 32, 0, cuda_stream>>>(*literal, request->literal_row, control);
    cuda_status = cudaGetLastError();
    if (cuda_status != cudaSuccess) return failure_status(cuda_status);
    if (!request->row_count) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    validate_rows<<<blocks(request->row_count), 128, 0, cuda_stream>>>(
        *rows, request->first_row, request->row_count,
        literal->identity.srid == rows->identity.srid, source_rows, selection_mask, control);
    cuda_status = cudaGetLastError();
    if (cuda_status != cudaSuccess) return failure_status(cuda_status);
    evaluate<<<blocks(request->row_count), 128, 0, cuda_stream>>>(
        *literal, *rows, request->literal_row, request->first_row,
        request->row_count, selection_mask, control);
    cuda_status = cudaGetLastError();
    return cuda_status == cudaSuccess ? CUGEO_GEOMETRY_CUDA_SUCCESS : failure_status(cuda_status);
}
