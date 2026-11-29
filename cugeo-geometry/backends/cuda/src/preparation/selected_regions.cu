// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "selected_regions.h"

// atomic_ref addresses provider-owned device scratch, never automatic storage.
// The CCCL opt-out avoids the CUDA 13.1 local-address workaround's per-thread
// call frame in the four gather kernels. cugeo_geometry_cuda_cpp_selected_region_ready()
// rejects any of them with nonzero cudaFuncAttributes::localSizeBytes.
// Remove the opt-out only when that readiness check passes without it on
// supported compiler/GPU combinations; scratch must remain provider-owned.
#define _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE 1
#include "../primitives/cccl_policy.cuh"
#undef _CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE
#include "cugeo/geometry/cuda/api.h"

#include <cooperative_groups.h>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

using cugeo_geometry_cuda::geometry::RegionView;
using cugeo_geometry_cuda::geometry::ZonesView;

struct Selected {
    uint64_t count;
    uint64_t error_row;
    uint32_t error;
    uint32_t reserved;
    uint64_t empty_parts;  // the output's ringless parts
};

struct Keep {
    const uint8_t* mask;
    __device__ bool operator()(uint64_t row) const { return mask[row] != 0; }
};

__device__ void fail(Selected* selected, uint32_t error, uint64_t row) {
    auto error_ref = cugeo_geometry_cuda::cccl::atomic_ref(&selected->error);
    auto expected = uint32_t{CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK};
    if (error_ref.compare_exchange_strong(expected, error,
                                          cuda::std::memory_order_relaxed))
        selected->error_row = row;
}

__host__ __device__ cugeo_geometry_cuda_selected_region_shape empty_shape() {
    return {0, 0, 0, 0, UINT64_MAX, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK, 0};
}

__host__ __device__ void record_error(cugeo_geometry_cuda_selected_region_shape& shape,
                                      uint32_t error, uint64_t row) {
    if (error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK) return;
    if (shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK || row < shape.error_row ||
        (row == shape.error_row && error < shape.error)) {
        shape.error = error;
        shape.error_row = row;
    }
}

struct AnalyzeRow {
    RegionView source;
    const uint64_t* source_rows;
    const uint8_t* mask;

    __device__ cugeo_geometry_cuda_selected_region_shape operator()(uint64_t row) const {
        auto shape = empty_shape();
        if (mask[row] > 1) {
            record_error(shape, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_MASK, row);
            return shape;
        }
        const uint64_t source_row = source_rows ? source_rows[row] : row;
        if (source_row >= source.rows) {
            record_error(shape, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_SOURCE_ROW, row);
            return shape;
        }
        if (!mask[row]) return shape;
        const uint64_t part_begin = source.row_parts[source.operand_rows.offset(source_row, false)];
        const uint64_t part_end = source.row_parts[source.operand_rows.offset(source_row, true)];
        if (part_begin > part_end || part_end > source.parts) {
            record_error(shape, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, row);
            return shape;
        }
        uint64_t ring_begin = source.part_rings[part_begin];
        uint64_t ring_end = source.part_rings[part_end];
        bool valid = ring_begin <= ring_end && ring_end <= source.rings;
        for (uint64_t part = part_begin; valid && part < part_end; ++part) {
            const auto begin = source.part_rings[part];
            const auto end = source.part_rings[part + 1];
            valid = begin <= end && end <= source.rings;
        }
        if (!valid) {
            record_error(shape, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, row);
            return shape;
        }
        uint64_t vertex_begin = source.ring_coordinates[ring_begin];
        uint64_t vertex_end = source.ring_coordinates[ring_end];
        valid = vertex_begin <= vertex_end && vertex_end <= source.vertices;
        for (uint64_t ring = ring_begin; valid && ring < ring_end; ++ring) {
            const auto begin = source.ring_coordinates[ring];
            const auto end = source.ring_coordinates[ring + 1];
            valid = begin <= end && end <= source.vertices;
        }
        if (!valid) {
            record_error(shape, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, row);
            return shape;
        }
        shape.rows = 1;
        shape.parts = part_end - part_begin;
        shape.rings = ring_end - ring_begin;
        shape.vertices = vertex_end - vertex_begin;
        const auto family = source.families[source.operand_rows.slot(source_row)];
        shape.family_mask = family == 1 ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT
            : family == 2 ? CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING
            : family == 3 ? CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON
            : family == 6 ? CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON : 0;
        const auto dimensions = source.dimensions[source.operand_rows.slot(source_row)];
        shape.axes_mask = dimensions <= CUGEO_GEOMETRY_CUDA_XYZM
            ? static_cast<uint16_t>(uint32_t{1} << dimensions) : 0;
        return shape;
    }
};

struct MergeShape {
    __host__ __device__ cugeo_geometry_cuda_selected_region_shape operator()(
        cugeo_geometry_cuda_selected_region_shape left,
        cugeo_geometry_cuda_selected_region_shape right) const {
        auto result = empty_shape();
        bool overflow = false;
        auto sum = [&](uint64_t a, uint64_t b) {
            if (b > UINT64_MAX - a) {
                overflow = true;
                return UINT64_MAX;
            }
            return a + b;
        };
        result.rows = sum(left.rows, right.rows);
        result.parts = sum(left.parts, right.parts);
        result.rings = sum(left.rings, right.rings);
        result.vertices = sum(left.vertices, right.vertices);
        result.family_mask = left.family_mask | right.family_mask;
        result.axes_mask = left.axes_mask | right.axes_mask;
        record_error(result, left.error, left.error_row);
        record_error(result, right.error, right.error_row);
        if (overflow)
            record_error(result, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OVERFLOW, 0);
        return result;
    }
};

__global__ void gather_rows(RegionView source, const uint64_t* lineage,
                            const uint64_t* positions, uint64_t rows,
                            const uint8_t* selection_mask,
                            const int64_t* group_keys,
                            const uint8_t* group_validity,
                            ZonesView output, uint64_t* output_source_rows,
                            Selected* selected) {
    if (selected->count != rows) {
        if (!blockIdx.x && !threadIdx.x)
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_OUTPUT, selected->count);
        return;
    }
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows; row += uint64_t(gridDim.x) * blockDim.x) {
        const auto position = positions[row];
        const auto source_row = lineage ? lineage[position] : position;
        if (source_row >= source.rows || selection_mask[position] != 1 ||
            group_validity[position] > 1) {
            fail(selected, source_row >= source.rows
                               ? CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_SOURCE_ROW
                               : CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_MASK,
                 position);
            continue;
        }
        const auto part_begin = source.row_parts[source.operand_rows.offset(source_row, false)];
        const auto part_end = source.row_parts[source.operand_rows.offset(source_row, true)];
        if (part_begin > part_end || part_end > source.parts) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, position);
            continue;
        }
        output_source_rows[row] = source_row;
        const_cast<uint8_t*>(output.states)[row] = source.states[source.operand_rows.slot(source_row)];
        const_cast<uint8_t*>(output.families)[row] = source.families[source.operand_rows.slot(source_row)];
        const_cast<uint8_t*>(output.dimensions)[row] = source.dimensions[source.operand_rows.slot(source_row)];
        if (source.source_families)
            const_cast<uint8_t*>(output.source_families)[row] =
                source.source_families[source.operand_rows.slot(source_row)];
        if (output.row_srid) const_cast<int32_t*>(output.row_srid)[row] =
            source.states[source.operand_rows.slot(source_row)]==0 ? 0 : source.row_srid[source.operand_rows.slot(source_row)];
        const_cast<uint8_t*>(output.id_valid)[row] = group_validity[position];
        const_cast<int64_t*>(output.ids)[row] =
            group_validity[position] ? group_keys[position] : 0;
        const_cast<uint64_t*>(output.row_parts)[row] =
            part_end - part_begin;
    }
}

__device__ uint64_t owner_of(const uint64_t* offsets, uint64_t rows,
                             uint64_t value) {
    uint64_t lower = 0, upper = rows;
    while (lower + 1 < upper) {
        const uint64_t middle = lower + (upper - lower) / 2;
        if (offsets[middle] <= value)
            lower = middle;
        else
            upper = middle;
    }
    return lower;
}

__global__ void gather_parts(RegionView source, const uint64_t* positions,
                             const uint64_t* lineage, RegionView output,
                             uint64_t* original_parts, Selected* selected) {
    if (selected->error != CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK ||
        output.row_parts[output.rows] != output.parts) {
        if (selected->error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK && !blockIdx.x &&
            !threadIdx.x)
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_OUTPUT, output.rows);
        return;
    }
    for (uint64_t part = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         part < output.parts; part += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = owner_of(output.row_parts, output.rows, part);
        const auto position = positions[row];
        const auto source_row = lineage ? lineage[position] : position;
        if (source_row >= source.rows) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_SOURCE_ROW, position);
            continue;
        }
        const auto part_begin = source.row_parts[source.operand_rows.offset(source_row, false)];
        const auto part_end = source.row_parts[source.operand_rows.offset(source_row, true)];
        const auto local_part = part - output.row_parts[row];
        if (part_begin > part_end || part_end > source.parts ||
            local_part >= part_end - part_begin) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, position);
            continue;
        }
        const auto source_part = part_begin + local_part;
        const auto ring_begin = source.part_rings[source_part];
        const auto ring_end = source.part_rings[source_part + 1];
        if (ring_begin > ring_end || ring_end > source.rings) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, position);
            continue;
        }
        original_parts[part] = source_part;
        const_cast<uint64_t*>(output.part_rings)[part] =
            ring_end - ring_begin;
        if (ring_end == ring_begin) {
            const auto ringless = cooperative_groups::coalesced_threads();
            if (ringless.thread_rank() == 0)
                atomicAdd(reinterpret_cast<unsigned long long*>(&selected->empty_parts),
                          static_cast<unsigned long long>(ringless.size()));
        }
    }
}

__global__ void gather_rings(RegionView source, RegionView output,
                             const uint64_t* original_parts,
                             uint64_t* original_rings, Selected* selected) {
    if (selected->error != CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK ||
        output.part_rings[output.parts] != output.rings) {
        if (selected->error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK && !blockIdx.x &&
            !threadIdx.x)
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_OUTPUT, output.parts);
        return;
    }
    for (uint64_t ring = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         ring < output.rings; ring += uint64_t(gridDim.x) * blockDim.x) {
        const auto part = owner_of(output.part_rings, output.parts, ring);
        const auto source_part = original_parts[part];
        if (source_part >= source.parts) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, part);
            continue;
        }
        const auto ring_begin = source.part_rings[source_part];
        const auto ring_end = source.part_rings[source_part + 1];
        const auto local_ring = ring - output.part_rings[part];
        if (ring_begin > ring_end || ring_end > source.rings ||
            local_ring >= ring_end - ring_begin) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, part);
            continue;
        }
        const auto source_ring = ring_begin + local_ring;
        const auto vertex_begin = source.ring_coordinates[source_ring];
        const auto vertex_end = source.ring_coordinates[source_ring + 1];
        if (vertex_begin > vertex_end || vertex_end > source.vertices) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, part);
            continue;
        }
        original_rings[ring] = source_ring;
        const_cast<uint64_t*>(output.ring_coordinates)[ring] =
            vertex_end - vertex_begin;
    }
}

__global__ void gather_vertices(RegionView source, RegionView output,
                                const uint64_t* original_rings,
                                Selected* selected) {
    if (selected->error != CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK ||
        output.ring_coordinates[output.rings] != output.vertices) {
        if (selected->error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK && !blockIdx.x &&
            !threadIdx.x)
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_OUTPUT, output.rings);
        return;
    }
    for (uint64_t vertex = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         vertex < output.vertices; vertex += uint64_t(gridDim.x) * blockDim.x) {
        const auto ring = owner_of(output.ring_coordinates, output.rings, vertex);
        const auto source_ring = original_rings[ring];
        if (source_ring >= source.rings) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, ring);
            continue;
        }
        const auto vertex_begin = source.ring_coordinates[source_ring];
        const auto vertex_end = source.ring_coordinates[source_ring + 1];
        const auto local_vertex = vertex - output.ring_coordinates[ring];
        if (vertex_begin > vertex_end || vertex_end > source.vertices ||
            local_vertex >= vertex_end - vertex_begin) {
            fail(selected, CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY, ring);
            continue;
        }
        const auto source_vertex = vertex_begin + local_vertex;
        auto* coordinates = const_cast<double*>(output.coordinates);
        coordinates[4 * vertex] =
            source.coordinates[source.coordinate_stride * source_vertex];
        coordinates[4 * vertex + 1] =
            source.coordinates[source.coordinate_stride * source_vertex + 1];
        coordinates[4 * vertex + 2] =
            source.coordinate_stride == 4
                ? source.coordinates[4 * source_vertex + 2]
                : 0.0;
        coordinates[4 * vertex + 3] =
            source.coordinate_stride == 4
                ? source.coordinates[4 * source_vertex + 3]
                : 0.0;
    }
}

unsigned blocks(uint64_t count) {
    return static_cast<unsigned>(
        std::max<uint64_t>(1, std::min<uint64_t>(256, (count + 127) / 128)));
}

bool add(uint64_t& total, uint64_t value) {
    if (value > UINT64_MAX - total) return false;
    total += value;
    return true;
}

bool aligned_add(uint64_t& total, uint64_t value) {
    if (total > UINT64_MAX - 255) return false;
    total = (total + 255) & ~uint64_t(255);
    return add(total, value);
}

bool topology_present(const RegionView& source) {
    return source.coordinate_stride == 2 || source.coordinate_stride == 4
               ? source.row_parts && source.part_rings &&
                     source.ring_coordinates &&
                     (!source.rows || (source.states && source.families &&
                                       source.dimensions)) &&
                     (!source.vertices || source.coordinates)
               : false;
}

int cuda_status(cudaError_t status) {
    if (status == cudaSuccess) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    return status == cudaErrorMemoryAllocation ? CUGEO_GEOMETRY_CUDA_CAPACITY
                                                : CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}

int shape_status(const cugeo_geometry_cuda_selected_region_shape& shape) {
    if (shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK) return CUGEO_GEOMETRY_CUDA_SUCCESS;
    return shape.error == CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OVERFLOW ? CUGEO_GEOMETRY_CUDA_CAPACITY
                                                          : CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
}

int query_analyze_temporary(uint64_t input_rows, cudaStream_t stream,
                            size_t* bytes) {
    if (input_rows > cugeo_geometry_cuda::cccl::wide_count_limit) return CUGEO_GEOMETRY_CUDA_CAPACITY;
    if (!input_rows) {
        *bytes = 0;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    auto input = thrust::make_transform_iterator(
        thrust::make_counting_iterator(uint64_t{0}), AnalyzeRow{});
    const auto status = cub::DeviceReduce::Reduce(
        nullptr, *bytes, input,
        static_cast<cugeo_geometry_cuda_selected_region_shape*>(nullptr),
        int64_t(input_rows), MergeShape{}, empty_shape(), stream);
    return cuda_status(status);
}

int query_temporary(uint64_t input_rows,
                    const cugeo_geometry_cuda_selected_region_shape& shape,
                    cudaStream_t stream, size_t* bytes) {
    if (input_rows > cugeo_geometry_cuda::cccl::wide_count_limit ||
        shape.rows >= cugeo_geometry_cuda::cccl::scan_num_tiles_limit ||
        shape.parts >= cugeo_geometry_cuda::cccl::scan_num_tiles_limit ||
        shape.rings >= cugeo_geometry_cuda::cccl::scan_num_tiles_limit)
        return CUGEO_GEOMETRY_CUDA_CAPACITY;
    size_t selected = 0, row_scan = 0, part_scan = 0, ring_scan = 0;
    auto status = cub::DeviceSelect::If(
        nullptr, selected, thrust::make_counting_iterator(uint64_t(0)),
        static_cast<uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        int64_t(input_rows), Keep{nullptr}, stream);
    if (status != cudaSuccess) return cuda_status(status);
    status = cub::DeviceScan::ExclusiveSum(
        nullptr, row_scan, static_cast<uint64_t*>(nullptr),
        static_cast<uint64_t*>(nullptr), int64_t(shape.rows + 1), stream);
    if (status != cudaSuccess) return cuda_status(status);
    status = cub::DeviceScan::ExclusiveSum(
        nullptr, part_scan, static_cast<uint64_t*>(nullptr),
        static_cast<uint64_t*>(nullptr), int64_t(shape.parts + 1), stream);
    if (status != cudaSuccess) return cuda_status(status);
    status = cub::DeviceScan::ExclusiveSum(
        nullptr, ring_scan, static_cast<uint64_t*>(nullptr),
        static_cast<uint64_t*>(nullptr), int64_t(shape.rings + 1), stream);
    if (status != cudaSuccess) return cuda_status(status);
    *bytes = std::max({selected, row_scan, part_scan, ring_scan});
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_selected_region_ready() {
    cudaFuncAttributes attributes{};
#define CHECK(kernel)                                                        \
    do {                                                                     \
        const auto status = cudaFuncGetAttributes(&attributes, kernel);      \
        if (status != cudaSuccess) return int(status);                       \
        if (attributes.localSizeBytes) return int(cudaErrorNotSupported);    \
    } while (0)
    CHECK(gather_rows);
    CHECK(gather_parts);
    CHECK(gather_rings);
    CHECK(gather_vertices);
#undef CHECK
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

extern "C" int cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(
    uint64_t input_rows, uint64_t* bytes, void* stream) {
    if (!bytes) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    size_t temporary = 0;
    auto status = query_analyze_temporary(
        input_rows, static_cast<cudaStream_t>(stream), &temporary);
    if (status) return status;
    uint64_t total = sizeof(cugeo_geometry_cuda_selected_region_shape);
    if (temporary && !aligned_add(total, temporary)) return CUGEO_GEOMETRY_CUDA_CAPACITY;
    *bytes = total;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

extern "C" int cugeo_geometry_cuda_cpp_selected_region_analyze(
    const ZonesView* source, const uint64_t* source_rows,
    const uint8_t* selection_mask, uint64_t input_rows, void* scratch,
    uint64_t scratch_bytes, cugeo_geometry_cuda_selected_region_shape* shape,
    cugeo_geometry_cuda_selected_region_telemetry* telemetry, void* stream) {
    if (shape) *shape = {};
    if (telemetry) *telemetry = {};
    uint64_t required = 0;
    auto status = cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(
        input_rows, &required, stream);
    if (status) return status;
    if (!source || !shape || !telemetry || !topology_present(*source) ||
        (input_rows && !selection_mask) ||
        (!source_rows && input_rows > source->rows) ||
        scratch_bytes < required || !scratch ||
        reinterpret_cast<uintptr_t>(scratch) % 256)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    auto* device_shape = static_cast<cugeo_geometry_cuda_selected_region_shape*>(scratch);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    cudaError_t cuda_result = cudaSuccess;
    // Pageable source of the empty-input upload; it must outlive the
    // synchronize below, not just the call that enqueues the copy.
    const auto initial = empty_shape();
    if (input_rows) {
        const auto temporary_offset = (sizeof(*device_shape) + 255) & ~size_t(255);
        auto* temporary = static_cast<uint8_t*>(scratch) + temporary_offset;
        size_t temporary_bytes = scratch_bytes - temporary_offset;
        auto input = thrust::make_transform_iterator(
            thrust::make_counting_iterator(uint64_t{0}),
            AnalyzeRow{*source, source_rows, selection_mask});
        cuda_result = cub::DeviceReduce::Reduce(
            temporary, temporary_bytes, input, device_shape,
            int64_t(input_rows), MergeShape{}, empty_shape(), cuda_stream);
        if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    } else {
        cuda_result = cudaMemcpyAsync(device_shape, &initial, sizeof(initial),
                                      cudaMemcpyHostToDevice, cuda_stream);
        if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    }
    cuda_result = cudaMemcpyAsync(shape, device_shape, sizeof(*shape),
                                  cudaMemcpyDeviceToHost, cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    cuda_result = cudaStreamSynchronize(cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    telemetry->input_rows = input_rows;
    telemetry->selected_rows = shape->rows;
    telemetry->selected_parts = shape->parts;
    telemetry->selected_rings = shape->rings;
    telemetry->selected_vertices = shape->vertices;
    telemetry->selection_items = input_rows;
    telemetry->topology_items = shape->rows + shape->parts + shape->rings +
                                shape->vertices;
    telemetry->primitive_calls = input_rows ? 1 : 0;
    telemetry->kernel_launches = 0;
    telemetry->scalar_reads = 1;
    telemetry->d2h_bytes = sizeof(*shape);
    return shape_status(*shape);
}

extern "C" int cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
    uint64_t input_rows, const cugeo_geometry_cuda_selected_region_shape* shape,
    uint64_t* bytes, void* stream) {
    if (!shape || !bytes || shape->error || shape->reserved) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    size_t temporary = 0;
    const auto status = query_temporary(
        input_rows, *shape, static_cast<cudaStream_t>(stream), &temporary);
    if (status) return status;
    uint64_t total = 0;
    if (!aligned_add(total, input_rows * sizeof(uint64_t)) ||
        !aligned_add(total, shape->parts * sizeof(uint64_t)) ||
        !aligned_add(total, shape->rings * sizeof(uint64_t)) ||
        !aligned_add(total, sizeof(Selected)) ||
        !aligned_add(total, temporary))
        return CUGEO_GEOMETRY_CUDA_CAPACITY;
    *bytes = total;
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}

extern "C" int cugeo_geometry_cuda_cpp_selected_region_materialize(
    const ZonesView* source, const uint64_t* source_rows,
    const uint8_t* selection_mask, const int64_t* group_keys,
    const uint8_t* group_validity, uint64_t input_rows,
    const cugeo_geometry_cuda_selected_region_shape* shape,
    cugeo_geometry_cuda_selected_region_output* output, void* scratch,
    uint64_t scratch_bytes, cugeo_geometry_cuda_selected_region_telemetry* telemetry,
    void* stream) {
    if (telemetry) *telemetry = {};
    if (output) output->empty_parts = 0;
    if (!source || !shape || !output || !telemetry || shape->error ||
        shape->reserved || !topology_present(*source) ||
        (input_rows && (!selection_mask || !group_keys || !group_validity)) ||
        !output->regions.row_parts || !output->regions.part_rings ||
        !output->regions.ring_coordinates ||
        (shape->rows && (!output->source_rows || !output->regions.states ||
                         !output->regions.families ||
                         !output->regions.dimensions || !output->regions.ids ||
                         !output->regions.id_valid)) ||
        (shape->rows && !source->source_families != !output->regions.source_families) ||
        (shape->vertices && !output->regions.coordinates) ||
        output->regions.rows != shape->rows ||
        output->regions.parts != shape->parts ||
        output->regions.rings != shape->rings ||
        output->regions.vertices != shape->vertices ||
        output->regions.coordinate_stride != 4)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    uint64_t required = 0;
    auto status = cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
        input_rows, shape, &required, stream);
    if (status) return status;
    if (scratch_bytes < required || (required && !scratch) ||
        (scratch && reinterpret_cast<uintptr_t>(scratch) % 256))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;

    output->regions.identity = source->identity;
    uint64_t cursor = 0;
    auto take = [&](uint64_t amount) -> uint8_t* {
        cursor = (cursor + 255) & ~uint64_t(255);
        auto* result = static_cast<uint8_t*>(scratch) + cursor;
        cursor += amount;
        return result;
    };
    auto* positions = reinterpret_cast<uint64_t*>(
        take(input_rows * sizeof(uint64_t)));
    auto* original_parts = reinterpret_cast<uint64_t*>(
        take(shape->parts * sizeof(uint64_t)));
    auto* original_rings = reinterpret_cast<uint64_t*>(
        take(shape->rings * sizeof(uint64_t)));
    auto* selected = reinterpret_cast<Selected*>(take(sizeof(Selected)));
    cursor = (cursor + 255) & ~uint64_t(255);
    auto* temporary = static_cast<uint8_t*>(scratch) + cursor;
    const auto temporary_bytes = required - cursor;

    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    auto cuda_result = cudaMemsetAsync(selected, 0, sizeof(*selected), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    cuda_result = cudaMemsetAsync(&selected->error_row, 0xff,
                                  sizeof(selected->error_row), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);

    size_t primitive_bytes = temporary_bytes;
    cuda_result = cub::DeviceSelect::If(
        temporary, primitive_bytes,
        thrust::make_counting_iterator(uint64_t(0)), positions,
        &selected->count, int64_t(input_rows), Keep{selection_mask}, cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    cuda_result = cudaMemsetAsync(
        const_cast<uint64_t*>(output->regions.row_parts), 0,
        (shape->rows + 1) * sizeof(uint64_t), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    gather_rows<<<blocks(std::max<uint64_t>(shape->rows, 1)), 128, 0,
                  cuda_stream>>>(*source, source_rows, positions, shape->rows,
                                 selection_mask, group_keys, group_validity,
                                 output->regions, output->source_rows, selected);
    cuda_result = cudaGetLastError();
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    primitive_bytes = temporary_bytes;
    cuda_result = cub::DeviceScan::ExclusiveSum(
        temporary, primitive_bytes,
        const_cast<uint64_t*>(output->regions.row_parts),
        const_cast<uint64_t*>(output->regions.row_parts), int64_t(shape->rows + 1),
        cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);

    cuda_result = cudaMemsetAsync(
        const_cast<uint64_t*>(output->regions.part_rings), 0,
        (shape->parts + 1) * sizeof(uint64_t), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    gather_parts<<<blocks(std::max<uint64_t>(shape->parts, 1)), 128, 0,
                   cuda_stream>>>(*source, positions, source_rows,
                                  output->regions, original_parts, selected);
    cuda_result = cudaGetLastError();
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    primitive_bytes = temporary_bytes;
    cuda_result = cub::DeviceScan::ExclusiveSum(
        temporary, primitive_bytes,
        const_cast<uint64_t*>(output->regions.part_rings),
        const_cast<uint64_t*>(output->regions.part_rings),
        int64_t(shape->parts + 1), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);

    cuda_result = cudaMemsetAsync(
        const_cast<uint64_t*>(output->regions.ring_coordinates), 0,
        (shape->rings + 1) * sizeof(uint64_t), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    gather_rings<<<blocks(std::max<uint64_t>(shape->rings, 1)), 128, 0,
                   cuda_stream>>>(*source, output->regions, original_parts,
                                  original_rings, selected);
    cuda_result = cudaGetLastError();
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    primitive_bytes = temporary_bytes;
    cuda_result = cub::DeviceScan::ExclusiveSum(
        temporary, primitive_bytes,
        const_cast<uint64_t*>(output->regions.ring_coordinates),
        const_cast<uint64_t*>(output->regions.ring_coordinates),
        int64_t(shape->rings + 1), cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);

    gather_vertices<<<blocks(std::max<uint64_t>(shape->vertices, 1)), 128, 0,
                      cuda_stream>>>(*source, output->regions, original_rings,
                                     selected);
    cuda_result = cudaGetLastError();
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);

    Selected host{};
    cuda_result = cudaMemcpyAsync(&host, selected, sizeof(host),
                                  cudaMemcpyDeviceToHost, cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    cuda_result = cudaStreamSynchronize(cuda_stream);
    if (cuda_result != cudaSuccess) return cuda_status(cuda_result);
    if (host.error != CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    if (host.count != shape->rows) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    output->empty_parts = host.empty_parts;

    telemetry->input_rows = input_rows;
    telemetry->selected_rows = shape->rows;
    telemetry->selected_parts = shape->parts;
    telemetry->selected_rings = shape->rings;
    telemetry->selected_vertices = shape->vertices;
    telemetry->selection_items = input_rows;
    telemetry->topology_items = shape->rows + shape->parts + shape->rings +
                                shape->vertices;
    telemetry->copied_vertices = shape->vertices;
    telemetry->primitive_calls = 4;
    telemetry->kernel_launches = 4;
    telemetry->scalar_reads = 1;
    telemetry->d2h_bytes = sizeof(host);
    return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
