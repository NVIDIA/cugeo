// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the Morton order of one KNN bound certificate page: 32-bit keys of
// the page's query Points inside the prepared root box and their CUB radix
// sort. Does not own the certificate kernels that consume the order
// (point_region_knn_bound.cu, point_region_knn_bound_walk.cu) or its storage
// (the certificate cursor).

#include "point_region_knn_bound.h"
#include "point_region_knn_bound.cuh"

#include "../geometry/morton_code.h"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_radix_sort.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

using cugeo_geometry_cuda::geometry::Box;

constexpr unsigned kOrderThreads = 256;

unsigned order_blocks(uint64_t rows) {
    return static_cast<unsigned>(std::min<uint64_t>(
        65535, std::max<uint64_t>(1, (rows + kOrderThreads - 1) /
                                         kOrderThreads)));
}

// 16 bits per axis of the query's position in the root box. The key only
// groups nearby queries; the certificates never depend on it.
__device__ __forceinline__ uint32_t quantize(double value, float minimum,
                                             float scale) {
    const auto cell = (float(value) - minimum) * scale;
    return cell >= 0.f ? static_cast<uint32_t>(fminf(cell, 65535.f)) : 0u;
}

__global__ void page_keys(cugeo_geometry_cuda_rt_points points, cugeo_geometry_cuda_prepared_view view,
                          CertificatePage page, uint32_t* keys,
                          uint32_t* positions) {
    const auto root = cugeo_geometry_cuda::knn_bound::root_box(view);
    const auto width = root.xmax - root.xmin;
    const auto height = root.ymax - root.ymin;
    const float x_scale =
        width > 0.f && isfinite(width) ? 65536.f / width : 0.f;
    const float y_scale =
        height > 0.f && isfinite(height) ? 65536.f / height : 0.f;
    for (uint64_t output = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         output < page.rows; output += uint64_t(gridDim.x) * blockDim.x) {
        const auto query = page.query(output);
        uint32_t key = UINT32_MAX;
        if (points.states[points.operand_rows.slot(query)] == CUGEO_GEOMETRY_CUDA_NONEMPTY)
            key = static_cast<uint32_t>(
                cugeo_geometry_cuda::geometry::morton_code::encode(
                    quantize(points.coordinates[4 * points.operand_rows.slot(query)], root.xmin,
                             x_scale),
                    quantize(points.coordinates[4 * points.operand_rows.slot(query) + 1], root.ymin,
                             y_scale)));
        keys[output] = key;
        positions[output] = static_cast<uint32_t>(output);
    }
}

cudaError_t sort(void* scratch, size_t& bytes, uint32_t* keys,
                 uint32_t* positions, uint64_t rows, bool* flipped,
                 cudaStream_t stream) {
    cub::DoubleBuffer<uint32_t> key_buffer(keys, keys ? keys + rows : nullptr);
    cub::DoubleBuffer<uint32_t> position_buffer(
        positions, positions ? positions + rows : nullptr);
    const auto status = cub::DeviceRadixSort::SortPairs(
        scratch, bytes, key_buffer, position_buffer,
        static_cast<int64_t>(rows), 0, 32, stream);
    if (flipped) *flipped = position_buffer.selector != 0;
    return status;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_order_scratch(
    uint64_t rows, uint64_t* bytes) {
    if (!bytes || rows >= UINT32_MAX) return int(cudaErrorInvalidValue);
    size_t required = 0;
    const auto status =
        sort(nullptr, required, nullptr, nullptr, rows, nullptr, nullptr);
    *bytes = required;
    return int(status);
}

extern "C" int cugeo_geometry_cuda_cpp_point_region_knn_bound_order(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const CertificatePage* page, uint32_t* keys, uint32_t* positions,
    void* scratch, uint64_t scratch_bytes, const uint32_t** order,
    void* stream) {
    if (!points || !view || !page || !order || !stream ||
        page->rows >= UINT32_MAX ||
        (page->rows && (!keys || !positions || !scratch)))
        return int(cudaErrorInvalidValue);
    *order = nullptr;
    if (!page->rows) return 0;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    page_keys<<<order_blocks(page->rows), kOrderThreads, 0, cuda_stream>>>(
        *points, *view, *page, keys, positions);
    if (const auto status = cudaGetLastError()) return int(status);
    bool flipped = false;
    size_t bytes = scratch_bytes;
    if (const auto status = sort(scratch, bytes, keys, positions, page->rows,
                                 &flipped, cuda_stream))
        return int(status);
    *order = flipped ? positions + page->rows : positions;
    return 0;
}
