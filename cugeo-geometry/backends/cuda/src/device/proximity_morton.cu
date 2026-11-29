// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "proximity_morton.h"

#include "../geometry/proximity_index.cuh"
#include "../geometry/proximity_morton.cuh"
#include "../geometry/tree_bounds.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cuda/std/algorithm>
#include <cuda/std/limits>

namespace {

using cugeo_geometry_cuda::geometry::Box;
using cugeo_geometry_cuda::proximity_morton::Header;

unsigned blocks(uint64_t count) {
    const auto value = count / 128 + (count % 128 != 0);
    return static_cast<unsigned>(value > 65535 ? 65535 : value);
}

__device__ void atomic_max_positive(double* output, double value) {
    atomicMax(reinterpret_cast<unsigned long long*>(output),
              static_cast<unsigned long long>(__double_as_longlong(value)));
}

__global__ void initialize(cugeo_geometry_cuda_prepared_view view, Header* header) {
    if (blockIdx.x || threadIdx.x) return;
    *header = {};
    if (!view.tree_leaves) return;
    const auto* tree = static_cast<const Box*>(view.tree);
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto extent = cugeo_geometry_cuda::geometry::tree_box(
        tree, bounds, view.order, view.tree_leaves, 1);
    header->extent = {extent.xmin, extent.ymin, extent.xmax, extent.ymax};
    header->valid = cugeo_geometry_cuda::geometry::present(extent) &&
                            isfinite(double(extent.xmin)) &&
                            isfinite(double(extent.ymin)) &&
                            isfinite(double(extent.xmax)) &&
                            isfinite(double(extent.ymax))
                        ? 1u
                        : 0u;
    if (!header->valid) return;
    const auto x0 = double(extent.xmin), x1 = double(extent.xmax);
    const auto y0 = double(extent.ymin), y1 = double(extent.ymax);
    const auto maximum = double(UINT32_MAX);
    header->window_scale[0] = __ddiv_rd(maximum, __dsub_ru(x1, x0));
    header->window_scale[1] = __ddiv_rd(maximum, __dsub_ru(y1, y0));
    header->window_scale[2] = __ddiv_ru(maximum, __dsub_rd(x1, x0));
    header->window_scale[3] = __ddiv_ru(maximum, __dsub_rd(y1, y0));
}

__global__ void seed(cugeo_geometry_cuda_prepared_view view, const uint8_t* flags,
                     Header* header, uint64_t* keys, uint64_t* rows) {
    const auto* bounds = static_cast<const Box*>(view.bounds);
    const auto extent = header->extent;
    const auto stride = uint64_t(gridDim.x) * blockDim.x;
    for (uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         position < view.regions.rows; position += stride) {
        const auto row = view.order[position];
        if (row == UINT64_MAX ||
            view.regions.states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            keys[position] = UINT64_MAX;
            rows[position] = UINT64_MAX;
            continue;
        }
        const auto policy = flags[view.tree_leaves + position];
        const auto box = bounds[row];
        if (!(policy & cugeo_geometry_cuda::proximity_index::finite_bounds) ||
            !cugeo_geometry_cuda::geometry::present(box)) {
            atomicExch(&header->valid, 0u);
            keys[position] = UINT64_MAX;
            rows[position] = UINT64_MAX;
            continue;
        }
        const double center_x =
            (double(box.xmin) + double(box.xmax)) * 0.5;
        const double center_y =
            (double(box.ymin) + double(box.ymax)) * 0.5;
        const double left = __dsub_ru(center_x, double(box.xmin));
        const double right = __dsub_ru(double(box.xmax), center_x);
        const double lower = __dsub_ru(center_y, double(box.ymin));
        const double upper = __dsub_ru(double(box.ymax), center_y);
        const double side =
            fmax(double(extent.xmax) - double(extent.xmin),
                 double(extent.ymax) - double(extent.ymin));
        const auto size_class = cugeo_geometry_cuda::proximity_morton::size_class(
            fmax(fmax(left, right), fmax(lower, upper)), side);
        auto& limits = header->classes[size_class];
        atomic_max_positive(&limits.left, left);
        atomic_max_positive(&limits.right, right);
        atomic_max_positive(&limits.lower, lower);
        atomic_max_positive(&limits.upper, upper);
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &header->nonempty_rows),
                  1ull);
        const auto qx = cugeo_geometry_cuda::proximity_morton::quantize_down(
            center_x, double(extent.xmin), double(extent.xmax));
        const auto qy = cugeo_geometry_cuda::proximity_morton::quantize_down(
            center_y, double(extent.ymin), double(extent.ymax));
        keys[position] =
            cugeo_geometry_cuda::proximity_morton::class_key(size_class, qx, qy);
        rows[position] = row;
    }
}

// Class boundaries of the sorted keys (one thread per boundary).
__global__ void class_begins(Header* header, const uint64_t* keys,
                             uint64_t count) {
    const auto size_class = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (size_class > cugeo_geometry_cuda::proximity_morton::size_classes) return;
    const auto key = size_class << cugeo_geometry_cuda::proximity_morton::class_shift;
    header->begin[size_class] = static_cast<uint64_t>(
        cuda::std::lower_bound(keys, keys + count, key) - keys);
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_ready() {
    cudaFuncAttributes attributes{};
    for (const void* kernel : {reinterpret_cast<const void*>(initialize),
                               reinterpret_cast<const void*>(seed),
                               reinterpret_cast<const void*>(class_begins)}) {
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status || attributes.localSizeBytes)
            return status ? int(status)
                          : int(cudaErrorInvalidConfiguration);
    }
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_initialize(
    const cugeo_geometry_cuda_prepared_view* view, Header* header, void* stream) {
    initialize<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(*view, header);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_seed(
    const cugeo_geometry_cuda_prepared_view* view, const uint8_t* flags, Header* header,
    uint64_t* keys, uint64_t* rows, void* stream) {
    if (!view->regions.rows) return 0;
    seed<<<blocks(view->regions.rows), 128, 0,
           static_cast<cudaStream_t>(stream)>>>(*view, flags, header, keys,
                                                rows);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_proximity_morton_classes(Header* header,
                                                  const uint64_t* keys,
                                                  uint64_t count,
                                                  void* stream) {
    class_begins<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        header, keys, count);
    return cudaGetLastError();
}
