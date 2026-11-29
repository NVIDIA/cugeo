// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "region_pair_cursor.h"
#include "geometry_gather.h"

#include "../fragments/persistent_lanes.cuh"

#include "../geometry/region_region_warp.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace cugeo_geometry_cuda::region_pair {

// Optional gather totals are parts/rings/vertices of a padded-row view. Host
// capacities size launches; kernels load these extents before any geometry read.
template<class View>
__device__ inline View live_regions(View view,
    const cugeo_geometry_cuda_cpp_gather_counts* extents, const uint32_t* fault = nullptr) {
    if (fault && *fault) { view.rows = view.parts = view.rings = view.vertices = 0; return view; }
    if (extents) {
        view.parts = extents->parts; view.rings = extents->rings; view.vertices = extents->vertices;
    }
    return view;
}
__device__ inline uint64_t live_count(uint64_t capacity, const uint64_t* count) {
    return count ? min(capacity, *count) : capacity;
}

__device__ __forceinline__ uint64_t source_row(const cugeo_geometry_cuda_prepared_view& view, uint64_t row) {
    return view.source_rows ? view.source_rows[row] : row;
}

__device__ inline void publish_error(cugeo_geometry_cuda_region_pair_control* control,
                                     const cugeo_geometry_cuda_prepared_view& left_view,
                                     const cugeo_geometry_cuda_prepared_view& right_view, uint64_t left,
                                     uint64_t right) {
    if (atomicCAS(&control->error, CUGEO_GEOMETRY_CUDA_REGION_PAIR_OK, CUGEO_GEOMETRY_CUDA_REGION_PAIR_UNSUPPORTED_NUMERIC) ==
        CUGEO_GEOMETRY_CUDA_REGION_PAIR_OK) {
        control->error_left = source_row(left_view, left);
        control->error_right = source_row(right_view, right);
    }
}

__device__ __forceinline__ bool shells_admit(uint32_t operation, geometry::Box left,
                                             geometry::Box right) {
    if (operation == CUGEO_GEOMETRY_CUDA_CONTAINS || operation == CUGEO_GEOMETRY_CUDA_COVERS)
        return geometry::contains(left, right);
    if (operation == CUGEO_GEOMETRY_CUDA_WITHIN || operation == CUGEO_GEOMETRY_CUDA_COVERED_BY)
        return geometry::contains(right, left);
    return geometry::overlaps(left, right);
}

inline geometry::region_region_warp::Topology device_topology(
    const cugeo_geometry_cuda_prepared_view& view, const cugeo_geometry_cuda_region_pair_topology& topology) {
    return {static_cast<const geometry::Box*>(topology.blocks),
            static_cast<const geometry::Box*>(topology.superblocks),
            static_cast<const geometry::Box*>(topology.hyperblocks), topology.ring_starts,
            static_cast<const geometry::Box*>(view.part_bounds),
            static_cast<const geometry::Box*>(view.part_superblocks),
            topology.lone_segments};
}

// The grid of a grid-stride kernel over `items` threads: one thread per
// item, at most 2^20 blocks. The environment variable
// CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS (a positive count, read once per
// process) lowers that cap so that tests make every grid-stride loop wrap.
inline unsigned grid_blocks(uint64_t items, unsigned threads) {
    static const uint64_t cap = [] {
        const char* text = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_REGION_PAIR_GRID_BLOCKS");
        const uint64_t limit = uint64_t{1} << 20;
        const uint64_t value = text ? std::strtoull(text, nullptr, 10) : 0;
        return value ? std::min(value, limit) : limit;
    }();
    return static_cast<unsigned>(
        std::max<uint64_t>(1, std::min<uint64_t>(cap, (items + threads - 1) / threads)));
}

// One resident wave at the block size the kernel's occupancy query chooses.
// The existing grid cap still forces stride coverage in the wrapped tests.
template <class Kernel>
inline int resident_grid(Kernel kernel, uint64_t items, unsigned& grid, unsigned& threads) {
    int minimum_grid = 0, block = 0;
    if (const auto status = cudaOccupancyMaxPotentialBlockSize(&minimum_grid, &block, kernel, 0, 0))
        return status;
    if (block <= 0) return int(cudaErrorInvalidConfiguration);
    threads = static_cast<unsigned>(block);
    uint64_t lanes = UINT64_MAX;
    if (const auto status = fragments::fold_resident_lanes(kernel, threads, &lanes)) return status;
    if (lanes < threads) return int(cudaErrorInvalidConfiguration);
    grid = static_cast<unsigned>(std::min<uint64_t>(grid_blocks(items, threads), lanes / threads));
    return 0;
}

// The status of the kernel launch just submitted; `work` counts it when the
// runtime accepted it.
inline cudaError_t launched(cugeo_geometry_cuda_region_pair_work* work) {
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) ++work->launches;
    return status;
}

// The status of a CUB call; `work` counts it when it succeeded.
inline cudaError_t primitive(cugeo_geometry_cuda_region_pair_work* work, cudaError_t status) {
    if (status == cudaSuccess) ++work->primitive_calls;
    return status;
}

}  // namespace cugeo_geometry_cuda::region_pair
