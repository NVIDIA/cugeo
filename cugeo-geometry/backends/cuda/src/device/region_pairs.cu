// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "region_pairs.h"

#include "region_pair_device.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_segmented_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr unsigned kThreads = 256;

unsigned blocks(uint64_t items) { return cugeo_geometry_cuda::region_pair::grid_blocks(items, kThreads); }

__device__ uint8_t state(const uint8_t* states, uint64_t row) {
    return row == UINT64_MAX ? uint8_t(CUGEO_GEOMETRY_CUDA_NULL) : states[row];
}

// 1 when both rows of the pair are NONEMPTY.
struct Live {
    cugeo_geometry_cuda_region_pairs_maps maps;
    __device__ uint64_t operator()(uint64_t pair) const {
        return state(maps.left_states, maps.left_rows[pair]) == CUGEO_GEOMETRY_CUDA_NONEMPTY &&
               state(maps.right_states, maps.right_rows[pair]) == CUGEO_GEOMETRY_CUDA_NONEMPTY;
    }
};

// Tile t's first pair, or the end of the call past the last tile.
struct TileStart {
    uint64_t tile, count;
    __device__ uint64_t operator()(uint64_t t) const { return t * tile < count ? t * tile : count; }
};

__global__ void classify(cugeo_geometry_cuda_region_pairs_maps maps, uint64_t count, uint8_t* values,
                         uint8_t* validity, cugeo_geometry_cuda_region_pairs_control* control) {
    unsigned long long present = ~0ull;
    for (uint64_t pair = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; pair < count;
         pair += uint64_t(gridDim.x) * blockDim.x) {
        const bool valid = state(maps.left_states, maps.left_rows[pair]) != CUGEO_GEOMETRY_CUDA_NULL &&
                           state(maps.right_states, maps.right_rows[pair]) != CUGEO_GEOMETRY_CUDA_NULL;
        values[pair] = 0;
        validity[pair] = valid;
        if (valid) {
            const auto l=maps.left_rows[pair],r=maps.right_rows[pair];
            const bool skip_empty=maps.operation==CUGEO_GEOMETRY_CUDA_COVERS &&
                (maps.left_states[l]==CUGEO_GEOMETRY_CUDA_EMPTY || maps.right_states[r]==CUGEO_GEOMETRY_CUDA_EMPTY);
            const auto ls=maps.left_srid ? maps.left_srid[l] : maps.left_uniform;
            const auto rs=maps.right_srid ? maps.right_srid[r] : maps.right_uniform;
            if (!skip_empty && ls!=rs && pair<present) present=pair;
        }
    }
    if (present != ~0ull) atomicMin(&control->first_mixed, present);
}

__global__ void reset(cugeo_geometry_cuda_region_pairs_control* control) {
    control->first_mixed = ~0ull;
    control->selected = 0;
}

__global__ void gather(cugeo_geometry_cuda_region_pairs_maps maps, const uint64_t* positions, uint64_t count,
                       cugeo_geometry_cuda_region_pair_candidate* candidates) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto pair = positions[i];
        candidates[i] = {maps.left_rows[pair], maps.right_rows[pair]};
    }
}

__global__ void scatter(const uint64_t* positions, const uint8_t* flags, uint64_t count,
                        uint8_t* values) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x)
        values[positions[i]] = flags[i] != 0;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_region_pairs_ready() {
    cudaFuncAttributes attributes{};
    for (const void* kernel :
         {reinterpret_cast<const void*>(reset), reinterpret_cast<const void*>(classify),
          reinterpret_cast<const void*>(gather), reinterpret_cast<const void*>(scatter)}) {
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return int(status);
    }
    return cudaSuccess;
}

extern "C" int cugeo_geometry_cuda_cpp_region_pairs_classify(cugeo_geometry_cuda_region_pairs_maps maps, uint64_t count,
                                               uint64_t tile, uint8_t* values, uint8_t* validity,
                                               uint64_t* tile_counts,
                                               cugeo_geometry_cuda_region_pairs_control* control, void* scratch,
                                               size_t* scratch_bytes, cugeo_geometry_cuda_region_pair_work* work,
                                               void* stream) {
    if (!scratch_bytes || !tile || count > static_cast<uint64_t>(INT64_MAX))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    const auto tiles = static_cast<int64_t>((count + tile - 1) / tile);
    const auto live = cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0}, Live{maps});
    const auto starts =
        cuda::make_transform_iterator(cuda::counting_iterator<uint64_t>{0}, TileStart{tile, count});
    if (!scratch)
        return int(cub::DeviceSegmentedReduce::Reduce(nullptr, *scratch_bytes, live, tile_counts,
                                                      tiles, starts, starts + 1,
                                                      cuda::std::plus<uint64_t>{}, uint64_t{0},
                                                      cuda_stream));
    if (!control || !work ||
        (count && (!maps.left_rows || !maps.right_rows || !values || !validity || !tile_counts)))
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    reset<<<1, 1, 0, cuda_stream>>>(control);
    if (const auto failed = cugeo_geometry_cuda::region_pair::launched(work)) return int(failed);
    if (!count) return cudaSuccess;
    classify<<<blocks(count), kThreads, 0, cuda_stream>>>(maps, count, values, validity, control);
    if (const auto failed = cugeo_geometry_cuda::region_pair::launched(work)) return int(failed);
    return int(cugeo_geometry_cuda::region_pair::primitive(
        work, cub::DeviceSegmentedReduce::Reduce(scratch, *scratch_bytes, live, tile_counts, tiles,
                                                 starts, starts + 1, cuda::std::plus<uint64_t>{},
                                                 uint64_t{0}, cuda_stream)));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pairs_select(cugeo_geometry_cuda_region_pairs_maps maps, uint64_t first,
                                             uint64_t count, uint64_t* positions,
                                             cugeo_geometry_cuda_region_pairs_control* control, void* scratch,
                                             size_t* scratch_bytes, cugeo_geometry_cuda_region_pair_work* work,
                                             void* stream) {
    if (!scratch_bytes || count > static_cast<uint64_t>(INT64_MAX)) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    const cuda::counting_iterator<uint64_t> pairs{first};
    const auto live = cuda::make_transform_iterator(pairs, Live{maps});
    if (!scratch)
        return int(cub::DeviceSelect::Flagged(nullptr, *scratch_bytes, pairs, live, positions,
                                              static_cast<uint64_t*>(nullptr),
                                              static_cast<int64_t>(count),
                                              static_cast<cudaStream_t>(stream)));
    if (!control || !work || (count && !positions)) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    return int(cugeo_geometry_cuda::region_pair::primitive(
        work, cub::DeviceSelect::Flagged(scratch, *scratch_bytes, pairs, live, positions,
                                         &control->selected, static_cast<int64_t>(count),
                                         static_cast<cudaStream_t>(stream))));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pairs_candidates(cugeo_geometry_cuda_region_pairs_maps maps,
                                                 const uint64_t* positions, uint64_t count,
                                                 cugeo_geometry_cuda_region_pair_candidate* candidates,
                                                 cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    if (!count) return cudaSuccess;
    if (!maps.left_rows || !maps.right_rows || !positions || !candidates || !work)
        return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    gather<<<blocks(count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(maps, positions,
                                                                             count, candidates);
    return int(cugeo_geometry_cuda::region_pair::launched(work));
}

extern "C" int cugeo_geometry_cuda_cpp_region_pairs_scatter(const uint64_t* positions, const uint8_t* flags,
                                              uint64_t count, uint8_t* values,
                                              cugeo_geometry_cuda_region_pair_work* work, void* stream) {
    if (!count) return cudaSuccess;
    if (!positions || !flags || !values || !work) return CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR;
    scatter<<<blocks(count), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(positions, flags,
                                                                              count, values);
    return int(cugeo_geometry_cuda::region_pair::launched(work));
}
