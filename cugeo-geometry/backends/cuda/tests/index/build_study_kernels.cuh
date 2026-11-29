// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Prototype construction and maintenance mechanisms of the point quadtree,
// measured by build_study.cu. Test-only: nothing here is linked into the SDK
// or selectable by a provider.
//
// - Quadtree keys from the FP64 midpoint loop or its ordered-integer form,
//   both equal to qt::morton_code.
// - Batched insert by merging a sorted batch into the sorted arrays, and
//   batched delete by compaction.
//
// Sizes are 64-bit throughout; launches use grid-stride loops.

#include "index/quadtree.cuh"
#include "index/quadtree_batch_walk.cuh"

#include <cub/device/device_merge.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/std/functional>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace study {

namespace qt = cugeo_geometry_cuda::index::quadtree;

struct Box {
    double xmin, ymin, xmax, ymax;
};

inline unsigned grid_for(std::uint64_t items) {
    return static_cast<unsigned>(
        std::min<std::uint64_t>(65535 * 4, (items + 255) / 256));
}

#define STUDY_LOOP(i, count)                                             \
    for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x +      \
                           threadIdx.x;                                  \
         i < (count); i += std::uint64_t(gridDim.x) * blockDim.x)

// Keys (qt::morton_code) and row ids (row_base + i) of n all-active points.
__global__ void fp64_keys(const double* xy, std::uint64_t n, qt::Bounds root,
                          std::uint32_t depth, std::uint64_t row_base,
                          std::uint64_t* keys, std::uint64_t* rows) {
    STUDY_LOOP(i, n) {
        rows[i] = row_base + i;
        keys[i] = qt::morton_code(xy[2 * i], xy[2 * i + 1], root, depth);
    }
}

// Keys of n all-active points from the quadtree's ordered-integer midpoint
// loop, the form its batch cursor quantizes queries with.
__global__ void ordered_keys(const double* xy, std::uint64_t n,
                             qt::Bounds root, std::uint32_t depth,
                             std::uint64_t* keys, std::uint64_t* rows) {
    STUDY_LOOP(i, n) {
        rows[i] = i;
        keys[i] = cugeo_geometry_cuda::geometry::morton_code::encode(
            std::uint32_t(qt::batch_coordinate_code(xy[2 * i], root.xmin,
                                                    root.xmax, depth)),
            std::uint32_t(qt::batch_coordinate_code(xy[2 * i + 1], root.ymin,
                                                    root.ymax, depth)));
    }
}

// keep[i] = 1 when sorted position i holds a row not marked deleted.
__global__ void keep_flags(const std::uint64_t* rows, std::uint64_t n,
                           const std::uint8_t* deleted, std::uint8_t* keep) {
    STUDY_LOOP(i, n) keep[i] = !deleted[rows[i]];
}

// Byte sizes of the CUB temporaries each mechanism needs.
struct Scratch {
    std::size_t radix = 0;   // pairs sort of n items
    std::size_t select = 0;  // select of n items
    std::size_t merge = 0;   // merge of n + m items
};

inline Scratch scratch_bytes(std::uint64_t n, std::uint64_t m) {
    Scratch s;
    cub::DoubleBuffer<std::uint64_t> k(nullptr, nullptr), v(nullptr, nullptr);
    cub::DeviceRadixSort::SortPairs(nullptr, s.radix, k, v, n, 0, 64);
    cub::DeviceSelect::Flagged(nullptr, s.select,
                               static_cast<std::uint64_t*>(nullptr),
                               static_cast<std::uint8_t*>(nullptr),
                               static_cast<std::uint64_t*>(nullptr),
                               static_cast<std::uint64_t*>(nullptr), n);
    cub::DeviceMerge::MergePairs(
        nullptr, s.merge, static_cast<std::uint64_t*>(nullptr),
        static_cast<std::uint64_t*>(nullptr), n,
        static_cast<std::uint64_t*>(nullptr),
        static_cast<std::uint64_t*>(nullptr), m,
        static_cast<std::uint64_t*>(nullptr),
        static_cast<std::uint64_t*>(nullptr), cuda::std::less<>{});
    return s;
}

}  // namespace study
