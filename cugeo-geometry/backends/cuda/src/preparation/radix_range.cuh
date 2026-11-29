// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <cub/block/block_reduce.cuh>

namespace cugeo_geometry_cuda_radix_range {
struct Interval { uint32_t begin, end; };

inline Interval interval(uint64_t variation) {
    if (!variation) return {0, 0};
    return {static_cast<uint32_t>(__builtin_ctzll(variation)),
            64u - static_cast<uint32_t>(__builtin_clzll(variation))};
}

struct BitsOr {
    __device__ unsigned long long operator()(unsigned long long a, unsigned long long b) const {
        return a | b;
    }
};

// All 128 threads must reach this point, including threads without an input row.
// Caller zeroes the scalar in the same stream before key generation. Key input,
// scalar reduction and subsequent host observation are distinct ordered phases.
__device__ inline void finish(unsigned long long local, unsigned long long* output) {
    using Reduce = cub::BlockReduce<unsigned long long, 128>;
    __shared__ Reduce::TempStorage storage;
    const auto combined = Reduce(storage).Reduce(local, BitsOr{});
    if (threadIdx.x == 0) atomicOr(output, combined);
}

struct Observation {
    uint64_t rows, variation;
    uint32_t begin, end, selector, active;
};
static_assert(sizeof(Observation) == 32, "private experiment observation layout");
}
