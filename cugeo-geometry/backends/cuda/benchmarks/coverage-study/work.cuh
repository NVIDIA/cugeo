// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace coverage_study {
struct Work { uint64_t ray_edges, segment_tests; };
// Each CUDA thread owns its counter; a warp reduces them after one pair.
static __device__ Work* lanes;
__device__ inline Work& current() {
    return lanes[uint64_t(blockIdx.x) * blockDim.x + threadIdx.x];
}
}
