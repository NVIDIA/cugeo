// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "xy_projection.cuh"

namespace cugeo_geometry_cuda::preparation {
// Custom kernel: it reads only the X and Y slots, and no CCCL form that does matched its time.
__global__ void project_xy_bits(const uint64_t* source,uint64_t* destination,uint64_t count) {
    for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=uint64_t(gridDim.x)*blockDim.x) {
        destination[2*i]=source[4*i]; destination[2*i+1]=source[4*i+1];
    }
}
}
