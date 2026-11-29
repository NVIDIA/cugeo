// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

namespace cugeo_geometry_cuda::preparation {
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool increasing_key(const int64_t* keys,const uint8_t* valid,uint64_t row) {
    if (valid[row]!=1) return false;
    return !row || (valid[row-1]==1 && keys[row-1]<keys[row]);
}
#ifdef __CUDACC__
// Defined in group_order.cuh.
__global__ void increasing_groups(const int64_t* keys,uint64_t count,
                                  uint64_t* codes,int64_t* group_keys,uint8_t* group_valid);
#endif
}
