// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "group_order.h"

namespace cugeo_geometry_cuda::preparation {
// Fuse code, original signed key and validity publication for a completely
// verified increasing domain; all three outputs share its row identity.
__global__ void increasing_groups(const int64_t* keys,uint64_t count,
                                  uint64_t* codes,int64_t* group_keys,uint8_t* group_valid) {
    for (uint64_t row=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<count;
         row+=uint64_t(gridDim.x)*blockDim.x) {
        codes[row]=row;group_keys[row]=keys[row];group_valid[row]=1;
    }
}
}
