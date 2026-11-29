// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
namespace cugeo_geometry_cuda::fragments {
// Extracted from the existing checked CountRows consumer. Every update proves
// the remaining range before CAS; neither signed counts nor telemetry wrap.
__device__ inline bool checked_increment(unsigned long long* pointer,uint64_t amount,int* error,uint64_t limit=INT64_MAX) {
    auto old=atomicAdd(pointer,0ull);
    for (;;) {
        if (old>limit || amount>limit-old) { atomicExch(error,2); return false; }
        const auto got=atomicCAS(pointer,old,old+amount);
        if (got==old) return true;
        old=got;
    }
}
// A query visits each declared point/region pair at most once. If the checked
// Cartesian upper bound fits uint64, these monotone telemetry sums cannot wrap.
// Use the hardware reduction in that common case; enormous domains keep CAS.
// Grouped Int64 counts use an independent signed bound (count_increment.cuh),
// and retain checked_increment whenever that stronger proof is unavailable.
__device__ inline void metric_increment(unsigned long long* pointer,int* error,bool bounded) {
    if (bounded) atomicAdd(pointer,1ull);
    else checked_increment(pointer,1,error,UINT64_MAX);
}

}
