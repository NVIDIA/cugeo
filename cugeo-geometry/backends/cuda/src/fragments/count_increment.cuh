// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "consumers.cuh"

namespace cugeo_geometry_cuda::fragments {
// The provider proves this for the complete declared domain, before tiling:
// freshly zeroed group counts, at most one update per original pair, and
// point_count*region_count <= INT64_MAX. An unknown proof retains checked CAS.
__device__ inline void count_increment(unsigned long long* pointer,int* error,bool bounded_counts) {
    if(bounded_counts) atomicAdd(pointer,1ull);
    else checked_increment(pointer,1,error);
}
}
