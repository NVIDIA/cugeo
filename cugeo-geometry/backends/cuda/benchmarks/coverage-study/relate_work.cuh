// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace relate_study {
#define RELATE_STUDY_FIELDS(X) \
    X(shell_tests) X(shell_rejected) X(rectangle_tests) X(rectangle_settled) \
    X(plans) X(whole_plans) X(planned_items) X(holder_items) X(held_items) \
    X(claimed) X(skipped) X(executed) X(finalized) X(refused) \
    X(ray_edges) X(lane_meets) X(warp_meets) X(near_memberships) \
    X(near_ray_comparisons) X(lone_ray_comparisons) X(crossing_orientations) \
    X(lone_locations) X(near_locations) X(areal_locations) X(piece_fallbacks)
#define RELATE_STUDY_ENUM(name) name,
enum Field { RELATE_STUDY_FIELDS(RELATE_STUDY_ENUM) field_count };
#undef RELATE_STUDY_ENUM
struct Counts { unsigned long long value[field_count]; };
struct Launch { uint64_t grid, count_grid, final_grid, limit, variant; };
#ifdef RELATE_STUDY_OWNER
static __device__ Counts* lanes;
__device__ inline Counts& current() {
    return lanes[uint64_t(blockIdx.x) * blockDim.x + threadIdx.x];
}
__device__ __noinline__ void add(Field field, uint64_t n=1) { current().value[field] += n; }
__device__ inline void flush(Counts* out, unsigned lane) {
    for (unsigned f=ray_edges; f<field_count; ++f) {
        auto n=current().value[f];
        for (unsigned delta=16; delta; delta>>=1) n+=__shfl_down_sync(0xffffffffu,n,delta);
        if (lane==0 && n) atomicAdd(out->value+f,n);
    }
}
#endif
}
