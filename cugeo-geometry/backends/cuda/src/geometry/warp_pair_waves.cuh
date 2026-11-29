// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: dense waves over the pairs of two sets of up to 32 items each (one
// per lane of a warp) whose fp32 boxes overlap. The warp first finds those
// pairs with fp32 box tests, then hands them out 32 at a time, one per lane,
// so that the exact work that follows runs on full warps. Exact geometry
// here is FP64, which many GPUs run at a small fraction of the FP32 rate
// (1/64 on Ada), and a warp instruction costs the same with one lane active
// as with 32: testing one broadcast item at a time against every lane
// leaves most of each FP64 instruction idle.
// Does not own: what a pair computes, or which items exist and what their
// boxes are (the caller's).

#include "tree_bounds.cuh"

#include <cstdint>

namespace cugeo_geometry_cuda::geometry::warp_pair_waves {

constexpr unsigned kFullMask = 0xffffffffu;

__device__ __forceinline__ Box shuffle(const Box& box, unsigned source) {
    return {__shfl_sync(kFullMask, box.xmin, source), __shfl_sync(kFullMask, box.ymin, source),
            __shfl_sync(kFullMask, box.xmax, source), __shfl_sync(kFullMask, box.ymax, source)};
}

// The position of set bit `k` (from 0) of `mask`, which has more than k.
__device__ __forceinline__ unsigned nth_set(unsigned mask, unsigned k) {
    for (; k; --k) mask &= mask - 1;
    return __ffs(mask) - 1;
}

// Calls wave(active, mine, theirs) for successive waves until every pair
// (item `mine` of the first set, item `theirs` of the second, as lane
// numbers) whose boxes overlap was handed out, or a wave returns true (then
// returns true). Each active lane holds one pair; `mine_ok` and `their_ok`
// say whether the lane's item of each set exists. Warp-uniform: every lane
// calls every wave. `keep(mine, theirs)` (lane numbers, called by the lane
// holding `mine`) may drop pairs before they are handed out.
template <class Keep, class Wave>
__device__ inline bool overlapping_pairs(const Box& mine_box, bool mine_ok, const Box& their_box,
                                         bool their_ok, unsigned lane, Keep&& keep,
                                         Wave&& wave) {
    const auto theirs = __ballot_sync(kFullMask, their_ok);
    if (!theirs || !__any_sync(kFullMask, mine_ok)) return false;
    // Four sources at a time, so that their shuffles overlap instead of each
    // waiting on the last; past the last source, the extra ones repeat lane
    // 31, which `theirs` masks unless it is a source anyway. Then `keep`
    // over the few that overlap.
    unsigned overlapping = 0;
    for (auto rest = theirs; rest;) {
        unsigned source[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            source[i] = rest ? __ffs(rest) - 1 : 31u;
            rest &= rest - 1;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
            overlapping |= unsigned(overlaps(mine_box, shuffle(their_box, source[i]))) << source[i];
    }
    overlapping &= theirs;
    unsigned candidates = 0;
    for (auto rest = mine_ok ? overlapping & theirs : 0u; rest; rest &= rest - 1) {
        const unsigned source = __ffs(rest) - 1;
        if (keep(lane, source)) candidates |= 1u << source;
    }
    const unsigned count = __popc(candidates);
    unsigned inclusive = count;
    for (unsigned offset = 1; offset < 32; offset <<= 1) {
        const unsigned below = __shfl_up_sync(kFullMask, inclusive, offset);
        if (lane >= offset) inclusive += below;
    }
    const unsigned total = __shfl_sync(kFullMask, inclusive, 31);
    for (unsigned base = 0; base < total; base += 32) {
        const unsigned rank = base + lane;
        // The owner of `rank` is the first lane whose inclusive count
        // passes it.
        unsigned low = 0, high = 31;
        for (int step = 0; step < 5; ++step) {
            const unsigned middle = (low + high) / 2;
            if (__shfl_sync(kFullMask, inclusive, middle) > rank) high = middle;
            else low = middle + 1 < high ? middle + 1 : high;
        }
        const unsigned owner = low;
        const unsigned owner_after = __shfl_sync(kFullMask, inclusive, owner);
        const unsigned owner_count = __shfl_sync(kFullMask, count, owner);
        const unsigned owner_candidates = __shfl_sync(kFullMask, candidates, owner);
        const bool active = rank < total;
        const unsigned source =
            active ? nth_set(owner_candidates, rank - (owner_after - owner_count)) : 0;
        if (wave(active, owner, source)) return true;
    }
    return false;
}

}  // namespace cugeo_geometry_cuda::geometry::warp_pair_waves
