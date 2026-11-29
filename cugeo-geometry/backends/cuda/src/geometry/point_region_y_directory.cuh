// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_region_y_directory.h"
#include "profile_bounds.cuh"
#include <cuda_runtime.h>
#include <cstdint>

namespace cugeo_geometry_cuda::geometry {

// Bin of one fp32-profile Y value inside a part's exact [minimum, maximum].
//
// Pruning soundness rests on this function being monotone non-decreasing in
// `value` for fixed (minimum, maximum, bins), and on edges and query points
// calling it with the same arguments:
//   * each step (subtract, divide by span>0, multiply by bins>0, floor,
//     clamp) is monotone under round-to-nearest;
//   * the device path spells every step with an explicit _rn intrinsic, so
//     no FMA contraction or reassociation can make the edge (preparation)
//     and point (query) evaluations differ.
// An edge that the exact evaluator could use satisfies
// min(ay,by) <= py <= max(ay,by), hence
//   profile_down(min(ay,by)) <= profile_down(py) and
//   profile_up(max(ay,by))   >= profile_up(py),
// so its membership range [bin(down(lo)), bin(up(hi))] contains the bin of a
// point envelope whose two ends share one bin. Envelopes straddling a bin
// boundary are not binned (the caller falls back to fixed ranges).
__host__ __device__ __forceinline__ int point_region_y_bin(
    double value,double minimum,double maximum,uint32_t bins) {
#ifdef __CUDA_ARCH__
    const double span=__dsub_rn(maximum,minimum);
#else
    const double span=maximum-minimum;
#endif
    if (!bins || !isfinite(value) || !isfinite(minimum) || !isfinite(maximum) ||
        !(span>0) || !isfinite(span)) return -1;
#ifdef __CUDA_ARCH__
    const double scaled=__dmul_rn(__ddiv_rn(__dsub_rn(value,minimum),span),double(bins));
#else
    const double scaled=((value-minimum)/span)*double(bins);
#endif
    if (!isfinite(scaled)) return -1;
    // Prove the floating-to-integer conversion range first. A finite point may
    // be arbitrarily far outside a narrow part even after the fp32 profile.
    if (scaled<=0) return 0;
    if (scaled>=double(bins)) return static_cast<int>(bins)-1;
    return static_cast<int>(floor(scaled));
}

// Selects the directory slot for a point envelope in `part`, or returns false
// when the part has no directory or the envelope straddles a bin boundary.
__device__ __forceinline__ bool point_region_y_directory_slot(
    const PointRegionYDirectory& directory,uint64_t part,const Box& point,
    uint64_t* slot) {
    if (!directory.entries || !directory.offsets || !directory.part_bins) return false;
    const auto bins=directory.part_bins[part];
    if (!bins) return false;
    const auto minimum=directory.part_ymin[part];
    const auto maximum=directory.part_ymax[part];
    const auto first=point_region_y_bin(double(point.ymin),minimum,maximum,bins);
    const auto last=point_region_y_bin(double(point.ymax),minimum,maximum,bins);
    if (first<0 || first!=last) return false;
    *slot=directory.part_slots[part]+static_cast<uint64_t>(first);
    return true;
}

__device__ __forceinline__ uint64_t point_region_y_lower_bound(
    const uint64_t* entries,uint64_t first,uint64_t last,uint64_t edge) {
    while (first<last) {
        const auto middle=first+(last-first)/2;
        if (entries[middle]<edge) first=middle+1;
        else last=middle;
    }
    return first;
}

}
