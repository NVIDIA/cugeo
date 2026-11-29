// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the proved lower bound on every distance metric candidate between
// rows bounded by prepared index boxes: fp32 boxes rounded outward and
// clamped to +-FLT_MAX, so a box at the clamp proves nothing, and otherwise
// distance::lower_bound of the boxes.
// Does not own: the boxes (index preparation) or the metric
// (distance.cuh).

#include "distance.cuh"
#include "profile_bounds.cuh"

#include <cfloat>

namespace cugeo_geometry_cuda::distance {

__device__ __forceinline__ Bounds bounds_of(geometry::Box box) {
    return {box.xmin, box.ymin, box.xmax, box.ymax};
}

// Whether a prepared box reaches the binary32 clamp (and so proves nothing).
__device__ __forceinline__ bool clamped(geometry::Box box) {
    return fmaxf(fmaxf(fabsf(box.xmin), fabsf(box.xmax)),
                 fmaxf(fabsf(box.ymin), fabsf(box.ymax))) >= FLT_MAX;
}

// Lower bound between a row bounded by `a` (exact or outward bounds; an
// unbounded box proves nothing) and a row bounded by present prepared box `b`.
__device__ __forceinline__ double gap_lower_bound(Bounds a, geometry::Box b) {
    return clamped(b) ? 0. : lower_bound(a, bounds_of(b));
}

// Between two rows bounded by present prepared boxes.
__device__ __forceinline__ double gap_lower_bound(geometry::Box a, geometry::Box b) {
    return clamped(a) ? 0. : gap_lower_bound(bounds_of(a), b);
}

}  // namespace cugeo_geometry_cuda::distance
