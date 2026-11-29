// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../geometry/midpoint_predicates.cuh"

namespace cugeo_geometry_cuda::region_union::detail {

struct RayBounds {
    double min_x, min_y, max_y;

    __device__ __forceinline__ bool reaches(double lo_y, double hi_x, double hi_y) const {
        // Equality retains coincident copies, including horizontal edges.
        return !(hi_x < min_x || hi_y < min_y || lo_y > max_y);
    }
};

__device__ __forceinline__ RayBounds ray_bounds(double ax, double ay, double bx, double by) {
    const auto x = geometry::midpoint::enclosure(ax, bx);
    const auto y = geometry::midpoint::enclosure(ay, by);
    return {x.lower, y.lower, y.upper};
}

}  // namespace cugeo_geometry_cuda::region_union::detail
