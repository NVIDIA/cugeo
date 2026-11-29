// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the binary64 planar segment norm for point-pair Length.
// Contraction follows the caller's compile options; squared-length overflow
// retains the separately rounded classification.

#include <cfloat>
#include <cmath>

namespace cugeo_geometry_cuda::geometry {

#ifdef __CUDACC__
__device__ __forceinline__ double segment_length(double x0, double y0, double x1, double y1) {
    const double dx = x0 - x1, dy = y0 - y1;
    double squared = dx * dx + dy * dy;
    // Fusing near DBL_MAX can turn a separately rounded overflow finite.
    if (squared >= DBL_MAX / 2)
        squared = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
    return sqrt(squared);
}
#endif

}  // namespace cugeo_geometry_cuda::geometry
