// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// A binary64 box side rounded outward to the binary32 box PostGIS's serialized
// geometry stores: float_down is the largest binary32 at or below d, float_up
// the smallest at or above, each clamped to [-FLT_MAX, FLT_MAX] (so a side
// past the binary32 range, infinities included, becomes +-FLT_MAX in both).
// Subnormal results are kept, a zero keeps its sign, and every NaN becomes
// the NaN with bits 7fffffff, so a NaN side fails every comparison.

#include <cuda_runtime.h>

#include <cfloat>

namespace cugeo_geometry_cuda::geometry {

// The directed conversion yields +-inf only past the range, and keeps a NaN's
// sign and leading payload bits.
__device__ __forceinline__ float clamp_to_finite(float f) {
    if (f != f) return __uint_as_float(0x7fffffffu);
    return fabsf(f) > FLT_MAX ? copysignf(FLT_MAX, f) : f;
}

__device__ __forceinline__ float float_down(double d) { return clamp_to_finite(__double2float_rd(d)); }

__device__ __forceinline__ float float_up(double d) { return clamp_to_finite(__double2float_ru(d)); }

}  // namespace cugeo_geometry_cuda::geometry
