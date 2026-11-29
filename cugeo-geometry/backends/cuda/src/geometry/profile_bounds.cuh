// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cuda_runtime.h>
#include <cfloat>
namespace cugeo_geometry_cuda::geometry {
struct Box { float xmin,ymin,xmax,ymax; };
__device__ inline Box empty_box() { return {INFINITY,INFINITY,-INFINITY,-INFINITY}; }
__device__ inline bool present(Box b) { return b.xmin<=b.xmax && b.ymin<=b.ymax; }
__device__ inline Box merge(Box a,Box b) {
    return {fminf(a.xmin,b.xmin),fminf(a.ymin,b.ymin),fmaxf(a.xmax,b.xmax),fmaxf(a.ymax,b.ymax)};
}
// Outward binary32 bounds of v, clamped to +-FLT_MAX. A NaN v bounds
// outward to -FLT_MAX below and FLT_MAX above (fmax and fmin return their
// non-NaN operand), so a box of NaN spans its axis.
__device__ inline float profile_down(double v) { return __double2float_rd(fmin(fmax(v,-double(FLT_MAX)),double(FLT_MAX))); }
__device__ inline float profile_up(double v) { return __double2float_ru(fmax(fmin(v,double(FLT_MAX)),-double(FLT_MAX))); }
__device__ inline Box point_box(double x,double y) { return {profile_down(x),profile_down(y),profile_up(x),profile_up(y)}; }
__device__ inline bool overlaps(Box a,Box b) {
    return present(a) && present(b) && a.xmin<=b.xmax && a.xmax>=b.xmin && a.ymin<=b.ymax && a.ymax>=b.ymin;
}
__device__ inline bool contains(Box a,Box b) {
    return present(a) && present(b) && a.xmin<=b.xmin && a.xmax>=b.xmax && a.ymin<=b.ymin && a.ymax>=b.ymax;
}
}
