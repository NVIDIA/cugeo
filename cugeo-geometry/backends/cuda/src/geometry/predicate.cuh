// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "profile_bounds.cuh"
#include "point_region.cuh"
#include "cugeo/geometry/cuda/api.h"
namespace cugeo_geometry_cuda::geometry {
enum GuardResult { NullValue=0, FalseValue=1, Evaluate=2, CrsError=3 };
__host__ __device__ inline GuardResult guard(uint32_t operation,uint8_t point_state,uint8_t region_state,bool same_crs) {
    if (point_state==CUGEO_GEOMETRY_CUDA_NULL || region_state==CUGEO_GEOMETRY_CUDA_NULL) return NullValue;
    const bool empty=point_state==CUGEO_GEOMETRY_CUDA_EMPTY || region_state==CUGEO_GEOMETRY_CUDA_EMPTY;
    if (operation==CUGEO_GEOMETRY_CUDA_COVERS && empty) return FalseValue;
    if (!same_crs) return CrsError;
    return empty ? FalseValue : Evaluate;
}
// region_family is the region row's family. A Point row of a mixed
// region-layout column (family 1) is located by point_vertex_location: it is
// Interior exactly where the two Points are equal and is never Boundary. Two
// Points intersect, contain, lie within, cover and are covered by each other
// exactly when they are equal, in either operand order, so every operation
// but Touches reads that location alike; two Points never touch (a Point has
// no boundary), and a Point touches a polygonal row exactly on its boundary.
// Only a polygonal row's containment predicates depend on the operand order
// (a Point never contains or covers one).
__host__ __device__ inline bool predicate(int location,uint32_t operation,uint32_t order,uint8_t region_family) {
    if (operation==CUGEO_GEOMETRY_CUDA_TOUCHES) return region_family!=1 && location==Boundary;
    if (operation==CUGEO_GEOMETRY_CUDA_INTERSECTS || region_family==1) return location!=Outside;
    const bool region_left=order==CUGEO_GEOMETRY_CUDA_REGION_POINT;
    if (operation==CUGEO_GEOMETRY_CUDA_CONTAINS) return region_left && location==Interior;
    if (operation==CUGEO_GEOMETRY_CUDA_WITHIN) return !region_left && location==Interior;
    if (operation==CUGEO_GEOMETRY_CUDA_COVERS) return region_left && location!=Outside;
    return !region_left && location!=Outside;
}
// Whether `operation` reads the input families of regions carrying them
// (GeometryColumn::source_families): CUGEO_GEOMETRY_CUDA_INTERSECTS only; every other
// operation reads the rows as stored (contracts/intersects-operand.md).
__host__ __device__ inline bool reads_images(const uint8_t* source_families,uint32_t operation) {
    return source_families && operation==CUGEO_GEOMETRY_CUDA_INTERSECTS;
}
// The envelope of a NONEMPTY Point that coarse admission reads: point_box for
// finite XY, and no envelope (empty_box) when X or Y is NaN or infinite, so
// no region admits that Point and every operation is false for it in either
// orientation, as in the reference. Edge arithmetic would not give that
// answer: a Point at -infinity can wind around a region whose products
// overflow, as a finite Point beyond the binary32 range does.
__device__ inline Box point_region_box(double px,double py) {
    return isfinite(px) && isfinite(py) ? point_box(px,py) : empty_box();
}
__device__ inline bool coarse_admits(uint32_t operation,Box point,Box region) {
    return operation==CUGEO_GEOMETRY_CUDA_INTERSECTS || operation==CUGEO_GEOMETRY_CUDA_TOUCHES ? overlaps(point,region)
                                                                    : contains(region,point);
}
}
