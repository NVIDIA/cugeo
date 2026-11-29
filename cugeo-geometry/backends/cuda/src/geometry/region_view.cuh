// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: RegionView, the prepared view the region predicates read: a
// GeometryColumn plus a coordinate stride (4 for public descriptors; 2 only
// for an owned XY-only index), and its xy() accessor.
// Does not own: building or validating views (providers, preparation), row
// keys or input identity (zones_view.h), or GeometryColumn
// itself (geometry_column.h), the view the engine operations read.

#include "geometry_column.h"

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda/std/type_traits>
#endif

namespace cugeo_geometry_cuda::geometry {
// Provider-private prepared representation. Public input descriptors continue
// to carry four XY/Z/M slots; only an owned XY-only index may use stride two.
struct RegionView : GeometryColumn {
    uint64_t coordinate_stride = 4;
    RegionView() : GeometryColumn{} {}
    explicit RegionView(const GeometryColumn& column) : GeometryColumn(column) {}
};
#ifdef __CUDACC__
// Four-slot columns (GeometryColumn and the like). Views derived from
// RegionView take the strided overload, never this one.
template<class Region,
         cuda::std::enable_if_t<!cuda::std::is_base_of_v<RegionView, Region>, int> = 0>
__device__ __forceinline__ double xy(const Region& region,uint64_t vertex,unsigned axis) {
    return region.coordinates[4*vertex+axis];
}
__device__ __forceinline__ double xy(const RegionView& region,uint64_t vertex,unsigned axis) {
    return region.coordinates[region.coordinate_stride*vertex+axis];
}
#endif
}
