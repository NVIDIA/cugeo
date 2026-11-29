// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>

#include <cstdint>

namespace cugeo::geometry::cudf::detail {

[[nodiscard]] inline bool grouped_point_normalized_shape_matches(
    std::uint32_t family_mask, std::uint32_t axes, std::uint64_t rows) noexcept
{
  if (rows == 0) {
    return (family_mask == 0 || family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT) &&
           (axes == 0 || axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  }
  return family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT && axes == CUGEO_GEOMETRY_CUDF_AXES_XY;
}

// cugeo-geometry-cuda reports observed family/axes masks. Empty typed Point carriers
// therefore retain kind=POINT while both observed masks are zero. Nonempty
// carriers must report the exact Point/XY shape.
[[nodiscard]] inline bool grouped_point_provider_shape_matches(
    cugeo_geometry_cuda_geometry_info const& info, std::uint64_t rows) noexcept
{
  if (info.kind != CUGEO_GEOMETRY_CUDA_POINT || info.rows != rows) return false;
  if (rows == 0) {
    return (info.family_mask == 0 ||
            info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT) &&
           (info.axes_mask == 0 || info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY);
  }
  return info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
         info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
}

}
