// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include <cugeo/geometry/cudf/api.h>

namespace cugeo::geometry::cudf::detail {
inline bool source_geometry_explicit_srid(cugeo_geometry_cudf_source_geometry_decode_flags flags) {
  if ((flags & ~CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID) != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "unknown source geometry decode flags");
  return (flags & CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID) != 0;
}
}
