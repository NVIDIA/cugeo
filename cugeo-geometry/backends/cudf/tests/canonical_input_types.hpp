// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace cugeo::geometry::cudf::test {

// A canonical input value type native execution binds: a primitive with its
// canonical digest (Decimal(15,5), Timestamp(ms) where a precision or unit
// applies), or a planar XY geometry sidecar with a uniform numeric SRID.
struct CanonicalInputType final {
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  std::uint32_t family_mask{};
  std::uint32_t axes{};
  std::int32_t srid{};
  std::array<std::uint8_t, 32> type_digest{};
};

inline CanonicalInputType canonical_primitive_input(std::uint32_t logical_type,
                                                    bool nullable) {
  std::int32_t precision{};
  std::int32_t scale{};
  std::uint32_t unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
  std::uint32_t adjusted = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
    precision = 15;
    scale = 5;
  } else if (logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP) {
    unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
    adjusted = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
  }
  auto const digest = detail::canonical_value_type_digest(
      logical_type, precision, scale, unit, adjusted, nullable ? 1u : 0u);
  if (!digest.has_value()) std::abort();
  CanonicalInputType result{
      logical_type, nullable ? 1u : 0u,
      logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT
          ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT)
          : static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH),
      0, 0, 0, {}};
  std::memcpy(result.type_digest.data(), digest->bytes, 32);
  return result;
}

inline CanonicalInputType canonical_geometry_input(std::uint32_t family_mask,
                                                   bool nullable = true,
                                                   std::int32_t srid = 0) {
  auto const digest =
      detail::canonical_geometry_type_digest(family_mask, 1u, true, nullable, srid, false);
  if (!digest.has_value()) std::abort();
  CanonicalInputType result{CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, nullable ? 1u : 0u,
                            CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, family_mask,
                            CUGEO_GEOMETRY_CUDF_AXES_XY, srid, {}};
  std::memcpy(result.type_digest.data(), digest->bytes, 32);
  return result;
}

}
