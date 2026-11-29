// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "coordinate_transforms.hpp"

#include "api_boundary.hpp"

#include <algorithm>

namespace cugeo::geometry::cudf::detail {

void validate_crs_definitions(cugeo_geometry_cudf_context_desc const& descriptor) {
  if (descriptor.crs_definitions == nullptr) {
    if (descriptor.crs_definition_count != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CRS definitions without records");
    }
    return;
  }
  for (std::uint64_t i = 0; i < descriptor.crs_definition_count; ++i) {
    auto const& entry = descriptor.crs_definitions[i];
    if (entry.reserved0 != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "CRS definition reserved field");
    }
    if (entry.srid >= 999000 ||
        (i != 0 && descriptor.crs_definitions[i - 1].srid >= entry.srid)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "CRS definitions not in ascending stored SRID order below 999000");
    }
    if (entry.definition.size != 0 && entry.definition.data == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CRS definition bytes");
    }
  }
}

void CoordinateTransforms::initialize(cugeo_geometry_cudf_context_desc const& descriptor,
                                      CoordinateMemory memory) {
  memory_ = memory;
  has_catalog_ = descriptor.crs_definitions != nullptr;
  if (!has_catalog_) return;
  catalog_.reserve(descriptor.crs_definition_count);
  for (std::uint64_t i = 0; i < descriptor.crs_definition_count; ++i) {
    auto const& entry = descriptor.crs_definitions[i];
    catalog_.push_back(
        {entry.srid, std::string{reinterpret_cast<char const*>(entry.definition.data),
                                 static_cast<std::size_t>(entry.definition.size)}});
  }
}

std::optional<std::string_view> CoordinateTransforms::definition(std::int32_t srid) const {
  auto const found = std::lower_bound(
      catalog_.begin(), catalog_.end(), srid,
      [](Entry const& entry, std::int32_t wanted) { return entry.srid < wanted; });
  if (found == catalog_.end() || found->srid != srid) return std::nullopt;
  return std::string_view{found->definition};
}

}  // namespace cugeo::geometry::cudf::detail
