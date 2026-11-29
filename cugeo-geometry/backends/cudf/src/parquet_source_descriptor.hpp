// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <memory_resource>
#include <string>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct ParquetSourcePreflight final {
  explicit ParquetSourcePreflight(std::pmr::memory_resource* resource)
      : path(resource) {}

  std::pmr::string path;
};

struct ParquetProjectionPreflight final {
  explicit ParquetProjectionPreflight(std::pmr::memory_resource* resource)
      : columns(resource), input_id(resource), row_domain_name(resource) {}

  std::pmr::vector<std::pmr::string> columns;
  std::pmr::string input_id;
  std::pmr::string row_domain_name;
};

[[nodiscard]] ParquetSourcePreflight validate_parquet_source(
    cugeo_geometry_cudf_parquet_source_desc const& descriptor,
    std::pmr::memory_resource* resource);
[[nodiscard]] ParquetProjectionPreflight validate_parquet_projection(
    cugeo_geometry_cudf_parquet_projection const& descriptor, std::string_view default_id,
    std::pmr::memory_resource* resource);

}
