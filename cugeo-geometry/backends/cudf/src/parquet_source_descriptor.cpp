// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_source_descriptor.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"

#include <cstddef>
#include <memory_resource>
#include <string_view>
#include <unordered_set>

namespace cugeo::geometry::cudf::detail {
namespace {

std::pmr::string copy_text(cugeo_geometry_cudf_bytes value, bool required,
                           std::pmr::memory_resource* resource,
                           char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, required, subject);
  return {reinterpret_cast<char const*>(value.data),
          static_cast<std::size_t>(value.size), resource};
}

}

ParquetSourcePreflight validate_parquet_source(
    cugeo_geometry_cudf_parquet_source_desc const& descriptor,
    std::pmr::memory_resource* resource) {
  require_header(descriptor, "Parquet source descriptor");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Parquet source descriptor");
  }
  if (resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source resource");
  }
  ParquetSourcePreflight result{resource};
  result.path = copy_text(descriptor.path, true, resource, "Parquet path");
  return result;
}

ParquetProjectionPreflight validate_parquet_projection(
    cugeo_geometry_cudf_parquet_projection const& descriptor, std::string_view default_id,
    std::pmr::memory_resource* resource) {
  require_header(descriptor, "Parquet projection");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Parquet projection");
  }
  if (resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet projection resource");
  }
  // An empty projection (COUNT(*) over a whole input) reads no column: the
  // table carries only the row count, which the footers already record.
  if ((descriptor.column_count == 0) != (descriptor.columns == nullptr)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet projected columns");
  }
  if (descriptor.column_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Parquet projected columns");
  }

  ParquetProjectionPreflight result{resource};
  result.input_id = descriptor.input_id.size == 0
                      ? std::pmr::string{default_id, resource}
                      : copy_text(descriptor.input_id, true, resource,
                                  "Parquet input id");
  result.row_domain_name = descriptor.row_domain_name.size == 0
                             ? result.input_id
                             : copy_text(descriptor.row_domain_name, true,
                                         resource, "Parquet row domain");
  result.columns.reserve(static_cast<std::size_t>(descriptor.column_count));
  std::pmr::unordered_set<std::pmr::string> unique{resource};
  unique.reserve(static_cast<std::size_t>(descriptor.column_count));
  for (std::uint64_t index = 0; index < descriptor.column_count; ++index) {
    auto name = copy_text(descriptor.columns[index], true, resource,
                          "Parquet column name");
    if (!unique.insert(name).second) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD,
                        "duplicate Parquet projected column");
    }
    result.columns.push_back(std::move(name));
  }
  return result;
}

}
