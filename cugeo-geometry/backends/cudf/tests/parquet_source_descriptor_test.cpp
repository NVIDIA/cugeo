// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "parquet_source_descriptor.hpp"

#include "api_boundary.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <memory_resource>
#include <string_view>

namespace {

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

template <class Function>
void expect(cugeo_geometry_cudf_status expected, Function&& function) {
  try {
    function();
    assert(false);
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    assert(error.status() == expected);
  }
}

}

int main() {
  std::array columns{bytes("t_pickuploc"), bytes("vendor_id")};
  auto source = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  source.path = bytes("/data/trip.parquet");
  auto source_result = cugeo::geometry::cudf::detail::validate_parquet_source(
      source, std::pmr::get_default_resource());
  assert(source_result.path == "/data/trip.parquet");

  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  descriptor.column_count = columns.size();
  descriptor.columns = columns.data();

  auto result = cugeo::geometry::cudf::detail::validate_parquet_projection(
      descriptor, source_result.path, std::pmr::get_default_resource());
  assert(result.input_id == source_result.path);
  assert(result.row_domain_name == source_result.path);
  assert(result.columns.size() == 2);
  assert(result.columns[0] == "t_pickuploc");

  descriptor.input_id = bytes("trip");
  descriptor.row_domain_name = bytes("trip_rows");
  result = cugeo::geometry::cudf::detail::validate_parquet_projection(
      descriptor, source_result.path, std::pmr::get_default_resource());
  assert(result.input_id == "trip");
  assert(result.row_domain_name == "trip_rows");

  descriptor.columns = nullptr;
  expect(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    (void)cugeo::geometry::cudf::detail::validate_parquet_projection(
        descriptor, source_result.path, std::pmr::get_default_resource());
  });
  // An empty projection (a whole-input COUNT(*)) names no column.
  descriptor.column_count = 0;
  result = cugeo::geometry::cudf::detail::validate_parquet_projection(
      descriptor, source_result.path, std::pmr::get_default_resource());
  assert(result.columns.empty());
  descriptor.columns = columns.data();
  expect(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    (void)cugeo::geometry::cudf::detail::validate_parquet_projection(
        descriptor, source_result.path, std::pmr::get_default_resource());
  });
  descriptor.column_count = columns.size();
  columns[1] = columns[0];
  expect(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, [&] {
    (void)cugeo::geometry::cudf::detail::validate_parquet_projection(
        descriptor, source_result.path, std::pmr::get_default_resource());
  });
  descriptor.reserved[2] = 1;
  expect(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, [&] {
    (void)cugeo::geometry::cudf::detail::validate_parquet_projection(
        descriptor, source_result.path, std::pmr::get_default_resource());
  });
}
