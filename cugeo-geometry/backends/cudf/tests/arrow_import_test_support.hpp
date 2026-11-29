// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::uint64_t kMiB = 1024 * 1024;
int g_checks = 0;

// Counts one check; a failed one prints `message` and exits with status 1.
inline void expect(bool condition, std::string const& message) {
  ++g_checks;
  if (!condition) {
    std::cerr << "check failed: " << message << '\n';
    std::exit(1);
  }
}

inline cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

inline std::string_view text(cugeo_geometry_cudf_bytes value) {
  return {reinterpret_cast<char const*>(value.data), value.size};
}

inline cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

inline void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag, std::string const& what) {
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
         what + ": status " + std::to_string(status) + ": " + diag.message);
}

// A native context on device 0 whose input and spatial budgets are
// `input_bytes` and `spatial_bytes` and whose composite budget holds both;
// its device memory comes from `device_allocator`, or the process pool when
// null.
struct Context final : cugeo::geometry::cudf::test::NativeContext {
  explicit Context(std::uint64_t input_bytes = 64 * kMiB, std::uint64_t maximum_rows = 1'000'000,
                   std::uint64_t spatial_bytes = 16 * kMiB,
                   cugeo_geometry_cudf_allocator const* device_allocator = nullptr,
                   std::uint64_t relational_bytes = 0, std::uint64_t export_bytes = 0)
      : NativeContext{{.maximum_rows = maximum_rows,
                       .input_device_bytes = input_bytes,
                       .spatial_device_bytes = spatial_bytes,
                       .relational_device_bytes = relational_bytes,
                       .export_device_bytes = export_bytes,
                       .device_allocator = device_allocator}} {}
};

inline void release_schema(ArrowSchema* schema) { schema->release = nullptr; }
inline void release_array(ArrowArray* array) { array->release = nullptr; }

// A storage owner whose release callback counts its calls. The count lives
// in heap state the handle shares, so a table that outlives this object
// releases into live memory; the callback frees its share.
struct Owner final {
  static void release(void* state) {
    auto* const count = static_cast<std::shared_ptr<std::atomic<int>>*>(state);
    ++**count;
    delete count;
  }
  Owner() {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    auto* const state = new std::shared_ptr<std::atomic<int>>(count);
    descriptor.state = state;
    descriptor.release = release;
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_external_owner_create(&descriptor, &value, &diag);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) delete state;
    require(status, diag, "owner create");
  }
  Owner(Owner const&) = delete;
  Owner& operator=(Owner const&) = delete;
  // Drops the caller's reference, as a producer handle's holder does once
  // registration returns.
  void drop() {
    if (value != nullptr) cugeo_geometry_cudf_external_owner_release(value);
    value = nullptr;
  }
  ~Owner() { drop(); }
  // The release callback's calls so far.
  int releases() const { return count->load(); }
  cugeo_geometry_cudf_external_owner* value{};

 private:
  std::shared_ptr<std::atomic<int>> count = std::make_shared<std::atomic<int>>(0);
};

// The rows [first_row, first_row + row_count) of a source table.
inline cugeo_geometry_cudf_parquet_row_range row_range(std::uint64_t first_row, std::uint64_t row_count) {
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = first_row;
  range.row_count = row_count;
  return range;
}

// Every row of `table`.
inline cugeo_geometry_cudf_parquet_row_range every_row(cugeo_geometry_cudf_table* table) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, "table info");
  return row_range(0, info.row_count);
}

using cugeo::geometry::cudf::test::download;
using cugeo::geometry::cudf::test::producer_stream;

}
