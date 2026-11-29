// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The context must outlive the ballast.
#include "cugeo/geometry/cudf/api.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cuda/stream_ref>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::test {

// The context's device memory figures; aborts the test when they cannot be
// read.
inline cugeo_geometry_cudf_device_memory_info device_memory(cugeo_geometry_cudf_context* context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  if (auto const status = cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag);
      status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::fprintf(stderr, "device memory: status %d: %s\n", static_cast<int>(status),
                 diag.message);
    std::abort();
  }
  return info;
}

class DeviceBallast final {
 public:
  // Writes `directory`/ballast.parquet, one row group of kRows zeros, and
  // reads rows of it through `context` until the context's available bytes
  // are at most `headroom`. The context's limit must exceed `headroom`, and
  // its input envelope and maximum_rows must admit the reads.
  DeviceBallast(cugeo_geometry_cudf_context* context, std::filesystem::path const& directory,
                std::uint64_t headroom) {
    auto const path = directory / "ballast.parquet";
    {
      ::cudf::numeric_scalar<std::int64_t> const zero{0};
      std::vector<std::unique_ptr<::cudf::column>> columns;
      columns.push_back(::cudf::make_column_from_scalar(zero, kRows));
      ::cudf::table const table{std::move(columns)};
      ::cudf::io::table_input_metadata metadata{table.view()};
      metadata.column_metadata[0].set_name("zero").set_nullability(false);
      auto options = ::cudf::io::parquet_writer_options::builder(
                         ::cudf::io::sink_info{path.string()}, table.view())
                         .metadata(std::move(metadata))
                         .row_group_size_rows(kRows)
                         .build();
      ::cudf::io::write_parquet(options);
      ::cuda::stream_ref{::cudf::get_default_stream()}.sync();
    }
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const text = path.string();
    descriptor.path = {reinterpret_cast<std::uint8_t const*>(text.data()), text.size()};
    require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source_, &diag_), "open");
    for (;;) {
      auto const available = device_memory(context).available_bytes;
      if (available <= headroom) break;
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      range.row_count = std::min<std::uint64_t>(kRows, (available - headroom + 7) / 8);
      auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
      cugeo_geometry_cudf_table* table{};
      require(cugeo_geometry_cudf_parquet_source_read_rows(source_, &projection_, &range, &table, &info,
                                             &diag_),
              "read");
      tables_.push_back(table);
    }
  }
  DeviceBallast(DeviceBallast const&) = delete;
  DeviceBallast& operator=(DeviceBallast const&) = delete;
  ~DeviceBallast() { release(); }

  // Releases every held table and the source.
  void release() {
    for (auto* table : tables_) cugeo_geometry_cudf_table_release(table);
    tables_.clear();
    if (source_ != nullptr) cugeo_geometry_cudf_parquet_source_release(source_);
    source_ = nullptr;
  }

 private:
  static constexpr ::cudf::size_type kRows = 1 << 22;

  void require(cugeo_geometry_cudf_status status, char const* step) {
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) return;
    std::fprintf(stderr, "device ballast %s: status %d: %s\n", step, static_cast<int>(status),
                 diag_.message);
    std::abort();
  }

  static cugeo_geometry_cudf_parquet_projection projection() {
    static cugeo_geometry_cudf_bytes const column{reinterpret_cast<std::uint8_t const*>("zero"), 4};
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    value.column_count = 1;
    value.columns = &column;
    value.input_id = {reinterpret_cast<std::uint8_t const*>("ballast"), 7};
    value.row_domain_name = {reinterpret_cast<std::uint8_t const*>("ballast-rows"), 12};
    return value;
  }

  cugeo_geometry_cudf_parquet_source* source_{};
  std::vector<cugeo_geometry_cudf_table*> tables_;
  cugeo_geometry_cudf_diagnostic diag_ = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_parquet_projection const projection_ = projection();
};

}
