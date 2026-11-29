// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Zero-row Parquet inputs are valid inputs, not internal failures.
//
// libcudf materializes a zero-row STRING column without its offsets child.
// The native byte-span contract publishes rows+1 offsets for every
// variable-width column, so every read path (complete read, row range,
// row-group filtered read) must publish one explicit zero offset for a
// zero-row UTF-8 or binary column.
//
// argv[1] is the checked-in fixture
// tests/fixtures/parquet-zero-rows/building-sf0.1-zero-rows.parquet: the
// SpatialBench SF0.1 `building` table exactly as spatialbench-cli 0.3.0
// (sedona-spatialbench 2c88536, parquet-rs 56.2.0) writes it. The building
// row count is 20000 * (1 + log2(SF)), which is negative at SF0.1, so the
// file has one row group of zero rows over Int64, UTF-8 and binary (WKB)
// columns. Canonical Q8 and Q12 at SF0.1 read it. The test also writes
// libcudf-shaped zero-row files and a multi-file dataset in which zero-row
// files surround a non-empty one.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

void expect(bool condition, char const* message)
{
  if (!condition) {
    std::cerr << "live_parquet_zero_row_read_test: " << message << '\n';
    std::exit(1);
  }
}

cugeo_geometry_cudf_bytes bytes(std::string_view value)
{
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

std::string_view text(cugeo_geometry_cudf_bytes value)
{
  return {reinterpret_cast<char const*>(value.data), value.size};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag,
             char const* what)
{
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::cerr << "live_parquet_zero_row_read_test: " << what << ": status "
              << status << ": " << diag.message << '\n';
    std::exit(1);
  }
}

using Context = cugeo::geometry::cudf::test::NativeContext;

struct Source final {
  Source(cugeo_geometry_cudf_context* context, std::string const& path)
  {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    descriptor.path = bytes(path);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &value, &diag),
            diag, "source open");
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_parquet_source_release(value); }
  cugeo_geometry_cudf_parquet_source* value{};
};

struct Column final {
  std::string name;
  std::uint32_t source_type{};
};

std::vector<Column> columns(cugeo_geometry_cudf_parquet_source* source, std::uint64_t* rows)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source, &info, &diag), diag,
          "source info");
  *rows = info.row_count;
  std::vector<Column> result;
  for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source, ordinal, &column,
                                                 &diag),
            diag, "column info");
    result.push_back({std::string{text(column.name)}, column.source_type});
  }
  return result;
}

bool variable_width(std::uint32_t source_type)
{
  return source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY ||
         source_type == CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
}

// Every column of `table` borrows with `rows` rows; a variable-width column
// publishes rows+1 Int32 offsets whose first value is zero.
void expect_published(cugeo_geometry_cudf_table* table, std::vector<Column> const& projected,
                      std::uint64_t rows, char const* what)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, what);
  expect(info.row_count == rows && info.column_count == projected.size(),
         what);
  for (std::uint64_t ordinal = 0; ordinal < projected.size(); ++ordinal) {
    auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag,
            what);
    expect(view.row_count == rows, what);
    if (!variable_width(projected[ordinal].source_type)) continue;
    expect(view.offsets != nullptr && view.offset_width == sizeof(std::int32_t) &&
               view.offsets_bytes == (rows + 1) * sizeof(std::int32_t),
           "variable-width column publishes rows+1 Int32 offsets");
    // The borrowed view is ordered on its producer stream (the context's
    // nonblocking execution stream), so the copy is issued on that stream.
    auto const producer =
        reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
    std::int32_t first = -1;
    expect(cudaMemcpyAsync(&first, view.offsets, sizeof(first),
                           cudaMemcpyDeviceToHost, producer) == cudaSuccess &&
               cudaStreamSynchronize(producer) == cudaSuccess && first == 0,
           "first published offset is zero");
    if (rows == 0) expect(view.chars_bytes == 0, "zero-row column has no chars");
  }
}

struct Projection final {
  explicit Projection(std::vector<Column> const& projected)
  {
    for (auto const& column : projected) names.push_back(bytes(column.name));
    value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    value.column_count = names.size();
    value.columns = names.data();
    value.input_id = bytes("zero-row");
    value.row_domain_name = bytes("zero-row-rows");
  }
  std::vector<cugeo_geometry_cudf_bytes> names;
  cugeo_geometry_cudf_parquet_projection value{};
};

void check_complete_and_range(cugeo_geometry_cudf_context* context, std::string const& path,
                              std::uint64_t expected_rows, char const* what)
{
  Source source{context, path};
  std::uint64_t rows{};
  auto const projected = columns(source.value, &rows);
  expect(rows == expected_rows, "dataset row count");
  Projection projection{projected};

  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &table,
                                    &diag),
          diag, what);
  expect_published(table, projected, expected_rows, what);
  cugeo_geometry_cudf_table_release(table);

  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = 0;
  range.row_count = 0;
  auto range_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read_rows(source.value, &projection.value,
                                         &range, &table, &range_info, &diag),
          diag, "empty row range");
  expect_published(table, projected, 0, "empty row range");
  cugeo_geometry_cudf_table_release(table);
}

std::unique_ptr<::cudf::column> string_column(std::vector<std::string> const& values)
{
  auto stream = ::cudf::get_default_stream();
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  rmm::device_buffer offset_buffer{offsets.data(),
                                   offsets.size() * sizeof(std::int32_t), stream};
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(offsets.size()), std::move(offset_buffer),
      rmm::device_buffer{}, 0);
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(char_buffer), 0,
                                   rmm::device_buffer{});
}

// key Int64, name UTF-8, payload binary; `rows` rows.
void write_parquet(std::filesystem::path const& path, std::int64_t rows)
{
  auto stream = ::cudf::get_default_stream();
  std::vector<std::int64_t> keys;
  std::vector<std::string> names;
  std::vector<std::string> payloads;
  for (std::int64_t row = 0; row < rows; ++row) {
    keys.push_back(row + 1);
    names.push_back("n" + std::to_string(row));
    payloads.push_back(std::string(static_cast<std::size_t>(row + 1), 'p'));
  }
  rmm::device_buffer key_buffer{keys.data(), keys.size() * sizeof(std::int64_t),
                                stream};
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<::cudf::size_type>(keys.size()), std::move(key_buffer),
      rmm::device_buffer{}, 0));
  columns.push_back(string_column(names));
  columns.push_back(string_column(payloads));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("name").set_nullability(false);
  metadata.column_metadata[2].set_name("payload").set_nullability(false)
      .set_output_as_binary(true);
  auto options = ::cudf::io::parquet_writer_options::builder(
                     ::cudf::io::sink_info{path.string()}, table.view())
                     .metadata(std::move(metadata))
                     .build();
  ::cudf::io::write_parquet(options);
}

}

int main(int argc, char** argv)
{
  expect(argc == 2, "usage: live_parquet_zero_row_read_test <fixture.parquet>");
  auto const directory =
      std::filesystem::temp_directory_path() /
      ("cugeo_geometry_cudf-zero-row-read-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory / "mixed");
  write_parquet(directory / "libcudf-zero-rows.parquet", 0);
  write_parquet(directory / "mixed" / "part.0.parquet", 0);
  write_parquet(directory / "mixed" / "part.1.parquet", 3);
  write_parquet(directory / "mixed" / "part.2.parquet", 0);
  {
    Context context;
    // The SpatialBench SF0.1 building table: one zero-row row group.
    check_complete_and_range(context.value, argv[1], 0,
                             "parquet-rs zero-row complete read");
    // The same schema written by libcudf.
    check_complete_and_range(context.value,
                             (directory / "libcudf-zero-rows.parquet").string(),
                             0, "libcudf zero-row complete read");
    // Zero-row files before and after a non-empty file.
    check_complete_and_range(context.value, (directory / "mixed").string(), 3,
                             "mixed zero-row and non-empty dataset");
  }
  std::filesystem::remove_all(directory);
  std::cout << "live_parquet_zero_row_read_test: ok\n";
  return 0;
}
