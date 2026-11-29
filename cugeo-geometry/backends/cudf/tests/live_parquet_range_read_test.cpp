// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Row-range read and bounded-scan planning contracts for streamed inputs.
//
// Writes a two-file dataset with several row groups per file, then checks that
// cugeo_geometry_cudf_parquet_source_read_rows returns exactly the requested dataset rows in
// order (across files and row groups, empty ranges included), records their
// original ordinals, decodes only the files overlapping the range, rejects
// out-of-range and malformed requests, fails closed when any dataset file
// (inside the range or not) changes after open, and reports libcudf's own
// message when a decode fails. A second dataset of unequal and empty shards
// with unequal row groups checks ranges starting and ending at every kind of
// file boundary. cugeo_geometry_cudf_parquet_source_plan_scan
// must cover the dataset contiguously, pack whole row groups under both
// bounds, split oversized row groups evenly, and honor the two-call capacity
// contract.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

// Layout checks for every record added with the streamed-input ABI. The Rust
// mirrors in crates/execution/src/data/c_abi.rs assert the same sizes.
static_assert(sizeof(cugeo_geometry_cudf_parquet_row_range) == 56);
static_assert(offsetof(cugeo_geometry_cudf_parquet_row_range, first_row) == 8);
static_assert(offsetof(cugeo_geometry_cudf_parquet_row_range, row_count) == 16);
static_assert(sizeof(cugeo_geometry_cudf_parquet_range_read_info) == 88);
static_assert(offsetof(cugeo_geometry_cudf_parquet_range_read_info, files_read) == 48);
static_assert(sizeof(cugeo_geometry_cudf_parquet_scan_request) == 64);
static_assert(offsetof(cugeo_geometry_cudf_parquet_scan_request, additional_row_bytes) == 24);
static_assert(sizeof(cugeo_geometry_cudf_parquet_scan_plan_info) == 88);
static_assert(sizeof(cugeo_geometry_cudf_table_chunk_stream) == 96);
static_assert(offsetof(cugeo_geometry_cudf_table_chunk_stream, state) == 40);
static_assert(offsetof(cugeo_geometry_cudf_table_chunk_stream, next) == 48);
static_assert(offsetof(cugeo_geometry_cudf_table_chunk_stream, rewind) == 56);

constexpr std::uint64_t kMiB = 1024 * 1024;
constexpr std::int64_t kRowsPerFile = 500;
constexpr std::int64_t kRowGroupRows = 100;
constexpr std::int64_t kDatasetRows = 2 * kRowsPerFile;
constexpr std::uint64_t kRowGroups = 2 * (kRowsPerFile / kRowGroupRows);

void expect(bool condition, char const* message)
{
  if (!condition) {
    std::cerr << "live_parquet_range_read_test: " << message << '\n';
    std::exit(1);
  }
}

cugeo_geometry_cudf_bytes bytes(std::string_view value)
{
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag)
{
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::cerr << "status " << status << ": " << diag.message << '\n';
    std::exit(1);
  }
}

std::unique_ptr<::cudf::column> strings(std::vector<std::string> const& values)
{
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer offset_buffer{offsets.data(),
                                   offsets.size() * sizeof(std::int32_t), stream};
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(offsets.size()), std::move(offset_buffer),
      rmm::device_buffer{}, 0);
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(char_buffer), 0, rmm::device_buffer{});
}

// Dataset row r has key 3*r + 1 and payload "p<r>".
void write_parquet(std::filesystem::path const& path, std::int64_t first_row,
                   std::int64_t row_count = kRowsPerFile,
                   std::int64_t row_group_rows = kRowGroupRows)
{
  std::vector<std::string> payloads;
  std::vector<std::int64_t> keys;
  for (std::int64_t i = 0; i < row_count; ++i) {
    auto const row = first_row + i;
    payloads.push_back("p" + std::to_string(row));
    keys.push_back(3 * row + 1);
  }
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer key_buffer{keys.data(), keys.size() * sizeof(std::int64_t),
                                stream};
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<::cudf::size_type>(keys.size()), std::move(key_buffer),
      rmm::device_buffer{}, 0));
  columns.push_back(strings(payloads));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("payload").set_nullability(false)
      .set_output_as_binary(true);
  auto options =
      ::cudf::io::chunked_parquet_writer_options::builder(
          ::cudf::io::sink_info{path.string()})
          .metadata(std::move(metadata))
          .build();
  ::cudf::io::chunked_parquet_writer writer{options};
  if (row_count == 0) writer.write(table.view());
  for (std::int64_t begin = 0; begin < row_count; begin += row_group_rows) {
    auto const slice = ::cudf::slice(
        table.view(),
        {static_cast<::cudf::size_type>(begin),
         static_cast<::cudf::size_type>(std::min(begin + row_group_rows, row_count))});
    writer.write(slice.front());
  }
  writer.close();
}

using Context = cugeo::geometry::cudf::test::NativeContext;

std::vector<cugeo_geometry_cudf_bytes> const kColumns{bytes("key"), bytes("payload")};

cugeo_geometry_cudf_parquet_projection projection()
{
  auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  value.column_count = kColumns.size();
  value.columns = kColumns.data();
  value.input_id = bytes("ranged");
  value.row_domain_name = bytes("ranged-rows");
  return value;
}

struct Ranged final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_parquet_range_read_info info{};
  cugeo_geometry_cudf_diagnostic diag{};
};

Ranged read_rows(cugeo_geometry_cudf_parquet_source* source, std::uint64_t first,
                 std::uint64_t count, std::uint64_t reserved = 0)
{
  auto const view = projection();
  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = first;
  range.row_count = count;
  range.reserved[1] = reserved;
  Ranged result;
  result.info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
  result.diag = diagnostic();
  result.status = cugeo_geometry_cudf_parquet_source_read_rows(source, &view, &range,
                                                 &result.table, &result.info,
                                                 &result.diag);
  return result;
}

// Borrowed allocations are ordered on their published nonblocking stream; a
// synchronous copy on stream 0 does not establish that dependency.
void copy_borrowed(void* host, void const* device, std::size_t count,
                   cugeo_geometry_cudf_table_cuda_column_view const& view, char const* message)
{
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  expect(cudaMemcpyAsync(host, device, count, cudaMemcpyDeviceToHost, stream) ==
             cudaSuccess, message);
  expect(cudaStreamSynchronize(stream) == cudaSuccess, "retire borrowed copy");
}

std::vector<std::int64_t> keys(cugeo_geometry_cudf_table* table)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag);
  std::vector<std::int64_t> host(view.row_count);
  if (!host.empty()) {
    copy_borrowed(host.data(), view.values, host.size() * sizeof(std::int64_t),
                  view, "copy key column");
  }
  return host;
}

std::vector<std::string> payloads(cugeo_geometry_cudf_table* table,
                                  std::uint32_t width = sizeof(std::int32_t),
                                  std::uint32_t flags = 0)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.view_flags = flags;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 1, &view, &diag), diag);
  expect(view.view_flags == flags, "view flags are echoed");
  expect(view.offsets != nullptr && view.offset_width == width &&
             view.offsets_bytes == (view.row_count + 1) * width &&
             reinterpret_cast<std::uintptr_t>(view.offsets) % width == 0,
         "range read publishes rows+1 binary offsets of the reported width");
  std::vector<std::int64_t> offsets(view.row_count + 1);
  std::string chars(view.chars_bytes, '\0');
  if (width == sizeof(std::int64_t)) {
    copy_borrowed(offsets.data(), view.offsets, view.offsets_bytes, view,
                  "copy Int64 payload offsets");
  } else {
    std::vector<std::int32_t> narrow(view.row_count + 1);
    copy_borrowed(narrow.data(), view.offsets, view.offsets_bytes, view,
                  "copy Int32 payload offsets");
    std::copy(narrow.begin(), narrow.end(), offsets.begin());
  }
  if (!chars.empty()) {
    copy_borrowed(chars.data(), view.chars, chars.size(), view,
                  "copy payload chars");
  }
  std::vector<std::string> values;
  for (std::uint64_t i = 0; i < view.row_count; ++i) {
    values.push_back(chars.substr(static_cast<std::size_t>(offsets[i]),
                                  static_cast<std::size_t>(offsets[i + 1] -
                                                           offsets[i])));
  }
  return values;
}

// Dataset files overlapping [first, first + count), given each file's
// [begin, end) dataset rows; a zero-row range still reads one file for its
// schema.
std::uint64_t overlapping_files(
    std::vector<std::pair<std::uint64_t, std::uint64_t>> const& files,
    std::uint64_t first, std::uint64_t count)
{
  if (count == 0) return 1;
  return static_cast<std::uint64_t>(std::count_if(
      files.begin(), files.end(), [&](auto const& file) {
        // An empty file holds no row of the range, even strictly inside it.
        return file.first < file.second && file.first < first + count &&
               first < file.second;
      }));
}

std::vector<std::pair<std::uint64_t, std::uint64_t>> const kFiles{
    {0, kRowsPerFile}, {kRowsPerFile, kDatasetRows}};

void expect_rows(Ranged const& ranged, std::uint64_t first, std::uint64_t count,
                 std::uint64_t groups, char const* message,
                 std::uint64_t dataset_rows = kDatasetRows,
                 std::uint64_t row_groups = kRowGroups,
                 std::vector<std::pair<std::uint64_t, std::uint64_t>> const& files = kFiles)
{
  require(ranged.status, ranged.diag);
  if (ranged.info.source_row_count != dataset_rows ||
      ranged.info.first_row != first || ranged.info.row_count != count ||
      ranged.info.row_groups_total != row_groups ||
      ranged.info.row_groups_read != groups ||
      ranged.info.files_read != overlapping_files(files, first, count)) {
    std::cerr << "range [" << first << ", +" << count << "): groups "
              << ranged.info.row_groups_read << " (expected " << groups
              << ") files " << ranged.info.files_read << " (expected "
              << overlapping_files(files, first, count) << ")\n";
    expect(false, message);
  }
  auto const got = keys(ranged.table);
  auto const text = payloads(ranged.table);
  expect(got.size() == count && text.size() == count, message);
  for (std::uint64_t i = 0; i < count; ++i) {
    auto const row = static_cast<std::int64_t>(first + i);
    expect(got[i] == 3 * row + 1 && text[i] == "p" + std::to_string(row),
           message);
  }
  std::vector<std::uint64_t> rows(count);
  std::uint64_t reported{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_copy_source_rows_host(ranged.table, rows.data(),
                                            rows.size(), &reported, &diag),
          diag);
  expect(reported == count, "range source-row count");
  for (std::uint64_t i = 0; i < count; ++i) {
    expect(rows[i] == first + i, "range rows keep original dataset ordinals");
  }
}

struct Plan final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_parquet_scan_plan_info info{};
  std::vector<cugeo_geometry_cudf_parquet_row_range> ranges;
};

Plan plan(cugeo_geometry_cudf_parquet_source* source, std::uint64_t bytes_bound,
          std::uint64_t rows_bound, std::uint64_t extra = 0)
{
  auto const view = projection();
  auto request = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_request);
  request.maximum_chunk_bytes = bytes_bound;
  request.maximum_chunk_rows = rows_bound;
  request.additional_row_bytes = extra;
  Plan result;
  result.info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_plan_info);
  auto diag = diagnostic();
  result.status = cugeo_geometry_cudf_parquet_source_plan_scan(
      source, &view, &request, nullptr, 0, &result.info, &diag);
  if (result.status != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) return result;
  result.ranges.assign(result.info.chunk_count,
                       CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range));
  diag = diagnostic();
  result.status = cugeo_geometry_cudf_parquet_source_plan_scan(
      source, &view, &request, result.ranges.data(), result.ranges.size(),
      &result.info, &diag);
  require(result.status, diag);
  return result;
}

void expect_cover(Plan const& planned, char const* message)
{
  std::uint64_t next = 0;
  for (auto const& range : planned.ranges) {
    expect(range.struct_size == sizeof(range) &&
               range.first_row == next && range.row_count != 0,
           message);
    next += range.row_count;
  }
  expect(next == static_cast<std::uint64_t>(kDatasetRows) &&
             planned.info.source_row_count == next &&
             planned.info.row_groups_total == kRowGroups &&
             planned.info.chunk_count == planned.ranges.size(),
         message);
}

}

int main()
{
  auto const directory = std::filesystem::temp_directory_path() /
                         ("cugeo_geometry_cudf-range-read-" + std::to_string(::getpid()));
  std::filesystem::create_directories(directory);
  write_parquet(directory / "part.1.parquet", 0);
  write_parquet(directory / "part.2.parquet", kRowsPerFile);
  {
    Context context;
    auto source_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = directory.string();
    source_descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor,
                                      &source, &diag),
            diag);

    // Exact rows: the whole dataset, one row group, a range spanning a row
    // group boundary, a range spanning the file boundary, and the tail.
    auto all = read_rows(source, 0, kDatasetRows);
    expect_rows(all, 0, kDatasetRows, kRowGroups, "whole range");
    cugeo_geometry_cudf_table_release(all.table);
    auto group = read_rows(source, 200, 100);
    expect_rows(group, 200, 100, 1, "one aligned row group");
    cugeo_geometry_cudf_table_release(group.table);
    auto split = read_rows(source, 150, 101);
    expect_rows(split, 150, 101, 2, "range split across row groups");
    cugeo_geometry_cudf_table_release(split.table);
    auto files = read_rows(source, 437, 130);
    expect_rows(files, 437, 130, 2, "range spanning two files");
    cugeo_geometry_cudf_table_release(files.table);
    auto boundary = read_rows(source, kRowsPerFile, 100);
    expect_rows(boundary, kRowsPerFile, 100, 1,
                "range starting at the second file keeps dataset ordinals");
    cugeo_geometry_cudf_table_release(boundary.table);
    auto ending = read_rows(source, kRowsPerFile - 50, 50);
    expect_rows(ending, kRowsPerFile - 50, 50, 1,
                "range ending at the first file's end");
    cugeo_geometry_cudf_table_release(ending.table);
    auto tail = read_rows(source, kDatasetRows - 1, 1);
    expect_rows(tail, kDatasetRows - 1, 1, 1, "final row");
    cugeo_geometry_cudf_table_release(tail.table);

    // An empty chunk is a valid zero-row table with one explicit offset.
    auto empty = read_rows(source, 300, 0);
    expect_rows(empty, 300, 0, 0, "empty range");
    auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(empty.table, &table_info, &diag), diag);
    expect(table_info.row_count == 0 && table_info.column_count == 2,
           "empty range table shape");
    cugeo_geometry_cudf_table_release(empty.table);
    auto eof = read_rows(source, kDatasetRows, 0);
    expect_rows(eof, kDatasetRows, 0, 0, "empty range at dataset end");
    cugeo_geometry_cudf_table_release(eof.table);
    auto start_empty = read_rows(source, 0, 0);
    expect_rows(start_empty, 0, 0, 0, "empty range at dataset start");
    cugeo_geometry_cudf_table_release(start_empty.table);

    // An empty projection reads no column: the table carries the range's
    // row count alone, for a range and for the complete dataset.
    {
      auto view = projection();
      view.column_count = 0;
      view.columns = nullptr;
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      range.first_row = 437;
      range.row_count = 130;
      auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
      cugeo_geometry_cudf_table* rows_only{};
      diag = diagnostic();
      require(cugeo_geometry_cudf_parquet_source_read_rows(source, &view, &range, &rows_only,
                                             &info, &diag),
              diag);
      auto rows_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_get_info(rows_only, &rows_info, &diag), diag);
      expect(rows_info.row_count == 130 && rows_info.column_count == 0 &&
                 info.row_count == 130 && info.first_row == 437 &&
                 info.files_read == 0,
             "empty projection over a row range");
      cugeo_geometry_cudf_table_release(rows_only);
      cugeo_geometry_cudf_table* whole{};
      diag = diagnostic();
      require(cugeo_geometry_cudf_parquet_source_read(source, &view, &whole, &diag), diag);
      rows_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_get_info(whole, &rows_info, &diag), diag);
      expect(rows_info.row_count == static_cast<std::uint64_t>(kDatasetRows) &&
                 rows_info.column_count == 0,
             "empty projection over the complete dataset");
      cugeo_geometry_cudf_table_release(whole);
    }

    // Capacity contract on range source rows.
    auto small = read_rows(source, 10, 5);
    require(small.status, small.diag);
    std::uint64_t count{};
    std::uint64_t one{};
    diag = diagnostic();
    expect(cugeo_geometry_cudf_table_copy_source_rows_host(small.table, &one, 1, &count,
                                             &diag) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED &&
               count == 5,
           "short source-row capacity reports the count");
    cugeo_geometry_cudf_table_release(small.table);

    // Malformed and out-of-range requests fail closed without a table.
    auto past = read_rows(source, kDatasetRows - 5, 6);
    expect(past.status == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH && past.table == nullptr,
           "range beyond the dataset");
    auto start = read_rows(source, kDatasetRows + 1, 0);
    expect(start.status == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH && start.table == nullptr,
           "range start beyond the dataset");
    auto huge = read_rows(source, 0, std::uint64_t{1} << 31);
    expect(huge.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && huge.table == nullptr,
           "range above the libcudf row bound");
    auto reserved = read_rows(source, 0, 1, 1);
    expect(reserved.status == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO &&
               reserved.table == nullptr,
           "nonzero reserved range field");
    {
      auto const view = projection();
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      range.struct_size = 8;
      auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
      cugeo_geometry_cudf_table* table{};
      diag = diagnostic();
      expect(cugeo_geometry_cudf_parquet_source_read_rows(source, &view, &range, &table,
                                            &info, &diag) ==
                     CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
                 table == nullptr,
             "range ABI size");
    }

    // Bounded-scan plans.
    auto whole = plan(source, 0, 0);
    expect_cover(whole, "unbounded plan cover");
    expect(whole.ranges.size() == 1 &&
               whole.info.maximum_chunk_rows ==
                   static_cast<std::uint64_t>(kDatasetRows) &&
               whole.info.estimated_bytes >=
                   static_cast<std::uint64_t>(kDatasetRows) * 8,
           "one chunk without bounds");
    auto packed = plan(source, 0, 250);
    expect_cover(packed, "row-bounded plan cover");
    expect(packed.ranges.size() == 5, "whole row groups packed under rows");
    for (auto const& range : packed.ranges) {
      expect(range.row_count == 200 && range.first_row % kRowGroupRows == 0,
             "packed chunks stay on row-group boundaries");
    }
    auto split_plan = plan(source, 0, 64);
    expect_cover(split_plan, "split plan cover");
    expect(split_plan.ranges.size() == 20, "oversized row groups split");
    for (auto const& range : split_plan.ranges) {
      expect(range.row_count == 50, "row groups split into near-equal ranges");
    }
    auto uneven = plan(source, 0, 30);
    expect_cover(uneven, "uneven split cover");
    expect(uneven.ranges.size() == 40, "four pieces per row group");
    for (auto const& range : uneven.ranges) {
      expect(range.row_count == 25, "near-equal pieces");
    }
    auto bytes_bound = whole.info.estimated_bytes / 4 + 1;
    auto by_bytes = plan(source, bytes_bound, 0);
    expect_cover(by_bytes, "byte-bounded plan cover");
    expect(by_bytes.ranges.size() >= 4 &&
               by_bytes.info.maximum_chunk_estimated_bytes <= bytes_bound,
           "chunks stay under the byte bound");
    auto with_extra = plan(source, bytes_bound, 0, 64);
    expect_cover(with_extra, "additional-row-bytes plan cover");
    expect(with_extra.ranges.size() > by_bytes.ranges.size(),
           "caller-derived row bytes shrink chunks");
    auto one_row = plan(source, 1, 0);
    expect_cover(one_row, "one-byte plan cover");
    expect(one_row.ranges.size() == static_cast<std::size_t>(kDatasetRows),
           "a tiny byte bound still makes progress one row at a time");

    // Every planned chunk reads back exactly.
    for (auto const& range : uneven.ranges) {
      auto chunk = read_rows(source, range.first_row, range.row_count);
      expect_rows(chunk, range.first_row, range.row_count, 1,
                  "planned chunk reads back");
      cugeo_geometry_cudf_table_release(chunk.table);
    }

    // An Int32-offset column is borrowed with or without the Int64 opt-in;
    // unknown view flags are refused before anything is published.
    {
      auto small_range = read_rows(source, 437, 130);
      require(small_range.status, small_range.diag);
      expect(payloads(small_range.table, sizeof(std::int32_t),
                      CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS)
                     .size() == 130,
             "Int32 offsets under the Int64 opt-in");
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      view.view_flags = 2;
      diag = diagnostic();
      expect(cugeo_geometry_cudf_table_borrow_column_cuda(small_range.table, 1, &view,
                                            &diag) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO &&
                 view.offsets == nullptr && view.view_flags == 0,
             "unknown view flags are refused");
      cugeo_geometry_cudf_table_release(small_range.table);
    }

    // Large binary columns: above LIBCUDF_LARGE_STRINGS_THRESHOLD libcudf
    // materializes Int64 offsets. A consumer that did not opt in keeps
    // failing closed with LIMIT_EXCEEDED and receives nothing; with
    // CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS the view publishes them with width 8.
    expect(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", "64", 1) == 0,
           "set large-strings threshold");
    auto large = read_rows(source, 437, 130);
    require(large.status, large.diag);
    {
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      expect(cugeo_geometry_cudf_table_borrow_column_cuda(large.table, 1, &view, &diag) ==
                     CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED &&
                 view.offsets == nullptr && view.chars == nullptr &&
                 view.row_count == 0 && view.offset_width == 0,
             "Int64 offsets without the opt-in fail closed");
      auto key_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(large.table, 0, &key_view, &diag),
              diag);
      expect(key_view.values != nullptr && key_view.offset_width == 0,
             "fixed-width columns need no opt-in");
    }
    auto const large_text = payloads(large.table, sizeof(std::int64_t),
                                     CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS);
    expect(large_text.size() == 130, "large range rows");
    for (std::size_t i = 0; i < large_text.size(); ++i) {
      expect(large_text[i] == "p" + std::to_string(437 + i),
             "Int64 offsets address the exact payloads");
    }
    cugeo_geometry_cudf_table_release(large.table);
    auto large_empty = read_rows(source, 10, 0);
    require(large_empty.status, large_empty.diag);
    cugeo_geometry_cudf_table_release(large_empty.table);
    expect(::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD") == 0,
           "clear large-strings threshold");

    // Releasing a decoded WKB (Binary) column's storage: only Binary columns
    // of a table whose caller holds the only reference; the other columns,
    // rows and identities stay intact and the bytes leave the table's
    // accounting.
    {
      auto whole_range = read_rows(source, 0, kDatasetRows);
      require(whole_range.status, whole_range.diag);
      auto* table = whole_range.table;
      auto before = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_get_info(table, &before, &diag), diag);
      auto release_storage = [&](cugeo_geometry_cudf_table* target, std::uint64_t ordinal,
                                 std::uint64_t* released) {
        diag = diagnostic();
        return cugeo_geometry_cudf_table_release_column_storage(target, ordinal, released,
                                                  &diag);
      };
      std::uint64_t released = 99;
      expect(release_storage(table, 0, &released) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
                 released == 0,
             "fixed-width columns keep their storage");
      expect(release_storage(table, 2, &released) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
             "release ordinal out of range");
      expect(release_storage(table, 1, nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
             "release requires a byte output");
      cugeo_geometry_cudf_table_retain(table);
      expect(release_storage(table, 1, &released) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH &&
                 released == 0,
             "a retained table keeps its storage");
      cugeo_geometry_cudf_table_release(table);
      cugeo_geometry_cudf_external_owner* owner{};
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_create_alias_owner(table, &owner, &diag), diag);
      expect(release_storage(table, 1, &released) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
             "an aliased table keeps its storage");
      cugeo_geometry_cudf_external_owner_release(owner);

      require(release_storage(table, 1, &released), diag);
      auto after = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_get_info(table, &after, &diag), diag);
      expect(released > 0 && before.owned_device_bytes > released &&
                 after.owned_device_bytes == before.owned_device_bytes - released &&
                 after.row_count == before.row_count &&
                 after.column_count == before.column_count &&
                 std::memcmp(&after.table_version, &before.table_version,
                             sizeof(before.table_version)) == 0 &&
                 std::memcmp(&after.table_owner, &before.table_owner,
                             sizeof(before.table_owner)) == 0,
             "release frees the column bytes and keeps rows and identities");
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      expect(cugeo_geometry_cudf_table_borrow_column_cuda(table, 1, &view, &diag) ==
                     CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH &&
                 view.offsets == nullptr && view.chars == nullptr,
             "a released column cannot be borrowed");
      auto const kept = keys(table);
      expect(kept.size() == static_cast<std::size_t>(kDatasetRows) &&
                 kept.front() == 1 && kept.back() == 3 * (kDatasetRows - 1) + 1,
             "other columns stay intact");
      expect(release_storage(table, 1, &released) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
             "a column is released once");
      cugeo_geometry_cudf_table_release(table);
    }

    // Release lifetime: work still queued on the table's producer stream must
    // retire before the column is freed; views of the other columns borrowed
    // before the release stay valid; the released column cannot be
    // re-borrowed; an alias owner created afterwards keeps the table alive
    // and blocks further releases.
    {
      auto ranged = read_rows(source, 0, kDatasetRows);
      require(ranged.status, ranged.diag);
      auto* table = ranged.table;
      auto key_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      auto bin_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &key_view, &diag), diag);
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 1, &bin_view, &diag), diag);
      auto producer = reinterpret_cast<cudaStream_t>(bin_view.cuda.producer_handle);
      constexpr std::size_t kDelayBytes = 256 * kMiB;
      void* delay_a{};
      void* delay_b{};
      void* chars_copy{};
      expect(cudaMalloc(&delay_a, kDelayBytes) == cudaSuccess &&
                 cudaMalloc(&delay_b, kDelayBytes) == cudaSuccess &&
                 cudaMalloc(&chars_copy, bin_view.chars_bytes) == cudaSuccess,
             "release lifetime scratch");
      expect(cudaDeviceSynchronize() == cudaSuccess, "release lifetime idle");
      for (int i = 0; i < 16; ++i) {
        expect(cudaMemcpyAsync(delay_b, delay_a, kDelayBytes,
                               cudaMemcpyDeviceToDevice, producer) == cudaSuccess,
               "release lifetime delay copy");
      }
      expect(cudaMemcpyAsync(chars_copy, bin_view.chars, bin_view.chars_bytes,
                             cudaMemcpyDeviceToDevice, producer) == cudaSuccess,
             "release lifetime pending chars read");
      auto const pending_before = cudaStreamQuery(producer);
      std::uint64_t released{};
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_release_column_storage(table, 1, &released, &diag), diag);
      auto const idle_after = cudaStreamQuery(producer);
      std::cout << "release lifetime: pending_before=" << pending_before
                << " idle_after=" << idle_after << " released=" << released << '\n';
      expect(pending_before == cudaErrorNotReady,
             "release lifetime: work was still pending when release was called");
      expect(idle_after == cudaSuccess,
             "release lifetime: release retired the producer stream before freeing");
      std::string copied(bin_view.chars_bytes, '\0');
      copy_borrowed(copied.data(), chars_copy, copied.size(), bin_view,
                    "release lifetime copy chars back");
      std::string expected_chars;
      for (std::int64_t row = 0; row < kDatasetRows; ++row) {
        expected_chars += "p" + std::to_string(row);
      }
      expect(copied.substr(0, expected_chars.size()) == expected_chars,
             "release lifetime: pending read observed the intact payload");
      std::vector<std::int64_t> stale_keys(key_view.row_count);
      copy_borrowed(stale_keys.data(), key_view.values,
                    stale_keys.size() * sizeof(std::int64_t), key_view,
                    "release lifetime: pre-release key view still readable");
      for (std::size_t i = 0; i < stale_keys.size(); ++i) {
        expect(stale_keys[i] == 3 * static_cast<std::int64_t>(i) + 1,
               "release lifetime: pre-release key view still exact");
      }
      auto again = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      expect(cugeo_geometry_cudf_table_borrow_column_cuda(table, 1, &again, &diag) ==
                 CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
             "release lifetime: released column re-borrow refused");
      cugeo_geometry_cudf_external_owner* owner{};
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_create_alias_owner(table, &owner, &diag), diag);
      std::uint64_t second{};
      diag = diagnostic();
      expect(cugeo_geometry_cudf_table_release_column_storage(table, 1, &second, &diag) ==
                 CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
             "release lifetime: aliased table refuses release");
      cugeo_geometry_cudf_table_release(table);  // alias owner keeps the table alive
      auto const kept = keys(table);
      expect(kept.size() == static_cast<std::size_t>(kDatasetRows),
             "release lifetime: table alive through alias owner");
      cugeo_geometry_cudf_external_owner_release(owner);
      cudaFree(delay_a);
      cudaFree(delay_b);
      cudaFree(chars_copy);
    }

    // Reads reuse the footers parsed at open: a rewritten dataset file fails
    // range reads closed, even when the range lies wholly in another file.
    std::filesystem::last_write_time(
        directory / "part.2.parquet",
        std::filesystem::last_write_time(directory / "part.2.parquet") +
            std::chrono::seconds{5});
    auto stale = read_rows(source, 0, 10);
    expect(stale.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && stale.table == nullptr,
           "a file changed outside the range fails range reads closed");
    auto stale_inside = read_rows(source, kRowsPerFile, 10);
    expect(stale_inside.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && stale_inside.table == nullptr,
           "a file changed inside the range fails range reads closed");
    auto stale_empty = read_rows(source, 0, 0);
    expect(stale_empty.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && stale_empty.table == nullptr,
           "a changed dataset fails zero-row range reads closed");
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  {
    // A context admitting 300 rows per table. The 1000-row dataset cannot be
    // read whole (refused from the footers before any I/O) and no range may
    // exceed the envelope, but bounded plans still cover every row.
    Context context{{.maximum_rows = 300}};
    auto source_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = directory.string();
    source_descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor,
                                      &source, &diag),
            diag);
    auto const view = projection();
    cugeo_geometry_cudf_table* table{};
    diag = diagnostic();
    expect(cugeo_geometry_cudf_parquet_source_read(source, &view, &table, &diag) ==
                   CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED &&
               table == nullptr,
           "complete read above the context row envelope");
    auto over = read_rows(source, 0, 301);
    expect(over.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && over.table == nullptr,
           "range above the context row envelope");
    auto at = read_rows(source, 700, 300);
    expect_rows(at, 700, 300, 3, "range at the context row envelope");
    cugeo_geometry_cudf_table_release(at.table);
    for (std::uint64_t rows_bound : {std::uint64_t{0}, std::uint64_t{500}}) {
      auto capped = plan(source, 0, rows_bound);
      expect_cover(capped, "context-capped plan cover");
      expect(capped.ranges.size() == 4 && capped.info.maximum_chunk_rows == 300,
             "plans never exceed the context row envelope");
    }
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  {
    // Ordinary integer/binary columns over unequal shards with unequal row
    // groups and empty shards at the start, middle and end.
    auto const uneven_directory = directory / "unequal";
    std::filesystem::create_directories(uneven_directory);
    std::vector<std::int64_t> const sizes{0, 73, 0, 211, 19, 337, 0};
    std::vector<std::int64_t> const group_sizes{100, 17, 100, 61, 19, 83, 100};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> groups;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> shards;
    std::uint64_t total{};
    for (std::size_t file = 0; file < sizes.size(); ++file) {
      write_parquet(uneven_directory / ("shard-" + std::to_string(file) + ".parquet"),
                    static_cast<std::int64_t>(total), sizes[file], group_sizes[file]);
      for (std::int64_t start = 0; start < sizes[file]; start += group_sizes[file])
        groups.emplace_back(total + start,
                            total + std::min(start + group_sizes[file], sizes[file]));
      shards.emplace_back(total, total + sizes[file]);
      total += sizes[file];
    }
    Context context;
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = uneven_directory.string();
    descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
    auto whole = read_rows(source, 0, total);
    require(whole.status, whole.diag);
    // An empty shard may or may not carry an empty row group.
    auto const total_groups = whole.info.row_groups_total;
    expect(total_groups >= groups.size(), "unequal row group total");
    expect_rows(whole, 0, total, groups.size(), "unequal whole dataset", total,
                total_groups, shards);
    cugeo_geometry_cudf_table_release(whole.table);
    auto check = [&](std::uint64_t first, std::uint64_t count) {
      auto const overlaps = std::count_if(groups.begin(), groups.end(),
          [&](auto const& group) {
            return count != 0 && group.first < first + count && first < group.second;
          });
      auto ranged = read_rows(source, first, count);
      expect_rows(ranged, first, count, static_cast<std::uint64_t>(overlaps),
                  "unequal shard range and global ordinals", total, total_groups,
                  shards);
      cugeo_geometry_cudf_table_release(ranged.table);
    };
    // Rows: shard 0 [0,0), 1 [0,73), 2 [73,73), 3 [73,284), 4 [284,303),
    // 5 [303,640), 6 [640,640). Ranges start and end at empty shards, at
    // shard and row-group boundaries, inside row groups, and are empty.
    for (auto const& range : std::vector<std::pair<std::uint64_t, std::uint64_t>>{
             {0, 0}, {0, 1}, {0, 73}, {73, 0}, {73, 1}, {72, 2}, {73, 211},
             {80, 245}, {284, 1}, {284, 19}, {303, 337}, {639, 1}, {640, 0},
             {17, 300}, {0, 640}})
      check(range.first, range.second);
    std::uint64_t state = 17;
    for (unsigned sample = 0; sample < 48; ++sample) {
      state = state * 6364136223846793005ULL + 1;
      auto const first = (state >> 33) % (total + 1);
      state = state * 6364136223846793005ULL + 1;
      check(first, (state >> 33) % (total - first + 1));
    }
    // A change to an empty shard outside the range still fails it closed.
    auto const last = uneven_directory / "shard-6.parquet";
    std::filesystem::last_write_time(
        last, std::filesystem::last_write_time(last) + std::chrono::seconds{5});
    auto stale = read_rows(source, 0, 73);
    expect(stale.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && stale.table == nullptr,
           "a changed empty shard outside the range fails it closed");
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  {
    // A decode failure inside libcudf keeps libcudf's message. The first
    // page header is overwritten in place before the source opens (opening
    // reads the footer only), so only the decode can notice.
    auto const corrupt_directory = directory / "corrupt";
    std::filesystem::create_directories(corrupt_directory);
    auto const file = corrupt_directory / "part.parquet";
    write_parquet(file, 0);
    {
      std::fstream stream{file, std::ios::in | std::ios::out | std::ios::binary};
      stream.seekp(4);
      std::string const garbage(64, '\xff');
      stream.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
      expect(static_cast<bool>(stream), "corrupt page header");
    }
    Context context;
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = corrupt_directory.string();
    descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
    auto broken = read_rows(source, 0, 10);
    std::string_view const prefix{"read projected Parquet columns: "};
    std::string_view const message{broken.diag.message};
    if (broken.status != CUGEO_GEOMETRY_CUDF_IO_ERROR || broken.table != nullptr ||
        message.substr(0, prefix.size()) != prefix || message.size() <= prefix.size()) {
      std::cerr << "status " << broken.status << ": " << message << '\n';
      expect(false, "a libcudf decode failure keeps its message");
    }
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  std::filesystem::remove_all(directory);
  std::cout << "live_parquet_range_read_test: ok\n";
  return 0;
}
