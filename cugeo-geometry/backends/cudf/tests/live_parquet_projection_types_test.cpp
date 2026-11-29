// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Projected Parquet column types every read path and scan planning share.
//
// Writes one libcudf file with an Int64 key, a UTF-8 name, a DECIMAL64
// (precision 10), a DECIMAL128 (precision 30), a LIST<Int32> and a
// STRUCT<Int32> column. The key, name and both decimal columns read (the
// filtered read keeps the rows whose name equals "n0"; values of Parquet
// decimals up to precision 38 are compared with PostgreSQL over another
// fixture in crates/execution/tests/live/wide_decimal_live.rs);
// projecting the LIST or STRUCT
// column is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE (a missing capability, not a type error)
// from cugeo_geometry_cudf_parquet_source_read, _read_filtered, _read_rows and
// _plan_scan alike, with the column named in the diagnostic.
//
// A second file holds nullable INT8, INT16, UINT8, UINT16, UINT32, UINT64,
// FLOAT32 and DATE32 columns beside a UTF-8 name, in four row groups; the
// projected CUDA failure cases read a copy of it in one row group. Each
// narrow column read alone through cugeo_geometry_cudf_parquet_source_read, and all eight
// through cugeo_geometry_cudf_parquet_source_read_filtered (name = "hit"), and the first
// one in row-range selections of that filtered table
// (cugeo_geometry_cudf_table_select_source_columns) with their dataset rows, must equal what
// PostgreSQL returns for the same values stored in the narrowest PostgreSQL
// type that holds the Parquet type's range (fixtures/parquet_narrow_types):
// smallint, smallint, smallint, integer, bigint, numeric(20,0), real
// (compared by binary32 bits) and date (compared as days since 1970-01-01).
// Each of the eight has such a PostgreSQL type, so none is asserted as
// refused. The source and read-table column infos must report the type each
// column was written with. These types are OPAQUE columns, except DATE32,
// that read in their libcudf representation (api.h, Parquet projections).
//
// The file named by the first argument (we.parquet of the wide-decimal
// fixture) holds BYTE_ARRAY DECIMAL(9,2), (18,2), (19,2) and (38,2) columns
// and no row groups. Each must be described and read as a typed decimal of
// its declared precision and scale, with no rows, as PostgreSQL returns for
// the same empty table (bytes-empty in that fixture).
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"
#include "parquet_source_internal.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <kvikio/bounce_buffer.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

#include "fixtures/parquet_narrow_types/parquet_narrow_types.inc"

extern "C" void cuda_error_producer_raise(int kind, int code);

namespace {

namespace oracle = parquet_narrow_types_oracle;

constexpr ::cudf::size_type kRows = 4;

void expect(bool condition, std::string const& message)
{
  if (!condition) {
    std::cerr << "live_parquet_projection_types_test: " << message << '\n';
    std::exit(1);
  }
}

cugeo_geometry_cudf_bytes bytes(std::string_view value)
{
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag,
             std::string const& what)
{
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS,
         what + ": status " + std::to_string(status) + ": " + diag.message);
}

using Context = cugeo::geometry::cudf::test::NativeContext;
using cugeo::geometry::cudf::test::download;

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

std::unique_ptr<::cudf::column> fixed(::cudf::data_type type,
                                    std::size_t element_bytes,
                                    ::cudf::size_type rows)
{
  auto stream = ::cudf::get_default_stream();
  std::vector<std::uint8_t> zeros(element_bytes * static_cast<std::size_t>(rows), 0);
  rmm::device_buffer buffer{zeros.data(), zeros.size(), stream};
  return std::make_unique<::cudf::column>(type, rows, std::move(buffer),
                                        rmm::device_buffer{}, 0);
}

std::unique_ptr<::cudf::column> int32_offsets(std::vector<std::int32_t> const& values)
{
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer buffer{values.data(), values.size() * sizeof(std::int32_t),
                            stream};
  return std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(values.size()), std::move(buffer),
      rmm::device_buffer{}, 0);
}

std::unique_ptr<::cudf::column> strings(std::vector<std::string> const& values)
{
  auto stream = ::cudf::get_default_stream();
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  rmm::device_buffer buffer{chars.data(), chars.size(), stream};
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   int32_offsets(offsets), std::move(buffer), 0,
                                   rmm::device_buffer{});
}

std::unique_ptr<::cudf::column> names() { return strings({"n0", "n1", "n2", "n3"}); }

void write_parquet(std::filesystem::path const& path)
{
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(fixed(::cudf::data_type{::cudf::type_id::INT64}, 8, kRows));
  columns.push_back(names());
  columns.push_back(fixed(
      ::cudf::data_type{::cudf::type_id::DECIMAL64, numeric::scale_type{-2}}, 8,
      kRows));
  columns.push_back(fixed(
      ::cudf::data_type{::cudf::type_id::DECIMAL128, numeric::scale_type{-2}}, 16,
      kRows));
  columns.push_back(::cudf::make_lists_column(
      kRows, int32_offsets({0, 1, 2, 3, 4}),
      fixed(::cudf::data_type{::cudf::type_id::INT32}, 4, kRows), 0,
      rmm::device_buffer{}));
  std::vector<std::unique_ptr<::cudf::column>> fields;
  fields.push_back(fixed(::cudf::data_type{::cudf::type_id::INT32}, 4, kRows));
  columns.push_back(
      ::cudf::make_structs_column(kRows, std::move(fields), 0, rmm::device_buffer{}));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("name").set_nullability(false);
  metadata.column_metadata[2].set_name("amount").set_nullability(false)
      .set_decimal_precision(10);
  metadata.column_metadata[3].set_name("wide").set_nullability(false)
      .set_decimal_precision(30);
  metadata.column_metadata[4].set_name("tags").set_nullability(false);
  metadata.column_metadata[4].child(1).set_name("element");
  metadata.column_metadata[5].set_name("point").set_nullability(false);
  metadata.column_metadata[5].child(0).set_name("x");
  auto options = ::cudf::io::parquet_writer_options::builder(
                     ::cudf::io::sink_info{path.string()}, table.view())
                     .metadata(std::move(metadata))
                     .build();
  ::cudf::io::write_parquet(options);
}

struct Projection final {
  explicit Projection(std::vector<std::string> const& projected)
      : names_(projected)
  {
    for (auto const& name : names_) names.push_back(bytes(name));
    value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    value.column_count = names.size();
    value.columns = names.data();
    value.input_id = bytes("projection-types");
    value.row_domain_name = bytes("projection-types-rows");
  }
  std::vector<std::string> names_;
  std::vector<cugeo_geometry_cudf_bytes> names;
  cugeo_geometry_cudf_parquet_projection value{};
};

struct Outcome final {
  cugeo_geometry_cudf_status status{};
  std::string message;
};

// The four projected paths over `projected`: complete read, filtered read
// (name = "n0"), whole-dataset row range and scan planning.
std::vector<Outcome> outcomes(cugeo_geometry_cudf_parquet_source* source,
                              std::vector<std::string> const& projected)
{
  Projection projection{projected};
  std::vector<Outcome> result;
  auto record = [&](cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag,
                    cugeo_geometry_cudf_table* table) {
    result.push_back({status, diag.message});
    if (table != nullptr) cugeo_geometry_cudf_table_release(table);
  };

  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  auto status = cugeo_geometry_cudf_parquet_source_read(source, &projection.value, &table, &diag);
  record(status, diag, status == CUGEO_GEOMETRY_CUDF_SUCCESS ? table : nullptr);

  auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
  filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL;
  filter.prune = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE;
  filter.column = bytes("name");
  filter.literal = bytes("n0");
  auto filtered_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
  table = nullptr;
  diag = diagnostic();
  status = cugeo_geometry_cudf_parquet_source_read_filtered(source, &projection.value, &filter,
                                              &table, &filtered_info, &diag);
  record(status, diag, status == CUGEO_GEOMETRY_CUDF_SUCCESS ? table : nullptr);

  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = 0;
  range.row_count = kRows;
  auto range_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
  table = nullptr;
  diag = diagnostic();
  status = cugeo_geometry_cudf_parquet_source_read_rows(source, &projection.value, &range,
                                          &table, &range_info, &diag);
  record(status, diag, status == CUGEO_GEOMETRY_CUDF_SUCCESS ? table : nullptr);

  auto request = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_request);
  auto plan_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_scan_plan_info);
  diag = diagnostic();
  status = cugeo_geometry_cudf_parquet_source_plan_scan(source, &projection.value, &request,
                                          nullptr, 0, &plan_info, &diag);
  // A zero-capacity sizing call reports the chunk count it needs.
  if (status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && plan_info.chunk_count > 0)
    status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  record(status, diag, nullptr);
  return result;
}

char const* const kPaths[] = {"read", "read_filtered", "read_rows", "plan_scan"};

struct Narrow final {
  ::cudf::type_id type;
  std::size_t width;
  std::uint32_t source_type;
  std::uint32_t logical_type;
};

constexpr Narrow kNarrow[oracle::kColumns] = {
    {::cudf::type_id::INT8, 1, CUGEO_GEOMETRY_CUDF_SOURCE_INT8, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::INT16, 2, CUGEO_GEOMETRY_CUDF_SOURCE_INT16, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::UINT8, 1, CUGEO_GEOMETRY_CUDF_SOURCE_UINT8, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::UINT16, 2, CUGEO_GEOMETRY_CUDF_SOURCE_UINT16, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::UINT32, 4, CUGEO_GEOMETRY_CUDF_SOURCE_UINT32, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::UINT64, 8, CUGEO_GEOMETRY_CUDF_SOURCE_UINT64, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::FLOAT32, 4, CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32, CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE},
    {::cudf::type_id::TIMESTAMP_DAYS, 4, CUGEO_GEOMETRY_CUDF_SOURCE_DATE32, CUGEO_GEOMETRY_CUDF_TYPE_DATE},
};

constexpr std::size_t kNarrowRows = sizeof(oracle::kRows) / sizeof(oracle::kRows[0]);
constexpr ::cudf::size_type kRowGroupRows = 10;
static_assert(kNarrowRows % kRowGroupRows == 0);

// The little-endian bytes of the value an oracle cell spells; zeros for NULL.
std::vector<std::uint8_t> value_bytes(std::string const& cell, std::size_t width)
{
  std::vector<std::uint8_t> bytes(width, 0);
  if (cell == "null") return bytes;
  auto const body = cell.substr(2);
  if (cell[0] == 'f') {
    expect(body.size() == 2 * width, "float cell " + cell);
    for (std::size_t index = 0; index < width; ++index)
      bytes[index] = static_cast<std::uint8_t>(std::stoul(body.substr(2 * index, 2), nullptr, 16));
  } else {
    expect(cell[0] == 'i' || cell[0] == 't', "oracle cell " + cell);
    auto const value = body[0] == '-' ? static_cast<std::uint64_t>(std::stoll(body))
                                      : std::stoull(body);
    std::memcpy(bytes.data(), &value, width);
  }
  return bytes;
}

std::unique_ptr<::cudf::column> narrow_column(std::size_t column)
{
  auto const& narrow = kNarrow[column];
  auto const rows = static_cast<::cudf::size_type>(kNarrowRows);
  std::vector<std::uint8_t> values;
  std::vector<::cudf::bitmask_type> mask(::cudf::num_bitmask_words(rows), 0);
  ::cudf::size_type nulls = 0;
  for (std::size_t row = 0; row < kNarrowRows; ++row) {
    std::string const cell = oracle::kRows[row].cells[column];
    auto const bytes = value_bytes(cell, narrow.width);
    values.insert(values.end(), bytes.begin(), bytes.end());
    if (cell == "null")
      ++nulls;
    else
      mask[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
  }
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer data{values.data(), values.size(), stream};
  rmm::device_buffer validity{mask.data(), mask.size() * sizeof(::cudf::bitmask_type), stream};
  ::cuda::stream_ref{stream}.sync();
  return std::make_unique<::cudf::column>(::cudf::data_type{narrow.type}, rows, std::move(data),
                                        std::move(validity), nulls);
}

void write_narrow_file(std::filesystem::path const& path, ::cudf::size_type group_rows)
{
  std::vector<std::string> name_values;
  for (auto const& row : oracle::kRows) name_values.emplace_back(row.name);
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(strings(name_values));
  for (std::size_t column = 0; column < oracle::kColumns; ++column)
    columns.push_back(narrow_column(column));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("name").set_nullability(false);
  for (std::size_t column = 0; column < oracle::kColumns; ++column)
    metadata.column_metadata[column + 1].set_name(oracle::kColumnNames[column]).set_nullability(true);
  auto options =
      ::cudf::io::chunked_parquet_writer_options::builder(::cudf::io::sink_info{path.string()})
          .metadata(std::move(metadata))
          .build();
  // One chunked write per row group: libcudf clamps small row_group_size_rows.
  ::cudf::io::chunked_parquet_writer writer{options};
  for (::cudf::size_type begin = 0; begin < static_cast<::cudf::size_type>(kNarrowRows);
       begin += group_rows) {
    writer.write(::cudf::slice(table.view(), {begin, begin + group_rows}).front());
  }
  writer.close();
}

std::string_view text(cugeo_geometry_cudf_bytes value)
{
  return {reinterpret_cast<char const*>(value.data), value.size};
}

cugeo_geometry_cudf_parquet_column_info column_info(cugeo_geometry_cudf_parquet_source* source, std::string_view name)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source, &info, &diag), diag, "source info");
  expect(info.row_count == kNarrowRows, "source row count " + std::to_string(info.row_count));
  for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source, ordinal, &column, &diag), diag,
            "column info");
    if (text(column.name) == name) return column;
  }
  expect(false, "source has no column " + std::string{name});
  return {};
}

std::string hex(std::uint8_t const* data, std::size_t size)
{
  static char const digits[] = "0123456789abcdef";
  std::string out;
  for (std::size_t index = 0; index < size; ++index) {
    out.push_back(digits[data[index] >> 4]);
    out.push_back(digits[data[index] & 15]);
  }
  return out;
}

template <typename T>
T load(std::uint8_t const* data)
{
  T value;
  std::memcpy(&value, data, sizeof(T));
  return value;
}

// Oracle-format cells of one table column, decoded as its source type says.
std::vector<std::string> cells(cugeo_geometry_cudf_table* table, std::uint64_t ordinal, std::string const& what)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag, what + " borrow");
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  auto const rows = view.row_count;
  std::vector<bool> valid(rows, true);
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    auto const mask = download(view.validity.data, view.validity.byte_length, stream);
    for (std::uint64_t row = 0; row < rows; ++row) {
      auto const bit = view.validity.bit_offset + row;
      valid[row] = (mask[bit / 8] >> (bit % 8)) & 1;
    }
  } else {
    expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID, what + ": validity encoding");
  }
  auto const values = download(view.values, view.values_bytes, stream);
  std::size_t width = 0;
  switch (view.source_type) {
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT8:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT8: width = 1; break;
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT16:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT16: width = 2; break;
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT32:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT32:
    case CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32:
    case CUGEO_GEOMETRY_CUDF_SOURCE_DATE32: width = 4; break;
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT64:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT64: width = 8; break;
    default: expect(false, what + ": source type " + std::to_string(view.source_type));
  }
  expect(values.size() == rows * width, what + ": " + std::to_string(values.size()) +
                                            " value bytes for " + std::to_string(rows) +
                                            " rows of " + std::to_string(width) + " bytes");
  std::vector<std::string> out(rows);
  for (std::uint64_t row = 0; row < rows; ++row) {
    auto const* p = values.data() + row * width;
    switch (view.source_type) {
      case CUGEO_GEOMETRY_CUDF_SOURCE_INT8: out[row] = "i:" + std::to_string(load<std::int8_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_INT16: out[row] = "i:" + std::to_string(load<std::int16_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_INT32: out[row] = "i:" + std::to_string(load<std::int32_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_INT64: out[row] = "i:" + std::to_string(load<std::int64_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_UINT8: out[row] = "i:" + std::to_string(load<std::uint8_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_UINT16: out[row] = "i:" + std::to_string(load<std::uint16_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_UINT32: out[row] = "i:" + std::to_string(load<std::uint32_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_UINT64: out[row] = "i:" + std::to_string(load<std::uint64_t>(p)); break;
      case CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32: out[row] = "f:" + hex(p, 4); break;
      default: out[row] = "t:" + std::to_string(load<std::int32_t>(p)); break;
    }
    if (!valid[row]) out[row] = "null";
  }
  return out;
}

void expect_column(cugeo_geometry_cudf_table* table, std::uint64_t ordinal, std::size_t column,
                   std::vector<std::size_t> const& rows, std::string const& what)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_source_column_info(table, ordinal, &info, &diag), diag, what + " info");
  expect(text(info.name) == oracle::kColumnNames[column], what + ": column " +
                                                              std::string{text(info.name)});
  expect(info.source_type == kNarrow[column].source_type,
         what + ": source type " + std::to_string(info.source_type) + ", written as " +
             std::to_string(kNarrow[column].source_type));
  expect(info.logical_type == kNarrow[column].logical_type,
         what + ": logical type " + std::to_string(info.logical_type));
  auto const got = cells(table, ordinal, what);
  expect(got.size() == rows.size(),
         what + ": " + std::to_string(got.size()) + " rows, PostgreSQL has " +
             std::to_string(rows.size()));
  for (std::size_t index = 0; index < rows.size(); ++index) {
    std::string const want = oracle::kRows[rows[index]].cells[column];
    expect(got[index] == want, what + " (PostgreSQL " + oracle::kPostgresTypes[column] +
                                   ") row " + std::to_string(rows[index]) + ": got " +
                                   got[index] + ", PostgreSQL has " + want);
  }
}

// The real libcudf reader calls this datasource for page bytes, after the
// source has opened and parsed its footers. Only the read boundary is faked.
class FailingPages final : public ::cudf::io::datasource {
 public:
  FailingPages(std::unique_ptr<datasource> original, int kind, cudaError_t code)
      : original_(std::move(original)), kind_(kind), code_(code) {}

  std::size_t size() const override { return original_->size(); }
  std::unique_ptr<buffer> host_read(std::size_t, std::size_t) override
  {
    raise();
    return {};
  }
  std::size_t host_read(std::size_t, std::size_t, std::uint8_t*) override
  {
    raise();
    return 0;
  }
  std::unique_ptr<datasource> restore() { return std::move(original_); }
  std::atomic<unsigned> calls{};

 private:
  void raise()
  {
    ++calls;
    cuda_error_producer_raise(kind_, static_cast<int>(code_));
    std::abort();
  }
  std::unique_ptr<datasource> original_;
  int kind_;
  cudaError_t code_;
};

void projected_cuda_failures(cugeo_geometry_cudf_context* context, std::filesystem::path const& path)
{
  Source source{context, path.string()};
  // The source itself is mutable; its private accessor exposes read-only
  // dataset state to production readers. Keep the replacement test-local.
  auto& dataset = const_cast<cugeo::geometry::cudf::detail::ParquetOpenedDataset&>(source.value->dataset());
  expect(dataset.datasources.size() == 1, "fault fixture has one datasource");
  std::vector<std::string> names;
  for (auto const* name : oracle::kColumnNames) names.emplace_back(name);
  Projection projection{names};
  std::vector<std::size_t> every_row(kNarrowRows);
  for (std::size_t row = 0; row < kNarrowRows; ++row) every_row[row] = row;
  expect(!every_row.empty(), "fault recovery compares nonempty rows");
  auto used_bytes = [&] {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag), diag, "device memory");
    return info.used_bytes;
  };
  auto const baseline = used_bytes();
  struct Fault final { int kind; cudaError_t code; cugeo_geometry_cudf_status expected; };
  unsigned cases{};
  for (auto const fault : {
           Fault{0, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED},
           Fault{2, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED},
           Fault{3, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED},
           Fault{0, cudaErrorIllegalAddress, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           Fault{2, cudaErrorInvalidConfiguration, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           Fault{3, cudaErrorIllegalAddress, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           Fault{1, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_IO_ERROR}}) {
    auto failing = std::make_unique<FailingPages>(std::move(dataset.datasources.front()),
                                                  fault.kind, fault.code);
    auto* pages = failing.get();
    dataset.datasources.front() = std::move(failing);
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &table, &diag);
    expect(pages->calls.load() != 0, "libcudf requested page bytes through the fault seam");
    dataset.datasources.front() = pages->restore();
    auto const what = "projected CUDA kind " + std::to_string(fault.kind) +
                      " code " + std::to_string(fault.code);
    expect(status == fault.expected && diag.status == fault.expected,
           what + ": got status " + std::to_string(status) + ", expected " +
               std::to_string(fault.expected) + ": " + diag.message);
    expect(table == nullptr, what + ": failure publishes no output");
    expect(used_bytes() == baseline, what + ": failure releases accounted memory");
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &table, &diag), diag,
            what + ": clean read of the same source");
    for (std::size_t column = 0; column < oracle::kColumns; ++column)
      expect_column(table, column, column, every_row, what + ": recovery");
    cugeo_geometry_cudf_table_release(table);
    expect(used_bytes() == baseline, what + ": recovery table releases accounted memory");
    ++cases;
  }
  expect(cases != 0, "projected CUDA failure cases ran");
  std::cout << "projected CUDA failures: " << cases << " faults and clean recovery reads, "
            << every_row.size() << " rows x " << oracle::kColumns << " nullable columns each\n";
}

void narrow_types(cugeo_geometry_cudf_context* context, std::filesystem::path const& path)
{
  Source source{context, path.string()};
  std::vector<std::size_t> every_row(kNarrowRows);
  for (std::size_t row = 0; row < kNarrowRows; ++row) every_row[row] = row;

  for (std::size_t column = 0; column < oracle::kColumns; ++column) {
    std::string const what = std::string{"read of "} + oracle::kColumnNames[column];
    auto const described = column_info(source.value, oracle::kColumnNames[column]);
    expect(described.source_type == kNarrow[column].source_type &&
               described.logical_type == kNarrow[column].logical_type && described.nullable == 1,
           what + ": source column info: source type " + std::to_string(described.source_type) +
               ", logical type " + std::to_string(described.logical_type));
    Projection projection{{oracle::kColumnNames[column]}};
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &table, &diag), diag, what);
    expect_column(table, 0, column, every_row, what);
    cugeo_geometry_cudf_table_release(table);
  }

  std::vector<std::string> projected{"name"};
  for (auto const* name : oracle::kColumnNames) projected.emplace_back(name);
  Projection projection{projected};
  auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
  filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL;
  filter.prune = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE;
  filter.column = bytes("name");
  filter.literal = bytes("hit");
  auto filtered_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read_filtered(source.value, &projection.value, &filter, &table,
                                             &filtered_info, &diag),
          diag, "filtered read of the narrow columns");
  std::vector<std::size_t> hits(std::begin(oracle::kHits), std::end(oracle::kHits));
  expect(filtered_info.selected_rows == hits.size(),
         "filtered read selected " + std::to_string(filtered_info.selected_rows) +
             " rows, PostgreSQL selects " + std::to_string(hits.size()));
  std::vector<std::uint64_t> source_rows(hits.size());
  std::uint64_t count = 0;
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_copy_source_rows_host(table, source_rows.data(), source_rows.size(), &count,
                                            &diag),
          diag, "filtered source rows");
  expect(count == hits.size() &&
             std::equal(source_rows.begin(), source_rows.end(), hits.begin(), hits.end()),
         "filtered read keeps other rows than PostgreSQL's name = 'hit'");
  for (std::size_t column = 0; column < oracle::kColumns; ++column)
    expect_column(table, column + 1, column, hits,
                  std::string{"filtered read of "} + oracle::kColumnNames[column]);

  // A selection of a row range keeps those rows' dataset ordinals, also once
  // the filtered table is released.
  std::vector<std::pair<std::size_t, std::size_t>> const ranges{
      {0, hits.size()}, {1, hits.size() - 3}, {hits.size(), 0}, {hits.size() - 1, 1}};
  std::vector<cugeo_geometry_cudf_table*> selections;
  for (auto const& [first, rows] : ranges) {
    std::uint64_t const ordinal = 1;
    auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
    range.first_row = first;
    range.row_count = rows;
    cugeo_geometry_cudf_table* selected{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &range, &selected, &diag), diag,
            "select filtered rows " + std::to_string(first) + "+" + std::to_string(rows));
    selections.push_back(selected);
  }
  cugeo_geometry_cudf_table_release(table);
  for (std::size_t at = 0; at < ranges.size(); ++at) {
    auto const [first, rows] = ranges[at];
    auto const what = "filtered rows " + std::to_string(first) + "+" + std::to_string(rows);
    std::vector<std::size_t> const expected(hits.begin() + static_cast<std::ptrdiff_t>(first),
                                            hits.begin() + static_cast<std::ptrdiff_t>(first + rows));
    std::vector<std::uint64_t> kept(hits.size());
    count = 0;
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(selections[at], kept.data(), kept.size(), &count,
                                              &diag),
            diag, what + ": source rows");
    expect(count == rows && std::equal(kept.begin(), kept.begin() + static_cast<std::ptrdiff_t>(count),
                                       expected.begin(), expected.end()),
           what + ": the selection keeps PostgreSQL's name = 'hit' rows of the range");
    expect_column(selections[at], 0, 0, expected, what + " of " + oracle::kColumnNames[0]);
    cugeo_geometry_cudf_table_release(selections[at]);
  }
}

void empty_byte_array_decimals(cugeo_geometry_cudf_context* context, std::string const& path)
{
  Source source{context, path};
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source.value, &info, &diag), diag, "we source info");
  expect(info.row_count == 0, "we source row count " + std::to_string(info.row_count));
  std::vector<std::string> const names{"b9_2", "b18_2", "b19_2", "b38_2"};
  std::vector<std::int32_t> const precisions{9, 18, 19, 38};
  std::vector<std::int32_t> described(names.size());
  for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source.value, ordinal, &column, &diag), diag,
            "we column info");
    auto const found = std::find(names.begin(), names.end(), text(column.name));
    if (found == names.end()) continue;
    auto const index = static_cast<std::size_t>(found - names.begin());
    expect(column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL &&
               column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
               column.decimal_scale == 2,
           "we " + names[index] + ": source type " + std::to_string(column.source_type) +
               ", logical type " + std::to_string(column.logical_type));
    described[index] = column.decimal_precision;
  }
  expect(described == precisions, "we decimal precisions differ from the declared ones");
  Projection projection{names};
  cugeo_geometry_cudf_table* table{};
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &table, &diag), diag,
          "read of we");
  for (std::size_t index = 0; index < names.size(); ++index) {
    auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_borrow_column_cuda(table, index, &view, &diag), diag,
             "we " + names[index] + " borrow");
    expect(view.row_count == 0 && view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
               view.decimal_precision == precisions[index] && view.decimal_scale == 2,
           "read of we " + names[index] + ": " + std::to_string(view.row_count) +
               " rows, logical type " + std::to_string(view.logical_type) + ", precision " +
               std::to_string(view.decimal_precision));
  }
  cugeo_geometry_cudf_table_release(table);
}

}

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::cerr << "usage: live_parquet_projection_types_test WE_PARQUET\n";
    return 2;
  }
  auto const directory =
      std::filesystem::temp_directory_path() /
      ("cugeo_geometry_cudf-projection-types-" + std::to_string(::getpid()));
  std::filesystem::remove_all(directory);
  std::filesystem::create_directories(directory);
  auto const path = directory / "types.parquet";
  write_parquet(path);
  auto const narrow_path = directory / "narrow.parquet";
  write_narrow_file(narrow_path, kRowGroupRows);
  // libcudf 26.10 lets a read_parquet whose datasource read throws return
  // while its other page reads still run against the freed datasource
  // (https://github.com/NVIDIA/cudf/pull/24791). The failure cases read one
  // row group, one page read, so none is left running; read them from
  // narrow_path again once the linked libcudf includes that fix.
  auto const single_group_path = directory / "narrow-single-group.parquet";
  write_narrow_file(single_group_path, static_cast<::cudf::size_type>(kNarrowRows));
  {
    Context context;
    projected_cuda_failures(context.value, single_group_path);
    narrow_types(context.value, narrow_path);
    empty_byte_array_decimals(context.value, argv[1]);
    Source source{context.value, path.string()};
    auto const readable = outcomes(source.value, {"key", "name", "amount", "wide"});
    for (std::size_t index = 0; index < readable.size(); ++index)
      expect(readable[index].status == CUGEO_GEOMETRY_CUDF_SUCCESS,
             std::string{kPaths[index]} + " of key, name, DECIMAL64 amount and DECIMAL128 wide: status " +
                 std::to_string(readable[index].status) + ": " +
                 readable[index].message);
    struct Refused final {
      char const* column;
      char const* kind;
    };
    for (auto const& [column, kind] :
         {Refused{"tags", "is a LIST"}, Refused{"point", "is a STRUCT"}}) {
      auto const refused = outcomes(source.value, {"key", "name", column});
      for (std::size_t index = 0; index < refused.size(); ++index) {
        auto const& outcome = refused[index];
        auto const what = std::string{kPaths[index]} + " of " + column;
        expect(outcome.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
               what + ": status " + std::to_string(outcome.status) +
                   " (expected CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE): " + outcome.message);
        expect(outcome.message.find(std::string{"column "} + column + " " + kind) !=
                   std::string::npos,
               what + ": diagnostic does not name the column and its type: " +
                   outcome.message);
      }
    }
  }
  std::filesystem::remove_all(directory);
  // KvikIO retains free pinned buffers at exit; release them while CUDA is live.
  expect(cudaDeviceSynchronize() == cudaSuccess, "retire I/O before pool teardown");
  kvikio::CudaPinnedBounceBufferPool::instance().clear();
  kvikio::CudaPageAlignedPinnedBounceBufferPool::instance().clear();
  std::cout << "live_parquet_projection_types_test: ok\n";
  return 0;
}
