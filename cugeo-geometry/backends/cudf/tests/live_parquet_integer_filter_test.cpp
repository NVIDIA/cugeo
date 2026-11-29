// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/device_ballast.hpp"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"
#include "support/profile_events.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::download;
using cugeo::geometry::cudf::test::producer_stream;

constexpr std::int64_t kRowGroupRows = 100;

void expect(bool condition, std::string const& message)
{
  if (!condition) {
    std::cerr << "live_parquet_integer_filter_test: " << message << '\n';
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

// Every INT64 and UINT64 value, so keys and literals compare by value.
using Value = __int128;

std::string text(Value value)
{
  if (value == 0) return "0";
  std::string digits;
  for (auto rest = value; rest != 0; rest /= 10)
    digits.insert(digits.begin(), static_cast<char>('0' + (rest < 0 ? -(rest % 10) : rest % 10)));
  return value < 0 ? "-" + digits : digits;
}

template <typename T>
constexpr Value low = std::numeric_limits<T>::min();
template <typename T>
constexpr Value high = std::numeric_limits<T>::max();
constexpr Value two_31 = Value{1} << 31;
constexpr Value two_63 = Value{1} << 63;

// Row r (dataset ordinal) of the statistics dataset. A NULL key is nullopt;
// its slot is written as zero.
std::optional<Value> k64(std::int64_t row)
{
  if (row % 97 == 0) return std::nullopt;
  return row == 1234 ? high<std::int64_t> : row == 1235 ? low<std::int64_t> : row;
}
std::optional<Value> k32(std::int64_t row)
{
  if (row % 97 == 0) return std::nullopt;
  return row == 999 ? high<std::int32_t> : row == 1000 ? low<std::int32_t> : row / 3;
}
std::optional<Value> cycle(std::int64_t row) { return row % 50; }
// row % 50 in each even 65536-row span of rows and 50 + row % 50 in each odd
// one, so a literal below 50 lies outside every odd span's range.
std::optional<Value> band(std::int64_t row) { return row % 50 + (row >> 16) % 2 * 50; }
std::optional<Value> i16(std::int64_t row)
{
  return row == 7 ? low<std::int16_t> : row == 8 ? high<std::int16_t> : row % 1000 - 500;
}
std::optional<Value> i8(std::int64_t row) { return row % 256 - 128; }
std::optional<Value> u8(std::int64_t row) { return row % 256; }
std::optional<Value> u16(std::int64_t row) { return row == 1999 ? high<std::uint16_t> : row; }
// Values at and above 2^31 share each row group with small ones.
std::optional<Value> u32(std::int64_t row)
{
  return row == 1555 ? high<std::uint32_t> : row % 10 == 9 ? two_31 + row : row;
}
// Values at and above 2^63 share each row group with small ones.
std::optional<Value> u64(std::int64_t row)
{
  if (row % 89 == 0) return std::nullopt;
  return row == 1777 ? high<std::uint64_t> : row % 10 == 5 ? two_63 + row : row;
}

using Key = std::function<std::optional<Value>(std::int64_t)>;

// One filter column of the statistics dataset and its type's range.
struct Column final {
  std::string_view name;
  Key key;
  Value low, high;
};

template <typename T>
Column column(std::string_view name, Key key)
{
  return {name, std::move(key), low<T>, high<T>};
}

std::unique_ptr<::cudf::column> strings(std::vector<std::string> const& values)
{
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  ::cuda::stream_ref const stream = ::cudf::get_default_stream();
  rmm::device_buffer offset_buffer{offsets.data(), offsets.size() * sizeof(std::int32_t), stream};
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(offsets.size()),
      std::move(offset_buffer), rmm::device_buffer{}, 0);
  auto column = ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                          std::move(offsets_column), std::move(char_buffer), 0,
                                          rmm::device_buffer{});
  stream.sync();
  return column;
}

template <typename T>
std::unique_ptr<::cudf::column> integers(Key const& key, std::int64_t first_row, std::int64_t rows)
{
  std::vector<T> values(static_cast<std::size_t>(rows));
  std::vector<std::uint32_t> mask((values.size() + 31) / 32, 0);
  ::cudf::size_type nulls = 0;
  for (std::int64_t i = 0; i < rows; ++i) {
    auto const value = key(first_row + i);
    values[static_cast<std::size_t>(i)] = static_cast<T>(value.value_or(Value{0}));
    if (value) mask[static_cast<std::size_t>(i) / 32] |= 1u << (i % 32);
    else ++nulls;
  }
  ::cuda::stream_ref const stream = ::cudf::get_default_stream();
  rmm::device_buffer data{values.data(), values.size() * sizeof(T), stream};
  rmm::device_buffer validity{mask.data(), mask.size() * sizeof(std::uint32_t), stream};
  auto column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_to_id<T>()}, static_cast<::cudf::size_type>(rows), std::move(data),
      nulls ? std::move(validity) : rmm::device_buffer{}, nulls);
  stream.sync();
  return column;
}

// One file of `rows` rows from dataset row `first_row`, one row group per
// `group_rows` rows, with or without column-chunk statistics.
void write_parquet(std::filesystem::path const& path, std::int64_t first_row, std::int64_t rows,
                   bool statistics, std::int64_t group_rows = kRowGroupRows)
{
  std::vector<std::string> payloads;
  for (std::int64_t i = 0; i < rows; ++i) payloads.push_back("p" + std::to_string(first_row + i));
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(integers<std::int64_t>(k64, first_row, rows));
  columns.push_back(integers<std::int32_t>(k32, first_row, rows));
  columns.push_back(integers<std::uint64_t>(u64, first_row, rows));
  columns.push_back(integers<std::int32_t>(cycle, first_row, rows));
  columns.push_back(integers<std::uint32_t>(u32, first_row, rows));
  columns.push_back(integers<std::int16_t>(i16, first_row, rows));
  columns.push_back(integers<std::int8_t>(i8, first_row, rows));
  columns.push_back(integers<std::uint8_t>(u8, first_row, rows));
  columns.push_back(integers<std::uint16_t>(u16, first_row, rows));
  columns.push_back(integers<std::int32_t>(band, first_row, rows));
  columns.push_back(strings(payloads));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  char const* names[] = {"k64",  "k32", "u64", "cycle", "u32",
                         "i16",  "i8",  "u8",  "u16",   "band", "payload"};
  for (std::size_t i = 0; i < metadata.column_metadata.size(); ++i)
    metadata.column_metadata[i].set_name(names[i]).set_nullability(i < 3);
  // One chunked write per row group: libcudf clamps small row_group_size_rows.
  auto options =
      ::cudf::io::chunked_parquet_writer_options::builder(::cudf::io::sink_info{path.string()})
          .metadata(std::move(metadata))
          .stats_level(statistics ? ::cudf::io::statistics_freq::STATISTICS_ROWGROUP
                                  : ::cudf::io::statistics_freq::STATISTICS_NONE)
          .build();
  ::cudf::io::chunked_parquet_writer writer{options};
  for (std::int64_t begin = 0; begin < rows; begin += group_rows) {
    auto const slice = ::cudf::slice(
        table.view(), {static_cast<::cudf::size_type>(begin),
                       static_cast<::cudf::size_type>(begin + group_rows)});
    writer.write(slice.front());
  }
  writer.close();
}

using Context = cugeo::geometry::cudf::test::NativeContext;

struct Filtered final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_parquet_filtered_read_info info{};
  cugeo_geometry_cudf_diagnostic diag{};
};

std::vector<cugeo_geometry_cudf_bytes> const kColumns{
    bytes("k64"), bytes("payload"), bytes("k32"), bytes("u64"), bytes("cycle"), bytes("u32"),
    bytes("i16"), bytes("i8"),      bytes("u8"),  bytes("u16"), bytes("band")};

// A filter literal: its value and whether it is sent as unsigned (its 64 bits
// read as uint64_t). By default a value above INT64_MAX is sent unsigned.
struct Literal final {
  Value value;
  bool as_unsigned;
  Literal(Value literal) : value{literal}, as_unsigned{literal > high<std::int64_t>} {}
  Literal(Value literal, bool is_unsigned) : value{literal}, as_unsigned{is_unsigned} {}
};

Filtered read(cugeo_geometry_cudf_parquet_source* source, std::string_view column, Literal literal,
              std::uint32_t kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL,
              std::string_view text = {}, std::vector<cugeo_geometry_cudf_bytes> const& columns = kColumns,
              std::function<void(cugeo_geometry_cudf_parquet_row_filter&)> const& adjust = {})
{
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.data();
  projection.input_id = bytes("keyed");
  projection.row_domain_name = bytes("keyed-rows");
  auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
  filter.kind = kind;
  filter.column = bytes(column);
  filter.literal = bytes(text);
  auto const bits = static_cast<std::uint64_t>(literal.value);
  filter.integer_literal = static_cast<std::int64_t>(bits);
  filter.integer_literal_unsigned = literal.as_unsigned ? 1 : 0;
  if (adjust) adjust(filter);
  Filtered result;
  result.info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
  result.diag = diagnostic();
  result.status = cugeo_geometry_cudf_parquet_source_read_filtered(source, &projection, &filter, &result.table,
                                                     &result.info, &result.diag);
  return result;
}

template <typename T>
std::vector<T> host_values(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  return download<T>(view.values, view.row_count, producer_stream(view));
}

// Whether each row of a borrowed column is valid.
std::vector<bool> row_validity(cugeo_geometry_cudf_table_cuda_column_view const& view)
{
  std::vector<std::uint8_t> validity;
  if (view.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID && view.validity.byte_length != 0)
    validity = download<std::uint8_t>(view.validity.data, view.validity.byte_length,
                                      producer_stream(view));
  std::vector<bool> valid(view.row_count);
  for (std::uint64_t row = 0; row < view.row_count; ++row) {
    switch (view.validity.encoding) {
      case CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID: valid[row] = true; break;
      case CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW: valid[row] = validity.at(row) != 0; break;
      case CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0: {
        auto const bit = view.validity.bit_offset + row;
        valid[row] = ((validity.at(bit / 8) >> (bit % 8)) & 1) != 0;
        break;
      }
      default: expect(false, "column validity encoding");
    }
  }
  return valid;
}

// An integer column's values, widened to Value; a NULL row is nullopt.
std::vector<std::optional<Value>> host_integers(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  auto const valid = row_validity(view);
  auto const widen = [&]<typename T>() {
    auto const values = download<T>(view.values, view.row_count, producer_stream(view));
    std::vector<std::optional<Value>> result;
    for (std::uint64_t row = 0; row < values.size(); ++row)
      result.push_back(valid[row] ? std::optional<Value>{values[row]} : std::nullopt);
    return result;
  };
  switch (view.source_type) {
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT8: return widen.template operator()<std::int8_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT16: return widen.template operator()<std::int16_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT32: return widen.template operator()<std::int32_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT64: return widen.template operator()<std::int64_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT8: return widen.template operator()<std::uint8_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT16: return widen.template operator()<std::uint16_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT32: return widen.template operator()<std::uint32_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT64: return widen.template operator()<std::uint64_t>();
    default: expect(false, "integer column source type"); return {};
  }
}

std::vector<std::string> host_strings(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  auto const offsets =
      download<std::int32_t>(view.offsets, view.row_count + 1, producer_stream(view));
  auto const bytes = download<char>(view.chars, view.chars_bytes, producer_stream(view));
  std::string const chars(bytes.begin(), bytes.end());
  std::vector<std::string> values;
  for (std::uint64_t i = 0; i < view.row_count; ++i)
    values.push_back(chars.substr(static_cast<std::size_t>(offsets[i] - offsets[0]),
                                  static_cast<std::size_t>(offsets[i + 1] - offsets[i])));
  return values;
}

// A text column's values; a NULL row is nullopt.
std::vector<std::optional<std::string>> host_text(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  auto const valid = row_validity(view);
  auto const values = host_strings(table, ordinal);
  std::vector<std::optional<std::string>> result;
  for (std::uint64_t row = 0; row < values.size(); ++row)
    result.push_back(valid[row] ? std::optional{values[row]} : std::nullopt);
  return result;
}

// The brute-force answer over `rows` dataset rows: the matching rows, the
// row groups whose non-NULL key range admits the literal (with statistics),
// the row groups holding a match and the files holding a match.
struct Expected final {
  std::vector<std::uint64_t> rows;
  std::uint64_t admitted_groups{};
  std::uint64_t matched_groups{};
  std::uint64_t matched_files{};
};

Expected brute_force(Key const& key, Value literal, std::int64_t rows,
                     std::int64_t rows_per_file, std::int64_t group_rows)
{
  Expected result;
  std::int64_t last_group = -1;
  std::int64_t last_file = -1;
  for (std::int64_t group = 0; group * group_rows < rows; ++group) {
    std::optional<Value> low, high;
    for (std::int64_t row = group * group_rows; row < (group + 1) * group_rows; ++row) {
      auto const value = key(row);
      if (!value) continue;
      low = low ? std::min(*low, *value) : *value;
      high = high ? std::max(*high, *value) : *value;
      if (*value != literal) continue;
      result.rows.push_back(static_cast<std::uint64_t>(row));
      if (group != last_group) ++result.matched_groups;
      if (row / rows_per_file != last_file) ++result.matched_files;
      last_group = group;
      last_file = row / rows_per_file;
    }
    if (low && *low <= literal && literal <= *high) ++result.admitted_groups;
  }
  return result;
}

// Reads `column = literal`, checks it against the brute-force answer and
// returns its counters. `statistics` says whether the dataset's row groups
// carry statistics. With `events`, receives the parquet_filtered_read profile
// events of the read of every column (crates/execution/README.md),
// captured through the file `log`.
cugeo_geometry_cudf_parquet_filtered_read_info check(cugeo_geometry_cudf_parquet_source* source, Column const& column,
                                       Literal literal, std::int64_t rows,
                                       std::int64_t rows_per_file, bool statistics,
                                       std::int64_t group_rows = kRowGroupRows,
                                       std::vector<std::string>* events = nullptr,
                                       std::filesystem::path const& log = {})
{
  auto const label = std::string{column.name} + " = " + text(literal.value) +
                     (literal.as_unsigned ? " (unsigned): " : ": ");
  auto const& key = column.key;
  auto const in_range = column.low <= literal.value && literal.value <= column.high;
  auto const expected = brute_force(key, literal.value, rows, rows_per_file, group_rows);
  auto const groups = static_cast<std::uint64_t>(rows / group_rows);
  Filtered filtered;
  auto const read_all = [&] { filtered = read(source, column.name, literal); };
  if (events) {
    expect(!log.empty(), label + "profile events need a log file");
    *events = cugeo::geometry::cudf::test::profile_events(log, "parquet_filtered_read", read_all);
  } else {
    read_all();
  }
  require(filtered.status, filtered.diag);
  expect(filtered.info.source_row_count == static_cast<std::uint64_t>(rows) &&
             filtered.info.selected_rows == expected.rows.size() &&
             filtered.info.row_groups_total == groups,
         label + "row evidence");
  expect(filtered.info.row_groups_read == expected.matched_groups,
         label + "only row groups holding a match are decoded");
  expect(filtered.info.files_read == std::max<std::uint64_t>(expected.matched_files, 1),
         label + "only files holding a match are decoded");
  auto const pruned = !in_range ? groups : statistics ? groups - expected.admitted_groups : 0;
  expect(filtered.info.row_groups_pruned == pruned,
         label + "row groups the statistics exclude are not read, " +
             std::to_string(filtered.info.row_groups_pruned) + " pruned, expected " +
             std::to_string(pruned));
  std::vector<std::uint64_t> ordinals(expected.rows.size() + 1);
  std::uint64_t count = 0;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_copy_source_rows_host(filtered.table, ordinals.data(), ordinals.size(),
                                            &count, &diag),
          diag);
  ordinals.resize(count);
  expect(ordinals == expected.rows, label + "matching rows in dataset order");
  auto const keys = host_values<std::int64_t>(filtered.table, 0);
  auto const payloads = host_strings(filtered.table, 1);
  expect(keys.size() == expected.rows.size() && payloads.size() == expected.rows.size(),
         label + "filtered table shape");
  for (std::size_t i = 0; i < expected.rows.size(); ++i) {
    auto const row = static_cast<std::int64_t>(expected.rows[i]);
    expect((!k64(row) || keys[i] == *k64(row)) && payloads[i] == "p" + std::to_string(row),
           label + "gathered values belong to their source row");
    expect(key(row) == literal.value, label + "every returned key equals the literal");
  }

  // The filter column projected alone: the same rows and evidence, and every
  // value is valid and equals the literal.
  std::vector<cugeo_geometry_cudf_bytes> const key_only{bytes(column.name)};
  auto alone = read(source, column.name, literal, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {},
                    key_only);
  require(alone.status, alone.diag);
  expect(alone.info.selected_rows == filtered.info.selected_rows &&
             alone.info.row_groups_read == filtered.info.row_groups_read &&
             alone.info.row_groups_pruned == filtered.info.row_groups_pruned &&
             alone.info.files_read == filtered.info.files_read,
         label + "a key-only projection reports the same evidence");
  std::vector<std::uint64_t> alone_ordinals(expected.rows.size() + 1);
  require(cugeo_geometry_cudf_table_copy_source_rows_host(alone.table, alone_ordinals.data(),
                                            alone_ordinals.size(), &count, &diag),
          diag);
  alone_ordinals.resize(count);
  expect(alone_ordinals == expected.rows, label + "key-only matching rows in dataset order");
  auto const alone_keys = host_integers(alone.table, 0);
  expect(alone_keys.size() == expected.rows.size() &&
             std::all_of(alone_keys.begin(), alone_keys.end(),
                         [&](std::optional<Value> const& value) {
                           return value && *value == literal.value;
                         }),
         label + "key-only values are valid and equal the literal");
  cugeo_geometry_cudf_table_release(alone.table);
  cugeo_geometry_cudf_table_release(filtered.table);
  return filtered.info;
}

// Thrift compact-protocol encoding of a hand-built Parquet footer and page
// headers (field types: 5 i32, 6 i64, 8 binary, 9 list, 12 struct).
struct Thrift final {
  std::string out;
  std::vector<int> last{0};

  void varint(std::uint64_t value)
  {
    for (; value >= 0x80; value >>= 7) out += static_cast<char>((value & 0x7f) | 0x80);
    out += static_cast<char>(value);
  }
  void zigzag(std::int64_t value)
  {
    varint((static_cast<std::uint64_t>(value) << 1) ^ static_cast<std::uint64_t>(value >> 63));
  }
  void field(int id, int type)
  {
    expect(id > last.back() && id - last.back() <= 15, "thrift field order");
    out += static_cast<char>((id - last.back()) << 4 | type);
    last.back() = id;
  }
  void i32(int id, std::int32_t value) { field(id, 5), zigzag(value); }
  void i64(int id, std::int64_t value) { field(id, 6), zigzag(value); }
  void binary(int id, std::string_view value) { field(id, 8), element(value); }
  void element(std::string_view value) { varint(value.size()), out += value; }
  void list(int id, int type, std::size_t size)
  {
    expect(size < 15, "thrift list size");
    field(id, 9), out += static_cast<char>(size << 4 | type);
  }
  void begin(int id) { field(id, 12), last.push_back(0); }
  void begin_element() { last.push_back(0); }
  void end() { out += '\0', last.pop_back(); }
};

std::string little_endian(std::uint32_t value)
{
  std::string bytes(sizeof value, '\0');
  for (std::size_t i = 0; i < sizeof value; ++i) bytes[i] = static_cast<char>(value >> (8 * i));
  return bytes;
}

// A valid Parquet file whose one REQUIRED UINT32 column `u` holds `groups`,
// one PLAIN data page per row group, with only the deprecated min/max a
// legacy writer computes under signed order and no min_value/max_value. With
// `type_order` the footer declares TYPE_ORDER for `u`; without it the footer
// has no column_orders, as legacy writers left it. A nonzero `claimed_rows`
// is the row count the footer records for the file and its first row group.
void write_legacy_unsigned(std::filesystem::path const& path,
                           std::vector<std::vector<std::uint32_t>> const& groups, bool type_order,
                           std::int64_t claimed_rows = 0)
{
  std::string file = "PAR1";
  std::vector<std::size_t> offsets, sizes;
  std::size_t rows = 0;
  for (auto const& group : groups) {
    std::string data;
    for (auto const value : group) data += little_endian(value);
    Thrift page;
    page.i32(1, 0);  // DATA_PAGE
    page.i32(2, static_cast<std::int32_t>(data.size()));
    page.i32(3, static_cast<std::int32_t>(data.size()));
    page.begin(5);
    page.i32(1, static_cast<std::int32_t>(group.size()));
    page.i32(2, 0);  // PLAIN
    page.i32(3, 3);  // RLE
    page.i32(4, 3);
    page.end();
    page.out += '\0';
    offsets.push_back(file.size());
    sizes.push_back(page.out.size() + data.size());
    file += page.out + data;
    rows += group.size();
  }
  Thrift footer;
  footer.i32(1, 1);
  footer.list(2, 12, 2);
  footer.begin_element();
  footer.binary(4, "schema");
  footer.i32(5, 1);
  footer.end();
  footer.begin_element();
  footer.i32(1, 1);  // INT32
  footer.i32(3, 0);  // REQUIRED
  footer.binary(4, "u");
  footer.i32(6, 13);  // UINT_32
  footer.end();
  footer.i64(3, claimed_rows != 0 ? claimed_rows : static_cast<std::int64_t>(rows));
  footer.list(4, 12, groups.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    auto const signed_order = [](std::uint32_t a, std::uint32_t b) {
      return static_cast<std::int32_t>(a) < static_cast<std::int32_t>(b);
    };
    auto const [min, max] = std::minmax_element(groups[g].begin(), groups[g].end(), signed_order);
    footer.begin_element();
    footer.list(1, 12, 1);
    footer.begin_element();
    footer.i64(2, static_cast<std::int64_t>(offsets[g]));
    footer.begin(3);
    footer.i32(1, 1);
    footer.list(2, 5, 1);
    footer.zigzag(0);
    footer.list(3, 8, 1);
    footer.element("u");
    footer.i32(4, 0);  // UNCOMPRESSED
    footer.i64(5, static_cast<std::int64_t>(groups[g].size()));
    footer.i64(6, static_cast<std::int64_t>(sizes[g]));
    footer.i64(7, static_cast<std::int64_t>(sizes[g]));
    footer.i64(9, static_cast<std::int64_t>(offsets[g]));
    footer.begin(12);
    footer.binary(1, little_endian(*max));
    footer.binary(2, little_endian(*min));
    footer.end();
    footer.end();
    footer.end();
    footer.i64(2, static_cast<std::int64_t>(sizes[g]));
    footer.i64(3, g == 0 && claimed_rows != 0 ? claimed_rows
                                              : static_cast<std::int64_t>(groups[g].size()));
    footer.end();
  }
  if (type_order) {
    footer.list(7, 12, 1);
    footer.begin_element();
    footer.begin(1);
    footer.end();
    footer.end();
  }
  footer.out += '\0';
  file += footer.out + little_endian(static_cast<std::uint32_t>(footer.out.size())) + "PAR1";
  std::ofstream{path, std::ios::binary}.write(file.data(),
                                             static_cast<std::streamsize>(file.size()));
}

// Reads `u = literal` from a legacy file: the matching rows, every row group
// kept because no statistic of `u` can be ordered.
void check_legacy(cugeo_geometry_cudf_parquet_source* source, std::string const& label, std::int64_t literal,
                  std::vector<std::uint64_t> const& rows, std::uint64_t groups_read)
{
  std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("u")};
  auto filtered = read(source, "u", Literal{literal}, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {},
                       columns);
  require(filtered.status, filtered.diag);
  auto const where = label + " u = " + std::to_string(literal) + ": ";
  expect(filtered.info.row_groups_total == 2 && filtered.info.row_groups_pruned == 0 &&
             filtered.info.row_groups_read == groups_read &&
             filtered.info.selected_rows == rows.size(),
         where + "every row group is kept, " + std::to_string(filtered.info.row_groups_pruned) +
             " pruned, " + std::to_string(filtered.info.selected_rows) + " selected");
  std::vector<std::uint64_t> ordinals(rows.size() + 1);
  std::uint64_t count = 0;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_copy_source_rows_host(filtered.table, ordinals.data(), ordinals.size(),
                                            &count, &diag),
          diag);
  ordinals.resize(count);
  expect(ordinals == rows, where + "matching rows");
  auto const values = host_values<std::uint32_t>(filtered.table, 0);
  expect(std::all_of(values.begin(), values.end(),
                     [&](std::uint32_t value) { return std::int64_t{value} == literal; }),
         where + "matching values");
  cugeo_geometry_cudf_table_release(filtered.table);
}

cugeo_geometry_cudf_parquet_source* open(Context& context, std::string const& path)
{
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  descriptor.path = bytes(path);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
  return source;
}

// A dataset of two files of four 65536-row row groups under `cycle = 17`,
// which every row group holds, and `band = 17`, which only the even row
// groups' statistics admit: one batch in an unlimited context, several decode
// batches in one whose available device bytes hold a few of those row groups,
// several selection batches too with fewer bytes, and the brute-force answer
// and the one-batch read's counters from each.
void batches(std::filesystem::path const& directory)
{
  constexpr std::int64_t group_rows = 1 << 16;
  constexpr std::int64_t file_rows = 4 * group_rows;
  auto const dataset = directory / "batches";
  std::filesystem::create_directories(dataset);
  write_parquet(dataset / "part.1.parquet", 0, file_rows, true, group_rows);
  write_parquet(dataset / "part.2.parquet", file_rows, file_rows, true, group_rows);
  // The selection batches, batches and refused batches of the full
  // projection's read, and its counters.
  struct Counts final {
    std::uint64_t selection{}, decode{}, refused{};
    cugeo_geometry_cudf_parquet_filtered_read_info info{};
  };
  auto const run = [&](Context& context, Column const& filter_column) {
    auto* source = open(context, dataset.string());
    std::vector<std::string> events;
    auto const info =
        check(source, filter_column, 17, 2 * file_rows, file_rows, true, group_rows, &events,
              directory / ("batches-" + std::string{filter_column.name} + ".log"));
    cugeo_geometry_cudf_parquet_source_release(source);
    expect(events.size() == 1, "a filtered read writes one parquet_filtered_read event");
    return Counts{cugeo::geometry::cudf::test::profile_field(events.front(), "selection_batches"),
                  cugeo::geometry::cudf::test::profile_field(events.front(), "batches"),
                  cugeo::geometry::cudf::test::profile_field(events.front(), "refused_batches"), info};
  };
  auto const cycle_column = column<std::int32_t>("cycle", cycle);
  auto const band_column = column<std::int32_t>("band", band);
  auto const same_counters = [](Counts const& left, Counts const& right) {
    return left.info.source_row_count == right.info.source_row_count &&
           left.info.selected_rows == right.info.selected_rows &&
           left.info.row_groups_total == right.info.row_groups_total &&
           left.info.row_groups_read == right.info.row_groups_read &&
           left.info.row_groups_pruned == right.info.row_groups_pruned &&
           left.info.files_read == right.info.files_read;
  };
  Counts whole_band;
  {
    Context context;
    auto const whole = run(context, cycle_column);
    expect(whole.selection == 1 && whole.decode == 1 && whole.refused == 0,
           "a read whose marked row groups fit decodes them in one batch");
    whole_band = run(context, band_column);
    expect(whole_band.selection == 1 && whole_band.decode == 1 &&
               whole_band.info.row_groups_pruned == 4,
           "the odd row groups' statistics exclude band = 17");
  }
  Context context{{.maximum_rows = 1 << 23,
                   .input_device_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
                   .device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES}};
  cugeo::geometry::cudf::test::DeviceBallast ballast{context.value, directory, std::uint64_t{32} << 20};
  auto const batched = run(context, cycle_column);
  std::cout << "live_parquet_integer_filter_test: " << batched.decode
            << " batches under a ballast\n";
  expect(batched.selection == 1 && batched.decode > 1 && batched.refused == 0,
         "row groups whose estimated decode exceeds the available bytes decode in several "
         "batches, each fitting");
  expect(same_counters(run(context, band_column), whole_band),
         "a pruning read under a ballast reports the one-batch read's counters");
  auto const tight_directory = directory / "tight";
  std::filesystem::create_directories(tight_directory);
  cugeo::geometry::cudf::test::DeviceBallast tight{context.value, tight_directory, std::uint64_t{8} << 20};
  auto const selected = run(context, cycle_column);
  std::cout << "live_parquet_integer_filter_test: " << selected.selection
            << " selection batches and " << selected.decode << " batches under a ballast\n";
  expect(selected.selection > 1 && selected.refused == 0,
         "a filter column whose estimated read exceeds the available bytes is read in several "
         "batches, each fitting");
  auto const pruned = run(context, band_column);
  std::cout << "live_parquet_integer_filter_test: band: " << pruned.selection
            << " selection batches and " << pruned.decode << " batches under a ballast\n";
  expect(pruned.selection > 1 && pruned.decode > 1,
         "a pruning read's selection and decode take several batches");
  expect(same_counters(pruned, whole_band),
         "a pruning read in several batches reports the one-batch read's counters");

  // The filter column alone: its batches' matching keys, in dataset order.
  auto* source = open(context, dataset.string());
  std::vector<cugeo_geometry_cudf_bytes> const key{bytes("cycle")};
  Filtered keys;
  auto const events = cugeo::geometry::cudf::test::profile_events(
      (dataset / "keys.log").string(), "parquet_filtered_read",
      [&] {
        keys = read(source, "cycle", Literal{17}, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {}, key);
      });
  require(keys.status, keys.diag);
  expect(events.size() == 1 &&
             cugeo::geometry::cudf::test::profile_field(events.front(), "selection_batches") > 1 &&
             cugeo::geometry::cudf::test::profile_field(events.front(), "batches") == 0,
         "the filter column alone is read in several batches and never decoded again");
  std::vector<std::uint64_t> expected;
  for (std::int64_t row = 0; row < 2 * file_rows; ++row)
    if (cycle(row) == 17) expected.push_back(static_cast<std::uint64_t>(row));
  std::vector<std::uint64_t> rows(expected.size() + 1);
  std::uint64_t count = 0;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_copy_source_rows_host(keys.table, rows.data(), rows.size(), &count, &diag),
          diag);
  rows.resize(count);
  auto const values = host_values<std::int32_t>(keys.table, 0);
  expect(rows == expected && values.size() == expected.size() &&
             std::all_of(values.begin(), values.end(),
                         [](std::int32_t value) { return value == 17; }),
         "the batches' keys are the matching rows in dataset order");
  cugeo_geometry_cudf_table_release(keys.table);
  cugeo_geometry_cudf_parquet_source_release(source);
}

// A source row's `key` and `payload` in the wide dataset: 33 row groups of
// 2^26 rows, together more rows than the libcudf size_type bound, whose first
// row holds key 1 and payload 2 and every other row zeros, then one row group
// of 100 rows holding key i and payload -1 - i in its row i.
constexpr std::int64_t kWideGroupRows = std::int64_t{1} << 26;
constexpr std::int64_t kWideGroups = 33;
constexpr std::int64_t kWideTailRows = 100;
constexpr std::int64_t kWideRows = kWideGroups * kWideGroupRows + kWideTailRows;
std::pair<std::int8_t, std::int8_t> wide_row(std::int64_t row)
{
  if (row >= kWideGroups * kWideGroupRows) {
    auto const index = static_cast<std::int8_t>(row - kWideGroups * kWideGroupRows);
    return {index, static_cast<std::int8_t>(-1 - index)};
  }
  return row % kWideGroupRows == 0 ? std::pair<std::int8_t, std::int8_t>{1, 2}
                                   : std::pair<std::int8_t, std::int8_t>{0, 0};
}

std::unique_ptr<::cudf::column> int8_column(std::vector<std::int8_t> const& values)
{
  ::cuda::stream_ref const stream = ::cudf::get_default_stream();
  rmm::device_buffer data{values.data(), values.size(), stream};
  auto column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT8}, static_cast<::cudf::size_type>(values.size()),
      std::move(data), rmm::device_buffer{}, 0);
  stream.sync();
  return column;
}

// The `rows` rows of the wide dataset from `first_row`, one row group.
std::unique_ptr<::cudf::table> wide_table(std::int64_t first_row, std::int64_t rows)
{
  std::vector<std::int8_t> keys(static_cast<std::size_t>(rows));
  std::vector<std::int8_t> payloads(static_cast<std::size_t>(rows));
  for (std::int64_t row = 0; row < rows; ++row) {
    auto const [key, payload] = wide_row(first_row + row);
    keys[static_cast<std::size_t>(row)] = key;
    payloads[static_cast<std::size_t>(row)] = payload;
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(int8_column(keys));
  columns.push_back(int8_column(payloads));
  return std::make_unique<::cudf::table>(std::move(columns));
}

// An integer filter over a dataset of more rows than the libcudf size_type
// bound selects its rows with their dataset ordinals, past that bound, in
// dataset order: `key = 7`, whose row group statistics exclude every large
// row group, under a device-memory limit, and `key = 1`, a row of every row
// group, whose selection and decode each span more rows than one libcudf
// table holds.
void wide(std::filesystem::path const& directory)
{
  auto const dataset = directory / "wide";
  std::filesystem::create_directories(dataset);
  {
    auto const group = wide_table(0, kWideGroupRows);
    auto const tail = wide_table(kWideGroups * kWideGroupRows, kWideTailRows);
    ::cudf::io::table_input_metadata metadata{group->view()};
    metadata.column_metadata[0].set_name("key").set_nullability(false);
    metadata.column_metadata[1].set_name("payload").set_nullability(false);
    auto options = ::cudf::io::chunked_parquet_writer_options::builder(
                       ::cudf::io::sink_info{(dataset / "part.1.parquet").string()})
                       .metadata(std::move(metadata))
                       .stats_level(::cudf::io::statistics_freq::STATISTICS_ROWGROUP)
                       .row_group_size_rows(static_cast<::cudf::size_type>(kWideGroupRows))
                       .row_group_size_bytes(std::size_t{1} << 30)
                       .build();
    ::cudf::io::chunked_parquet_writer writer{options};
    for (std::int64_t index = 0; index < kWideGroups; ++index) writer.write(group->view());
    writer.write(tail->view());
    writer.close();
  }
  std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("key"), bytes("payload")};
  auto const check_wide = [&](Context& context, std::int8_t literal) {
    auto const label = "wide key = " + std::to_string(literal) + ": ";
    auto* source = open(context, dataset.string());
    Filtered filtered;
    auto const events = cugeo::geometry::cudf::test::profile_events(
        directory / ("wide-" + std::to_string(literal) + ".log"), "parquet_filtered_read", [&] {
          filtered = read(source, "key", Literal{literal},
                          CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {}, columns);
        });
    require(filtered.status, filtered.diag);
    expect(events.size() == 1, label + "one parquet_filtered_read event");
    std::vector<std::uint64_t> expected;
    for (std::int64_t group = 0; group < kWideGroups; ++group)
      if (wide_row(group * kWideGroupRows).first == literal)
        expected.push_back(static_cast<std::uint64_t>(group * kWideGroupRows));
    for (std::int64_t row = kWideGroups * kWideGroupRows; row < kWideRows; ++row)
      if (wide_row(row).first == literal) expected.push_back(static_cast<std::uint64_t>(row));
    std::vector<std::uint64_t> rows(expected.size() + 1);
    std::uint64_t count = 0;
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(filtered.table, rows.data(), rows.size(),
                                                            &count, &diag),
            diag);
    rows.resize(count);
    expect(rows == expected, label + "the matching rows' dataset ordinals, in order");
    expect(filtered.info.source_row_count == static_cast<std::uint64_t>(kWideRows) &&
               filtered.info.selected_rows == expected.size(),
           label + "source and selected row counts");
    auto const keys = host_values<std::int8_t>(filtered.table, 0);
    auto const payloads = host_values<std::int8_t>(filtered.table, 1);
    expect(keys.size() == expected.size() && payloads.size() == expected.size(),
           label + "one projected row per match");
    for (std::size_t index = 0; index < expected.size(); ++index) {
      auto const [key, payload] = wide_row(static_cast<std::int64_t>(expected[index]));
      expect(keys[index] == key && payloads[index] == payload,
             label + "the projected values of row " + std::to_string(expected[index]));
    }
    cugeo_geometry_cudf_table_release(filtered.table);
    cugeo_geometry_cudf_parquet_source_release(source);
    return events.front();
  };
  {
    Context context{{.input_device_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
                     .device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES}};
    check_wide(context, 7);
  }
  {
    Context context{{.input_device_bytes = std::uint64_t{1} << 40}};
    // The decode spans more rows than one batch holds, so it takes several
    // batches, and each gathers only its own selected rows: the host gather
    // map is per batch, never the whole selection (parquet_filtered_read's
    // gather_rows, crates/execution/README.md).
    auto const event = check_wide(context, 1);
    auto const field = [&](char const* name) {
      return cugeo::geometry::cudf::test::profile_field(event, name);
    };
    expect(field("batches") > 1 && field("gather_rows") != 0 &&
               field("gather_rows") < field("selected_rows"),
           "wide key = 1: each decode batch gathers only its own selected rows");
  }
}

// A selection of more rows than the context's maximum_rows is refused as a
// resource limit (cugeo_geometry_cudf_parquet_source_read_filtered).
void selection_limit(std::filesystem::path const& dataset)
{
  Context context{{.maximum_rows = 30}};
  auto* source = open(context, dataset.string());
  auto filtered = read(source, "cycle", Literal{7});
  expect(filtered.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && filtered.table == nullptr,
         "cycle = 7 selects 40 rows, more than maximum_rows 30");
  cugeo_geometry_cudf_parquet_source_release(source);
}

// One row group whose footer records 2^31 rows, more than any libcudf table
// holds, cannot be read in batches: a filter over it is refused as a resource
// limit (cugeo_geometry_cudf_parquet_source_read_filtered) before its pages are read.
void oversized_row_group(std::filesystem::path const& directory)
{
  auto const dataset = directory / "oversized";
  std::filesystem::create_directories(dataset);
  write_legacy_unsigned(dataset / "part.1.parquet", {{5, 6, 7}}, true, std::int64_t{1} << 31);
  Context context;
  auto* source = open(context, dataset.string());
  std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("u")};
  auto filtered = read(source, "u", Literal{5}, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {},
                       columns);
  expect(filtered.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && filtered.table == nullptr,
         "a row group of 2^31 rows is LIMIT_EXCEEDED, got status " +
             std::to_string(filtered.status));
  cugeo_geometry_cudf_parquet_source_release(source);
}

// Captured TSV rows use \N for NULL and sort as text; id is the dataset ordinal.
void reference_rows(std::filesystem::path const& fixture, std::filesystem::path const& directory)
{
  auto const lines = [](std::filesystem::path const& path) {
    std::ifstream in{path};
    expect(in.good(), "read " + path.string());
    std::vector<std::string> result;
    for (std::string line; std::getline(in, line);) result.push_back(line);
    return result;
  };
  auto const fields = [](std::string const& line) {
    std::vector<std::string> result;
    std::size_t begin = 0;
    for (auto end = line.find('\t'); end != std::string::npos; end = line.find('\t', begin)) {
      result.push_back(line.substr(begin, end - begin));
      begin = end + 1;
    }
    result.push_back(line.substr(begin));
    return result;
  };
  auto const keyed = (fixture / "keyed.parquet").string();
  auto const cases = lines(fixture / "integer-cases.tsv");
  expect(!cases.empty(), "the fixture lists no integer case");
  Context unlimited;
  Context context{{.maximum_rows = 1 << 23,
                   .input_device_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
                   .device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES}};
  auto const ballast_directory = directory / "reference";
  std::filesystem::create_directories(ballast_directory);
  cugeo::geometry::cudf::test::DeviceBallast ballast{context.value, ballast_directory,
                                            std::uint64_t{16} << 20};
  for (auto const& line : cases) {
    auto const spec = fields(line);
    expect(spec.size() == 3, "integer case line: " + line);
    auto const& name = spec[0];
    auto const& filter_column = spec[1];
    Literal const literal{std::stoll(spec[2])};
    auto expected = lines(fixture / (name + ".tsv"));
    expect(!expected.empty(), name + ": PostGIS returned no row");
    auto const id_of = [&](std::string const& row) { return std::stoull(fields(row).at(0)); };
    std::sort(expected.begin(), expected.end(),
              [&](auto const& left, auto const& right) { return id_of(left) < id_of(right); });
    std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("id"), bytes(filter_column), bytes("payload")};

    auto* whole_source = open(unlimited, keyed);
    auto const whole = read(whole_source, filter_column, literal,
                            CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {}, columns);
    require(whole.status, whole.diag);
    cugeo_geometry_cudf_table_release(whole.table);
    cugeo_geometry_cudf_parquet_source_release(whole_source);

    auto* source = open(context, keyed);
    Filtered filtered;
    auto const events = cugeo::geometry::cudf::test::profile_events(
        directory / (name + ".log"), "parquet_filtered_read", [&] {
          filtered = read(source, filter_column, literal, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL,
                          {}, columns);
        });
    require(filtered.status, filtered.diag);
    expect(events.size() == 1, name + ": a filtered read writes one parquet_filtered_read event");
    auto const batches = cugeo::geometry::cudf::test::profile_field(events.front(), "batches");
    std::cout << "live_parquet_integer_filter_test: " << name << ": " << batches
              << " batches under a ballast\n";
    expect(batches > 1, name + ": the marked row groups decode in several batches");
    expect(filtered.info.source_row_count == whole.info.source_row_count &&
               filtered.info.selected_rows == whole.info.selected_rows &&
               filtered.info.row_groups_total == whole.info.row_groups_total &&
               filtered.info.row_groups_read == whole.info.row_groups_read &&
               filtered.info.row_groups_pruned == whole.info.row_groups_pruned &&
               filtered.info.files_read == whole.info.files_read,
           name + ": the batched read reports the one-batch read's counters");
    expect(filtered.info.row_groups_pruned == 0,
           name + ": the literal lies inside every row group's statistics");

    std::vector<std::uint64_t> ordinals(expected.size() + 1);
    std::uint64_t count = 0;
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(filtered.table, ordinals.data(), ordinals.size(),
                                              &count, &diag),
            diag);
    ordinals.resize(count);
    auto const ids = host_integers(filtered.table, 0);
    auto const keys = host_integers(filtered.table, 1);
    auto const payloads = host_text(filtered.table, 2);
    std::vector<std::string> rows;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      expect(ids[i].has_value() && keys.size() == ids.size() && payloads.size() == ids.size(),
             name + ": filtered table shape");
      rows.push_back(text(*ids[i]) + '\t' + (keys[i] ? text(*keys[i]) : "\\N") + '\t' +
                     payloads[i].value_or("\\N"));
    }
    expect(rows == expected, name + ": PostGIS's rows in source order");
    std::vector<std::uint64_t> expected_ordinals;
    for (auto const& row : expected) expected_ordinals.push_back(id_of(row));
    expect(ordinals == expected_ordinals, name + ": each row keeps its dataset ordinal");
    cugeo_geometry_cudf_table_release(filtered.table);
    cugeo_geometry_cudf_parquet_source_release(source);
  }
}

}

int main(int argc, char** argv)
{
  expect(argc == 2, "usage: live_parquet_integer_filter_test BOUNDED_FILTERED_READ_FIXTURE");
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  auto const directory = std::filesystem::temp_directory_path() /
                         ("cugeo_geometry_cudf-integer-filter-" + std::to_string(::getpid()));
  auto const with_stats = directory / "stats";
  auto const without_stats = directory / "no-stats";
  std::filesystem::create_directories(with_stats);
  std::filesystem::create_directories(without_stats);
  constexpr std::int64_t file_rows = 1000;
  constexpr std::int64_t rows = 2 * file_rows;
  write_parquet(with_stats / "part.1.parquet", 0, file_rows, true);
  write_parquet(with_stats / "part.2.parquet", file_rows, file_rows, true);
  write_parquet(without_stats / "part.1.parquet", 0, 500, false);
  // 3000000000 orders below 5 and 7 as signed, so the legacy bounds of the
  // first row group exclude 5 and 7 under unsigned order.
  std::vector<std::vector<std::uint32_t>> const legacy_groups{{5, 3000000000u, 7},
                                                               {100, 200, 300}};
  auto const legacy = directory / "legacy";
  auto const legacy_typed = directory / "legacy-typed";
  std::filesystem::create_directories(legacy);
  std::filesystem::create_directories(legacy_typed);
  write_legacy_unsigned(legacy / "part.1.parquet", legacy_groups, false);
  write_legacy_unsigned(legacy_typed / "part.1.parquet", legacy_groups, true);

  {
    Context context;
    auto* source = open(context, with_stats.string());
    auto const keyed = [&](Column const& filter_column, std::vector<Literal> const& literals) {
      for (auto const& literal : literals)
        check(source, filter_column, literal, rows, file_rows, true);
    };
    // Int64: one match; a NULL key in an admitted row group; absent from
    // every row group; the type bounds; zero, held only by a NULL slot; a
    // literal sent unsigned, compared by value; one above INT64_MAX.
    keyed(column<std::int64_t>("k64", k64),
          {250, 291, -5, rows + 7, high<std::int64_t>, low<std::int64_t>, 0, {250, true},
           two_63});
    // Int32 with duplicates: across the file boundary, beside a NULL, the
    // bounds, and zero beside the NULL slot of row 0.
    keyed(column<std::int32_t>("k32", k32), {333, 32, high<std::int32_t>, low<std::int32_t>, 0});
    // Every row group's range admits the literal: every one is read.
    keyed(column<std::int32_t>("cycle", cycle), {7});
    keyed(column<std::int16_t>("i16", i16), {-500, low<std::int16_t>, high<std::int16_t>, 40000});
    keyed(column<std::int8_t>("i8", i8), {-128, 127, 0, 128, -129});
    keyed(column<std::uint8_t>("u8", u8), {0, 255, 256, -1});
    keyed(column<std::uint16_t>("u16", u16), {1500, high<std::uint16_t>, 65536});
    // Unsigned values at and above 2^31 and 2^63 beside small ones.
    keyed(column<std::uint32_t>("u32", u32),
          {1500, two_31 + 1509, high<std::uint32_t>, Value{1} << 32, -1});
    keyed(column<std::uint64_t>("u64", u64),
          {two_63 + 5, high<std::uint64_t>, 100, {100, true}, 0, -1});

    // Malformed filters.
    auto text_column = read(source, "payload", 7);
    auto const refused = [&](std::function<void(cugeo_geometry_cudf_parquet_row_filter&)> const& adjust,
                             std::uint32_t kind, std::string_view column, std::string_view text) {
      auto filtered = read(source, column, 7, kind, text, kColumns, adjust);
      return filtered.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && filtered.table == nullptr;
    };
    expect(refused([](auto& filter) { filter.integer_literal_unsigned = 2; },
                   CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, "k64", {}),
           "the unsigned flag is 0 or 1");
    expect(refused([](auto& filter) { filter.reserved0 = 1; },
                   CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, "k64", {}),
           "reserved0 is zero");
    expect(refused(
               [](auto& filter) {
                 filter.integer_literal = 0;
                 filter.integer_literal_unsigned = 1;
               },
               CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL, "payload", "p7"),
           "a text filter carries no unsigned flag");
    expect(text_column.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && text_column.table == nullptr,
           "an integer filter over a text column is a type mismatch");
    auto with_text = read(source, "k64", 7, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, "7");
    expect(with_text.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && with_text.table == nullptr,
           "an integer filter carries no text literal");
    auto text_with_integer = read(source, "payload", 7, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL, "p7");
    expect(text_with_integer.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && text_with_integer.table == nullptr,
           "a text filter carries no integer literal");
    std::vector<cugeo_geometry_cudf_bytes> const unfiltered{bytes("payload")};
    auto unprojected =
        read(source, "k64", 7, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL, {}, unfiltered);
    expect(unprojected.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && unprojected.table == nullptr,
           "an integer filter column must be projected");
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  {
    // Without statistics every row group is read.
    Context context;
    auto* source = open(context, without_stats.string());
    check(source, column<std::int64_t>("k64", k64), 250, 500, 500, false);
    check(source, column<std::int64_t>("k64", k64), -5, 500, 500, false);
    check(source, column<std::uint64_t>("u64", u64), two_63 + 5, 500, 500, false);
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  for (auto const& [path, label] :
       {std::pair{legacy, "legacy"}, std::pair{legacy_typed, "typed"}}) {
    // An unsigned column whose only statistics are legacy signed min/max:
    // they order no value, so every row group is kept.
    Context context;
    auto* source = open(context, path.string());
    check_legacy(source, label, 5, {0}, 1);
    check_legacy(source, label, 3000000000, {1}, 1);
    check_legacy(source, label, 200, {4}, 1);
    check_legacy(source, label, 4, {}, 0);
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  batches(directory);
  selection_limit(with_stats);
  oversized_row_group(directory);
  wide(directory);
  reference_rows(argv[1], directory);
  std::filesystem::remove_all(directory);
  std::cout << "live_parquet_integer_filter_test: ok\n";
  return 0;
}
