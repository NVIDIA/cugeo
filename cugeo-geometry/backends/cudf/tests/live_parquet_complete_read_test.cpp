// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Complete Parquet reads, whole and in row-group batches.
//
// Writes a four-file dataset (one file empty, row groups of unequal sizes)
// whose rows hold a required Int64 key, nullable Float64, DECIMAL64, Boolean,
// Int8 and Int16 columns, a required UTF-8 label and a nullable binary
// payload with empty values that dominates the table's bytes, then reads it
// with cugeo_geometry_cudf_parquet_source_read. Every row must equal the model the writer
// used, in dataset order, with its NULLs, and each text column's offsets must
// be Int64 exactly when its bytes pass libcudf's large-strings threshold
// (LIBCUDF_LARGE_STRINGS_THRESHOLD below 2^31 - 1, else 2^31 - 1), as a
// single libcudf read of the dataset decides.
//
// The read sizes its batches by the context's allocator
// (src/parquet_source_complete_read.cpp, README "Local Parquet sources"). On
// the context's own device memory it reads as few batches as the available
// device bytes admit; a ballast held through a context at the minimum device
// memory limit sets those bytes (support/device_ballast.hpp). Through
// an application allocator over cudaMallocAsync each batch holds row groups up
// to an eighth of the read's decoded columns, whatever the free bytes, and the
// allocator can refuse blocks past a ceiling the available bytes do not show.
// The read's parquet_complete_read profile event (CUGEO_GEOMETRY_CUDF_QUERY_PROFILE=1)
// guards that it ran in one batch where the device holds the whole read, and
// in more than one under a headroom below the whole read and through the
// application allocator; and, where a patched statistic differs from the
// decoded bytes, that it resized the payload's characters.
//
// Under a headroom of 5/4 of the table, the dataset written with column size
// statistics, whose unencoded byte-array sizes let the text columns be
// assembled in place, reads with a device peak above the bytes in use before
// it below 1.4 times the table it published: the output plus one batch's
// pages and columns. A single read of every row group, or holding the
// payload's batch columns until the last batch, passes that bound. Written
// without size statistics, under a headroom of 7/4 of the table, the text
// columns' batch columns are held until the last batch and the peak stays
// below 1.8 times the table, which a single read of every row group passes.
// Through the application allocator refusing any block that would take its
// live bytes a quarter of the table past the table and the bytes live before
// the read, a later batch beside the output is refused and runs again smaller
// (refused_batches nonzero), and the read returns every row. Projecting only
// the fixed-width columns, whose output columns are allocated whole when the
// first batch is placed, with the allocator refusing blocks past 19/16 of
// their table, a later batch beside the output is refused and the read
// returns every row from smaller batches. Under a headroom of 3/2 of that table
// the read runs in batches; with the allocator refusing only its first block
// past a sixteenth of it, the first batch is refused and the read returns
// every row. With the allocator refusing blocks past half the table, a single
// row group is refused after earlier batches were placed: the read fails with
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, publishes no table and returns every byte it
// charged, and the context then reads every row. Under a headroom of 7/4 of the
// table, with one row group's payload size statistic patched one byte above
// or below the decoded bytes, the read still returns every row; with the
// threshold between the statistics' total and the decoded bytes, the
// payload's offsets are widened or narrowed to the type the decoded bytes
// take. Through the application allocator under a 1 GiB limit, with the
// statistic patched 1 GiB above, more than the context can allocate, the read
// still returns every row within that limit. Each of these tables holds the
// bytes the read of the unpatched dataset under the same threshold holds.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/device_ballast.hpp"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"
#include "support/parquet_footer_patch.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>
#include <fcntl.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t kMiB = 1024 * 1024;

void expect(bool condition, std::string const& message)
{
  if (!condition) {
    std::cerr << "live_parquet_complete_read_test: " << message << '\n';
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

// An application device allocator over cudaMallocAsync that reports no
// reserve. It refuses a block that would take its live bytes past `ceiling`,
// when that is nonzero, and clears `ceiling` at that refusal when `once`.
struct Device final {
  std::atomic<std::uint64_t> live{0};
  std::atomic<std::uint64_t> ceiling{0};
  std::atomic<bool> once{false};

  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t,
                               std::uintptr_t stream, void** out)
  {
    auto& self = *static_cast<Device*>(state);
    auto const ceiling = self.ceiling.load();
    if (ceiling != 0 && self.live.load() + bytes > ceiling) {
      if (self.once) self.ceiling = 0;
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    if (cudaMallocAsync(out, bytes == 0 ? 1 : bytes, reinterpret_cast<cudaStream_t>(stream)) !=
        cudaSuccess)
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    self.live += bytes;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t stream)
  {
    static_cast<Device*>(state)->live -= bytes;
    expect(cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess,
           "device block free");
  }
  static void release(void*) {}

  cugeo_geometry_cudf_allocator callbacks()
  {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    value.release = release;
    return value;
  }
};

// The model: dataset row r.
std::int64_t key(std::int64_t r) { return 7 * r + 3; }
std::optional<double> value(std::int64_t r)
{
  if (r % 7 == 0) return std::nullopt;
  return static_cast<double>(r) * 0.5;
}
std::optional<std::int64_t> amount(std::int64_t r)
{
  if (r % 5 == 0) return std::nullopt;
  return 3 * r - 1000;
}
std::optional<std::uint8_t> flag(std::int64_t r)
{
  if (r % 3 == 0) return std::nullopt;
  return static_cast<std::uint8_t>((r / 3) % 2);
}
std::optional<std::int8_t> tiny(std::int64_t r)
{
  if (r % 17 == 0) return std::nullopt;
  return static_cast<std::int8_t>(r % 251 - 125);
}
std::optional<std::int16_t> small(std::int64_t r)
{
  if (r % 19 == 0) return std::nullopt;
  return static_cast<std::int16_t>((r * 37) % 65'000 - 32'500);
}
std::optional<std::string> label(std::int64_t r) { return "k" + std::to_string(r); }
std::optional<std::string> payload(std::int64_t r)
{
  if (r % 11 == 0) return std::nullopt;
  if (r % 13 == 0) return std::string{};
  return "r" + std::to_string(r) + std::string(static_cast<std::size_t>(r % 97), 'x');
}

using TextModel = std::optional<std::string> (*)(std::int64_t);

// Decoded bytes of a text column over dataset rows [first, first + rows).
std::uint64_t text_bytes(TextModel model, std::int64_t first, std::int64_t rows)
{
  std::uint64_t bytes{};
  for (std::int64_t r = first; r < first + rows; ++r) {
    if (auto const value = model(r)) bytes += value->size();
  }
  return bytes;
}

template <typename T>
std::unique_ptr<::cudf::column> fixed_column(::cudf::data_type type,
                                           std::vector<T> const& values,
                                           std::vector<bool> const& valid)
{
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer data{values.data(), values.size() * sizeof(T), stream};
  auto const rows = static_cast<::cudf::size_type>(values.size());
  if (valid.empty())
    return std::make_unique<::cudf::column>(type, rows, std::move(data),
                                          rmm::device_buffer{}, 0);
  std::vector<std::uint32_t> words((values.size() + 31) / 32, 0);
  ::cudf::size_type nulls{};
  for (std::size_t i = 0; i < valid.size(); ++i) {
    if (valid[i]) {
      words[i / 32] |= std::uint32_t{1} << (i % 32);
    } else {
      ++nulls;
    }
  }
  rmm::device_buffer mask{words.data(), words.size() * sizeof(std::uint32_t), stream};
  return std::make_unique<::cudf::column>(type, rows, std::move(data), std::move(mask),
                                        nulls);
}

template <typename T, typename Model>
std::unique_ptr<::cudf::column> nullable_column(::cudf::type_id type, Model model,
                                              std::int64_t first, std::int64_t rows)
{
  std::vector<T> values;
  std::vector<bool> valid;
  for (std::int64_t r = first; r < first + rows; ++r) {
    values.push_back(model(r).value_or(T{}));
    valid.push_back(model(r).has_value());
  }
  return fixed_column(::cudf::data_type{type}, values, valid);
}

std::unique_ptr<::cudf::column> text_column(TextModel model, std::int64_t first,
                                          std::int64_t rows)
{
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  std::vector<bool> valid;
  for (std::int64_t i = 0; i < rows; ++i) {
    auto const text = model(first + i);
    valid.push_back(text.has_value());
    if (text) chars += *text;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto stream = ::cudf::get_default_stream();
  auto offsets_column = fixed_column(::cudf::data_type{::cudf::type_id::INT32}, offsets, {});
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  std::vector<std::uint32_t> words((valid.size() + 31) / 32, 0);
  ::cudf::size_type nulls{};
  for (std::size_t i = 0; i < valid.size(); ++i) {
    if (valid[i]) {
      words[i / 32] |= std::uint32_t{1} << (i % 32);
    } else {
      ++nulls;
    }
  }
  rmm::device_buffer mask{words.data(), words.size() * sizeof(std::uint32_t), stream};
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(rows),
                                   std::move(offsets_column), std::move(char_buffer),
                                   nulls, std::move(mask));
}

// Dataset rows [first, first + rows) in row groups of group_rows rows.
void write_parquet(std::filesystem::path const& path, std::int64_t first,
                   std::int64_t rows, std::int64_t group_rows,
                   ::cudf::io::statistics_freq statistics)
{
  std::vector<std::int64_t> keys, amounts;
  std::vector<bool> amount_valid;
  for (std::int64_t r = first; r < first + rows; ++r) {
    keys.push_back(key(r));
    amounts.push_back(amount(r).value_or(0));
    amount_valid.push_back(amount(r).has_value());
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(fixed_column(::cudf::data_type{::cudf::type_id::INT64}, keys, {}));
  columns.push_back(nullable_column<double>(::cudf::type_id::FLOAT64, value, first, rows));
  columns.push_back(fixed_column(
      ::cudf::data_type{::cudf::type_id::DECIMAL64, numeric::scale_type{-2}}, amounts,
      amount_valid));
  columns.push_back(nullable_column<std::uint8_t>(::cudf::type_id::BOOL8, flag, first, rows));
  columns.push_back(nullable_column<std::int8_t>(::cudf::type_id::INT8, tiny, first, rows));
  columns.push_back(nullable_column<std::int16_t>(::cudf::type_id::INT16, small, first, rows));
  columns.push_back(text_column(label, first, rows));
  columns.push_back(text_column(payload, first, rows));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("value").set_nullability(true);
  metadata.column_metadata[2].set_name("amount").set_nullability(true)
      .set_decimal_precision(15);
  metadata.column_metadata[3].set_name("flag").set_nullability(true);
  metadata.column_metadata[4].set_name("tiny").set_nullability(true);
  metadata.column_metadata[5].set_name("small").set_nullability(true);
  metadata.column_metadata[6].set_name("label").set_nullability(false);
  metadata.column_metadata[7].set_name("payload").set_nullability(true)
      .set_output_as_binary(true);
  auto options = ::cudf::io::chunked_parquet_writer_options::builder(
                     ::cudf::io::sink_info{path.string()})
                     .metadata(std::move(metadata))
                     .stats_level(statistics)
                     .build();
  ::cudf::io::chunked_parquet_writer writer{options};
  if (rows == 0) writer.write(table.view());
  for (std::int64_t begin = 0; begin < rows; begin += group_rows) {
    auto const slice = ::cudf::slice(
        table.view(), {static_cast<::cudf::size_type>(begin),
                       static_cast<::cudf::size_type>(std::min(begin + group_rows, rows))});
    writer.write(slice.front());
  }
  writer.close();
}

struct Shard final {
  std::int64_t rows;
  std::int64_t group_rows;
};

// 1.2M rows in 39 row groups; the second file is empty.
std::vector<Shard> const kShards{{400'000, 40'000}, {0, 1}, {500'000, 30'000},
                                 {300'000, 25'000}};

std::int64_t dataset_rows()
{
  std::int64_t rows{};
  for (auto const& shard : kShards) rows += shard.rows;
  return rows;
}

std::int64_t first_row(std::size_t file)
{
  std::int64_t first{};
  for (std::size_t shard = 0; shard < file; ++shard) first += kShards[shard].rows;
  return first;
}

std::filesystem::path write_dataset(std::filesystem::path const& directory,
                                    ::cudf::io::statistics_freq statistics)
{
  std::filesystem::create_directories(directory);
  std::int64_t first{};
  for (std::size_t file = 0; file < kShards.size(); ++file) {
    write_parquet(directory / ("part-" + std::to_string(file) + ".parquet"), first,
                  kShards[file].rows, kShards[file].group_rows, statistics);
    first += kShards[file].rows;
  }
  return directory;
}

using Context = cugeo::geometry::cudf::test::NativeContext;

struct Source final {
  Source(cugeo_geometry_cudf_context* context, std::string const& path)
  {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    descriptor.path = bytes(path);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &value, &diag), diag,
            "source open");
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_parquet_source_release(value); }
  cugeo_geometry_cudf_parquet_source* value{};
};

struct Table final {
  Table() = default;
  Table(Table const&) = delete;
  Table& operator=(Table const&) = delete;
  ~Table()
  {
    if (value) cugeo_geometry_cudf_table_release(value);
  }
  cugeo_geometry_cudf_table* value{};
};

cugeo_geometry_cudf_device_memory_info device_memory(cugeo_geometry_cudf_context* context)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag), diag,
          "device memory");
  return info;
}

// Borrowed allocations are ordered on their published nonblocking stream.
template <typename T>
std::vector<T> copy_borrowed(void const* device, std::size_t count,
                             cugeo_geometry_cudf_table_cuda_column_view const& view)
{
  std::vector<T> host(count);
  if (count == 0) return host;
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  expect(cudaMemcpyAsync(host.data(), device, count * sizeof(T),
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess,
         "copy borrowed column");
  expect(cudaStreamSynchronize(stream) == cudaSuccess, "retire borrowed copy");
  return host;
}

struct Column final {
  cugeo_geometry_cudf_table_cuda_column_view view{};
  std::vector<std::uint8_t> mask;

  bool valid(std::int64_t row) const
  {
    if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) return true;
    auto const bit = static_cast<std::uint64_t>(row) + view.validity.bit_offset;
    return (mask[bit / 8] >> (bit % 8)) & 1;
  }
};

Column borrow(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  Column column;
  column.view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  column.view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &column.view, &diag), diag,
          "borrow column " + std::to_string(ordinal));
  if (column.view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    column.mask = copy_borrowed<std::uint8_t>(
        column.view.validity.data, column.view.validity.byte_length, column.view);
  } else {
    expect(column.view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
           "column validity is a bitmask or all valid");
  }
  return column;
}

std::uint64_t large_strings_threshold()
{
  auto constexpr limit = std::uint64_t{std::numeric_limits<std::int32_t>::max()};
  auto const* text = std::getenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
  auto const value = text == nullptr ? 0 : std::strtoull(text, nullptr, 10);
  return value > 0 && value < limit ? value : limit;
}

template <typename T, typename Model>
void expect_fixed(Column const& column, Model model, std::string const& where)
{
  auto const rows = dataset_rows();
  auto const values = copy_borrowed<T>(column.view.values,
                                       static_cast<std::size_t>(rows), column.view);
  for (std::int64_t r = 0; r < rows; ++r) {
    auto const expected = model(r);
    expect(column.valid(r) == expected.has_value() &&
               (!expected || values[static_cast<std::size_t>(r)] == *expected),
           where + " row " + std::to_string(r));
  }
}

void expect_text(Column const& column, TextModel model, std::string const& where)
{
  auto const rows = dataset_rows();
  auto const& text = column.view;
  auto const width =
      text_bytes(model, 0, rows) > large_strings_threshold() ? 8u : 4u;
  expect(text.offset_width == width,
         where + " offsets are Int64 exactly above the large-strings threshold");
  std::vector<std::int64_t> offsets(static_cast<std::size_t>(rows) + 1);
  if (width == 8) {
    offsets = copy_borrowed<std::int64_t>(text.offsets, offsets.size(), text);
  } else {
    auto const narrow = copy_borrowed<std::int32_t>(text.offsets, offsets.size(), text);
    std::copy(narrow.begin(), narrow.end(), offsets.begin());
  }
  expect(text.chars_bytes == text_bytes(model, 0, rows) &&
             offsets.back() == static_cast<std::int64_t>(text.chars_bytes),
         where + " characters are the decoded bytes");
  auto const chars = copy_borrowed<char>(text.chars, text.chars_bytes, text);
  for (std::int64_t r = 0; r < rows; ++r) {
    auto const at = static_cast<std::size_t>(r);
    auto const expected = model(r);
    auto const row = where + " row " + std::to_string(r);
    expect(column.valid(r) == expected.has_value(), row + " validity");
    if (expected) {
      expect(offsets[at] >= 0 && offsets[at + 1] >= offsets[at] &&
                 static_cast<std::size_t>(offsets[at + 1]) <= chars.size() &&
                 std::string_view(chars.data() + offsets[at],
                                  static_cast<std::size_t>(offsets[at + 1] -
                                                           offsets[at])) == *expected,
             row);
    }
  }
}

constexpr std::size_t kColumns = 8;
constexpr std::size_t kFixedWidthColumns = 6;

// Every row of the table's first `count` columns, kColumns or
// kFixedWidthColumns, against the model, in dataset order.
void expect_model(cugeo_geometry_cudf_table* table, std::string const& label_text,
                  std::size_t count = kColumns)
{
  std::vector<Column> columns;
  for (std::uint64_t ordinal = 0; ordinal < count; ++ordinal)
    columns.push_back(borrow(table, ordinal));
  for (auto const& column : columns)
    expect(column.view.row_count == static_cast<std::uint64_t>(dataset_rows()),
           label_text + ": every column holds every dataset row");
  for (std::size_t const ordinal : {0, 6}) {
    if (ordinal < count)
      expect(columns[ordinal].view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
             label_text + ": a required column carries no NULL");
  }
  expect_fixed<std::int64_t>(
      columns[0], [](std::int64_t r) { return std::optional{key(r)}; },
      label_text + ": key");
  expect_fixed<double>(columns[1], value, label_text + ": value");
  expect_fixed<std::int64_t>(columns[2], amount, label_text + ": amount");
  expect_fixed<std::uint8_t>(columns[3], flag, label_text + ": flag");
  expect_fixed<std::int8_t>(columns[4], tiny, label_text + ": tiny");
  expect_fixed<std::int16_t>(columns[5], small, label_text + ": small");
  if (count == kFixedWidthColumns) return;
  expect_text(columns[6], label, label_text + ": label");
  expect_text(columns[7], payload, label_text + ": payload");
}

// The first `count` columns, kColumns or kFixedWidthColumns.
struct ProjectionNames final {
  std::vector<cugeo_geometry_cudf_bytes> columns{bytes("key"),  bytes("value"), bytes("amount"),
                                   bytes("flag"), bytes("tiny"),  bytes("small"),
                                   bytes("label"), bytes("payload")};
  cugeo_geometry_cudf_parquet_projection value{};
  explicit ProjectionNames(std::size_t count = kColumns)
  {
    columns.resize(count);
    value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    value.column_count = columns.size();
    value.columns = columns.data();
    value.input_id = bytes("complete");
    value.row_domain_name = bytes("complete-rows");
  }
};

struct CompleteReadEvent final {
  std::uint64_t batches{};
  std::uint64_t refused_batches{};
  std::uint64_t resized_text_columns{};
};

std::uint64_t event_field(std::string const& line, std::string const& name)
{
  auto const key_text = "\"" + name + "\":";
  auto const at = line.find(key_text);
  expect(at != std::string::npos, "profile event carries " + name);
  return std::strtoull(line.c_str() + at + key_text.size(), nullptr, 10);
}

// Reads the source with stderr redirected to `log`, and returns the read's
// parquet_complete_read profile event.
CompleteReadEvent read_with_profile(cugeo_geometry_cudf_parquet_source* source,
                                    cugeo_geometry_cudf_parquet_projection const& projection,
                                    cugeo_geometry_cudf_table** table,
                                    std::filesystem::path const& log,
                                    std::string const& label_text)
{
  std::fflush(stderr);
  auto const file = ::open(log.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
  expect(file >= 0, label_text + ": open profile log");
  auto const saved = ::dup(2);
  expect(saved >= 0 && ::dup2(file, 2) >= 0, label_text + ": redirect stderr");
  ::close(file);
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_parquet_source_read(source, &projection, table, &diag);
  std::fflush(stderr);
  ::dup2(saved, 2);
  ::close(saved);
  require(status, diag, label_text + ": complete read");
  std::ifstream in{log};
  std::vector<std::string> events;
  for (std::string line; std::getline(in, line);) {
    if (line.find("\"stage\":\"parquet_complete_read\"") != std::string::npos)
      events.push_back(line);
  }
  expect(events.size() == 1, label_text + ": the read emits one parquet_complete_read event");
  return {event_field(events.front(), "batches"),
          event_field(events.front(), "refused_batches"),
          event_field(events.front(), "resized_text_columns")};
}

struct Expected final {
  // The context's device memory comes from the application allocator, not
  // the context's own.
  bool application{};
  // The read's device peak above the bytes in use before it stays below this
  // many fifths of the bytes the published table holds.
  std::optional<std::uint64_t> peak_fifths{};
  // The application allocator refuses blocks that would take its live bytes
  // this many bytes past those live before the read.
  std::optional<std::uint64_t> refuse_past{};
  // A size statistic differs from the decoded bytes by less than the device
  // can hold, so the read reallocates the payload's characters.
  bool resizes{};
  // The bytes the read of the unpatched dataset publishes.
  std::optional<std::uint64_t> output{};
  // The context's device_memory_limit_bytes; 0 for none.
  std::uint64_t memory_limit{};
  // The context's available device bytes before the read: a context at the
  // minimum device memory limit holds a ballast until they fall to this.
  std::optional<std::uint64_t> headroom{};
  // The projected columns, kColumns or kFixedWidthColumns.
  std::size_t columns{kColumns};
  // The allocator refuses only its first block past refuse_past.
  bool refuse_once{};
};

// Returns the bytes the published table holds.
std::uint64_t check_dataset(std::filesystem::path const& directory, Expected expected,
                            std::string const& label_text)
{
  Device device;
  auto const allocator = device.callbacks();
  Context context{{.input_device_bytes = 1024 * kMiB,
                   .device_memory_limit_bytes = expected.headroom
                                                    ? CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES
                                                    : expected.memory_limit,
                   .device_allocator = expected.application ? &allocator : nullptr}};
  Source source{context.value, directory.string()};
  ProjectionNames projection{expected.columns};
  std::optional<cugeo::geometry::cudf::test::DeviceBallast> ballast;
  if (expected.headroom) {
    auto const ballast_directory =
        directory.parent_path() / (directory.filename().string() + "-ballast");
    std::filesystem::create_directories(ballast_directory);
    ballast.emplace(context.value, ballast_directory, *expected.headroom);
  }
  auto const before = device_memory(context.value);
  device.once = expected.refuse_once;
  if (expected.refuse_past) device.ceiling = device.live.load() + *expected.refuse_past;
  Table table;
  auto const event = read_with_profile(source.value, projection.value, &table.value,
                                       directory.parent_path() /
                                           (directory.filename().string() + ".log"),
                                       label_text);
  device.ceiling = 0;
  auto const after = device_memory(context.value);
  expect(after.used_bytes > before.used_bytes && after.peak_bytes >= after.used_bytes,
         label_text + ": the published table is charged to the context");
  auto const output = after.used_bytes - before.used_bytes;
  auto const peak = after.peak_bytes - before.used_bytes;
  std::cout << label_text << ": output " << output << " bytes, read peak " << peak
            << " bytes above the bytes in use before it, " << event.batches << " batches, "
            << event.refused_batches << " refused, " << event.resized_text_columns
            << " resized text columns\n";
  if (expected.peak_fifths)
    expect(peak < output * *expected.peak_fifths / 5,
           label_text + ": the read's peak stays within its batched bound, below a "
                        "single read of every row group");
  if (expected.application || expected.headroom) {
    expect(event.batches > 1,
           label_text + ": the read runs in batches the headroom or the allocator admits");
  } else {
    expect(event.batches == 1,
           label_text + ": the read the device holds whole runs as one batch");
  }
  expect(!expected.refuse_past || event.refused_batches != 0,
         label_text + ": batches the device memory refuses run again smaller");
  expect(!expected.resizes || event.resized_text_columns != 0,
         label_text + ": the read reallocates the characters of a text column whose "
                      "size statistics differ from its decoded bytes");
  expect(!expected.output || output == *expected.output,
         label_text + ": the table holds the bytes the unpatched dataset's read holds");
  expect_model(table.value, label_text, expected.columns);
  return output;
}

// The read under an allocator refusing blocks past `refuse_past` bytes above
// those live before it fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, publishes no table
// and leaves the context's and the allocator's bytes where they were before
// it; the same source then reads every row.
void check_refusal(std::filesystem::path const& directory, std::uint64_t refuse_past)
{
  Device device;
  auto const allocator = device.callbacks();
  Context context{{.input_device_bytes = 1024 * kMiB, .device_allocator = &allocator}};
  Source source{context.value, directory.string()};
  ProjectionNames projection;
  auto const before = device_memory(context.value);
  auto const live = device.live.load();
  device.ceiling = live + refuse_past;
  cugeo_geometry_cudf_table* refused = nullptr;
  auto diag = diagnostic();
  auto const status =
      cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &refused, &diag);
  device.ceiling = 0;
  expect(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         "refused row group: the read fails with the allocator's refusal, status " +
             std::to_string(status));
  expect(refused == nullptr, "refused row group: the failed read publishes no table");
  expect(device_memory(context.value).used_bytes == before.used_bytes,
         "refused row group: the failed read returns every byte it charged the context");
  expect(device.live.load() == live,
         "refused row group: the failed read frees every block it allocated");
  Table table;
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value, &table.value, &diag),
          diag, "refused row group: read again");
  expect_model(table.value, "refused row group: read again");
}

// A copy of the sized dataset whose payload size statistic for the first row
// group of the last file is off by delta bytes.
std::filesystem::path patched_dataset(std::filesystem::path const& sized,
                                      std::filesystem::path const& directory,
                                      std::int64_t delta)
{
  std::filesystem::remove_all(directory);
  std::filesystem::copy(sized, directory);
  auto const file = kShards.size() - 1;
  auto const recorded = static_cast<std::int64_t>(
      text_bytes(payload, first_row(file), kShards[file].group_rows));
  cugeo::geometry::cudf::test::patch_footer(directory / ("part-" + std::to_string(file) + ".parquet"),
                                   cugeo::geometry::cudf::test::zigzag_varint(recorded),
                                   cugeo::geometry::cudf::test::zigzag_varint(recorded + delta));
  return directory;
}

void set_threshold(std::optional<std::uint64_t> threshold)
{
  if (threshold) {
    ::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", std::to_string(*threshold).c_str(), 1);
  } else {
    ::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
  }
}

}

int main()
{
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  auto const root = std::filesystem::temp_directory_path() /
                    ("cugeo-geometry-cudf-complete-read-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  auto const sized =
      write_dataset(root / "sized", ::cudf::io::statistics_freq::STATISTICS_COLUMN);
  auto const unsized =
      write_dataset(root / "unsized", ::cudf::io::statistics_freq::STATISTICS_ROWGROUP);
  auto const sized_output = check_dataset(sized, {}, "size statistics, whole");
  // Headrooms below the whole read's estimate (its pages and columns, about
  // 2.4 times the table): 5/4 of the table leaves batches about a quarter of
  // it beside the output; 7/4 also holds a text column assembled after the
  // last batch, or reallocated when its statistic differs from its bytes.
  auto const tight = sized_output * 5 / 4;
  auto const loose = sized_output * 7 / 4;
  check_dataset(sized, {.peak_fifths = 7, .output = sized_output, .headroom = tight},
                "size statistics, batched");
  check_dataset(unsized, {.peak_fifths = 9, .output = sized_output, .headroom = loose},
                "no size statistics, batched");
  check_dataset(sized,
                {.application = true,
                 .refuse_past = sized_output + sized_output / 4,
                 .output = sized_output},
                "batches past the allocator's room");
  auto const fixed_output = check_dataset(sized, {.columns = kFixedWidthColumns},
                                          "fixed-width columns, whole");
  check_dataset(sized,
                {.application = true,
                 .refuse_past = fixed_output * 19 / 16,
                 .output = fixed_output,
                 .columns = kFixedWidthColumns},
                "fixed-width batch columns and output past the allocator's room");
  check_dataset(sized,
                {.output = fixed_output,
                 .headroom = fixed_output * 3 / 2,
                 .columns = kFixedWidthColumns},
                "fixed-width columns, batched");
  // An allocator refusing one block past a sixteenth of the table refuses
  // the first batch, which holds several row groups.
  check_dataset(sized,
                {.application = true,
                 .refuse_past = fixed_output / 16,
                 .output = fixed_output,
                 .columns = kFixedWidthColumns,
                 .refuse_once = true},
                "fixed-width columns, first batch refused once");
  check_refusal(sized, sized_output / 2);
  check_dataset(patched_dataset(sized, root / "overstated", 1),
                {.resizes = true, .output = sized_output, .headroom = loose},
                "size statistic one byte over");
  check_dataset(patched_dataset(sized, root / "understated", -1),
                {.resizes = true, .output = sized_output, .headroom = loose},
                "size statistic one byte under");
  check_dataset(patched_dataset(sized, root / "overstated-past-limit",
                                static_cast<std::int64_t>(1024 * kMiB)),
                {.application = true, .output = sized_output, .memory_limit = 1024 * kMiB},
                "size statistic 1 GiB over under a 1 GiB device memory limit");

  std::optional<std::uint64_t> configured;
  if (auto const* text = std::getenv("LIBCUDF_LARGE_STRINGS_THRESHOLD"))
    configured = std::strtoull(text, nullptr, 10);
  auto const decoded = text_bytes(payload, 0, dataset_rows());
  set_threshold(decoded - 1);
  auto const wide_output = check_dataset(sized, {.headroom = loose},
                                         "size statistics past a threshold");
  check_dataset(root / "understated",
                {.resizes = true, .output = wide_output, .headroom = loose},
                "size statistics below a threshold the payload passes");
  set_threshold(decoded);
  auto const narrow_output = check_dataset(sized, {.headroom = loose},
                                           "size statistics at a threshold");
  check_dataset(patched_dataset(sized, root / "far-overstated",
                                static_cast<std::int64_t>(8 * kMiB)),
                {.resizes = true, .output = narrow_output, .headroom = loose},
                "size statistics 8 MiB past a threshold the payload does not pass");
  set_threshold(configured);
  std::filesystem::remove_all(root);
  std::cout << "live_parquet_complete_read_test: ok\n";
  return 0;
}
