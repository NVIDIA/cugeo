// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Filtered-row-domain contract for cugeo_geometry_cudf_parquet_source_read_filtered.
//
// Writes a two-file dataset with several row groups per file, then checks that
// a pushed-down text equality returns exactly the matching rows in original
// dataset order, keeps each row's original dataset ordinal, decodes only the
// row groups that contain a match, hands libcudf only the files holding such a
// row group, excludes NULL filter values, and rejects malformed filters.
// Under a context limit whose available device bytes, after a ballast, hold a
// few of a larger dataset's row groups, the read decodes in several batches
// and returns the table, source rows and counters of the one-batch read,
// each decode batch asking for itself and the next ahead; with
// fewer bytes its read of the filter column takes several batches too; a
// row group larger than those bytes refuses in the resource-limit class and
// leaves the context usable. Row groups whose decode the estimate understates
// (a dictionary-encoded payload without size statistics) are refused by the
// device memory and run again in halves, returning the one-batch read's
// answer (api.h cugeo_geometry_cudf_parquet_source_read_filtered).
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "parquet_source_internal.hpp"
#include "support/device_ballast.hpp"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"
#include "support/parquet_footer_patch.hpp"
#include "support/profile_events.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/types.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::download;
using cugeo::geometry::cudf::test::producer_stream;

constexpr std::int64_t kRowsPerFile = 1000;
constexpr std::int64_t kRowGroupRows = 100;

void expect(bool condition, char const* message)
{
  if (!condition) {
    std::cerr << "live_parquet_filtered_read_test: " << message << '\n';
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

// Row r (dataset ordinal) is named "hit" when r % 250 == 17, NULL when
// r % 97 == 0, otherwise "row<r>". Its key is 7*r; its payload is "p<r>".
bool is_hit(std::int64_t row) { return row % 250 == 17 && row % 97 != 0; }
bool is_null(std::int64_t row) { return row % 97 == 0; }

std::unique_ptr<::cudf::column> strings(std::vector<std::string> const& values,
                                      std::vector<bool> const& valid)
{
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (auto const& value : values) {
    chars += value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer offset_buffer{offsets.data(), offsets.size() * sizeof(std::int32_t), stream};
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  std::vector<std::uint32_t> mask((values.size() + 31) / 32, 0);
  std::size_t nulls = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (valid[i]) mask[i / 32] |= 1u << (i % 32);
    else ++nulls;
  }
  rmm::device_buffer mask_buffer{mask.data(), mask.size() * sizeof(std::uint32_t), stream};
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(offsets.size()),
      std::move(offset_buffer), rmm::device_buffer{}, 0);
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column), std::move(char_buffer),
                                   static_cast<::cudf::size_type>(nulls),
                                   nulls ? std::move(mask_buffer) : rmm::device_buffer{});
}

// The batch dataset's rows: every row of its first row group is named "hit",
// and later rows as in the small dataset.
constexpr std::int64_t kBatchGroupRows = 1 << 16;
bool is_batch_null(std::int64_t row) { return row >= kBatchGroupRows && row % 97 == 0; }
bool is_batch_hit(std::int64_t row)
{
  return !is_batch_null(row) && (row < kBatchGroupRows || row % 1000 == 17);
}

// Row r's payload: "p<r>", padded with '.' to `width` bytes.
std::string payload_of(std::int64_t row, std::size_t width = 0)
{
  auto value = "p" + std::to_string(row);
  if (value.size() < width) value.resize(width, '.');
  return value;
}

// Row r's dictionary payload: `width` copies of one of four letters, so a
// dictionary of four values encodes a whole column.
std::string repeated_payload(std::int64_t row, std::size_t width)
{
  return std::string(width, static_cast<char>('a' + row % 4));
}

struct Layout final {
  std::int64_t rows{kRowsPerFile};
  std::int64_t group_rows{kRowGroupRows};
  bool (*hit)(std::int64_t){is_hit};
  bool (*null)(std::int64_t){is_null};
  std::size_t payload_width{};
  std::string (*payload)(std::int64_t, std::size_t){payload_of};
  bool dictionary{};
  std::string (*name)(std::int64_t){};
  bool (*payload_null)(std::int64_t){};
  std::optional<::cudf::io::statistics_freq> statistics{};
  bool plain{};
  std::optional<::cudf::io::compression_type> compression{};
  std::optional<::cudf::io::column_encoding> name_encoding{};
};

// With the default name model, `hits=false` replaces hits with row names.
void write_parquet(std::filesystem::path const& path, std::int64_t first_row, bool hits = true,
                   Layout const& layout = {})
{
  std::vector<std::string> names, payloads;
  std::vector<bool> name_valid, payload_valid;
  std::vector<std::int64_t> keys;
  for (std::int64_t i = 0; i < layout.rows; ++i) {
    auto const row = first_row + i;
    names.push_back(layout.name ? layout.name(row)
                                : hits && layout.hit(row) ? "hit" : "row" + std::to_string(row));
    name_valid.push_back(!layout.null(row));
    payloads.push_back(layout.payload(row, layout.payload_width));
    payload_valid.push_back(!layout.payload_null || !layout.payload_null(row));
    keys.push_back(7 * row);
  }
  auto stream = ::cudf::get_default_stream();
  rmm::device_buffer key_buffer{keys.data(), keys.size() * sizeof(std::int64_t), stream};
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(strings(names, name_valid));
  columns.push_back(strings(payloads, payload_valid));
  columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64}, static_cast<::cudf::size_type>(keys.size()),
      std::move(key_buffer), rmm::device_buffer{}, 0));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("name").set_nullability(true);
  if (layout.name_encoding) metadata.column_metadata[0].set_encoding(*layout.name_encoding);
  metadata.column_metadata[1].set_name("payload")
      .set_nullability(layout.payload_null != nullptr).set_output_as_binary(true);
  metadata.column_metadata[2].set_name("key").set_nullability(false);
  // One chunked write per row group: libcudf clamps small row_group_size_rows.
  auto options =
      ::cudf::io::chunked_parquet_writer_options::builder(::cudf::io::sink_info{path.string()})
          .metadata(std::move(metadata))
          .build();
  if (layout.dictionary) options.set_dictionary_policy(::cudf::io::dictionary_policy::ALWAYS);
  else if (layout.plain) options.set_dictionary_policy(::cudf::io::dictionary_policy::NEVER);
  if (layout.compression) options.set_compression(*layout.compression);
  if (layout.statistics) options.set_stats_level(*layout.statistics);
  else if (layout.dictionary) options.set_stats_level(::cudf::io::statistics_freq::STATISTICS_NONE);
  if (layout.statistics == ::cudf::io::statistics_freq::STATISTICS_COLUMN)
    options.set_column_index_truncate_length(4);
  ::cudf::io::chunked_parquet_writer writer{options};
  for (std::int64_t begin = 0; begin < layout.rows; begin += layout.group_rows) {
    auto const slice = ::cudf::slice(
        table.view(), {static_cast<::cudf::size_type>(begin),
                       static_cast<::cudf::size_type>(begin + layout.group_rows)});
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

Filtered read(cugeo_geometry_cudf_parquet_source* source, std::vector<cugeo_geometry_cudf_bytes> const& columns,
              std::string_view filter_column, std::string_view literal,
              std::uint32_t kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL)
{
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.data();
  projection.input_id = bytes("filtered");
  projection.row_domain_name = bytes("filtered-rows");
  auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
  filter.kind = kind;
  filter.column = bytes(filter_column);
  filter.literal = bytes(literal);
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

std::vector<std::string> host_strings(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  if (view.row_count == 0) return {};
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

#include "fixtures/parquet_text/fixtures.inc"

std::vector<std::string> const& text_values() { return text_stats_names; }

std::string constant_text_name(std::int64_t) { return "same"; }
bool never_null(std::int64_t) { return false; }
std::string text_name(std::int64_t row) { return text_values()[row % text_values().size()]; }
bool text_null(std::int64_t row) { return row % 7 == 0; }
bool payload_null(std::int64_t row) { return row % 3 == 0; }
std::string binary_payload(std::int64_t row, std::size_t)
{
  return std::to_string(row) + std::string{"\0\xff", 2};
}

// Each fixture's rows under each kind of footer statistics. Only TYPE_ORDER
// min_value and max_value exclude a row group, and the text reader filter
// runs only when they exclude some, so the legacy and unordered fixtures,
// which have none, take the explicit filter, and the truncated one reaches
// the reader filter.
void text_statistics(std::filesystem::path const& directory)
{
  Context context;
  for (auto const& fixture : text_stats_fixtures) {
    auto const dataset = directory / fixture.name;
    std::filesystem::create_directories(dataset);
    for (std::size_t file = 0; file < fixture.files.size(); ++file)
      cugeo::geometry::cudf::test::write_file(dataset / ("part." + std::to_string(file) + ".parquet"),
                                     fixture.files[file]);
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = dataset.string();
    descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
    auto literals = text_stats_names;
    literals.emplace_back("absent");
    std::uint64_t reader_batches{};
    for (auto const& literal : literals) {
      std::vector<std::uint64_t> expected;
      for (std::size_t row = 0; row < text_stats_names.size(); ++row)
        if (text_stats_names[row] == literal) expected.push_back(row);
      Filtered answer;
      auto const events = cugeo::geometry::cudf::test::profile_events(
          dataset.string() + ".log", "parquet_filtered_read", [&] {
            answer = read(source, {bytes("name"), bytes("payload"), bytes("key")},
                          "name", literal);
          });
      require(answer.status, answer.diag);
      expect(events.size() == 1, "one filtered-read profile event");
      auto const reader = cugeo::geometry::cudf::test::profile_field(events.front(), "reader_filter_batches");
      reader_batches += reader;
      std::string_view const mode{fixture.name};
      expect(reader == 0 || (mode != "legacy" && mode != "unordered"),
             "statistics without TYPE_ORDER bounds exclude no row group");
      std::vector<std::uint64_t> actual(expected.size());
      std::uint64_t count{};
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_copy_source_rows_host(answer.table, actual.data(), actual.size(),
                                                &count, &diag), diag);
      expect(count == expected.size() && actual == expected,
             "valid statistics preserve ordered global row identity");
      auto const names = host_strings(answer.table, 0);
      auto const payloads = host_strings(answer.table, 1);
      auto const keys = host_values<std::int64_t>(answer.table, 2);
      expect(names.size() == expected.size() && payloads.size() == expected.size() &&
                 keys.size() == expected.size(), "valid statistics preserve the full result shape");
      for (std::size_t i = 0; i < expected.size(); ++i) {
        auto const row = static_cast<std::int64_t>(expected[i]);
        expect(names[i] == text_stats_names[row] && payloads[i] == binary_payload(row, 0) &&
                   keys[i] == 7 * row, "valid statistics preserve full text and binary payloads");
      }
      // api.h: without bbox pruning or an integer filter this public counter is zero.
      expect(answer.info.row_groups_pruned == 0, "text reads preserve the public pruning counter");
      cugeo_geometry_cudf_table_release(answer.table);
    }
    expect(reader_batches != 0 || std::string_view{fixture.name} != "truncated",
           "TYPE_ORDER bounds reach the text reader filter");
    cugeo_geometry_cudf_parquet_source_release(source);
  }
}

// Byte equality over the input records is independent of the Parquet writer,
// reader AST, statistics, source-index construction and gather.
void text_edges(std::filesystem::path const& directory)
{
  using ::cudf::io::statistics_freq;
  Context context;
  for (bool all : {false, true}) {
    for (bool dictionary : {false, true}) {
      for (auto statistics : {statistics_freq::STATISTICS_ROWGROUP,
                              statistics_freq::STATISTICS_NONE,
                              statistics_freq::STATISTICS_COLUMN}) {
        auto const dataset = directory / ("text-" + std::to_string(dictionary) + "-" +
                                           std::to_string(statistics) + "-" + std::to_string(all));
        std::filesystem::create_directories(dataset);
        Layout layout;
        layout.group_rows = 5;
        layout.name = all ? constant_text_name : text_name;
        layout.null = all ? never_null : text_null;
        layout.payload = binary_payload;
        layout.payload_null = payload_null;
        layout.dictionary = dictionary;
        layout.plain = !dictionary;
        layout.statistics = statistics;
        std::int64_t total{};
        std::size_t file{};
        for (auto rows : {15, 10, 20, 5}) {
          layout.rows = rows;
          layout.statistics = statistics == statistics_freq::STATISTICS_COLUMN && file == 1
                                  ? statistics_freq::STATISTICS_NONE : statistics;
          write_parquet(dataset / ("part." + std::to_string(file++) + ".parquet"), total,
                        true, layout);
          total += rows;
        }
        auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
        auto const path = dataset.string();
        descriptor.path = bytes(path);
        cugeo_geometry_cudf_parquet_source* source{};
        auto diag = diagnostic();
        require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
        auto literals = all ? std::vector<std::string>{"same"} : text_values();
        literals.emplace_back("absent");
        for (auto const& literal : literals) {
          std::vector<std::uint64_t> expected;
          for (std::int64_t row = 0; row < total; ++row)
            if (!layout.null(row) && layout.name(row) == literal)
              expected.push_back(static_cast<std::uint64_t>(row));
          for (bool key_only : {false, true}) {
            std::vector<cugeo_geometry_cudf_bytes> const columns = key_only
                ? std::vector<cugeo_geometry_cudf_bytes>{bytes("name")}
                : std::vector<cugeo_geometry_cudf_bytes>{bytes("name"), bytes("payload"), bytes("key")};
            auto answer = read(source, columns, "name", literal);
            require(answer.status, answer.diag);
            auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
            diag = diagnostic();
            require(cugeo_geometry_cudf_table_get_info(answer.table, &info, &diag), diag);
            expect(info.row_count == expected.size() && info.column_count == columns.size(),
                   "binary text equality returns the complete model result shape");
            std::vector<std::uint64_t> actual(expected.size());
            std::uint64_t count{};
            diag = diagnostic();
            require(cugeo_geometry_cudf_table_copy_source_rows_host(answer.table, actual.data(), actual.size(),
                                                      &count, &diag), diag);
            expect(count == expected.size() && actual == expected,
                   "binary text equality preserves ordered global source IDs");
            for (std::size_t ordinal = 0; ordinal < columns.size(); ++ordinal) {
              auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
              diag = diagnostic();
              require(cugeo_geometry_cudf_table_borrow_column_cuda(answer.table, ordinal, &view, &diag), diag);
              auto const logical_type = ordinal == 0 ? CUGEO_GEOMETRY_CUDF_TYPE_TEXT
                                      : ordinal == 1 ? CUGEO_GEOMETRY_CUDF_TYPE_BINARY : CUGEO_GEOMETRY_CUDF_TYPE_INT64;
              auto const source_type = ordinal == 0 ? CUGEO_GEOMETRY_CUDF_SOURCE_TEXT
                                     : ordinal == 1 ? CUGEO_GEOMETRY_CUDF_SOURCE_BINARY : CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
              expect(view.logical_type == logical_type && view.source_type == source_type,
                     "filtered text rows preserve logical and source types");
              expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
                         view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW ||
                         view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
                     "filtered rows expose a documented validity encoding");
              auto const validity = download<std::uint8_t>(
                  view.validity.data, view.validity.byte_length, producer_stream(view));
              auto const values = ordinal < 2 ? host_strings(answer.table, ordinal)
                                              : std::vector<std::string>{};
              auto const keys = ordinal == 2 ? host_values<std::int64_t>(answer.table, ordinal)
                                             : std::vector<std::int64_t>{};
              for (std::size_t i = 0; i < expected.size(); ++i) {
                auto const row = static_cast<std::int64_t>(expected[i]);
                auto const bit = view.validity.bit_offset + i;
                auto const valid = view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
                    (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW
                         ? validity[i] != 0 : (validity[bit / 8] & (1u << (bit % 8))) != 0);
                expect(valid == (ordinal != 1 || !payload_null(row)),
                       "filtered rows preserve payload NULLs and non-NULL keys");
                if (!valid) continue;
                expect(ordinal == 0 ? values[i] == layout.name(row)
                       : ordinal == 1 ? values[i] == binary_payload(row, 0) : keys[i] == 7 * row,
                       "filtered rows preserve every selected byte and integer payload");
              }
            }
            cugeo_geometry_cudf_table_release(answer.table);
          }
        }
        cugeo_geometry_cudf_parquet_source_release(source);
      }
    }
  }
}

std::string sorted_name(std::int64_t row)
{
  auto digits = std::to_string(row / 64);
  return "name-" + std::string(8 - digits.size(), '0') + digits;
}

// A text equality over 16 row groups of sorted names with row-group
// statistics, which exclude every row group but the literal's, under each
// encoding of the names. Where the pages store every character (PLAIN,
// DELTA_LENGTH_BYTE_ARRAY), libcudf reads that one row group with the
// filter. Dictionary and DELTA_BYTE_ARRAY pages bound no characters, so the
// explicit filter reads every row group. Each match keeps its dataset row and
// text.
void text_pruned(std::filesystem::path const& directory)
{
  using ::cudf::io::column_encoding;
  constexpr std::int64_t group_rows = 4096;
  constexpr std::int64_t groups = 16;
  struct Case final {
    char const* label;
    column_encoding encoding;
    bool reader;
  };
  Context context;
  for (auto const& [label, encoding, reader] :
       {Case{"plain", column_encoding::PLAIN, true},
        Case{"delta-length", column_encoding::DELTA_LENGTH_BYTE_ARRAY, true},
        Case{"delta", column_encoding::DELTA_BYTE_ARRAY, false},
        Case{"dictionary", column_encoding::DICTIONARY, false}}) {
    auto const dataset = directory / ("text-pruned-" + std::string{label});
    std::filesystem::create_directories(dataset);
    Layout layout;
    layout.rows = groups * group_rows;
    layout.group_rows = group_rows;
    layout.name = sorted_name;
    layout.null = never_null;
    layout.name_encoding = encoding;
    layout.statistics = ::cudf::io::statistics_freq::STATISTICS_ROWGROUP;
    write_parquet(dataset / "part.0.parquet", 0, true, layout);
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = dataset.string();
    descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
    auto const literal = sorted_name(5 * group_rows + 100);
    std::vector<std::uint64_t> expected;
    for (std::int64_t row = 0; row < layout.rows; ++row)
      if (sorted_name(row) == literal) expected.push_back(static_cast<std::uint64_t>(row));
    Filtered answer;
    auto const events = cugeo::geometry::cudf::test::profile_events(
        dataset.string() + ".log", "parquet_filtered_read",
        [&] { answer = read(source, {bytes("name"), bytes("key")}, "name", literal); });
    require(answer.status, answer.diag);
    expect(events.size() == 1, "one filtered-read profile event");
    // crates/execution/README.md: the parquet_filtered_read fields.
    auto const field = [&](char const* name) {
      return cugeo::geometry::cudf::test::profile_field(events.front(), name);
    };
    std::cout << "live_parquet_filtered_read_test: pruned " << label << ": reader batches "
              << field("reader_filter_batches") << ", explicit batches "
              << field("explicit_filter_batches") << "\n";
    expect(reader ? field("reader_filter_batches") == 1 && field("explicit_filter_batches") == 0 &&
                        field("reader_row_groups_pruned") == groups - 1
                  : field("reader_filter_batches") == 0 && field("explicit_filter_batches") == 1,
           "libcudf filters the one row group the statistics leave only when its pages bound "
           "its characters");
    std::vector<std::uint64_t> actual(expected.size());
    std::uint64_t count{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(answer.table, actual.data(), actual.size(), &count,
                                              &diag), diag);
    expect(count == expected.size() && actual == expected,
           "the pruned read preserves ordered global row identity");
    auto const names = host_strings(answer.table, 0);
    auto const keys = host_values<std::int64_t>(answer.table, 1);
    expect(names.size() == expected.size() && keys.size() == expected.size(),
           "the pruned read returns every selected row");
    for (std::size_t i = 0; i < expected.size() && i < names.size() && i < keys.size(); ++i)
      expect(names[i] == literal && keys[i] == 7 * static_cast<std::int64_t>(expected[i]),
             "the pruned read preserves each selected row's text and key");
    cugeo_geometry_cudf_table_release(answer.table);
    cugeo_geometry_cudf_parquet_source_release(source);
  }
}

// Writes `layout`'s rows, PLAIN and uncompressed unless `layout` names a
// codec, with column statistics and without, and reads each in a fresh
// context with a text equality to `literal`; `patch` rewrites the file with
// statistics before its read. Both reads take the explicit filter and return
// `expected` in dataset order with the literal's text, and the read with
// statistics holds no more device memory than the one without.
void explicit_peaks(std::filesystem::path const& directory, std::string const& label,
                    Layout layout, std::string const& literal,
                    std::function<void(std::filesystem::path const&)> const& patch = {})
{
  using ::cudf::io::statistics_freq;
  std::vector<std::uint64_t> expected;
  for (std::int64_t row = 0; row < layout.rows; ++row)
    if (layout.name(row) == literal) expected.push_back(static_cast<std::uint64_t>(row));
  std::uint64_t peaks[2]{};
  for (bool sizes : {true, false}) {
    auto const dataset = directory / (label + "-" + std::to_string(sizes));
    std::filesystem::create_directories(dataset);
    layout.null = never_null;
    layout.plain = true;
    if (!layout.compression) layout.compression = ::cudf::io::compression_type::NONE;
    layout.statistics = sizes ? statistics_freq::STATISTICS_COLUMN : statistics_freq::STATISTICS_NONE;
    write_parquet(dataset / "part.0.parquet", 0, true, layout);
    if (sizes && patch) patch(dataset / "part.0.parquet");

    Context context;
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = dataset.string();
    descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &source, &diag), diag);
    Filtered answer;
    auto const events = cugeo::geometry::cudf::test::profile_events(
        dataset.string() + ".log", "parquet_filtered_read",
        [&] { answer = read(source, {bytes("name")}, "name", literal); });
    require(answer.status, answer.diag);
    peaks[sizes] = cugeo::geometry::cudf::test::device_memory(context.value).peak_bytes;
    expect(events.size() == 1, "one filtered-read profile event");
    // crates/execution/README.md: the parquet_filtered_read fields.
    auto const reader = cugeo::geometry::cudf::test::profile_field(events.front(), "reader_filter_batches");
    std::cout << "live_parquet_filtered_read_test: " << label << ", column statistics " << sizes
              << ": peak " << peaks[sizes] << " bytes, reader batches " << reader << "\n";
    expect(reader == 0, "a batch whose reader filter would exceed the explicit filter takes it");
    std::vector<std::uint64_t> actual(expected.size());
    std::uint64_t count{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(answer.table, actual.data(), actual.size(), &count,
                                              &diag), diag);
    expect(count == expected.size() && actual == expected,
           "every matching row is selected, in dataset order");
    auto const names = host_strings(answer.table, 0);
    expect(names.size() == expected.size() &&
               std::all_of(names.begin(), names.end(), [&](auto const& v) { return v == literal; }),
           "every selected row keeps the literal's text");
    cugeo_geometry_cudf_table_release(answer.table);
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  expect(peaks[true] <= peaks[false], "a read the statistics leave to the explicit filter holds no "
                                      "more device memory than the explicit filter over the same "
                                      "rows");
}

// 16 row groups whose widths differ: 12 of empty strings and 4 of 64-byte
// strings, with one row of the other kind each so that no row group's
// statistics exclude the empty literal, which every empty row matches. With
// nothing pruned, a reader filter would hold the matches' indices and copies
// beside the decoded column.
void text_skewed_widths(std::filesystem::path const& directory)
{
  constexpr std::int64_t group_rows = 65536;
  Layout layout;
  layout.rows = 16 * group_rows;
  layout.group_rows = group_rows;
  layout.name = [](std::int64_t row) {
    auto const first = row % group_rows == 0;
    if (row / group_rows < 12) return first ? std::string{"z"} : std::string{};
    return first ? std::string{} : std::string(64, 'z');
  };
  explicit_peaks(directory, "text-skewed", layout, "");
}

// 16 row groups of 1,024-byte names: ten alternating "a..." and "z...", whose
// statistics leave a 64 MiB literal of "m", and six of "b...", which they
// exclude. The reader filter holds the literal while it decodes the ten,
// where the explicit filter allocates it after decoding all sixteen.
void text_long_literal(std::filesystem::path const& directory)
{
  constexpr std::int64_t group_rows = 4096;
  Layout layout;
  layout.rows = 16 * group_rows;
  layout.group_rows = group_rows;
  layout.name = [](std::int64_t row) {
    if (row / group_rows >= 10) return std::string(1024, 'b');
    return std::string(1024, row % 2 == 0 ? 'a' : 'z');
  };
  explicit_peaks(directory, "text-long-literal", layout, std::string(std::size_t{64} << 20, 'm'));
}

// One row group of 5,120-byte names, alternating "a..." and "z...", whose
// statistics leave a 64 MiB literal of "m", and 15 of shorter "b..." names,
// which they exclude. The footer overstates each of the 15 name chunks by
// 16 MiB: its recorded characters and uncompressed page bytes uncompressed,
// its uncompressed page bytes alone under ZSTD. No size the read does not
// verify admits a reader filter that holds more than the explicit filter.
void text_overstated_sizes(std::filesystem::path const& directory)
{
  constexpr std::int64_t group_rows = 4096;
  constexpr std::int64_t overstated = std::int64_t{16} << 20;
  Layout layout;
  layout.rows = 16 * group_rows;
  layout.group_rows = group_rows;
  layout.name = [](std::int64_t row) {
    auto const group = row / group_rows;
    if (group == 0) return std::string(5120, row % 2 == 0 ? 'a' : 'z');
    return std::string(static_cast<std::size_t>(8 + group), 'b');
  };
  // Thrift compact: the next field of a struct, an i64.
  auto const field = [](std::int64_t value) {
    auto bytes = cugeo::geometry::cudf::test::zigzag_varint(value);
    bytes.insert(bytes.begin(), 0x16);
    return bytes;
  };
  for (auto const codec : {::cudf::io::compression_type::NONE, ::cudf::io::compression_type::ZSTD}) {
    auto const characters = codec == ::cudf::io::compression_type::NONE;
    layout.compression = codec;
    explicit_peaks(
        directory, characters ? "text-overstated" : "text-overstated-zstd", layout,
        std::string(std::size_t{64} << 20, 'm'), [&](std::filesystem::path const& file) {
          std::vector<std::unique_ptr<::cudf::io::datasource>> sources;
          sources.push_back(::cudf::io::datasource::create(file.string()));
          auto const footer = ::cudf::io::read_parquet_footers(sources).front();
          for (std::size_t group = 1; group < footer.row_groups.size(); ++group) {
            auto const& name = footer.row_groups[group].columns[0].meta_data;
            // ColumnMetaData's num_values, then total_uncompressed_size.
            auto from = field(name.num_values), to = field(name.num_values);
            auto const size = field(name.total_uncompressed_size);
            auto const larger = field(name.total_uncompressed_size + overstated);
            from.insert(from.end(), size.begin(), size.end());
            to.insert(to.end(), larger.begin(), larger.end());
            cugeo::geometry::cudf::test::patch_footer(file, from, to);
            if (!characters) continue;
            expect(name.size_statistics && name.size_statistics->unencoded_byte_array_data_bytes,
                   "the footer records each name chunk's characters");
            // ColumnMetaData's size_statistics, field 16 after encoding_stats,
            // a struct whose first field is unencoded_byte_array_data_bytes.
            auto const recorded = *name.size_statistics->unencoded_byte_array_data_bytes;
            from = field(recorded), to = field(recorded + overstated);
            from.insert(from.begin(), 0x3c);
            to.insert(to.begin(), 0x3c);
            cugeo::geometry::cudf::test::patch_footer(file, from, to);
          }
        });
  }
}

// The device bytes a ballast leaves the limited context: the selection read
// of the batch dataset's filter column fits, and its marked row groups'
// estimated decode does not.
constexpr std::uint64_t kHeadroom = std::uint64_t{32} << 20;
// Fewer bytes, which the selection read's estimate exceeds too.
constexpr std::uint64_t kSelectionHeadroom = std::uint64_t{8} << 20;

// A context limited to the minimum device memory limit whose input envelope
// and row limit admit a ballast of nearly all of it.
cugeo::geometry::cudf::test::NativeContextResources limited()
{
  return {.maximum_rows = 1 << 23,
          .input_device_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
          .device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES};
}

struct Answer final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_parquet_filtered_read_info info{};
  std::vector<std::uint64_t> rows;
  std::vector<std::string> names, payloads;
  std::vector<std::int64_t> keys;
  // The read's parquet_filtered_read profile event
  // (crates/execution/README.md): its filter column's read batches,
  // its decode batches and the batches the device memory refused and retried
  // in halves.
  std::uint64_t selection_batches{}, batches{}, refused{};
  // Read-aheads the source requested during the read, and their bytes.
  std::uint64_t read_aheads{}, ahead_bytes{};
  // The projected column chunks of every row group of the dataset, and of
  // its smallest row group.
  std::uint64_t dataset_bytes{}, smallest_group_bytes{};
};

std::uint64_t extent_bytes(std::vector<cugeo::geometry::cudf::detail::FileExtent> const& extents)
{
  std::uint64_t total{};
  for (auto const& extent : extents) total += extent.size;
  return total;
}

// `name = 'hit'` over `dataset`, projecting name, payload and key.
Answer read_hits(cugeo_geometry_cudf_context* context, std::filesystem::path const& dataset)
{
  auto source_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  auto const path = dataset.string();
  source_descriptor.path = bytes(path);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_open(context, &source_descriptor, &source, &diag), diag);
  std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("name"), bytes("payload"), bytes("key")};
  Filtered hit;
  auto& read_ahead = *source->dataset().read_ahead;
  auto const requested = read_ahead.accepted();
  auto const requested_bytes = read_ahead.accepted_bytes();
  auto const events = cugeo::geometry::cudf::test::profile_events(
      dataset.string() + ".log", "parquet_filtered_read",
      [&] { hit = read(source, columns, "name", "hit"); });
  Answer answer;
  answer.status = hit.status;
  answer.read_aheads = read_ahead.accepted() - requested;
  answer.ahead_bytes = read_ahead.accepted_bytes() - requested_bytes;
  std::vector<std::string> const names{"name", "payload", "key"};
  auto const& footers = source->dataset().footers;
  for (std::size_t file = 0; file < footers.size(); ++file)
    for (::cudf::size_type group = 0;
         group < static_cast<::cudf::size_type>(footers[file].row_groups.size()); ++group) {
      auto const bytes = extent_bytes(cugeo::geometry::cudf::detail::column_chunk_extents(
          footers, std::vector<std::size_t>{file},
          std::vector<std::vector<::cudf::size_type>>{{group}}, names));
      answer.dataset_bytes += bytes;
      if (answer.smallest_group_bytes == 0 || bytes < answer.smallest_group_bytes)
        answer.smallest_group_bytes = bytes;
    }
  if (hit.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    expect(events.size() == 1, "a filtered read writes one parquet_filtered_read event");
    answer.selection_batches =
        cugeo::geometry::cudf::test::profile_field(events.front(), "selection_batches");
    answer.batches = cugeo::geometry::cudf::test::profile_field(events.front(), "batches");
    answer.refused = cugeo::geometry::cudf::test::profile_field(events.front(), "refused_batches");
    answer.info = hit.info;
    answer.rows.resize(hit.info.selected_rows);
    std::uint64_t count = 0;
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(hit.table, answer.rows.data(), answer.rows.size(),
                                              &count, &diag),
            diag);
    answer.names = host_strings(hit.table, 0);
    answer.payloads = host_strings(hit.table, 1);
    answer.keys = host_values<std::int64_t>(hit.table, 2);
    cugeo_geometry_cudf_table_release(hit.table);
  } else {
    expect(hit.table == nullptr, "a failed filtered read publishes no table");
  }
  cugeo_geometry_cudf_parquet_source_release(source);
  return answer;
}

// Every row of `answer` is the model's row, named "hit", in dataset order;
// `payload` is row r's payload.
void expect_model(Answer const& answer, std::vector<std::uint64_t> const& expected,
                  std::function<std::string(std::int64_t)> const& payload, char const* message)
{
  expect(answer.status == CUGEO_GEOMETRY_CUDF_SUCCESS && answer.rows == expected &&
             answer.names.size() == expected.size() &&
             answer.payloads.size() == expected.size() && answer.keys.size() == expected.size(),
         message);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    auto const row = static_cast<std::int64_t>(expected[i]);
    expect(answer.names[i] == "hit" && answer.payloads[i] == payload(row) &&
               answer.keys[i] == 7 * row,
           message);
  }
}

// The batch dataset (two files of four row groups) read in one batch by an
// unlimited context and in several by a limited one; a one-row-group file
// whose payload decode exceeds the limited context's headroom.
void batches(std::filesystem::path const& directory)
{
  constexpr std::int64_t file_rows = 4 * kBatchGroupRows;
  // Empty nonmatches bound the filter/index estimate independently of the
  // payload width: selection's estimate fits 32 MiB, projected decode's does not.
  constexpr std::size_t payload_width = 12;
  Layout layout{file_rows, kBatchGroupRows, is_batch_hit, is_batch_null, payload_width};
  layout.name = [](std::int64_t row) {
    return is_batch_hit(row) ? std::string{"hit"} : std::string{};
  };
  layout.plain = true;
  layout.compression = ::cudf::io::compression_type::NONE;
  layout.statistics = ::cudf::io::statistics_freq::STATISTICS_ROWGROUP;
  auto const dataset = directory / "batches";
  std::filesystem::create_directories(dataset);
  write_parquet(dataset / "part.0.parquet", 0, true, layout);
  write_parquet(dataset / "part.1.parquet", file_rows, true, layout);
  std::vector<std::uint64_t> expected;
  for (std::int64_t row = 0; row < 2 * file_rows; ++row)
    if (is_batch_hit(row)) expected.push_back(static_cast<std::uint64_t>(row));

  constexpr std::int64_t wide_rows = 4 * kBatchGroupRows;
  constexpr std::size_t wide_payload = 256;
  auto const wide = directory / "one-group";
  std::filesystem::create_directories(wide);
  write_parquet(wide / "part.0.parquet", 0, true,
                {wide_rows, wide_rows, is_batch_hit, is_batch_null, wide_payload});
  std::vector<std::uint64_t> wide_expected;
  for (std::int64_t row = 0; row < wide_rows; ++row)
    if (is_batch_hit(row)) wide_expected.push_back(static_cast<std::uint64_t>(row));

  Answer whole;
  {
    Context context;
    whole = read_hits(context.value, dataset);
  }
  auto const plain = [&](std::int64_t row) { return payload_of(row, layout.payload_width); };
  expect_model(whole, expected, plain, "the one-batch read returns the model's rows");
  expect(whole.info.row_groups_read == 8 && whole.info.files_read == 2,
         "every row group holds a selected row");
  expect(whole.selection_batches == 1 && whole.batches == 1 && whole.refused == 0,
         "a read whose marked row groups fit decodes them in one batch");
  expect(whole.read_aheads == 1 && whole.ahead_bytes == whole.dataset_bytes &&
             whole.dataset_bytes != 0,
         "a one-batch read asks for its batch: the projected chunks of every marked row group");

  Context context{limited()};
  cugeo::geometry::cudf::test::DeviceBallast ballast{context.value, directory, kHeadroom};
  auto const batched = read_hits(context.value, dataset);
  std::cout << "live_parquet_filtered_read_test: selection_batches=" << batched.selection_batches
            << " payload_batches=" << batched.batches << " refused_batches=" << batched.refused
            << " under " << cugeo::geometry::cudf::test::device_memory(context.value).available_bytes
            << " available bytes\n";
  expect_model(batched, expected, plain, "the batched read returns the model's rows");
  expect(batched.selection_batches == 1 && batched.batches > 1 && batched.refused == 0,
         "row groups whose estimated decode exceeds the available bytes decode in several "
         "batches, each fitting");
  expect(batched.read_aheads == batched.batches,
         "each decode batch asks for itself and the next");
  std::cout << "live_parquet_filtered_read_test: batched read-ahead asked for "
            << batched.ahead_bytes << " bytes over a dataset of " << batched.dataset_bytes
            << "\n";
  expect(batched.ahead_bytes >=
                 batched.dataset_bytes + (batched.batches - 1) * batched.smallest_group_bytes &&
             batched.ahead_bytes <= 2 * batched.dataset_bytes,
         "every decode batch but the last also asks for marked row groups after it, at most "
         "as many as its own");
  expect(batched.info.source_row_count == whole.info.source_row_count &&
             batched.info.selected_rows == whole.info.selected_rows &&
             batched.info.row_groups_total == whole.info.row_groups_total &&
             batched.info.row_groups_read == whole.info.row_groups_read &&
             batched.info.row_groups_pruned == whole.info.row_groups_pruned &&
             batched.info.files_read == whole.info.files_read,
         "the batched read reports the one-batch read's counters");

  auto const refused = read_hits(context.value, wide);
  expect(refused.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || refused.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
         "a row group whose decode exceeds the available bytes refuses in the resource-limit "
         "class");
  {
    auto const tight_directory = directory / "tight";
    std::filesystem::create_directories(tight_directory);
    cugeo::geometry::cudf::test::DeviceBallast tight{context.value, tight_directory, kSelectionHeadroom};
    auto const selected = read_hits(context.value, dataset);
    std::cout << "live_parquet_filtered_read_test: selection_batches=" << selected.selection_batches
              << " payload_batches=" << selected.batches << " refused_batches=" << selected.refused
              << " under "
              << cugeo::geometry::cudf::test::device_memory(context.value).available_bytes
              << " available bytes\n";
    expect_model(selected, expected, plain, "the batched selection returns the model's rows");
    expect(selected.selection_batches > 1 && selected.refused == 0,
           "a filter column whose estimated read exceeds the available bytes is read in "
           "several batches, each fitting");
    expect(selected.info.selected_rows == whole.info.selected_rows &&
               selected.info.row_groups_read == whole.info.row_groups_read &&
               selected.info.row_groups_pruned == whole.info.row_groups_pruned &&
               selected.info.files_read == whole.info.files_read,
           "the batched selection reports the one-batch read's counters");
  }
  ballast.release();
  expect_model(read_hits(context.value, wide), wide_expected,
               [&](std::int64_t row) { return payload_of(row, wide_payload); },
               "the context reads that row group once the bytes are free");
}

// Two files of four 4096-row row groups whose payload is dictionary-encoded
// without size statistics, so a row group's estimated decode is its pages, a
// few hundred KB, while its payload decodes to 16 MiB. Under a ballast leaving
// three of those row groups' decode, the read estimates every marked row group
// to fit at once, is refused by the device memory, and runs again in halves.
// It returns the model's rows and the one-batch read's counters.
void refused(std::filesystem::path const& directory)
{
  constexpr std::int64_t group_rows = 1 << 12;
  constexpr std::int64_t file_rows = 4 * group_rows;
  constexpr std::size_t width = std::size_t{1} << 12;
  Layout const layout{file_rows, group_rows, is_hit, is_null, width, repeated_payload, true};
  auto const dataset = directory / "underestimated";
  std::filesystem::create_directories(dataset);
  write_parquet(dataset / "part.0.parquet", 0, true, layout);
  write_parquet(dataset / "part.1.parquet", file_rows, true, layout);
  std::vector<std::uint64_t> expected;
  for (std::int64_t row = 0; row < 2 * file_rows; ++row)
    if (is_hit(row)) expected.push_back(static_cast<std::uint64_t>(row));
  auto const payload = [](std::int64_t row) { return repeated_payload(row, width); };

  Answer whole;
  {
    Context context;
    whole = read_hits(context.value, dataset);
  }
  expect_model(whole, expected, payload, "the one-batch read returns the model's rows");
  expect(whole.info.row_groups_read == 8 && whole.batches == 1 && whole.refused == 0,
         "an unlimited read decodes every marked row group in one batch");

  Context context{limited()};
  auto const ballast_directory = directory / "underestimated-ballast";
  std::filesystem::create_directories(ballast_directory);
  cugeo::geometry::cudf::test::DeviceBallast ballast{context.value, ballast_directory,
                                            std::uint64_t{48} << 20};
  auto const retried = read_hits(context.value, dataset);
  std::cout << "live_parquet_filtered_read_test: " << retried.refused << " refused and "
            << retried.batches << " batches under "
            << cugeo::geometry::cudf::test::device_memory(context.value).available_bytes
            << " available bytes\n";
  expect_model(retried, expected, payload, "the retried read returns the model's rows");
  expect(retried.refused != 0 && retried.batches > 1,
         "row groups whose decode exceeds their estimate are refused and run again in halves");
  expect(retried.info.source_row_count == whole.info.source_row_count &&
             retried.info.selected_rows == whole.info.selected_rows &&
             retried.info.row_groups_total == whole.info.row_groups_total &&
             retried.info.row_groups_read == whole.info.row_groups_read &&
             retried.info.row_groups_pruned == whole.info.row_groups_pruned &&
             retried.info.files_read == whole.info.files_read,
         "the retried read reports the one-batch read's counters");
}

}

int main(int argc, char** argv)
{
  auto const statistics_only = argc == 2 && std::string_view{argv[1]} == "text_statistics";
  if (argc != 1 && !statistics_only) {
    std::cerr << "usage: live_parquet_filtered_read_test [text_statistics]\n";
    return 1;
  }
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  auto const directory = std::filesystem::temp_directory_path() /
                         ("cugeo_geometry_cudf-filtered-read-" + std::to_string(::getpid()));
  std::filesystem::create_directories(directory);
  if (statistics_only) {
    text_statistics(directory);
    auto diag = diagnostic();
    std::uint64_t freed{};
    require(cugeo_geometry_cudf_io_pinned_cache_trim(0, &freed, &diag), diag);
    std::filesystem::remove_all(directory);
    std::cout << "live_parquet_filtered_read_test: text_statistics ok\n";
    return 0;
  }
  write_parquet(directory / "part.1.parquet", 0);
  write_parquet(directory / "part.2.parquet", kRowsPerFile);
  constexpr std::int64_t dataset_rows = 2 * kRowsPerFile;
  constexpr std::uint64_t row_groups_total = 2 * (kRowsPerFile / kRowGroupRows);

  std::vector<std::uint64_t> expected_rows;
  std::uint64_t expected_groups = 0;
  std::int64_t last_group = -1;
  for (std::int64_t row = 0; row < dataset_rows; ++row) {
    if (!is_hit(row)) continue;
    expected_rows.push_back(static_cast<std::uint64_t>(row));
    if (row / kRowGroupRows != last_group) {
      ++expected_groups;
      last_group = row / kRowGroupRows;
    }
  }
  expect(expected_rows.size() == 8 && expected_groups == 8, "fixture hit layout");

  {
    Context context;
    auto source_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = directory.string();
    source_descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor, &source, &diag), diag);

    std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("name"), bytes("payload"), bytes("key")};

    // Matching rows: exact identity, order, values, and row-group pruning.
    auto hit = read(source, columns, "name", "hit");
    require(hit.status, hit.diag);
    expect(hit.info.source_row_count == static_cast<std::uint64_t>(dataset_rows),
           "dataset row count evidence");
    expect(hit.info.selected_rows == expected_rows.size(), "selected row count");
    expect(hit.info.row_groups_total == row_groups_total, "row group total");
    expect(hit.info.row_groups_read == expected_groups, "only matching row groups are read");
    expect(hit.info.files_read == 2, "both files hold a match");
    auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(hit.table, &table_info, &diag), diag);
    expect(table_info.row_count == expected_rows.size() && table_info.column_count == 3,
           "filtered table shape");
    std::vector<std::uint64_t> rows(expected_rows.size());
    std::uint64_t count = 0;
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(hit.table, rows.data(), rows.size(), &count, &diag),
            diag);
    expect(count == expected_rows.size() && rows == expected_rows,
           "original dataset row ordinals are preserved");
    auto const keys = host_values<std::int64_t>(hit.table, 2);
    auto const names = host_strings(hit.table, 0);
    auto const payloads = host_strings(hit.table, 1);
    for (std::size_t i = 0; i < expected_rows.size(); ++i) {
      auto const row = static_cast<std::int64_t>(expected_rows[i]);
      expect(keys[i] == 7 * row, "gathered key belongs to its source row");
      expect(names[i] == "hit", "gathered filter value");
      expect(payloads[i] == "p" + std::to_string(row), "gathered binary payload");
    }
    // Capacity contract.
    count = 0;
    diag = diagnostic();
    expect(cugeo_geometry_cudf_table_copy_source_rows_host(hit.table, rows.data(), 1, &count, &diag) ==
               CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED &&
               count == expected_rows.size(),
           "short source-row capacity reports the count");
    cugeo_geometry_cudf_table_release(hit.table);

    // A single row group match keeps its row identity in the second file.
    auto single = read(source, columns, "name", "row1523");
    require(single.status, single.diag);
    expect(single.info.selected_rows == 1 && single.info.row_groups_read == 1 &&
               single.info.files_read == 1,
           "single selected row decodes only its file");
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(single.table, rows.data(), rows.size(), &count,
                                              &diag),
            diag);
    expect(count == 1 && rows[0] == 1523, "single source row identity");
    expect(host_values<std::int64_t>(single.table, 2).at(0) == 7 * 1523, "single row key");
    cugeo_geometry_cudf_table_release(single.table);

    // NULL filter values never match; no match reads no projected row group.
    auto none = read(source, columns, "name", "row97");
    require(none.status, none.diag);
    expect(none.info.selected_rows == 0 && none.info.row_groups_read == 0 &&
               none.info.files_read == 1,
           "NULL and absent values select nothing; one file supplies the schema");
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(none.table, &table_info, &diag), diag);
    expect(table_info.row_count == 0 && table_info.column_count == 3, "empty filtered table");
    cugeo_geometry_cudf_table_release(none.table);

    // Malformed filters.
    expect(read(source, {bytes("payload"), bytes("key")}, "name", "hit").status ==
               CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "filter column must be projected");
    expect(read(source, columns, "key", "hit").status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
           "filter column must be text");
    expect(read(source, columns, "name", "hit", 2).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "unknown filter kind");

    // A complete read has no filtered row domain.
    auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    projection.column_count = columns.size();
    projection.columns = columns.data();
    projection.input_id = bytes("complete");
    projection.row_domain_name = bytes("complete-rows");
    cugeo_geometry_cudf_table* complete{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_read(source, &projection, &complete, &diag), diag);
    diag = diagnostic();
    expect(cugeo_geometry_cudf_table_copy_source_rows_host(complete, nullptr, 0, &count, &diag) ==
               CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
           "complete reads have no filtered source rows");
    cugeo_geometry_cudf_table_release(complete);

    // Reads reuse the datasources and footers parsed at open. Rewriting a
    // dataset file afterwards must fail both read paths closed rather than
    // decode pages against the stale footer; a fresh open sees the new file.
    write_parquet(directory / "part.2.parquet", 3 * kRowsPerFile);
    complete = nullptr;
    diag = diagnostic();
    expect(cugeo_geometry_cudf_parquet_source_read(source, &projection, &complete, &diag) ==
                   CUGEO_GEOMETRY_CUDF_IO_ERROR &&
               complete == nullptr,
           "complete read of a rewritten dataset file fails closed");
    auto stale = read(source, columns, "name", "hit");
    expect(stale.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && stale.table == nullptr,
           "filtered read of a rewritten dataset file fails closed");
    cugeo_geometry_cudf_parquet_source_release(source);

    source = nullptr;
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor, &source, &diag), diag);
    auto reopened = read(source, columns, "name", "row3523");
    require(reopened.status, reopened.diag);
    expect(reopened.info.selected_rows == 1 && reopened.info.row_groups_read == 1,
           "reopened source reads the rewritten file");
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(reopened.table, rows.data(), rows.size(), &count,
                                              &diag),
            diag);
    expect(count == 1 && rows[0] == 1523, "rewritten row keeps its dataset ordinal");
    expect(host_values<std::int64_t>(reopened.table, 2).at(0) == 7 * 3523,
           "rewritten row key");
    cugeo_geometry_cudf_table_release(reopened.table);
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  {
    // Four files; only the first and third hold a match. Whole files without
    // a selected row group are not decoded, and the row-group selection of a
    // later file is not shifted by the skipped ones.
    auto const sparse = directory / "sparse";
    std::filesystem::create_directories(sparse);
    for (std::int64_t file = 0; file < 4; ++file)
      write_parquet(sparse / ("part." + std::to_string(file) + ".parquet"), file * kRowsPerFile,
                    file % 2 == 0);
    std::vector<std::uint64_t> sparse_rows;
    std::uint64_t sparse_groups = 0;
    std::int64_t previous_group = -1;
    for (std::int64_t row = 0; row < 4 * kRowsPerFile; ++row) {
      if ((row / kRowsPerFile) % 2 != 0 || !is_hit(row)) continue;
      sparse_rows.push_back(static_cast<std::uint64_t>(row));
      if (row / kRowGroupRows != previous_group) ++sparse_groups;
      previous_group = row / kRowGroupRows;
    }
    expect(sparse_rows.size() == 8 && sparse_groups == 8, "sparse fixture hit layout");
    Context context;
    auto source_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = sparse.string();
    source_descriptor.path = bytes(path);
    cugeo_geometry_cudf_parquet_source* source{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &source_descriptor, &source, &diag), diag);
    std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("name"), bytes("payload"), bytes("key")};
    auto hit = read(source, columns, "name", "hit");
    require(hit.status, hit.diag);
    expect(hit.info.source_row_count == 4 * kRowsPerFile &&
               hit.info.selected_rows == sparse_rows.size() &&
               hit.info.row_groups_total == 4 * (kRowsPerFile / kRowGroupRows) &&
               hit.info.row_groups_read == sparse_groups && hit.info.files_read == 2,
           "sparse match decodes only the files holding it");
    std::vector<std::uint64_t> rows(sparse_rows.size());
    std::uint64_t count = 0;
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(hit.table, rows.data(), rows.size(), &count, &diag),
            diag);
    expect(count == sparse_rows.size() && rows == sparse_rows,
           "sparse match keeps global dataset ordinals");
    auto const keys = host_values<std::int64_t>(hit.table, 2);
    auto const payloads = host_strings(hit.table, 1);
    for (std::size_t i = 0; i < sparse_rows.size(); ++i) {
      auto const row = static_cast<std::int64_t>(sparse_rows[i]);
      expect(keys[i] == 7 * row && payloads[i] == "p" + std::to_string(row),
             "sparse match values belong to their source rows");
    }
    cugeo_geometry_cudf_table_release(hit.table);
    // One match in the last file only.
    auto last = read(source, columns, "name", "row3999");
    require(last.status, last.diag);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_copy_source_rows_host(last.table, rows.data(), rows.size(), &count, &diag),
            diag);
    expect(last.info.files_read == 1 && count == 1 && rows[0] == 3999 &&
               host_values<std::int64_t>(last.table, 2).at(0) == 7 * 3999,
           "a match in the last file alone");
    cugeo_geometry_cudf_table_release(last.table);
    // A file outside the selection that changed after open still fails the
    // read closed.
    std::filesystem::last_write_time(
        sparse / "part.1.parquet",
        std::filesystem::last_write_time(sparse / "part.1.parquet") + std::chrono::seconds{5});
    auto stale = read(source, columns, "name", "hit");
    expect(stale.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && stale.table == nullptr,
           "a changed unselected file fails the filtered read closed");
    cugeo_geometry_cudf_parquet_source_release(source);
  }
  text_edges(directory);
  text_pruned(directory);
  text_skewed_widths(directory);
  text_long_literal(directory);
  text_overstated_sizes(directory);
  text_statistics(directory);
  batches(directory);
  refused(directory);
  std::filesystem::remove_all(directory);
  std::cout << "live_parquet_filtered_read_test: ok\n";
  return 0;
}
