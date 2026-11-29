// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Multi-file GeoParquet 1.1 datasets whose files differ in their column bbox.
//
// argv[1] is tests/fixtures/geoparquet_bbox_dataset; its generate.py writes
// the datasets and expected.inc, the rows and per-file `geo` values pyarrow
// reads from them. A column's bbox describes its own file (GeoParquet 1.1),
// and so do the bounds of a pandas RangeIndex, so files that differ only there
// form one dataset, also when ARROW:schema embeds each file's `geo` and
// `pandas` (pyarrow's and geopandas' layouts): it opens with the agreed
// declaration, keeps each file's own `geo` value under its source index, and
// a complete read and a row-range read across file boundaries return the
// Arrow reader's rows, payloads and NULLs in dataset order. Every other
// declaration difference, malformed `geo` JSON, a Parquet schema difference,
// any other ARROW:schema difference, a malformed `pandas` entry, and an
// ARROW:schema that does not decode refuse the dataset with CUGEO_GEOMETRY_CUDF_IO_ERROR,
// while each file that is valid alone still opens alone.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"

#include "fixtures/geoparquet_bbox_dataset/expected.inc"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace expected = geoparquet_bbox_dataset;

constexpr std::uint64_t kMiB = 1024 * 1024;

void expect(bool condition, std::string const& message)
{
  if (!condition) {
    std::cerr << "live_parquet_source_bbox_dataset_test: " << message << '\n';
    std::exit(1);
  }
}

cugeo_geometry_cudf_bytes bytes(std::string_view value)
{
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

std::string text(cugeo_geometry_cudf_bytes value)
{
  return value.size == 0
             ? std::string{}
             : std::string{reinterpret_cast<char const*>(value.data), value.size};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag,
             std::string const& what)
{
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS, what + ": status " + std::to_string(status) +
                                      ": " + diag.message);
}

using Context = cugeo::geometry::cudf::test::NativeContext;

struct Source final {
  Source(cugeo_geometry_cudf_context* context, std::string const& path)
  {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    descriptor.path = bytes(path);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &value, &diag),
            diag, "open " + path);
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
  ~Table() { cugeo_geometry_cudf_table_release(value); }
  cugeo_geometry_cudf_table* value{};
};

struct Row final {
  std::int64_t id{};
  std::optional<std::string> name;
  std::optional<std::string> geom_hex;
  bool operator==(Row const&) const = default;
};

std::string describe(Row const& row)
{
  return "{" + std::to_string(row.id) + ", " + row.name.value_or("NULL") +
         ", " + row.geom_hex.value_or("NULL") + "}";
}

std::string hex(std::string_view value)
{
  static constexpr char digits[] = "0123456789abcdef";
  std::string result;
  for (auto const byte : value) {
    result.push_back(digits[static_cast<unsigned char>(byte) >> 4]);
    result.push_back(digits[static_cast<unsigned char>(byte) & 15]);
  }
  return result;
}

template <class T>
std::vector<T> copy_to_host(void const* device, std::uint64_t count,
                            cudaStream_t stream)
{
  std::vector<T> host(count);
  if (count == 0) return host;
  expect(device != nullptr &&
             cudaMemcpyAsync(host.data(), device, count * sizeof(T),
                             cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
             cudaStreamSynchronize(stream) == cudaSuccess,
         "device to host copy");
  return host;
}

struct HostColumn final {
  std::vector<bool> valid;
  std::vector<std::int64_t> integers;
  std::vector<std::string> strings;
};

HostColumn read_column(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                       std::uint64_t rows, bool variable_width)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag,
          "borrow column");
  expect(view.row_count == rows, "borrowed column row count");
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  HostColumn column;
  column.valid.assign(rows, true);
  auto const& validity = view.validity;
  if (validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    auto const mask = copy_to_host<std::uint8_t>(validity.data,
                                                 validity.byte_length, stream);
    for (std::uint64_t row = 0; row < rows; ++row) {
      auto const bit = validity.bit_offset + row;
      expect(bit / 8 < mask.size(), "validity bitmap covers every row");
      column.valid[row] = (mask[bit / 8] >> (bit % 8)) & 1u;
    }
  } else if (validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW) {
    auto const mask = copy_to_host<std::uint8_t>(validity.data,
                                                 validity.byte_length, stream);
    expect(mask.size() >= validity.bit_offset + rows,
           "validity bytes cover every row");
    for (std::uint64_t row = 0; row < rows; ++row)
      column.valid[row] = mask[validity.bit_offset + row] != 0;
  } else {
    expect(validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
           "known validity encoding");
  }
  if (!variable_width) {
    expect(view.values_bytes >= rows * sizeof(std::int64_t), "Int64 values");
    column.integers = copy_to_host<std::int64_t>(view.values, rows, stream);
    return column;
  }
  expect(view.offset_width == sizeof(std::int32_t) &&
             view.offsets_bytes == (rows + 1) * sizeof(std::int32_t),
         "Int32 offsets");
  auto const offsets = copy_to_host<std::int32_t>(view.offsets, rows + 1, stream);
  auto const chars = copy_to_host<char>(view.chars, view.chars_bytes, stream);
  for (std::uint64_t row = 0; row < rows; ++row) {
    expect(offsets[row] >= 0 && offsets[row] <= offsets[row + 1] &&
               static_cast<std::uint64_t>(offsets[row + 1]) <= chars.size(),
           "offsets address the chars");
    column.strings.emplace_back(chars.data() + offsets[row],
                                chars.data() + offsets[row + 1]);
  }
  return column;
}

// Projection order: id, name, geom.
std::vector<Row> read_rows(cugeo_geometry_cudf_table* table)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, "table info");
  expect(info.column_count == 3, "projected column count");
  auto const rows = info.row_count;
  auto const id = read_column(table, 0, rows, false);
  auto const name = read_column(table, 1, rows, true);
  auto const geom = read_column(table, 2, rows, true);
  std::vector<Row> result(rows);
  for (std::uint64_t row = 0; row < rows; ++row) {
    expect(id.valid[row], "id is never NULL");
    result[row].id = id.integers[row];
    if (name.valid[row]) result[row].name = name.strings[row];
    if (geom.valid[row]) result[row].geom_hex = hex(geom.strings[row]);
  }
  return result;
}

std::vector<Row> expected_rows(expected::Valid const& dataset, std::size_t first,
                               std::size_t count)
{
  expect(first + count <= dataset.row_count, "expected row range");
  std::vector<Row> result;
  for (std::size_t index = first; index < first + count; ++index) {
    auto const& row = dataset.rows[index];
    Row value;
    value.id = row.id;
    if (row.name != nullptr) value.name = row.name;
    if (row.geom_hex != nullptr) value.geom_hex = row.geom_hex;
    result.push_back(std::move(value));
  }
  return result;
}

void expect_rows(std::vector<Row> const& actual, std::vector<Row> const& wanted,
                 std::string const& what)
{
  expect(actual.size() == wanted.size(),
         what + ": " + std::to_string(actual.size()) + " rows, expected " +
             std::to_string(wanted.size()));
  for (std::size_t row = 0; row < wanted.size(); ++row)
    expect(actual[row] == wanted[row], what + ": row " + std::to_string(row) +
                                           " is " + describe(actual[row]) +
                                           ", expected " + describe(wanted[row]));
}

// Every file's `geo` value, indexed by source index, from metadata entries
// read by `entry` (the source's or a table's).
template <class Entry>
void expect_per_file_geo(expected::Valid const& dataset, std::uint64_t count,
                         Entry entry, std::string const& what)
{
  auto const files = dataset.file_count;
  std::vector<std::optional<std::string>> geo(files);
  for (std::uint64_t ordinal = 0; ordinal < count; ++ordinal) {
    auto const value = entry(ordinal);
    expect(value.source_index < files, what + ": source index in range");
    if (text(value.key) != "geo") continue;
    expect(!geo[value.source_index].has_value(), what + ": one geo per file");
    geo[value.source_index] = text(value.value);
  }
  for (std::size_t file = 0; file < files; ++file)
    expect(geo[file] == std::string{dataset.geo[file]},
           what + ": file " + std::to_string(file) + " keeps its own geo");
}

struct Projection final {
  explicit Projection(char const* geometry)
      : names{bytes("id"), bytes("name"), bytes(geometry)}
  {
    value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
    value.column_count = names.size();
    value.columns = names.data();
    value.input_id = bytes("bbox-dataset");
    value.row_domain_name = bytes("bbox-dataset-rows");
  }
  std::vector<cugeo_geometry_cudf_bytes> names;
  cugeo_geometry_cudf_parquet_projection value{};
};

void check_valid(cugeo_geometry_cudf_context* context, std::filesystem::path const& root,
                 expected::Valid const& dataset)
{
  std::string const name{dataset.directory};
  Source source{context, (root / dataset.directory).string()};
  auto const rows = dataset.row_count;
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source.value, &info, &diag), diag,
          name + ": source info");
  expect(info.row_count == rows, name + ": dataset row count");
  expect_per_file_geo(
      dataset, info.metadata_count,
      [&](std::uint64_t ordinal) {
        auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_metadata_info);
        auto entry = diagnostic();
        require(cugeo_geometry_cudf_parquet_source_get_metadata(source.value, ordinal, &value,
                                                  &entry),
                entry, name + ": source metadata");
        return value;
      },
      name + ": source metadata");

  bool found{};
  for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source.value, ordinal, &column,
                                                 &diag),
            diag, name + ": column info");
    if (text(column.name) != dataset.geometry) continue;
    found = true;
    expect(column.is_geometry == 1 && text(column.geometry_encoding) == "WKB" &&
               column.geometry_family_mask ==
                   (CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON) &&
               column.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY &&
               column.geometry_edges == CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR &&
               column.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT &&
               column.bbox_prunable == (dataset.covering ? 1 : 0),
           name + ": the geometry column carries the dataset's declaration");
  }
  expect(found, name + ": geometry column");

  Projection projection{dataset.geometry};
  Table complete;
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection.value,
                                    &complete.value, &diag),
          diag, name + ": complete read");
  expect_rows(read_rows(complete.value), expected_rows(dataset, 0, rows),
              name + ": complete read");
  auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(complete.value, &table_info, &diag), diag,
          name + ": table info");
  expect_per_file_geo(
      dataset, table_info.metadata_count,
      [&](std::uint64_t ordinal) {
        auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_metadata_info);
        auto entry = diagnostic();
        require(cugeo_geometry_cudf_table_get_metadata(complete.value, ordinal, &value, &entry),
                entry, name + ": table metadata");
        return value;
      },
      name + ": table metadata");

  auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  range.first_row = dataset.range_first;
  range.row_count = dataset.range_count;
  auto range_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
  Table ranged;
  diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read_rows(source.value, &projection.value, &range,
                                         &ranged.value, &range_info, &diag),
          diag, name + ": row-range read");
  expect_rows(read_rows(ranged.value),
              expected_rows(dataset, dataset.range_first, dataset.range_count),
              name + ": row-range read");
}

cugeo_geometry_cudf_status open_status(cugeo_geometry_cudf_context* context, std::filesystem::path const& path)
{
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
  auto const value = path.string();
  descriptor.path = bytes(value);
  cugeo_geometry_cudf_parquet_source* source{};
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_parquet_source_open(context, &descriptor, &source, &diag);
  expect((status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (source != nullptr),
         "a source is published only on success");
  cugeo_geometry_cudf_parquet_source_release(source);
  return status;
}

void check_refused(cugeo_geometry_cudf_context* context, std::filesystem::path const& root)
{
  for (auto const& dataset : expected::kRefused) {
    auto const directory = root / dataset.directory;
    auto const status = open_status(context, directory);
    expect(status == CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string{dataset.directory} +
                                         ": dataset open status " +
                                         std::to_string(status));
    expect(open_status(context, directory / "part-0.parquet") == CUGEO_GEOMETRY_CUDF_SUCCESS,
           std::string{dataset.directory} + ": first file opens alone");
    auto const second = open_status(context, directory / "part-1.parquet");
    expect(second == (dataset.second_opens_alone ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_IO_ERROR),
           std::string{dataset.directory} + ": second file alone status " +
               std::to_string(second));
  }
}

// Fails closed on a dataset directory that expected.inc does not list.
void check_listed(std::filesystem::path const& root)
{
  std::set<std::string> listed;
  for (auto const& dataset : expected::kValid) listed.insert(dataset.directory);
  for (auto const& dataset : expected::kRefused) listed.insert(dataset.directory);
  std::set<std::string> present;
  for (auto const& entry : std::filesystem::directory_iterator{root})
    if (entry.is_directory() && entry.path().filename() != "__pycache__")
      present.insert(entry.path().filename().string());
  expect(present == listed, "every fixture dataset is listed in expected.inc");
}

}

int main(int argc, char** argv)
{
  expect(argc == 2, "usage: live_parquet_source_bbox_dataset_test <fixture dir>");
  std::filesystem::path const root{argv[1]};
  check_listed(root);
  {
    Context context{{.maximum_rows = 1'000'000,
                     .input_device_bytes = 64 * kMiB,
                     .spatial_device_bytes = 16 * kMiB}};
    for (auto const& dataset : expected::kValid)
      check_valid(context.value, root, dataset);
    check_refused(context.value, root);
  }
  std::cout << "live_parquet_source_bbox_dataset_test: ok\n";
  return 0;
}
