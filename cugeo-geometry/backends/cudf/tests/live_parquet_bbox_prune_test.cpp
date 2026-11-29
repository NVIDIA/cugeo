// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GeoParquet row-group bbox pruning through cugeo_geometry_cudf_parquet_source_read_filtered.
//
// Writes GeoParquet 1.1 datasets whose row groups occupy disjoint x ranges,
// with a covering bbox struct and a native point-encoded column, then checks
// that a bbox prune decodes only row groups the column-chunk statistics cannot
// exclude, keeps every selected row's original dataset ordinal, composes with
// a text or integer filter, and keeps row groups whose statistics are missing
// or partial. Under a context limit whose available device bytes, after a
// ballast, hold a few of a larger dataset's kept row groups, a prune decodes
// them in several batches and returns the rows and counters of the unlimited
// read (api.h cugeo_geometry_cudf_parquet_source_read_filtered).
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
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::download;
using cugeo::geometry::cudf::test::producer_stream;

constexpr std::int64_t kRowsPerFile = 500;
constexpr std::int64_t kRowGroupRows = 100;
constexpr std::int64_t kGroupsPerFile = kRowsPerFile / kRowGroupRows;

void expect(bool condition, char const* message)
{
  if (!condition) {
    std::cerr << "live_parquet_bbox_prune_test: " << message << '\n';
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

// Row r (dataset ordinal) is the point (r, r / 2). Every row group of 100 rows
// therefore covers x in [100 g, 100 g + 99]. Its name is "hit" when
// r % 50 == 7, otherwise "row<r>"; its key is r.
double x_of(std::int64_t row) { return static_cast<double>(row); }
double y_of(std::int64_t row) { return static_cast<double>(row) / 2.0; }
bool is_hit(std::int64_t row) { return row % 50 == 7; }

std::string point_wkb(double x, double y)
{
  std::string wkb(21, '\0');
  wkb[0] = 1;  // little endian
  std::uint32_t const type = 1;
  std::memcpy(wkb.data() + 1, &type, 4);
  std::memcpy(wkb.data() + 5, &x, 8);
  std::memcpy(wkb.data() + 13, &y, 8);
  return wkb;
}

rmm::device_buffer validity(std::vector<bool> const& valid, std::size_t& nulls)
{
  std::vector<std::uint32_t> mask((valid.size() + 31) / 32, 0);
  nulls = 0;
  for (std::size_t i = 0; i < valid.size(); ++i) {
    if (valid[i]) mask[i / 32] |= 1u << (i % 32);
    else ++nulls;
  }
  if (nulls == 0) return {};
  return rmm::device_buffer{mask.data(), mask.size() * sizeof(std::uint32_t),
                            ::cudf::get_default_stream()};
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
  rmm::device_buffer offset_buffer{offsets.data(), offsets.size() * sizeof(std::int32_t), stream};
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(offsets.size()),
      std::move(offset_buffer), rmm::device_buffer{}, 0);
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column), std::move(char_buffer), 0,
                                   rmm::device_buffer{});
}

template <class T>
std::unique_ptr<::cudf::column> fixed(::cudf::type_id type, std::vector<T> const& values,
                                    std::vector<bool> const& valid)
{
  std::size_t nulls{};
  auto mask = validity(valid, nulls);
  rmm::device_buffer data{values.data(), values.size() * sizeof(T), ::cudf::get_default_stream()};
  return std::make_unique<::cudf::column>(::cudf::data_type{type},
                                        static_cast<::cudf::size_type>(values.size()),
                                        std::move(data), std::move(mask),
                                        static_cast<::cudf::size_type>(nulls));
}

std::string const kCovering =
    R"("covering":{"bbox":{"xmin":["bbox","xmin"],"ymin":["bbox","ymin"],)"
    R"("xmax":["bbox","xmax"],"ymax":["bbox","ymax"]}})";

std::string geo_metadata(std::string const& geometry_extra, std::string const& point_extra = "")
{
  return R"({"version":"1.1.0","primary_column":"geometry","columns":{)"
         R"("geometry":{"encoding":"WKB","geometry_types":["Point"])" +
         geometry_extra + R"(},"pt":{"encoding":"point","geometry_types":["Point"])" +
         point_extra + "}}}";
}

struct FileOptions final {
  bool statistics{true};
  std::string geo;
  // Rows [0, null_rows) of the file have a NULL geometry, bbox and point.
  std::int64_t null_rows{};
  // An empty file holds the schema and no row.
  bool empty{};
  std::int64_t rows{kRowsPerFile};
  std::int64_t group_rows{kRowGroupRows};
};

void write_parquet(std::filesystem::path const& path, std::int64_t first_row,
                   FileOptions const& file)
{
  std::vector<std::int64_t> keys;
  std::vector<std::string> names, wkbs;
  std::vector<double> xs, ys;
  std::vector<bool> valid;
  auto const file_rows = file.empty ? std::int64_t{0} : file.rows;
  for (std::int64_t i = 0; i < file_rows; ++i) {
    auto const row = first_row + i;
    keys.push_back(row);
    names.push_back(is_hit(row) ? "hit" : "row" + std::to_string(row));
    wkbs.push_back(point_wkb(x_of(row), y_of(row)));
    xs.push_back(x_of(row));
    ys.push_back(y_of(row));
    valid.push_back(i >= file.null_rows);
  }
  std::vector<bool> const all(keys.size(), true);
  auto const rows = static_cast<::cudf::size_type>(keys.size());
  auto struct_of = [&](std::vector<std::vector<double> const*> const& leaves) {
    std::vector<std::unique_ptr<::cudf::column>> children;
    for (auto const* leaf : leaves)
      children.push_back(fixed(::cudf::type_id::FLOAT64, *leaf, valid));
    std::size_t nulls{};
    auto mask = validity(valid, nulls);
    return ::cudf::make_structs_column(rows, std::move(children),
                                     static_cast<::cudf::size_type>(nulls), std::move(mask));
  };
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(fixed(::cudf::type_id::INT64, keys, all));
  columns.push_back(strings(names));
  auto geometry = strings(wkbs);
  {
    std::size_t nulls{};
    auto mask = validity(valid, nulls);
    geometry->set_null_mask(std::move(mask), static_cast<::cudf::size_type>(nulls));
  }
  columns.push_back(std::move(geometry));
  columns.push_back(struct_of({&xs, &ys, &xs, &ys}));
  columns.push_back(struct_of({&xs, &ys}));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("name").set_nullability(false);
  metadata.column_metadata[2].set_name("geometry").set_nullability(true).set_output_as_binary(
      true);
  auto& bbox = metadata.column_metadata[3].set_name("bbox").set_nullability(true);
  bbox.child(0).set_name("xmin");
  bbox.child(1).set_name("ymin");
  bbox.child(2).set_name("xmax");
  bbox.child(3).set_name("ymax");
  auto& point = metadata.column_metadata[4].set_name("pt").set_nullability(true);
  point.child(0).set_name("x");
  point.child(1).set_name("y");
  // One chunked write per row group: libcudf clamps small row_group_size_rows.
  auto options =
      ::cudf::io::chunked_parquet_writer_options::builder(::cudf::io::sink_info{path.string()})
          .metadata(std::move(metadata))
          .key_value_metadata({{{"geo", file.geo}}})
          .stats_level(file.statistics ? ::cudf::io::statistics_freq::STATISTICS_ROWGROUP
                                       : ::cudf::io::statistics_freq::STATISTICS_NONE)
          .build();
  ::cudf::io::chunked_parquet_writer writer{options};
  if (file.empty) writer.write(table.view());
  for (std::int64_t begin = 0; begin < file_rows; begin += file.group_rows) {
    auto const slice = ::cudf::slice(
        table.view(), {static_cast<::cudf::size_type>(begin),
                       static_cast<::cudf::size_type>(begin + file.group_rows)});
    writer.write(slice.front());
  }
  writer.close();
}

using Context = cugeo::geometry::cudf::test::NativeContext;

struct Source final {
  Source(Context const& context, std::filesystem::path const& directory)
  {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const path = directory.string();
    descriptor.path = bytes(path);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &value, &diag), diag);
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_parquet_source_release(value); }
  cugeo_geometry_cudf_parquet_source* value{};
};

struct Envelope final {
  double xmin, ymin, xmax, ymax;
};

struct Filtered final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_parquet_filtered_read_info info{};
  cugeo_geometry_cudf_diagnostic diag{};
  std::vector<std::uint64_t> rows;
  std::vector<std::int64_t> keys;
  // The read returned a complete table with no row domain (a prune alone
  // that pruned nothing).
  bool complete{};
};

std::vector<std::int64_t> host_keys(cugeo_geometry_cudf_table* table)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag);
  return download<std::int64_t>(view.values, view.row_count, producer_stream(view));
}

bool bbox_prunable(Source const& source, std::string_view name)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source.value, &info, &diag), diag);
  for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source.value, ordinal, &column, &diag), diag);
    if (std::string_view{reinterpret_cast<char const*>(column.name.data), column.name.size} ==
        name)
      return column.bbox_prunable == 1;
  }
  expect(false, "column info");
  return false;
}

// Reads key (and name) under an optional text filter on name or integer
// filter on key, and an optional prune. On success the table is consumed into
// rows/keys and released.
Filtered read(Source const& source, std::string_view prune_column, Envelope envelope,
              std::string_view literal = {},
              std::uint32_t prune = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX,
              std::optional<std::int64_t> key = {})
{
  std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("key"), bytes("name")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.data();
  projection.input_id = bytes("pruned");
  projection.row_domain_name = bytes("pruned-rows");
  auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
  if (!literal.empty()) {
    filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL;
    filter.column = bytes("name");
    filter.literal = bytes(literal);
  }
  if (key) {
    filter.kind = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL;
    filter.column = bytes("key");
    filter.integer_literal = *key;
  }
  filter.prune = prune;
  filter.prune_column = bytes(prune_column);
  filter.prune_xmin = envelope.xmin;
  filter.prune_ymin = envelope.ymin;
  filter.prune_xmax = envelope.xmax;
  filter.prune_ymax = envelope.ymax;
  Filtered result;
  result.info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
  result.diag = diagnostic();
  result.status = cugeo_geometry_cudf_parquet_source_read_filtered(source.value, &projection, &filter,
                                                     &result.table, &result.info, &result.diag);
  if (result.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return result;
  result.rows.resize(result.info.selected_rows);
  std::uint64_t count{};
  auto diag = diagnostic();
  auto const copied = cugeo_geometry_cudf_table_copy_source_rows_host(result.table, result.rows.data(),
                                                        result.rows.size(), &count, &diag);
  if (copied == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH) {
    // A complete table: every dataset row in order.
    result.complete = true;
    for (std::uint64_t row = 0; row < result.rows.size(); ++row) result.rows[row] = row;
  } else {
    require(copied, diag);
    expect(count == result.info.selected_rows, "source row count");
  }
  result.keys = host_keys(result.table);
  cugeo_geometry_cudf_table_release(result.table);
  result.table = nullptr;
  return result;
}

// Expected selection: rows of the dataset whose row group is not in `pruned`
// (global row-group indexes), optionally restricted to hits.
std::vector<std::uint64_t> expected_rows(std::int64_t dataset_rows,
                                         std::vector<std::int64_t> const& pruned, bool hits)
{
  std::vector<std::uint64_t> rows;
  for (std::int64_t row = 0; row < dataset_rows; ++row) {
    auto const group = row / kRowGroupRows;
    if (std::find(pruned.begin(), pruned.end(), group) != pruned.end()) continue;
    if (hits && !is_hit(row)) continue;
    rows.push_back(static_cast<std::uint64_t>(row));
  }
  return rows;
}

void expect_selection(Filtered const& result, std::int64_t dataset_rows,
                      std::vector<std::int64_t> const& pruned, bool hits,
                      std::uint64_t groups_read, char const* message)
{
  if (result.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::cerr << message << ": status " << result.status << ": " << result.diag.message << '\n';
    std::exit(1);
  }
  auto const rows = expected_rows(dataset_rows, pruned, hits);
  auto const groups_total = static_cast<std::uint64_t>(dataset_rows / kRowGroupRows);
  // Only files holding a selected row are decoded (a complete read decodes
  // every file; selecting nothing still reads one file for the schema).
  std::uint64_t files_read = 0;
  if (!hits && pruned.empty()) {
    files_read = static_cast<std::uint64_t>(dataset_rows / kRowsPerFile);
  } else {
    std::int64_t last_file = -1;
    for (auto const row : rows) {
      auto const file = static_cast<std::int64_t>(row) / kRowsPerFile;
      if (file != last_file) ++files_read;
      last_file = file;
    }
    files_read = std::max<std::uint64_t>(files_read, 1);
  }
  bool ok = result.info.source_row_count == static_cast<std::uint64_t>(dataset_rows) &&
            result.info.row_groups_total == groups_total &&
            result.info.row_groups_pruned == pruned.size() &&
            result.info.row_groups_read == groups_read &&
            result.info.files_read == files_read &&
            result.info.selected_rows == rows.size() && result.rows == rows &&
            result.keys.size() == rows.size() &&
            // Exactly a prune alone that prunes nothing is a complete read.
            result.complete == (!hits && pruned.empty());
  for (std::size_t i = 0; ok && i < rows.size(); ++i)
    ok = result.keys[i] == static_cast<std::int64_t>(rows[i]);
  if (!ok) {
    std::cerr << message << ": pruned " << result.info.row_groups_pruned << " read "
              << result.info.row_groups_read << " selected " << result.info.selected_rows
              << " files " << result.info.files_read << " (expected pruned " << pruned.size()
              << " read " << groups_read << " selected " << rows.size() << " files "
              << files_read << ") complete " << result.complete << "\n";
    std::exit(1);
  }
}

// An integer filter on key composed with a prune: key equals the dataset row,
// so the selection is {key} when its row group survives the prune, and the
// key's statistics prune every other surviving row group.
void expect_key_selection(Filtered const& result, std::vector<std::uint64_t> const& rows,
                          std::uint64_t pruned, char const* message)
{
  if (result.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::cerr << message << ": status " << result.status << ": " << result.diag.message << '\n';
    std::exit(1);
  }
  bool const ok = result.info.row_groups_pruned == pruned &&
                  result.info.row_groups_read == rows.size() && result.info.files_read == 1 &&
                  !result.complete && result.rows == rows &&
                  result.keys.size() == rows.size() &&
                  std::equal(rows.begin(), rows.end(), result.keys.begin(),
                             [](std::uint64_t row, std::int64_t key) {
                               return key == static_cast<std::int64_t>(row);
                             });
  if (!ok) {
    std::cerr << message << ": pruned " << result.info.row_groups_pruned << " read "
              << result.info.row_groups_read << " selected " << result.info.selected_rows
              << " first row " << (result.rows.empty() ? -1 : std::int64_t(result.rows[0]))
              << " first key " << (result.keys.empty() ? -1 : result.keys[0])
              << " (expected pruned " << pruned << " selected " << rows.size() << ")\n";
    std::exit(1);
  }
}

std::filesystem::path dataset(std::filesystem::path const& root, std::string const& name,
                              FileOptions const& first, FileOptions const& second)
{
  auto const directory = root / name;
  std::filesystem::create_directories(directory);
  write_parquet(directory / "part.1.parquet", 0, first);
  write_parquet(directory / "part.2.parquet", kRowsPerFile, second);
  return directory;
}

// Two files of four 65536-row row groups under an envelope that keeps the
// middle four: the prune alone, read by an unlimited context and by one whose
// available device bytes, after a ballast, hold a few of those row groups'
// estimated decode. Both return every row of the kept row groups in dataset
// order with its key, and the same counters; the limited read decodes in
// several batches (the documented parquet_filtered_read profile event).
void batched(std::filesystem::path const& root, std::string const& geo)
{
  constexpr std::int64_t group_rows = 1 << 16;
  constexpr std::int64_t file_rows = 4 * group_rows;
  auto const directory = root / "batched";
  std::filesystem::create_directories(directory);
  FileOptions const options{true, geo, 0, false, file_rows, group_rows};
  write_parquet(directory / "part.1.parquet", 0, options);
  write_parquet(directory / "part.2.parquet", file_rows, options);
  // x in [2 g, 6 g - 1] for g = group_rows: row groups 2 to 5.
  Envelope const kept{2.0 * group_rows, -1.0e9, 6.0 * group_rows - 1.0, 1.0e9};
  std::vector<std::uint64_t> rows;
  for (auto row = 2 * group_rows; row < 6 * group_rows; ++row)
    rows.push_back(static_cast<std::uint64_t>(row));
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  // The read and its decode batches.
  auto const profiled = [&](Context const& context, std::string const& log) {
    Source source{context, directory};
    Filtered result;
    auto const events = cugeo::geometry::cudf::test::profile_events(
        root / log, "parquet_filtered_read", [&] { result = read(source, "geometry", kept); });
    if (result.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      std::cerr << log << ": status " << result.status << ": " << result.diag.message << '\n';
      std::exit(1);
    }
    expect(events.size() == 1, "a filtered read writes one parquet_filtered_read event");
    return std::pair{result, cugeo::geometry::cudf::test::profile_field(events.front(), "batches")};
  };
  auto const expect_kept = [&](Filtered const& result, char const* message) {
    expect(!result.complete && result.rows == rows && result.keys.size() == rows.size() &&
               std::equal(rows.begin(), rows.end(), result.keys.begin(),
                          [](std::uint64_t row, std::int64_t key) {
                            return key == static_cast<std::int64_t>(row);
                          }) &&
               result.info.row_groups_pruned == 4 && result.info.row_groups_read == 4 &&
               result.info.files_read == 2,
           message);
  };
  Context unlimited;
  auto const [whole, whole_batches] = profiled(unlimited, "whole.log");
  expect_kept(whole, "the unlimited prune returns every row of the kept row groups");
  expect(whole_batches == 1, "an unlimited prune decodes its kept row groups in one batch");

  Context context{{.maximum_rows = 1 << 23,
                   .input_device_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES,
                   .device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES}};
  auto const ballast_directory = root / "batched-ballast";
  std::filesystem::create_directories(ballast_directory);
  cugeo::geometry::cudf::test::DeviceBallast ballast{context.value, ballast_directory,
                                            std::uint64_t{12} << 20};
  auto const [limited, limited_batches] = profiled(context, "batched.log");
  ::unsetenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  std::cout << "live_parquet_bbox_prune_test: " << limited_batches
            << " batches under a ballast\n";
  expect(limited_batches > 1, "kept row groups over the available bytes decode in several batches");
  expect_kept(limited, "the batched prune returns every row of the kept row groups");
  expect(limited.info.source_row_count == whole.info.source_row_count &&
             limited.info.selected_rows == whole.info.selected_rows &&
             limited.info.row_groups_total == whole.info.row_groups_total &&
             limited.info.row_groups_read == whole.info.row_groups_read &&
             limited.info.row_groups_pruned == whole.info.row_groups_pruned &&
             limited.info.files_read == whole.info.files_read,
         "the batched prune reports the unlimited read's counters");
}

}

int main()
{
  auto const root = std::filesystem::temp_directory_path() /
                    ("cugeo_geometry_cudf-bbox-prune-" + std::to_string(::getpid()));
  std::filesystem::create_directories(root);
  constexpr std::int64_t dataset_rows = 2 * kRowsPerFile;
  auto const covered = geo_metadata("," + kCovering);
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  // x in [250, 449.5] overlaps row groups 2, 3 and 4 only.
  Envelope const middle{250.0, -1.0e9, 449.5, 1.0e9};
  std::vector<std::int64_t> const outside_middle{0, 1, 5, 6, 7, 8, 9};
  Envelope const nowhere{5000.0, 5000.0, 6000.0, 6000.0};
  std::vector<std::int64_t> const all_groups{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  {
    Context context;

    // Complete statistics with a covering and a native point column.
    FileOptions const stats{true, covered};
    Source source{context, dataset(root, "complete", stats, stats)};
    expect_selection(read(source, "geometry", middle), dataset_rows, outside_middle, false, 3,
                     "covering prune");
    expect_selection(read(source, "pt", middle), dataset_rows, outside_middle, false, 3,
                     "native point prune");
    expect_selection(read(source, "geometry", middle, "hit"), dataset_rows, outside_middle,
                     true, 3, "covering prune intersects the text filter");
    expect_selection(read(source, "geometry", nowhere), dataset_rows, all_groups, false, 0,
                     "disjoint envelope prunes every row group");
    expect_selection(read(source, "geometry", nowhere, "hit"), dataset_rows, all_groups, true,
                     0, "disjoint envelope with a text filter reads nothing");
    // Touching the last x of row group 0 and the first x of row group 2 keeps
    // both; row group 1 lies strictly between and is kept too.
    expect_selection(read(source, "geometry", {99.0, 0.0, 200.0, 1.0e9}), dataset_rows,
                     {3, 4, 5, 6, 7, 8, 9}, false, 3, "touching bounds keep the group");
    // The y axis prunes independently: y = r / 2, so y in [100, 149.5] is
    // rows 200..299, row group 2 only.
    expect_selection(read(source, "geometry", {-1.0e9, 100.0, 1.0e9, 149.5}), dataset_rows,
                     {0, 1, 3, 4, 5, 6, 7, 8, 9}, false, 1, "y bounds prune");
    // An integer filter composes with the prune. x in [720, 830] keeps row
    // groups 7 and 8, both in the second file; the key's statistics drop 7.
    Envelope const second_file{720.0, -1.0e9, 830.0, 1.0e9};
    expect_key_selection(read(source, "geometry", second_file, {}, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX,
                              815),
                         {815}, 9, "prune with an integer filter in the second file");
    expect_key_selection(read(source, "geometry", middle, {}, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX, 815),
                         {}, 10, "prune with an integer filter outside the kept row groups");
    // A text filter without a prune is unchanged.
    expect_selection(read(source, "", {0, 0, 0, 0}, "hit", CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE),
                     dataset_rows, {}, true, 10, "text filter without a prune");

    // Rejected requests.
    expect(read(source, "key", middle).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "a non-geometry prune column is rejected");
    expect(read(source, "missing", middle).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "a missing prune column is rejected");
    expect(read(source, "", middle).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "an empty prune column is rejected");
    expect(read(source, "geometry", {nan, 0, 1, 1}).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "a NaN envelope is rejected");
    expect(read(source, "geometry", {2, 0, 1, 1}).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "an inverted envelope is rejected");
    expect(read(source, "geometry", middle, {}, CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE).status ==
               CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "an empty row selection is rejected");
    expect(read(source, "geometry", middle, {}, 2).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
           "an unknown prune kind is rejected");
  }
  {
    Context context;
    // No statistics at all: nothing is pruned.
    FileOptions const bare{false, covered};
    Source missing{context, dataset(root, "missing", bare, bare)};
    expect_selection(read(missing, "geometry", nowhere), dataset_rows, {}, false, 10,
                     "missing statistics keep every row group");
    expect_selection(read(missing, "pt", nowhere, "hit"), dataset_rows, {}, true, 10,
                     "missing point statistics keep every row group");

    // Partial statistics across the dataset: only the file with statistics
    // prunes.
    Source partial{context, dataset(root, "partial", {true, covered}, bare)};
    expect_selection(read(partial, "geometry", nowhere), dataset_rows, {0, 1, 2, 3, 4}, false,
                     5, "row groups without statistics are kept");

    // A covering with one unknown leaf has partial bounds: nothing is pruned.
    auto const broken = geo_metadata(
        R"(,"covering":{"bbox":{"xmin":["bbox","xmin"],"ymin":["bbox","ymin"],)"
        R"("xmax":["bbox","zmax"],"ymax":["bbox","ymax"]}})");
    Source leaf{context, dataset(root, "leaf", {true, broken}, {true, broken})};
    expect_selection(read(leaf, "geometry", nowhere), dataset_rows, {}, false, 10,
                     "a covering with a missing leaf keeps every row group");

    // No covering: the WKB column has no bounds; the point column still does.
    auto const uncovered = geo_metadata("");
    Source plain{context, dataset(root, "plain", {true, uncovered}, {true, uncovered})};
    expect_selection(read(plain, "geometry", nowhere), dataset_rows, {}, false, 10,
                     "a WKB column without a covering keeps every row group");
    expect_selection(read(plain, "pt", nowhere), dataset_rows, all_groups, false, 0,
                     "the point column prunes without a covering");

    // Spherical edges never prune.
    auto const spherical =
        geo_metadata(R"(,"edges":"spherical",)" + kCovering, R"(,"edges":"spherical")");
    Source sphere{context, dataset(root, "sphere", {true, spherical}, {true, spherical})};
    expect_selection(read(sphere, "geometry", nowhere), dataset_rows, {}, false, 10,
                     "spherical covering keeps every row group");
    expect_selection(read(sphere, "pt", nowhere), dataset_rows, {}, false, 10,
                     "spherical point column keeps every row group");

    // Malformed optimization metadata disables pruning of that column
    // without failing the open; the point column is unaffected.
    for (auto const& extra : {std::string{R"(,"edges":null,)"} + kCovering,
                              std::string{R"(,"edges":5,)"} + kCovering,
                              std::string{R"(,"edges":["planar"],)"} + kCovering,
                              std::string{R"(,"covering":null)"},
                              std::string{R"(,"covering":{"bbox":null})"},
                              std::string{R"(,"covering":{"bbox":{"xmin":"bbox",)"
                                          R"("ymin":["bbox","ymin"],"xmax":["bbox","xmax"],)"
                                          R"("ymax":["bbox","ymax"]}})"},
                              std::string{R"(,"covering":{"bbox":{"xmin":["bbox",1],)"
                                          R"("ymin":["bbox","ymin"],"xmax":["bbox","xmax"],)"
                                          R"("ymax":["bbox","ymax"]}})"},
                              std::string{R"(,"covering":{"bbox":{"xmin":["bbox","xmin"],)"
                                          R"("xmin":["bbox","xmin"],"ymin":["bbox","ymin"],)"
                                          R"("xmax":["bbox","xmax"],"ymax":["bbox","ymax"]}})"}}) {
      static int index = 0;
      auto const geo = geo_metadata(extra);
      FileOptions const options{true, geo};
      Source malformed{context,
                       dataset(root, "malformed-" + std::to_string(index++), options, options)};
      expect(!bbox_prunable(malformed, "geometry"), "malformed metadata is not prunable");
      expect(bbox_prunable(malformed, "pt"), "the point column stays prunable");
      expect_selection(read(malformed, "geometry", nowhere), dataset_rows, {}, false, 10,
                       "malformed covering or edges keeps every row group");
      expect_selection(read(malformed, "pt", nowhere), dataset_rows, all_groups, false, 0,
                       "the point column still prunes beside malformed metadata");
    }
    expect(bbox_prunable(missing, "geometry"), "a covering without statistics is prunable");

    // A row group whose bbox values are all NULL has no min/max statistics
    // and is kept; the other row groups of the file still prune.
    FileOptions const nulls{true, covered, kRowGroupRows};
    Source null_group{context, dataset(root, "nulls", nulls, {true, covered})};
    expect_selection(read(null_group, "geometry", nowhere), dataset_rows,
                     {1, 2, 3, 4, 5, 6, 7, 8, 9}, false, 1,
                     "an all-NULL row group has no bounds and is kept");

    // An empty file between the two holds no decoded row group, so neither
    // the complete read (a prune that excludes nothing) nor a pruned read
    // counts it in files_read.
    FileOptions const full{true, covered};
    auto const with_empty = dataset(root, "with-empty", full, full);
    write_parquet(with_empty / "part.1e.parquet", kRowsPerFile, {true, covered, 0, true});
    Source sparse{context, with_empty};
    auto const everywhere = read(sparse, "geometry", {-1.0e9, -1.0e9, 1.0e9, 1.0e9});
    bool complete_ok = everywhere.status == CUGEO_GEOMETRY_CUDF_SUCCESS && everywhere.complete &&
                       everywhere.info.files_read == 2 &&
                       everywhere.info.row_groups_pruned == 0 &&
                       everywhere.info.row_groups_read == everywhere.info.row_groups_total &&
                       everywhere.info.selected_rows ==
                         static_cast<std::uint64_t>(dataset_rows) &&
                       everywhere.keys.size() == static_cast<std::size_t>(dataset_rows);
    for (std::size_t i = 0; complete_ok && i < everywhere.keys.size(); ++i)
      complete_ok = everywhere.keys[i] == static_cast<std::int64_t>(i);
    if (!complete_ok)
      std::cerr << "complete read beside an empty file: status " << everywhere.status
                << " complete " << everywhere.complete << " files "
                << everywhere.info.files_read << " groups " << everywhere.info.row_groups_read
                << "/" << everywhere.info.row_groups_total << " rows "
                << everywhere.info.selected_rows << '\n';
    expect(complete_ok, "a complete read counts only files holding a row");
    auto const pruned_read = read(sparse, "geometry", middle);
    expect(pruned_read.status == CUGEO_GEOMETRY_CUDF_SUCCESS && !pruned_read.complete &&
               pruned_read.info.files_read == 1 && pruned_read.info.row_groups_read == 3 &&
               pruned_read.info.selected_rows == 300,
           "a pruned read beside an empty file counts only files holding a row");
  }
  batched(root, covered);
  std::filesystem::remove_all(root);
  std::cout << "live_parquet_bbox_prune_test: ok\n";
  return 0;
}
