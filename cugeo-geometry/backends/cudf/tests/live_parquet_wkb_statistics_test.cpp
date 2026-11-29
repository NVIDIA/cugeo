// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/native_test_context.hpp"
#include "wkb_statistics.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void expect(bool condition, std::string const& what) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

std::string_view text(cugeo_geometry_cudf_bytes value) {
  return {reinterpret_cast<char const*>(value.data), value.size};
}

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag) {
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::cerr << "unexpected status " << status << ": " << diag.message << '\n';
    std::exit(2);
  }
}

using Context = cugeo::geometry::cudf::test::NativeContext;

std::string point(double x, double y, bool little_endian = true) {
  std::string wkb(21, '\0');
  wkb[0] = little_endian ? 1 : 0;
  std::uint32_t const type = 1;
  for (int index = 0; index < 4; ++index)
    wkb[1 + index] = static_cast<char>(
        little_endian ? (type >> (8 * index)) & 0xff : (type >> (8 * (3 - index))) & 0xff);
  std::memcpy(wkb.data() + 5, &x, 8);
  std::memcpy(wkb.data() + 13, &y, 8);
  if (!little_endian) {
    std::reverse(wkb.begin() + 5, wkb.begin() + 13);
    std::reverse(wkb.begin() + 13, wkb.begin() + 21);
  }
  return wkb;
}

std::string square(double x, double y, double d) {
  std::string wkb;
  auto u32 = [&](std::uint32_t value) {
    wkb.append(reinterpret_cast<char const*>(&value), 4);
  };
  auto f64 = [&](double value) {
    wkb.append(reinterpret_cast<char const*>(&value), 8);
  };
  wkb.push_back(1);
  u32(3);
  u32(1);
  u32(5);
  double const xs[] = {x - d, x + d, x + d, x - d, x - d};
  double const ys[] = {y - d, y - d, y + d, y + d, y - d};
  for (int index = 0; index < 5; ++index) {
    f64(xs[index]);
    f64(ys[index]);
  }
  return wkb;
}

std::unique_ptr<::cudf::column> binary_column(
    std::vector<std::optional<std::string>> const& values) {
  auto stream = ::cudf::get_default_stream();
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  std::vector<bool> valid;
  ::cudf::size_type nulls = 0;
  for (auto const& value : values) {
    if (value) chars += *value;
    valid.push_back(value.has_value());
    nulls += value ? 0 : 1;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  rmm::device_buffer offset_buffer{offsets.data(),
                                   offsets.size() * sizeof(std::int32_t), stream};
  rmm::device_buffer char_buffer{chars.data(), chars.size(), stream};
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32},
      static_cast<::cudf::size_type>(offsets.size()), std::move(offset_buffer),
      rmm::device_buffer{}, 0);
  rmm::device_buffer mask{};
  if (nulls > 0) {
    std::vector<::cudf::bitmask_type> words(
        ::cudf::num_bitmask_words(static_cast<::cudf::size_type>(values.size())), 0);
    for (std::size_t row = 0; row < values.size(); ++row)
      if (valid[row]) words[row / 32] |= ::cudf::bitmask_type{1} << (row % 32);
    mask = rmm::device_buffer{words.data(),
                              words.size() * sizeof(::cudf::bitmask_type), stream};
  }
  return ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                   std::move(offsets_column),
                                   std::move(char_buffer), nulls, std::move(mask));
}

// One file with columns id (INT64) and geom (Binary WKB), row groups of
// 64 rows, with or without statistics.
void write_parquet(std::filesystem::path const& path,
                   std::vector<std::optional<std::string>> const& geometries,
                   std::int64_t first_id, bool statistics) {
  auto stream = ::cudf::get_default_stream();
  std::vector<std::int64_t> ids;
  for (std::size_t row = 0; row < geometries.size(); ++row)
    ids.push_back(first_id + static_cast<std::int64_t>(row));
  rmm::device_buffer id_buffer{ids.data(), ids.size() * sizeof(std::int64_t), stream};
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64}, static_cast<::cudf::size_type>(ids.size()),
      std::move(id_buffer), rmm::device_buffer{}, 0));
  columns.push_back(binary_column(geometries));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("id").set_nullability(false);
  metadata.column_metadata[1].set_name("geom").set_nullability(true).set_output_as_binary(true);
  auto options = ::cudf::io::parquet_writer_options::builder(
                     ::cudf::io::sink_info{path.string()}, table.view())
                     .metadata(std::move(metadata))
                     .row_group_size_rows(64)
                     .stats_level(statistics ? ::cudf::io::statistics_freq::STATISTICS_ROWGROUP
                                             : ::cudf::io::statistics_freq::STATISTICS_NONE)
                     .build();
  ::cudf::io::write_parquet(options);
}

struct Source final {
  Source(Context& context, std::string const& path) {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    descriptor.path = bytes(path);
    auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &value, &diag), diag);
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_parquet_source_release(value); }

  cugeo_geometry_cudf_parquet_column_info geometry_column() const {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
    auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    require(cugeo_geometry_cudf_parquet_source_get_info(value, &info, &diag), diag);
    for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
      auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
      diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      require(cugeo_geometry_cudf_parquet_source_get_column_info(value, ordinal, &column, &diag), diag);
      if (text(column.name) == "geom") return column;
    }
    std::cerr << "no geom column\n";
    std::exit(2);
  }

  cugeo_geometry_cudf_parquet_source* value{};
};

struct Decode final {
  cugeo_geometry_cudf_status status{};
  std::string message;
  bool published{};
};

// Read `geom` (all rows, or `range`) and decode it as Points, as a plan that
// observed Point-only statistics does.
Decode decode_points(Context& context, Source& source,
                     std::optional<cugeo_geometry_cudf_parquet_row_range> range) {
  static std::uint64_t identity = 0x7100;
  std::string_view const name = "geom";
  cugeo_geometry_cudf_bytes column_name = bytes(name);
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = 1;
  projection.columns = &column_name;
  projection.input_id = bytes("observed");
  projection.row_domain_name = bytes("observed-rows");
  cugeo_geometry_cudf_table* table{};
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  if (range) {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
    require(cugeo_geometry_cudf_parquet_source_read_rows(source.value, &projection, &*range, &table,
                                           &info, &diag),
            diag);
  } else {
    require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &table, &diag), diag);
  }
  auto table_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  require(cugeo_geometry_cudf_table_get_info(table, &table_info, &diag), diag);
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag);
  cugeo_geometry_cuda_cuda_wkb_column_desc wkb = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
  wkb.kind = CUGEO_GEOMETRY_CUDA_POINT;
  wkb.rows = table_info.row_count;
  wkb.payload_bytes = view.chars_bytes;
  wkb.payload = view.chars;
  wkb.offsets = view.offsets;
  wkb.offsets_bytes = view.offsets_bytes;
  wkb.validity = static_cast<std::uint8_t const*>(view.validity.data);
  wkb.validity_bytes = view.validity.byte_length;
  wkb.validity_bit_offset = view.validity.bit_offset;
  wkb.validity_encoding = view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID
                              ? CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ALL_VALID
                              : CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP;
  identity += 2;
  wkb.identity.hi = identity;
  wkb.identity.lo = identity + 1;
  wkb.identity.assurance_hi = identity;
  wkb.identity.assurance_lo = identity + 1;
  wkb.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  wkb.cuda_context = reinterpret_cast<CUcontext>(view.cuda.cuda_context);
  wkb.producer_stream = reinterpret_cast<CUstream>(view.cuda.producer_handle);
  wkb.device_ordinal = view.cuda.device_ordinal;
  void* geometry{};
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  Decode result;
  result.status =
      cugeo_geometry_cudf_context_decode_wkb_device(context.value, &wkb, 0, nullptr, &geometry, &info, &diag);
  result.message = diag.message;
  result.published = geometry != nullptr;
  if (geometry != nullptr) cugeo_geometry_cudf_spatial_geometry_release(geometry);
  cugeo_geometry_cudf_table_release(table);
  return result;
}

std::vector<std::uint8_t> v(std::initializer_list<int> values) {
  std::vector<std::uint8_t> result;
  for (auto value : values) result.push_back(static_cast<std::uint8_t>(value));
  return result;
}

void header_ranges() {
  using cugeo::geometry::cudf::detail::wkb_headers_between;
  auto axes = [](std::vector<std::uint8_t> const& min,
                 std::vector<std::uint8_t> const& max) {
    return wkb_headers_between(min, max).axes_mask;
  };
  expect(axes(v({1, 1, 0, 0, 0}), v({1, 1, 0, 0, 0, 9})) == 1, "LE XY bound");
  expect(axes(v({0, 0, 0, 0, 1}), v({0, 0, 0, 0, 1, 9})) == 1, "BE XY bound");
  expect(axes(v({1, 0xe9, 3, 0, 0}), v({1, 0xe9, 3, 0, 0, 9})) == 2, "ISO XYZ bound");
  expect(axes(v({1, 0xd1, 7, 0, 0}), v({1, 0xd1, 7, 0, 0, 9})) == 4, "ISO XYM bound");
  expect(axes(v({1, 0xb9, 11, 0, 0}), v({1, 0xb9, 11, 0, 0, 9})) == 8, "ISO XYZM bound");
  expect(axes(v({1, 1, 0, 0, 0x20}), v({1, 1, 0, 0, 0x20, 9})) == 1, "EWKB SRID XY bound");
  expect(axes(v({1, 1, 0, 0, 0x80}), v({1, 1, 0, 0, 0x80, 9})) == 2, "EWKB XYZ bound");
  expect(axes(v({1, 1, 0, 0, 0x40}), v({1, 1, 0, 0, 0x40, 9})) == 4, "EWKB XYM bound");
  expect(axes(v({1, 1, 0, 0, 0xc0}), v({1, 1, 0, 0, 0xc0, 9})) == 8, "EWKB XYZM bound");
  expect(axes(v({1, 1, 0, 0, 0}), v({1, 1, 0, 0, 0x80, 9})) == 7, "mixed axes bound");
  auto families = [](std::vector<std::uint8_t> const& min,
                     std::vector<std::uint8_t> const& max) {
    return wkb_headers_between(min, max).family_mask;
  };
  auto const region_like = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT |
                           CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  // Little-endian Points: one header.
  expect(families(v({1, 1, 0, 0, 0, 0x10}), v({1, 1, 0, 0, 0, 0xff})) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
         "LE Point range");
  // Big-endian Points.
  expect(families(v({0, 0, 0, 0, 1, 0x40}), v({0, 0, 0, 0, 1, 0xc0})) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
         "BE Point range");
  // Big-endian Polygon .. MultiPolygon (the SpatialBench zone statistics).
  expect(families(v({0, 0, 0, 0, 3, 0, 0, 0, 1}), v({0, 0, 0, 0, 6, 0, 0, 3, 0xe0})) ==
             region_like,
         "BE Polygon..MultiPolygon range");
  // Little-endian Polygon .. MultiPolygon: later bytes are free, but only
  // well-formed headers count.
  expect(families(v({1, 3, 0, 0, 0}), v({1, 6, 0, 0, 0, 9})) == region_like,
         "LE Polygon..MultiPolygon range");
  // Little-endian Polygons only.
  expect(families(v({1, 3, 0, 0, 0, 1}), v({1, 3, 0, 0, 0, 1, 2})) == CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON,
         "LE Polygon range");
  // ISO Z Points (type 1001) are Points.
  expect(families(v({1, 0xe9, 3, 0, 0}), v({1, 0xe9, 3, 0, 0, 7})) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
         "LE ISO Z Point");
  // EWKB Z Point (0x80000001) is a Point.
  expect(families(v({1, 1, 0, 0, 0x80}), v({1, 1, 0, 0, 0x80, 1})) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
         "LE EWKB Z Point");
  // Truncated statistics: a max shorter than a header excludes the header it
  // prefixes; min {1} with max {1, 2} admits only LE type bytes 0x00..0x01.
  expect(families(v({1}), v({1, 2})) == CUGEO_GEOMETRY_CUDF_FAMILY_POINT, "truncated max");
  expect(families(v({1}), v({1, 1})) == 0, "max shorter than every header");
  // Either byte order, every type: every family.
  expect(families(v({}), v({0xff})) == 0x7f, "unbounded range");
  // An empty max admits only empty values: malformed, no family.
  expect(families(v({}), v({})) == 0, "empty max");
  // Garbage that no well-formed header fits.
  expect(families(v({7}), v({9})) == 0, "no WKB byte order");
}

}

int main() {
  header_ranges();

  auto const directory = std::filesystem::temp_directory_path() /
                         ("cugeo_geometry_cudf-wkb-statistics-" + std::to_string(::getpid()));
  std::filesystem::create_directories(directory);
  constexpr std::size_t kRows = 512;
  constexpr std::size_t kPolygonRow = 500;  // in the second file
  std::vector<std::optional<std::string>> points;
  for (std::size_t row = 0; row < kRows; ++row)
    points.push_back(point(0.5 * static_cast<double>(row), -1.0 * static_cast<double>(row)));
  auto mixed = points;
  mixed[kPolygonRow] = square(3.0, 4.0, 0.25);
  // Some NULLs: covered, no family of their own.
  for (std::size_t row = 3; row < kRows; row += 97) points[row] = std::nullopt;
  for (std::size_t row = 3; row < kRows; row += 97) mixed[row] = std::nullopt;
  auto half = [](auto const& values, bool second) {
    auto const middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    return second ? std::vector<std::optional<std::string>>(middle, values.end())
                  : std::vector<std::optional<std::string>>(values.begin(), middle);
  };
  auto const dataset = [&](std::string const& name) {
    std::filesystem::create_directories(directory / name);
    return directory / name;
  };
  // complete: one file, statistics on, Points only.
  write_parquet(dataset("complete") / "part-0.parquet", points, 0, true);
  // mixed-complete: statistics on every row group, one Polygon.
  write_parquet(dataset("mixed-complete") / "part-0.parquet", mixed, 0, true);
  // partial: Points with statistics, then rows without statistics that hold
  // the Polygon late.
  write_parquet(dataset("partial") / "part-0.parquet", half(mixed, false), 0, true);
  write_parquet(dataset("partial") / "part-1.parquet", half(mixed, true), kRows / 2, false);
  // none: no statistics at all.
  write_parquet(dataset("none") / "part-0.parquet", points, 0, false);
  // nulls: every value NULL, statistics on.
  write_parquet(dataset("nulls") / "part-0.parquet",
                std::vector<std::optional<std::string>>(kRows), 0, true);

  {
    Context context{{.maximum_rows = 1'000'000}};
    auto observed = [&](char const* name) {
      Source source(context, (directory / name).string());
      return source.geometry_column();
    };
    auto const complete = observed("complete");
    expect(complete.statistics_coverage == CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE &&
               complete.statistics_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT && complete.statistics_axes_mask == 1,
           "complete Point statistics: coverage " +
               std::to_string(complete.statistics_coverage) + " mask " +
               std::to_string(complete.statistics_family_mask));
    expect(complete.is_geometry == 0 && complete.geometry_family_mask == 0,
           "statistics are no declaration");
    auto const mixed_complete = observed("mixed-complete");
    expect(mixed_complete.statistics_coverage == CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE &&
               (mixed_complete.statistics_family_mask & CUGEO_GEOMETRY_CUDF_FAMILY_POINT) != 0 &&
               (mixed_complete.statistics_family_mask & CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON) != 0,
           "mixed statistics show the Polygon: mask " +
               std::to_string(mixed_complete.statistics_family_mask));
    auto const partial = observed("partial");
    expect(partial.statistics_coverage == CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_PARTIAL &&
               partial.statistics_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
           "partial statistics observe Points only: coverage " +
               std::to_string(partial.statistics_coverage) + " mask " +
               std::to_string(partial.statistics_family_mask));
    auto const none = observed("none");
    expect(none.statistics_coverage == CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_NONE &&
               none.statistics_family_mask == 0,
           "no statistics, no observation");
    auto const nulls = observed("nulls");
    expect(nulls.statistics_coverage == CUGEO_GEOMETRY_CUDF_STATISTICS_COVERAGE_COMPLETE &&
               nulls.statistics_family_mask == 0,
           "all-NULL column: covered, no family");

    // The observation (Point, partial) is contradicted by a row the
    // statistics did not cover: a Point decode refuses it, naming the
    // family and the row, and publishes no geometry, for a complete read
    // and for the row range (chunk) holding it; the chunks before it decode.
    Source source(context, (directory / "partial").string());
    auto const whole = decode_points(context, source, std::nullopt);
    expect(whole.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && !whole.published &&
               whole.message.find("unsupported geometry family Polygon") !=
                   std::string::npos &&
               whole.message.find("invalid WKB row " + std::to_string(kPolygonRow)) !=
                   std::string::npos,
           "complete read refuses the contradicting row: status " +
               std::to_string(whole.status) + " " + whole.message);
    for (std::uint64_t first = 0; first < kRows; first += 128) {
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      range.first_row = first;
      range.row_count = 128;
      auto const chunk = decode_points(context, source, range);
      auto const holds = first <= kPolygonRow && kPolygonRow < first + 128;
      if (holds) {
        expect(chunk.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && !chunk.published &&
                   chunk.message.find("unsupported geometry family Polygon") !=
                       std::string::npos &&
                   chunk.message.find("invalid WKB row " +
                                      std::to_string(kPolygonRow - first)) !=
                       std::string::npos,
               "chunk " + std::to_string(first) + " refuses: status " +
                   std::to_string(chunk.status) + " " + chunk.message);
      } else {
        expect(chunk.status == CUGEO_GEOMETRY_CUDF_SUCCESS && chunk.published,
               "chunk " + std::to_string(first) + " decodes: " + chunk.message);
      }
    }
    // The context stays usable after the refusal.
    Source points_only(context, (directory / "complete").string());
    auto const ok = decode_points(context, points_only, std::nullopt);
    expect(ok.status == CUGEO_GEOMETRY_CUDF_SUCCESS && ok.published, "Points decode after a refusal");
  }
  std::filesystem::remove_all(directory);
  std::cout << checks << " checks, " << failures << " failures\n";
  return failures == 0 ? 0 : 1;
}
