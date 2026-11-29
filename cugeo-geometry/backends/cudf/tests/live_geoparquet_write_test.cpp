// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cudf_geoparquet_write: GeoParquet 1.1 output that the landed bbox pruning
// reads back.
//
// Attributes come from a Parquet table (key, name) read through the public
// source API; geometries are uploaded to the context's CugeoGeometryCuda child. Row r
// of "geom" is a Polygon Z square at x in [r, r + 0.5] (every 50th row a
// two-member MultiPolygon Z in the same box), with NULL and EMPTY rows mixed
// in; "pt" is a Point XY (r, -r). The file is written in 100-row chunks with a
// "geom_bbox" covering, so every row group spans a disjoint x range. The test
// checks the footer as parsed by the source reader, a bbox-pruned read that
// returns exactly the surviving row groups' rows with the same keys and WKB as
// a complete read, byte-bounded chunk splitting, a zero-row file and the fail
// closed paths (M/ZM rows, CugeoGeometryCuda capacity, crs forms, publication). It
// also covers the source side the Rust writer plan depends on: the parsed
// `edges` and crs form in the column info, and the device scan of root WKB
// header dimensions over plain-binary and GeoParquet columns.
// CUGEO_GEOMETRY_CUDF_GEOPARQUET_TEST_KEEP=<dir> keeps the written files there
// (for external GeoParquet validation).
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/expect_status.hpp"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::download;
using cugeo::geometry::cudf::test::expect_status;
using cugeo::geometry::cudf::test::producer_stream;

constexpr std::uint64_t kMiB = 1024 * 1024;
constexpr std::int64_t kRows = 1000;
constexpr std::uint64_t kChunkRows = 100;

void expect(bool condition, std::string const& message)
{
  if (!condition) {
    std::cerr << "live_geoparquet_write_test: " << message << '\n';
    std::exit(1);
  }
}

// Empty text is the empty (null) byte span.
cugeo_geometry_cudf_bytes bytes(std::string_view value)
{
  if (value.empty()) return {nullptr, 0};
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag, char const* what)
{
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    std::cerr << what << ": status " << status << ": " << diag.message << '\n';
    std::exit(1);
  }
}

bool is_null(std::int64_t row) { return row % 97 == 3; }
bool is_empty(std::int64_t row) { return row % 89 == 5; }
bool is_multi(std::int64_t row) { return row % 50 == 20; }

struct Context final : cugeo::geometry::cudf::test::NativeContext {
  explicit Context(std::uint64_t spatial_bytes = 64 * kMiB)
      : NativeContext{{.spatial_device_bytes = spatial_bytes}} {
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(value, &spatial, &diag), diag, "borrow spatial");
  }
  cugeo_geometry_cuda_context* spatial{};
};

struct Source final {
  Source(Context const& context, std::filesystem::path const& path)
  {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    auto const text = path.string();
    descriptor.path = bytes(text);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_open(context.value, &descriptor, &value, &diag), diag,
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
  ~Table() { cugeo_geometry_cudf_table_release(value); }
  cugeo_geometry_cudf_table* value{};
};

void write_attributes(std::filesystem::path const& path)
{
  std::vector<std::int64_t> keys;
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  for (std::int64_t row = 0; row < kRows; ++row) {
    keys.push_back(row);
    chars += "row" + std::to_string(row);
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto stream = ::cudf::get_default_stream();
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64}, static_cast<::cudf::size_type>(kRows),
      rmm::device_buffer{keys.data(), keys.size() * 8, stream}, rmm::device_buffer{}, 0));
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(offsets.size()),
      rmm::device_buffer{offsets.data(), offsets.size() * 4, stream}, rmm::device_buffer{}, 0);
  columns.push_back(::cudf::make_strings_column(
      static_cast<::cudf::size_type>(kRows), std::move(offsets_column),
      rmm::device_buffer{chars.data(), chars.size(), stream}, 0, rmm::device_buffer{}));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("name").set_nullability(false);
  auto options = ::cudf::io::parquet_writer_options::builder(::cudf::io::sink_info{path.string()},
                                                           table.view())
                     .metadata(std::move(metadata))
                     .build();
  ::cudf::io::write_parquet(options);
}

void read_table(Source const& source, std::vector<std::string_view> const& names, Table& out)
{
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.data();
  projection.input_id = bytes("written");
  projection.row_domain_name = bytes("written-rows");
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &out.value, &diag), diag,
          "source read");
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t version)
{
  cugeo_geometry_cuda_geometry_identity out{};
  out.hi = out.assurance_hi = version;
  out.lo = out.assurance_lo = version + 7;
  out.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  return out;
}

void require_spatial(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diag, char const* what)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    std::cerr << what << ": CugeoGeometryCuda status " << status << ": " << diag.message << '\n';
    std::exit(1);
  }
}

std::uint64_t spatial_owned_bytes(cugeo_geometry_cuda_context* context)
{
  cugeo_geometry_cuda_memory_info memory = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  require_spatial(cugeo_geometry_cuda_context_get_memory_info(context, &memory, &diag), diag, "memory info");
  return memory.owned_device_bytes;
}

// Row r's square(s): [r, r + 0.5] x [r / 2, r / 2 + 0.5], z = r.
cugeo_geometry_cuda_geometry* upload_regions(cugeo_geometry_cuda_context* context, std::int64_t rows)
{
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states, dimensions, families;
  std::vector<std::uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
  auto ring = [&](double x0, double y0, double size, double z) {
    double const xs[5] = {x0, x0 + size, x0 + size, x0, x0};
    double const ys[5] = {y0, y0, y0 + size, y0 + size, y0};
    for (int k = 0; k < 5; ++k) {
      coordinates.insert(coordinates.end(), {xs[k], ys[k], z, 0.0});
    }
    ring_coordinates.push_back(coordinates.size() / 4);
    part_rings.push_back(ring_coordinates.size() - 1);
  };
  for (std::int64_t row = 0; row < rows; ++row) {
    auto const x = static_cast<double>(row);
    auto const y = static_cast<double>(row) / 2.0;
    dimensions.push_back(CUGEO_GEOMETRY_CUDA_XYZ);
    families.push_back(is_multi(row) ? 6 : 3);
    if (is_null(row)) {
      states.push_back(CUGEO_GEOMETRY_CUDA_NULL);
    } else if (is_empty(row)) {
      states.push_back(CUGEO_GEOMETRY_CUDA_EMPTY);
    } else if (is_multi(row)) {
      states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
      ring(x, y, 0.25, x);
      ring(x + 0.25, y + 0.25, 0.25, x);
    } else {
      states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
      ring(x, y, 0.5, x);
    }
    row_parts.push_back(part_rings.size() - 1);
  }
  cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  auto const n = static_cast<std::uint64_t>(rows);
  desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
  desc.rows = n;
  desc.parts = part_rings.size() - 1;
  desc.rings = ring_coordinates.size() - 1;
  desc.vertices = coordinates.size() / 4;
  desc.coordinate_stride_bytes = 32;
  desc.coordinates = coordinates.empty() ? nullptr : coordinates.data();
  desc.coordinates_bytes = coordinates.size() * 8;
  desc.states = n ? states.data() : nullptr;
  desc.states_bytes = n;
  desc.dimensions = n ? dimensions.data() : nullptr;
  desc.dimensions_bytes = n;
  desc.families = n ? families.data() : nullptr;
  desc.families_bytes = n;
  desc.row_parts = row_parts.data();
  desc.row_parts_bytes = row_parts.size() * 8;
  desc.part_rings = part_rings.data();
  desc.part_rings_bytes = part_rings.size() * 8;
  desc.ring_coordinates = ring_coordinates.data();
  desc.ring_coordinates_bytes = ring_coordinates.size() * 8;
  desc.identity = identity(1000 + static_cast<std::uint64_t>(rows));
  cugeo_geometry_cuda_geometry* out{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  require_spatial(cugeo_geometry_cuda_geometry_upload(context, &desc, &out, &diag), diag, "region upload");
  return out;
}

cugeo_geometry_cuda_geometry* upload_points(cugeo_geometry_cuda_context* context, std::int64_t rows,
                              std::uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY)
{
  std::vector<double> coordinates;
  std::vector<std::uint8_t> states, dimensions;
  for (std::int64_t row = 0; row < rows; ++row) {
    coordinates.insert(coordinates.end(),
                       {static_cast<double>(row), -static_cast<double>(row), 0.0, 0.0});
    states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
    dimensions.push_back(row == rows - 1 ? dimension : std::uint8_t{CUGEO_GEOMETRY_CUDA_XY});
  }
  cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  auto const n = static_cast<std::uint64_t>(rows);
  desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  desc.rows = n;
  desc.vertices = n;
  desc.coordinate_stride_bytes = 32;
  desc.coordinates = coordinates.data();
  desc.coordinates_bytes = coordinates.size() * 8;
  desc.states = states.data();
  desc.states_bytes = n;
  desc.dimensions = dimensions.data();
  desc.dimensions_bytes = n;
  desc.identity = identity(2000 + dimension);
  cugeo_geometry_cuda_geometry* out{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  require_spatial(cugeo_geometry_cuda_geometry_upload(context, &desc, &out, &diag), diag, "point upload");
  return out;
}

struct Geometry final {
  explicit Geometry(cugeo_geometry_cuda_geometry* value) : value(value) {}
  Geometry(Geometry const&) = delete;
  Geometry& operator=(Geometry const&) = delete;
  ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
  cugeo_geometry_cuda_geometry* value;
};

std::vector<std::int64_t> host_keys(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag, "borrow key");
  return download<std::int64_t>(view.values, view.row_count, producer_stream(view));
}

std::vector<std::optional<std::string>> host_binary(cugeo_geometry_cudf_table* table, std::uint64_t ordinal)
{
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag, "borrow binary");
  auto const rows = view.row_count;
  auto const stream = producer_stream(view);
  auto const offsets = download<std::int32_t>(view.offsets, rows + 1, stream);
  auto const bytes = download<char>(view.chars, view.chars_bytes, stream);
  std::string const chars(bytes.begin(), bytes.end());
  auto const validity = view.validity.data == nullptr
                            ? std::vector<std::uint8_t>{}
                            : download(view.validity.data, view.validity.byte_length, stream);
  std::vector<std::optional<std::string>> out;
  for (std::uint64_t r = 0; r < rows; ++r) {
    auto const bit = r + view.validity.bit_offset;
    bool const valid =
        view.validity.data == nullptr || (validity[bit / 8] >> (bit % 8) & 1u) != 0;
    if (!valid) out.emplace_back();
    else out.emplace_back(chars.substr(offsets[r], offsets[r + 1] - offsets[r]));
  }
  return out;
}

// Host ISO WKB of row r of "geom" (little endian).
std::optional<std::string> expected_wkb(std::int64_t row)
{
  if (is_null(row)) return std::nullopt;
  std::string out;
  auto u32 = [&](std::uint32_t v) { out.append(reinterpret_cast<char const*>(&v), 4); };
  auto f64 = [&](double v) { out.append(reinterpret_cast<char const*>(&v), 8); };
  auto polygon = [&](double x0, double y0, double size, double z) {
    out += '\x01';
    u32(1003);
    u32(1);
    u32(5);
    double const xs[5] = {x0, x0 + size, x0 + size, x0, x0};
    double const ys[5] = {y0, y0, y0 + size, y0 + size, y0};
    for (int k = 0; k < 5; ++k) { f64(xs[k]); f64(ys[k]); f64(z); }
  };
  auto const x = static_cast<double>(row);
  auto const y = x / 2.0;
  if (is_empty(row)) {
    out += '\x01';
    u32(is_multi(row) ? 1006 : 1003);
    u32(0);
  } else if (is_multi(row)) {
    out += '\x01';
    u32(1006);
    u32(2);
    polygon(x, y, 0.25, x);
    polygon(x + 0.25, y + 0.25, 0.25, x);
  } else {
    polygon(x, y, 0.5, x);
  }
  return out;
}

std::string text_of(cugeo_geometry_cudf_bytes value)
{
  return {reinterpret_cast<char const*>(value.data), static_cast<std::size_t>(value.size)};
}

cugeo_geometry_cudf_parquet_column_info column_info(Source const& source, std::string_view name)
{
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_parquet_source_get_info(source.value, &info, &diag), diag, "source info");
  for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_column_info(source.value, ordinal, &column, &diag), diag,
            "column info");
    if (text_of(column.name) == name) return column;
  }
  expect(false, "missing column " + std::string(name));
  return {};
}

struct Written final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_geoparquet_write_info info{};
  cugeo_geometry_cudf_diagnostic diag{};
};

struct WriteRequest final {
  std::filesystem::path path;
  cugeo_geometry_cudf_table* attributes{};
  std::vector<cugeo_geometry_cudf_geoparquet_geometry_column> geometries;
  std::uint32_t flags{CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_ALL_ATTRIBUTES};
  std::vector<std::uint64_t> attribute_columns;
  std::uint64_t chunk_rows{kChunkRows};
  std::uint64_t chunk_bytes{};
  std::uint64_t primary{};
};

Written write(Context const& context, WriteRequest const& request)
{
  auto const path = request.path.string();
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geoparquet_write_desc);
  descriptor.flags = request.flags;
  descriptor.path = bytes(path);
  descriptor.attributes = request.attributes;
  descriptor.attribute_columns =
      request.attribute_columns.empty() ? nullptr : request.attribute_columns.data();
  descriptor.attribute_column_count = request.attribute_columns.size();
  descriptor.geometry_columns = request.geometries.data();
  descriptor.geometry_column_count = request.geometries.size();
  descriptor.primary_column = request.primary;
  descriptor.chunk_rows = request.chunk_rows;
  descriptor.chunk_bytes = request.chunk_bytes;
  Written result;
  result.info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geoparquet_write_info);
  result.diag = diagnostic();
  result.status = cugeo_geometry_cudf_geoparquet_write(context.value, &descriptor, &result.info, &result.diag);
  return result;
}

cugeo_geometry_cudf_geoparquet_geometry_column geometry_column(std::string_view name, std::string_view covering,
                                                 cugeo_geometry_cuda_geometry* geometry,
                                                 std::string_view crs = {},
                                                 std::uint32_t flags = 0)
{
  auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geoparquet_geometry_column);
  column.name = bytes(name);
  column.covering_name = bytes(covering);
  column.crs = crs.empty() ? cugeo_geometry_cudf_bytes{nullptr, 0} : bytes(crs);
  column.flags = flags;
  column.geometry = geometry;
  return column;
}

// Reads key and geom from path, optionally pruned by an envelope, and checks
// every returned row against the expected WKB. Returns the keys.
std::vector<std::int64_t> read_back(Context const& context, std::filesystem::path const& path,
                                    double const* envelope,
                                    cugeo_geometry_cudf_parquet_filtered_read_info* info = nullptr)
{
  Source source{context, path};
  std::vector<cugeo_geometry_cudf_bytes> const columns{bytes("key"), bytes("geom")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.data();
  projection.input_id = bytes("read-back");
  projection.row_domain_name = bytes("read-back-rows");
  Table table;
  auto diag = diagnostic();
  if (envelope == nullptr) {
    require(cugeo_geometry_cudf_parquet_source_read(source.value, &projection, &table.value, &diag), diag,
            "complete read");
  } else {
    auto filter = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_filter);
    filter.prune = CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX;
    filter.prune_column = bytes("geom");
    filter.prune_xmin = envelope[0];
    filter.prune_ymin = envelope[1];
    filter.prune_xmax = envelope[2];
    filter.prune_ymax = envelope[3];
    auto read_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
    require(cugeo_geometry_cudf_parquet_source_read_filtered(source.value, &projection, &filter, &table.value,
                                               &read_info, &diag),
            diag, "pruned read");
    if (info != nullptr) *info = read_info;
  }
  auto const keys = host_keys(table.value, 0);
  auto const wkbs = host_binary(table.value, 1);
  expect(keys.size() == wkbs.size(), "read-back row counts");
  for (std::size_t i = 0; i < keys.size(); ++i) {
    auto const expected = expected_wkb(keys[i]);
    if (expected != wkbs[i]) expect(false, "WKB mismatch at key " + std::to_string(keys[i]));
  }
  return keys;
}

// Leftover temporary outputs in root (the writer's ".<name>.cugeo_geometry_cudf-*.tmp").
bool has_temporaries(std::filesystem::path const& root)
{
  for (auto const& entry : std::filesystem::directory_iterator(root)) {
    auto const name = entry.path().filename().string();
    if (name.find(".cugeo_geometry_cudf-") != std::string::npos && name.ends_with(".tmp")) return true;
  }
  return false;
}

std::string le32(std::uint32_t value)
{
  std::string out(4, '\0');
  std::memcpy(out.data(), &value, 4);
  return out;
}

std::string le_doubles(std::initializer_list<double> values)
{
  std::string out;
  for (double value : values) {
    char raw[8];
    std::memcpy(raw, &value, 8);
    out.append(raw, 8);
  }
  return out;
}

// (key INT64, wkb BINARY) with an optional "geo" footer.
void write_wkb_file(std::filesystem::path const& path,
                    std::vector<std::optional<std::string>> const& rows, std::string const& geo)
{
  std::vector<std::int64_t> keys;
  std::vector<std::int32_t> offsets{0};
  std::vector<std::uint32_t> validity((rows.size() + 31) / 32, 0);
  std::string chars;
  ::cudf::size_type nulls = 0;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    keys.push_back(static_cast<std::int64_t>(row));
    if (rows[row]) {
      chars += *rows[row];
      validity[row / 32] |= 1u << (row % 32);
    } else {
      ++nulls;
    }
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const n = static_cast<::cudf::size_type>(rows.size());
  auto stream = ::cudf::get_default_stream();
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT64}, n,
      rmm::device_buffer{keys.data(), keys.size() * 8, stream}, rmm::device_buffer{}, 0));
  auto offsets_column = std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(offsets.size()),
      rmm::device_buffer{offsets.data(), offsets.size() * 4, stream}, rmm::device_buffer{}, 0);
  columns.push_back(::cudf::make_strings_column(
      n, std::move(offsets_column), rmm::device_buffer{chars.data(), chars.size(), stream}, nulls,
      rmm::device_buffer{validity.data(), validity.size() * 4, stream}));
  ::cudf::table table{std::move(columns)};
  ::cudf::io::table_input_metadata metadata{table.view()};
  metadata.column_metadata[0].set_name("key").set_nullability(false);
  metadata.column_metadata[1].set_name("wkb").set_nullability(true).set_output_as_binary(true);
  auto builder = ::cudf::io::parquet_writer_options::builder(
                     ::cudf::io::sink_info{path.string()}, table.view())
                     .metadata(std::move(metadata));
  if (!geo.empty()) builder.key_value_metadata({{{"geo", geo}}});
  ::cudf::io::write_parquet(builder.build());
}

std::string geo_footer(std::string_view extra)
{
  return R"({"version":"1.1.0","primary_column":"wkb","columns":{"wkb":{"encoding":"WKB",)"
         R"("geometry_types":[])" +
         std::string(extra) + "}}}";
}

std::uint32_t scan_dimensions(Context const& context, std::filesystem::path const& path,
                              cugeo_geometry_cudf_status expected = CUGEO_GEOMETRY_CUDF_SUCCESS, std::uint64_t ordinal = 1)
{
  Source source{context, path};
  Table table;
  read_table(source, {"key", "wkb"}, table);
  std::uint32_t mask = 0xffffffffu;
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_scan_wkb_dimensions(table.value, ordinal, &mask, &diag);
  if (status != expected) {
    std::cerr << "WKB dimension scan: expected " << expected << ", got " << status << ": "
              << diag.message << '\n';
    std::exit(1);
  }
  return mask;
}

}

int main()
{
  auto const keep = std::getenv("CUGEO_GEOMETRY_CUDF_GEOPARQUET_TEST_KEEP");
  auto const root = keep != nullptr && keep[0] != '\0'
                        ? std::filesystem::path{keep}
                        : std::filesystem::temp_directory_path() /
                              ("cugeo_geometry_cudf-geoparquet-write-" + std::to_string(::getpid()));
  std::filesystem::create_directories(root);
  Context context;
  write_attributes(root / "attributes.parquet");
  Source attributes_source{context, root / "attributes.parquet"};
  Table attributes;
  read_table(attributes_source, {"key", "name"}, attributes);
  Geometry regions{upload_regions(context.spatial, kRows)};
  Geometry points{upload_points(context.spatial, kRows)};
  std::string const crs = R"({"id":{"authority":"EPSG","code":3857}})";

  // The main file: attributes, geom (+ covering, primary), pt (no covering).
  auto const main_path = root / "written.parquet";
  WriteRequest request;
  request.path = main_path;
  request.attributes = attributes.value;
  request.geometries = {geometry_column("geom", "geom_bbox", regions.value, crs),
                        geometry_column("pt", "", points.value)};
  {
    auto const written = write(context, request);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, written, "main write");
    expect(written.info.rows == kRows && written.info.chunks == kRows / kChunkRows,
           "main write info rows/chunks");
    expect(written.info.wkb_bytes > 0, "main write WKB bytes");
    expect(!has_temporaries(root), "temporary removed");
  }
  {
    Source source{context, main_path};
    auto const geom = column_info(source, "geom");
    expect(geom.is_geometry == 1 && geom.bbox_prunable == 1, "geom is a prunable geometry");
    expect(geom.geometry_family_mask == (CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON),
           "geom geometry_types");
    expect(geom.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XYZ, "geom axes");
    expect(text_of(geom.geometry_encoding) == "WKB", "geom encoding");
    expect(text_of(geom.geometry_crs) == crs, "geom crs");
    expect(geom.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, "geom crs object");
    expect(geom.geometry_srid == 3857, "geom stored SRID from the pinned EPSG catalog row");
    expect(geom.geometry_edges == CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, "geom edges planar");
    auto const pt = column_info(source, "pt");
    expect(pt.is_geometry == 1 && pt.bbox_prunable == 0, "pt has no covering");
    expect(pt.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT && pt.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY,
           "pt geometry_types");
    // No crs given: written as "crs": null (unknown), not omitted (CRS84).
    expect(pt.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL, "pt crs null");
    expect(pt.geometry_srid == 0, "unknown CRS carries no stored label");
    // Header scan of the written columns: geom is XYZ only, pt XY only.
    Table table;
    read_table(source, {"geom", "pt"}, table);
    std::uint32_t mask = 0;
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_scan_wkb_dimensions(table.value, 0, &mask, &diag), diag, "geom scan");
    expect(mask == (1u << CUGEO_GEOMETRY_CUDA_XYZ), "geom scan dimensions");
    require(cugeo_geometry_cudf_table_scan_wkb_dimensions(table.value, 1, &mask, &diag), diag, "pt scan");
    expect(mask == (1u << CUGEO_GEOMETRY_CUDA_XY), "pt scan dimensions");
    auto const name = column_info(source, "name");
    expect(name.is_geometry == 0, "attribute column");
  }
  // Round trip: a complete read returns every row with its exact WKB.
  {
    auto const keys = read_back(context, main_path, nullptr);
    expect(keys.size() == static_cast<std::size_t>(kRows), "complete read rows");
    for (std::int64_t r = 0; r < kRows; ++r) expect(keys[r] == r, "complete read keys");
  }
  // Pruned read: x in [250, 349] touches row groups 2 and 3 only.
  {
    double const envelope[4] = {250.25, -1e9, 349.0, 1e9};
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
    auto const keys = read_back(context, main_path, envelope, &info);
    expect(info.row_groups_total == kRows / kChunkRows, "row groups total");
    expect(info.row_groups_pruned == kRows / kChunkRows - 2, "row groups pruned");
    expect(keys.size() == 200, "pruned read rows");
    for (std::size_t i = 0; i < keys.size(); ++i)
      expect(keys[i] == static_cast<std::int64_t>(200 + i), "pruned read keys");
  }
  // An envelope beyond every square prunes every group.
  {
    double const envelope[4] = {5000.0, 0.0, 6000.0, 1.0};
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
    auto const keys = read_back(context, main_path, envelope, &info);
    expect(keys.empty() && info.row_groups_pruned == kRows / kChunkRows, "prune everything");
  }
  // Byte-bounded chunks: a 2 KiB WKB bound splits every 100-row chunk.
  {
    auto split = request;
    split.path = root / "split.parquet";
    split.chunk_bytes = 2048;
    auto const written = write(context, split);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, written, "split write");
    expect(written.info.chunks > kRows / kChunkRows, "split write chunks");
    auto const keys = read_back(context, split.path, nullptr);
    expect(keys.size() == static_cast<std::size_t>(kRows), "split read rows");
    double const envelope[4] = {250.25, -1e9, 349.0, 1e9};
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_filtered_read_info);
    auto const pruned = read_back(context, split.path, envelope, &info);
    expect(info.row_groups_total == written.info.chunks, "split row groups");
    expect(!pruned.empty() && pruned.size() < 200 && pruned.front() <= 250 &&
               pruned.back() >= 349,
           "split pruned read covers the envelope");
  }
  // Selected attributes in a chosen order, geometry only as primary.
  {
    auto selected = request;
    selected.path = root / "selected.parquet";
    selected.flags = 0;
    selected.attribute_columns = {0};
    selected.geometries = {geometry_column("pt", "pt_bbox", points.value),
                           geometry_column("geom", "geom_bbox", regions.value)};
    selected.primary = 1;
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, write(context, selected), "selected write");
    Source source{context, selected.path};
    expect(column_info(source, "pt").bbox_prunable == 1, "pt covering");
    expect(column_info(source, "pt").geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL,
           "selected pt crs null");
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_info);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_parquet_source_get_info(source.value, &info, &diag), diag, "selected info");
    expect(info.column_count == 5, "selected column count");
  }
  // Zero rows: a readable file with the same schema and no rows.
  {
    Geometry none{upload_regions(context.spatial, 0)};
    WriteRequest empty;
    empty.path = root / "empty.parquet";
    empty.flags = 0;
    empty.geometries = {geometry_column("geom", "geom_bbox", none.value)};
    auto const written = write(context, empty);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, written, "empty write");
    expect(written.info.rows == 0 && written.info.chunks == 1, "empty write info");
    Source source{context, empty.path};
    auto const geom = column_info(source, "geom");
    expect(geom.is_geometry == 1 && geom.geometry_family_mask == 0, "empty geometry types");
  }
  // CRS forms: an explicit null and the omitted (CRS84) form.
  {
    WriteRequest forms;
    forms.path = root / "crs-forms.parquet";
    forms.flags = 0;
    forms.geometries = {geometry_column("pt", "", points.value, {},
                                        CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS),
                        geometry_column("geom", "", regions.value, "null")};
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, write(context, forms), "crs forms write");
    Source source{context, forms.path};
    expect(column_info(source, "pt").geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED,
           "omitted crs");
    expect(column_info(source, "geom").geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL,
           "explicit null crs");
  }
  // Source metadata the Rust plan admits on: edges and the crs form, plus
  // the root-header dimension scan of a plain-binary WKB column.
  {
    auto const point_xy = std::string{"\x01"} + le32(1) + le_doubles({1, 2});
    auto const point_z_iso = std::string{"\x01"} + le32(1001) + le_doubles({1, 2, 3});
    auto const point_m_ewkb = std::string{"\x01"} + le32(0x40000001u) + le_doubles({1, 2, 3});
    auto const point_zm_iso_be = std::string{"\x00\x00\x00\x0b\xb9", 5} + std::string(32, '\0');
    auto const plain = root / "plain.parquet";
    write_wkb_file(plain, {point_xy, point_z_iso, std::nullopt, point_m_ewkb}, {});
    {
      Source source{context, plain};
      auto const wkb = column_info(source, "wkb");
      expect(wkb.is_geometry == 0 && wkb.geometry_edges == CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_NONE &&
                 wkb.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE,
             "plain binary has no geometry metadata");
    }
    expect(scan_dimensions(context, plain) ==
               ((1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYZ) | (1u << CUGEO_GEOMETRY_CUDA_XYM)),
           "plain scan dimensions");
    auto const xy_only = root / "plain-xy.parquet";
    write_wkb_file(xy_only, {point_xy, std::nullopt, point_xy}, {});
    expect(scan_dimensions(context, xy_only) == (1u << CUGEO_GEOMETRY_CUDA_XY), "XY-only scan");
    auto const odd = root / "plain-odd.parquet";
    write_wkb_file(odd, {point_zm_iso_be, std::string{"\x01\x01", 2}, std::string{}}, {});
    expect(scan_dimensions(context, odd) == ((1u << CUGEO_GEOMETRY_CUDA_XYZM) | 16u), "odd rows scan");
    (void)scan_dimensions(context, odd, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, 0);

    struct Form final {
      char const* name;
      std::string extra;
      std::uint32_t edges;
      std::uint32_t crs;
      std::int32_t srid{};
      std::string_view object{};
    };
    Form const forms[] = {
        {"planar-omitted", "", CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OMITTED},
        {"spherical-null", R"(,"edges":"spherical","crs":null)", CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_SPHERICAL,
         CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL},
        {"planar-object", R"(,"edges":"planar","crs":{"id":{"code":4326}})",
         CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT},
        {"other-other", R"(,"edges":"geodesic","crs":"OGC:CRS84")", CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_OTHER,
         CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER},
        {"epsg", R"(,"crs":{"id":{"authority":"EPSG","code":4326}})",
         CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, 4326,
         R"({"id":{"authority":"EPSG","code":4326}})"},
        {"esri", R"(,"crs":{"id":{"authority":"esri","code":"102100"}})",
         CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, 102100,
         R"({"id":{"authority":"esri","code":"102100"}})"},
        {"absent-esri", R"(,"crs":{"id":{"authority":"ESRI","code":3857}})",
         CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, 0,
         R"({"id":{"authority":"ESRI","code":3857}})"},
        {"absent-epsg", R"(,"crs":{"id":{"authority":"EPSG","code":900913}})",
         CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, 0,
         R"({"id":{"authority":"EPSG","code":900913}})"},
        {"opaque", R"(,"crs":{"id":{"authority":"OGC","code":"CRS84"}})",
         CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, 0,
         R"({"id":{"authority":"OGC","code":"CRS84"}})"},
    };
    for (auto const& form : forms) {
      auto const path = root / (std::string{"geo-"} + form.name + ".parquet");
      write_wkb_file(path, {point_xy}, geo_footer(form.extra));
      Source source{context, path};
      auto const wkb = column_info(source, "wkb");
      expect(wkb.is_geometry == 1, std::string{form.name} + " is geometry");
      expect(wkb.geometry_edges == form.edges, std::string{form.name} + " edges");
      expect(wkb.geometry_crs_state == form.crs, std::string{form.name} + " crs form");
      expect(wkb.geometry_srid == form.srid, std::string{form.name} + " stored catalog label");
      if (!form.object.empty())
        expect(text_of(wkb.geometry_crs) == form.object, std::string{form.name} + " raw CRS JSON");
    }
  }
  // Fail closed.
  {
    expect_status(CUGEO_GEOMETRY_CUDF_IO_ERROR, write(context, request), "existing path");
    auto replace = request;
    replace.flags |= CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE;
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, write(context, replace), "replace");

    auto duplicate = request;
    duplicate.path = root / "duplicate.parquet";
    duplicate.geometries = {geometry_column("name", "", regions.value)};
    expect_status(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, write(context, duplicate), "duplicate attribute name");
    duplicate.geometries = {geometry_column("geom", "geom", regions.value)};
    expect_status(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, write(context, duplicate), "duplicate covering name");
    expect(!std::filesystem::exists(duplicate.path), "no output after failure");

    Geometry fewer{upload_regions(context.spatial, kRows - 1)};
    auto mismatch = request;
    mismatch.path = root / "mismatch.parquet";
    mismatch.geometries = {geometry_column("geom", "geom_bbox", fewer.value)};
    expect_status(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, write(context, mismatch), "row count mismatch");

    auto bad_crs = request;
    bad_crs.path = root / "bad-crs.parquet";
    bad_crs.geometries = {geometry_column("geom", "", regions.value, "EPSG:4326")};
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, write(context, bad_crs), "bad crs");

    auto omit_with_crs = request;
    omit_with_crs.path = root / "omit-with-crs.parquet";
    omit_with_crs.geometries = {geometry_column("geom", "", regions.value, crs,
                                                CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS)};
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, write(context, omit_with_crs), "omit flag with crs");
    auto malformed = request;
    malformed.path = root / "malformed-crs.parquet";
    malformed.geometries = {geometry_column("geom", "", regions.value, R"({"id":})")};
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, write(context, malformed), "malformed crs JSON");
    malformed.geometries = {geometry_column("geom", "", regions.value, R"({"id":1} {})")};
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, write(context, malformed), "trailing crs JSON");

    // GeoParquet 1.1 cannot declare M or ZM: refused before any file exists.
    for (std::uint8_t dimension : {std::uint8_t{CUGEO_GEOMETRY_CUDA_XYM}, std::uint8_t{CUGEO_GEOMETRY_CUDA_XYZM}}) {
      Geometry measured{upload_points(context.spatial, kRows, dimension)};
      auto m = request;
      m.path = root / "measured.parquet";
      m.geometries = {geometry_column("pt", "", measured.value)};
      expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, write(context, m), "M/ZM rows");
      expect(!std::filesystem::exists(m.path) && !has_temporaries(root),
             "no output after M/ZM refusal");
    }

    auto tiny = request;
    tiny.path = root / "tiny.parquet";
    tiny.chunk_bytes = 16;
    expect_status(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, write(context, tiny), "row above chunk bytes");
    expect(!std::filesystem::exists(tiny.path), "no output after limit failure");

    auto primary = request;
    primary.path = root / "primary.parquet";
    primary.primary = 2;
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, write(context, primary), "primary column");

    auto no_table = request;
    no_table.path = root / "no-table.parquet";
    no_table.attributes = nullptr;
    expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, write(context, no_table), "attributes flag without table");
  }
  // A CugeoGeometryCuda budget too small for the export is reported with the SDK's
  // capacity message, not retried as a chunk split. The budget is the regions'
  // own footprint plus a quarter: the spatial child charges whole pinned pages
  // without a pool and 256-byte allocations through the context's pool
  // (cugeo_geometry_cuda_device_allocator), and either way the export needs more.
  {
    std::uint64_t upload = 0;
    {
      Context probe;
      Geometry regions{upload_regions(probe.spatial, kRows)};
      upload = spatial_owned_bytes(probe.spatial);
    }
    expect(upload != 0, "the uploaded regions own no spatial bytes");
    Context small{upload + upload / 4};
    Geometry big{upload_regions(small.spatial, kRows)};
    WriteRequest capacity;
    capacity.path = root / "capacity.parquet";
    capacity.flags = 0;
    capacity.chunk_rows = kRows;
    capacity.geometries = {geometry_column("geom", "", big.value)};
    auto const written = write(small, capacity);
    expect_status(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, written, "spatial budget");
    expect(std::string_view{written.diag.message}.find("chunk byte bound") ==
               std::string_view::npos,
           "capacity is not a chunk split: " + std::string{written.diag.message});
    expect(!std::filesystem::exists(capacity.path), "no output after capacity failure");
    expect(std::string_view{written.diag.message}.find("budget") != std::string_view::npos,
           "capacity carries the SDK message: " + std::string{written.diag.message});
  }
  expect(!has_temporaries(root), "no temporary outputs remain");
  if (keep == nullptr || keep[0] == '\0') std::filesystem::remove_all(root);
  std::cout << "live_geoparquet_write_test: ok\n";
  return 0;
}
