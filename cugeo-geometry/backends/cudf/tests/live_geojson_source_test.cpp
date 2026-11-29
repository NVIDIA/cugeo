// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Live GeoJSON source test: FeatureCollection and GeoJSONSeq documents
// written to a temporary directory, every property cell against values
// computed here (FLOAT64 bit-exact against strtod), column typing and type conflicts,
// id columns, typed open failures, CUDA exhaustion under the JSON read, the
// CRS84 binding, the geometry decode bridge, empty documents, and a generated
// document larger than one 64 MiB staging chunk.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"

#include "sdk_decode_fault.hpp"
#include "srid_mismatch_expectations.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <rmm/aligned.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/std/__exception/cuda_error.h>
#include <cuda/stream_ref>

#include <cuda_runtime_api.h>
#include <kvikio/bounce_buffer.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::uint64_t kMiB = 1024 * 1024;

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

std::string_view text(cugeo_geometry_cudf_bytes value) {
  return {reinterpret_cast<char const*>(value.data), value.size};
}

cugeo_geometry_cudf_diagnostic diagnostic() { return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic); }

void require(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag) {
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << diag.message << '\n';
  assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS);
}

void require_cuda(cudaError_t status) {
  if (status != cudaSuccess) std::cerr << cudaGetErrorString(status) << '\n';
  assert(status == cudaSuccess);
}

using Context = cugeo::geometry::cudf::test::NativeContext;
using cugeo::geometry::cudf::test::download;

std::filesystem::path directory;
// --host-staging forces CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_HOST for every source
// (sanitizer runs: initcheck does not track KvikIO's batched copies).
bool force_host_staging = false;

// Writes `content` to `name` in the test directory and returns its path.
std::string write(std::string const& name, std::string const& content) {
  auto const path = (directory / name).string();
  cugeo::geometry::cudf::test::write_file(path, content);
  return path;
}

cugeo_geometry_cudf_status open(cugeo_geometry_cudf_context* context, std::string const& path, std::uint32_t format,
                  cugeo_geometry_cudf_geojson_source** source, cugeo_geometry_cudf_diagnostic& diag, bool host = false) {
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geojson_source_desc);
  descriptor.path = bytes(path);
  descriptor.format = format;
  descriptor.staging =
      host || force_host_staging ? CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_HOST : CUGEO_GEOMETRY_CUDF_GEOJSON_STAGING_AUTO;
  diag = diagnostic();
  return cugeo_geometry_cudf_geojson_source_open(context, &descriptor, source, &diag);
}

struct Source final {
  Source(cugeo_geometry_cudf_context* context, std::string const& path,
         std::uint32_t format = CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION, bool host = false) {
    auto diag = diagnostic();
    require(open(context, path, format, &value, diag, host), diag);
    info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geojson_source_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_geojson_source_get_info(value, &info, &diag), diag);
    assert(text(info.path) == path && info.format == format);
    for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
      auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_geojson_source_get_column_info(value, ordinal, &column, &diag), diag);
      assert(column.ordinal == ordinal);
      columns.push_back(column);
    }
    auto const& geometry = columns.back();
    assert(text(geometry.name) == "geometry" && geometry.is_geometry == 1);
    assert(geometry.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY && geometry.nullable == 1);
    assert(text(geometry.geometry_encoding) == "GeoJSON");
    assert(geometry.geometry_family_mask == 0 && geometry.geometry_srid == 4326);
    assert(geometry.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER &&
           geometry.geometry_crs_format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON &&
           text(geometry.geometry_crs) == R"("OGC:CRS84")");
    assert(geometry.geometry_axes == ((1u << CUGEO_GEOMETRY_CUDA_XY) | (1u << CUGEO_GEOMETRY_CUDA_XYZ)));
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
    diag = diagnostic();
    assert(cugeo_geometry_cudf_geojson_source_get_column_info(value, info.column_count, &column, &diag) ==
           CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_geojson_source_release(value); }

  std::vector<std::string> names() const {
    std::vector<std::string> out;
    for (auto const& column : columns) out.emplace_back(text(column.name));
    return out;
  }
  cugeo_geometry_cudf_parquet_column_info const& column(std::string_view name) const {
    for (auto const& column : columns)
      if (text(column.name) == name) return column;
    std::cerr << "no column " << name << '\n';
    assert(false);
    return columns.front();
  }

  cugeo_geometry_cudf_geojson_source* value{};
  cugeo_geometry_cudf_geojson_source_info info{};
  std::vector<cugeo_geometry_cudf_parquet_column_info> columns;
};

cugeo_geometry_cudf_status read(Source const& source, std::vector<std::string> const& names, cugeo_geometry_cudf_table** table,
                  cugeo_geometry_cudf_diagnostic& diag) {
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto const& name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.empty() ? nullptr : columns.data();
  projection.input_id = bytes("geojson");
  diag = diagnostic();
  return cugeo_geometry_cudf_geojson_source_read(source.value, &projection, table, &diag);
}

std::string hex(void const* data, std::size_t size) {
  static char const digits[] = "0123456789abcdef";
  std::string out;
  auto const* p = static_cast<std::uint8_t const*>(data);
  for (std::size_t i = 0; i < size; ++i) {
    out.push_back(digits[p[i] >> 4]);
    out.push_back(digits[p[i] & 15]);
  }
  return out;
}

// Canonical cells: "s:<utf8>", "i:<int64>", "f:<binary64 hex>", "b:0|1",
// "null".
std::vector<std::string> cells(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  auto const rows = view.row_count;
  std::vector<bool> valid(rows, true);
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    auto const mask = download(view.validity.data, view.validity.byte_length, stream);
    for (std::uint64_t r = 0; r < rows; ++r) {
      auto const bit = view.validity.bit_offset + r;
      valid[r] = (mask[bit / 8] >> (bit % 8)) & 1;
    }
  } else {
    assert(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  }
  std::vector<std::string> out(rows);
  if (view.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_TEXT) {
    assert(view.offset_width == 4);
    auto const offsets_raw = download(view.offsets, view.offsets_bytes, stream);
    auto const chars = download(view.chars, view.chars_bytes, stream);
    std::vector<std::int32_t> offsets(rows + 1);
    std::memcpy(offsets.data(), offsets_raw.data(), offsets_raw.size());
    for (std::uint64_t r = 0; r < rows; ++r)
      out[r] = "s:" + std::string(reinterpret_cast<char const*>(chars.data()) + offsets[r],
                                  offsets[r + 1] - offsets[r]);
  } else {
    auto const values = download(view.values, view.values_bytes, stream);
    auto const width = rows == 0 ? 0 : values.size() / rows;
    for (std::uint64_t r = 0; r < rows; ++r) {
      auto const* p = values.data() + r * width;
      switch (view.source_type) {
        case CUGEO_GEOMETRY_CUDF_SOURCE_INT64: {
          std::int64_t v;
          std::memcpy(&v, p, 8);
          out[r] = "i:" + std::to_string(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64: out[r] = "f:" + hex(p, 8); break;
        case CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8: out[r] = p[0] ? "b:1" : "b:0"; break;
        default: assert(false);
      }
    }
  }
  for (std::uint64_t r = 0; r < rows; ++r)
    if (!valid[r]) out[r] = "null";
  return out;
}

std::string f(char const* literal) {
  double const value = std::strtod(literal, nullptr);
  return "f:" + hex(&value, 8);
}

void expect_cells(Source const& source, std::vector<std::string> const& names,
                  std::vector<std::vector<std::string>> const& want) {
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(read(source, names, &table, diag), diag);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(info.row_count == source.info.feature_count && info.column_count == names.size());
  for (std::size_t index = 0; index < names.size(); ++index) {
    auto const got = cells(table, index);
    assert(got.size() == want[index].size());
    for (std::size_t row = 0; row < got.size(); ++row)
      if (got[row] != want[index][row]) {
        std::cerr << names[index] << " row " << row << ": got " << got[row] << " want "
                  << want[index][row] << '\n';
        assert(false);
      }
  }
  cugeo_geometry_cudf_table_release(table);
}

void expect_read_failure(Source const& source, std::vector<std::string> const& names,
                         cugeo_geometry_cudf_status status, std::string_view message) {
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_diagnostic diag{};
  auto const got = read(source, names, &table, diag);
  if (got != status || std::string_view{diag.message}.find(message) == std::string_view::npos) {
    std::cerr << "status " << got << " message '" << diag.message << "', want " << status << " '"
              << message << "'\n";
    assert(false);
  }
  assert(table == nullptr);
}

void expect_open_failure(cugeo_geometry_cudf_context* context, std::string const& name,
                         std::string const& content, cugeo_geometry_cudf_status status, std::string_view message,
                         std::uint32_t format = CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION) {
  cugeo_geometry_cudf_geojson_source* source{};
  cugeo_geometry_cudf_diagnostic diag{};
  auto const got = open(context, write(name, content), format, &source, diag);
  if (got != status || std::string_view{diag.message}.find(message) == std::string_view::npos) {
    std::cerr << name << ": status " << got << " message '" << diag.message << "', want "
              << status << " '" << message << "'\n";
    assert(false);
  }
  assert(source == nullptr);
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value, std::uint32_t srid = 4326) {
  cugeo_geometry_cuda_geometry_identity result{};
  result.hi = 0x474a;
  result.lo = value;
  result.assurance_hi = result.hi;
  result.assurance_lo = result.lo;
  result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  result.srid = srid;
  return result;
}

std::uint64_t next_identity = 1;

cugeo_geometry_cuda_geometry_info decode(Source const& source, std::uint32_t kind,
                           cugeo_geometry_cudf_status expected = CUGEO_GEOMETRY_CUDF_SUCCESS, std::uint32_t srid = 4326,
                           std::string_view message = {}) {
  auto const id = identity(next_identity++, srid);
  void* geometry{};
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  auto diag = diagnostic();
  auto const status =
      cugeo_geometry_cudf_geojson_source_decode_geometry(source.value, kind, &id, 0, nullptr, &geometry, &info, &diag);
  if (status != expected ||
      std::string_view{diag.message}.find(message) == std::string_view::npos) {
    std::cerr << "decode status " << status << ": " << diag.message << '\n';
    assert(false);
  }
  assert((geometry != nullptr) == (expected == CUGEO_GEOMETRY_CUDF_SUCCESS));
  if (geometry) cugeo_geometry_cudf_spatial_geometry_release(geometry);
  return info;
}

void typed_properties(cugeo_geometry_cudf_context* context) {
  auto const path = write("typed.geojson", R"({"type":"FeatureCollection","features":[
{"type":"Feature","id":7,"geometry":{"type":"Point","coordinates":[179.5,-10.25]},
 "properties":{"name":"caf\u00e9 \"one\"\n","pop":12,"area":1,"flag":true,"mixed":"x",
  "nested":{"a":[1,2]},"big":1,"inf":1.0,"sparse":null,"none":null}},
{"type":"Feature","id":-3,"geometry":null,
 "properties":{"pop":-9223372036854775808,"area":2.5e-3,"flag":false,"mixed":2,
  "nested":3,"big":123456789012345678901234567890,"inf":1e400}},
{"type":"Feature","geometry":{"type":"Point","coordinates":[-180,90,5]},"properties":null},
{"type":"Feature","id":9223372036854775807,"geometry":{"type":"Point","coordinates":[0.1,-0.0]},
 "properties":{"name":"\ud83d\ude00","area":-7,"sparse":"s","pop":null}}
]})");
  Source source{context, path};
  assert(source.info.feature_count == 4 && source.info.document_flags == 0);
  assert((source.names() == std::vector<std::string>{"id", "name", "pop", "area", "flag", "mixed",
                                                      "nested", "big", "inf", "sparse", "none",
                                                      "geometry"}));
  auto const type = [&](char const* name) { return source.column(name).logical_type; };
  assert(type("id") == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && type("name") == CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  assert(type("pop") == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && type("area") == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
  assert(type("flag") == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && type("sparse") == CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  assert(type("none") == CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  for (auto const* opaque : {"mixed", "nested", "big", "inf"}) {
    assert(type(opaque) == CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE);
    expect_read_failure(source, {"name", opaque}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        std::string{"GeoJSON property '"} + opaque + "'");
  }
  for (auto const& column : source.columns) assert(column.nullable == 1);
  expect_cells(source, {"area", "id", "name", "pop", "flag", "sparse", "none"},
               {{f("1"), f("2.5e-3"), "null", f("-7")},
                {"i:7", "i:-3", "null", "i:9223372036854775807"},
                {"s:caf\xc3\xa9 \"one\"\n", "null", "null", "s:\xf0\x9f\x98\x80"},
                {"i:12", "i:-9223372036854775808", "null", "null"},
                {"b:1", "b:0", "null", "null"},
                {"null", "null", "null", "s:s"},
                {"null", "null", "null", "null"}});
  expect_cells(source, {}, {});
  expect_read_failure(source, {"geometry"}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "decode it");
  expect_read_failure(source, {"missing"}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing GeoJSON");
  expect_read_failure(source, {"pop", "pop"}, CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate");

  auto const points = decode(source, CUGEO_GEOMETRY_CUDA_POINT);
  assert(points.rows == 4);
  auto const any = decode(source, CUGEO_GEOMETRY_CUDA_ANY);
  assert(any.rows == 4 && any.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
  decode(source, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  // RFC 7946: the only binding is SRID 4326, crs or not.
  decode(source, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, 3857, "identity.srid must be 4326");

}

void admitted_geometry(cugeo_geometry_cudf_context* context) {
  Source damaged{context, write("admitted.geojson", R"({"type":"FeatureCollection","features":[
{"type":"Feature","geometry":{"type":"Point","coordinates":[0.5,0.5]},"properties":{}},
{"type":"Feature","geometry":{"type":"Point","coordinates":[1]},"properties":{}},
{"type":"Feature","geometry":null,"properties":{}},
{"type":"Feature","geometry":{"type":"Point","coordinates":[]},"properties":{}}]})")};
  decode(damaged, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  auto const id = identity(next_identity++);
  auto rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  cugeo_geometry_cuda_geometry_info admitted_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  void* geometry{};
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_geojson_source_decode_geometry(
              damaged.value, CUGEO_GEOMETRY_CUDA_POINT, &id, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &rejections,
              &geometry, &admitted_info, &diag), diag);
  assert(admitted_info.rows == 4 && admitted_info.identity.srid == 4326);
  assert(rejections.rejected_rows == 1 && rejections.first_rejected_row == 1);
  assert(rejections.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && rejections.rejected_bytes == 4);
  assert(download(rejections.rejected, rejections.rejected_bytes, nullptr) ==
         (std::vector<std::uint8_t>{0, 1, 0, 0}));
  cugeo_geometry_cudf_spatial_geometry_release(geometry);
  cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);

  for (auto const& [suffix, invalid, expected] : {
           std::tuple{"unsupported-family", R"({"type":"Polygon","coordinates":[[[0,0],[1,0],[0,1],[0,0]]]})",
                      CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE},
           std::tuple{"family", R"({"type":"GeometryCollection","geometries":[]})",
                      CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE},
           std::tuple{"crs", R"({"type":"Point","coordinates":[1,2],"crs":{"type":"name","properties":{"name":"EPSG:3857"}}})",
                      CUGEO_GEOMETRY_CUDF_SRID_MISMATCH}}) {
    Source refused{context, write(std::string{suffix} + "-admission.geojson",
        std::string{R"({"type":"FeatureCollection","features":[{"type":"Feature","properties":{},"geometry":{"type":"Point","coordinates":[1]}},{"type":"Feature","properties":{},"geometry":)"} +
            invalid + "}]}")};
    rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
    geometry = nullptr;
    diag = diagnostic();
    assert(cugeo_geometry_cudf_geojson_source_decode_geometry(
               refused.value, CUGEO_GEOMETRY_CUDA_POINT, &id, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &rejections,
               &geometry, &admitted_info, &diag) == expected);
    assert(geometry == nullptr && rejections.rejected_owner == nullptr);
  }
}

// Every SDK status, and a status the SDK does not define, maps to the
// cugeo_geometry_cudf_status of its decode row in contracts/status-classes.toml; a genuine
// rejection stays a data error.
void injected_decode_statuses(cugeo_geometry_cudf_context* context) {
  Source source{context, write("injected.geojson", R"({"type":"FeatureCollection","features":[
{"type":"Feature","geometry":{"type":"Point","coordinates":[1,2]},"properties":{}}]})")};
  for (auto const& fault : sdk_decode_fault::kFaults) {
    sdk_decode_fault::Armed const armed{fault};
    auto const id = identity(next_identity++, 4326);
    void* geometry{};
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_geojson_source_decode_geometry(source.value, CUGEO_GEOMETRY_CUDA_POINT, &id, 0, nullptr,
                                                             &geometry, &info, &diag);
    sdk_decode_fault::expect(fault, &cugeo::geometry::cudf::detail::SdkStatusMap::decode, status, diag.message);
    assert(geometry == nullptr);
  }
  assert(decode(source, CUGEO_GEOMETRY_CUDA_POINT).rows == 1);
}

// FLOAT64 is exactly rounded from the source text (the SDK decimal parser):
// an id column, fractions mixed with integers beyond int64, exponents,
// subnormals, signed zero, 17 significant digits and halfway cases.
void exact_numbers(cugeo_geometry_cudf_context* context) {
  auto const path = write("numbers.geojson", R"({"type":"FeatureCollection","features":[
{"type":"Feature","id":1.5,"geometry":null,"properties":{"bigfrac":0.5,"x":2.2250738585072011e-308,"n":1}},
{"type":"Feature","id":2,"geometry":null,"properties":{"bigfrac":123456789012345678901234567890,"x":-0.0,"n":2}},
{"type":"Feature","id":-7e-3,"geometry":null,"properties":{"bigfrac":-99999999999999999999,"x":4.9e-324,"n":3}},
{"type":"Feature","geometry":null,"properties":{"bigfrac":null,"x":9007199254740993,"n":4}},
{"type":"Feature","id":1E+2,"geometry":null,"properties":{"x":0.30000000000000004441,"n":5}},
{"type":"Feature","id":0,"geometry":null,"properties":{"x":1.7976931348623157e308,"n":6}}
]})");
  Source source{context, path};
  assert((source.names() == std::vector<std::string>{"id", "bigfrac", "x", "n", "geometry"}));
  assert(source.column("id").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
  assert(source.column("bigfrac").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
  assert(source.column("x").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
  assert(source.column("n").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64);
  expect_cells(source, {"id", "bigfrac", "x", "n"},
               {{f("1.5"), f("2"), f("-7e-3"), "null", f("1E+2"), f("0")},
                {f("0.5"), f("123456789012345678901234567890"), f("-99999999999999999999"), "null",
                 "null", "null"},
                {f("2.2250738585072011e-308"), f("-0.0"), f("4.9e-324"), f("9007199254740993"),
                 f("0.30000000000000004441"), f("1.7976931348623157e308")},
                {"i:1", "i:2", "i:3", "i:4", "i:5", "i:6"}});
  // Only FLOAT64 and OPAQUE columns: no typed read runs.
  Source floats{context,
                write("floats.geojsonl",
                      R"({"type":"Feature","geometry":null,"properties":{"a":1.25,"o":[1]}}
{"type":"Feature","geometry":null,"properties":{"a":3,"o":{}}}
)"),
                CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE};
  assert(floats.column("a").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
  assert(floats.column("o").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE);
  expect_cells(floats, {"a"}, {{f("1.25"), f("3")}});
  expect_read_failure(floats, {"o"}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoJSON property 'o'");
}

void sequence(cugeo_geometry_cudf_context* context) {
  // RS-separated and LF-separated records, string ids mixed with a number
  // (an OPAQUE id column), no properties.
  auto const path = write("sequence.geojsonl",
                          "\x1e{\"type\":\"Feature\",\"id\":\"a\",\"geometry\":{\"type\":"
                          "\"LineString\",\"coordinates\":[[0,0],[1,1]]},\"properties\":{}}\n"
                          "{\"type\":\"Feature\",\"id\":2,\"geometry\":{\"type\":\"Polygon\","
                          "\"coordinates\":[[[0,0],[1,0],[1,1],[0,0]]]}}\n");
  Source source{context, path, CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE};
  assert(source.info.feature_count == 2);
  assert((source.names() == std::vector<std::string>{"id", "geometry"}));
  assert(source.column("id").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE);
  expect_read_failure(source, {"id"}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoJSON property 'id'");
  auto const any = decode(source, CUGEO_GEOMETRY_CUDA_ANY);
  assert(any.rows == 2 && any.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON));
  decode(source, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);

  // Without ids a property named "id" is an ordinary column.
  Source plain{context,
               write("plain.geojsonl",
                     "{\"type\":\"Feature\",\"geometry\":null,\"properties\":{\"id\":\"x\"}}\n"),
               CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE};
  assert((plain.names() == std::vector<std::string>{"id", "geometry"}));
  expect_cells(plain, {"id"}, {{"s:x"}});
  assert(decode(plain, CUGEO_GEOMETRY_CUDA_ANY).rows == 1);

  // A FeatureCollection is not a sequence record.
  expect_open_failure(context, "fc-as-seq.geojsonl",
                      R"({"type":"FeatureCollection","features":[]})", CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      "invalid GeoJSON document", CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE);
}

void empty_and_flags(cugeo_geometry_cudf_context* context) {
  for (auto const& [name, content, format] :
       {std::tuple{"empty.geojson", std::string{R"({"type":"FeatureCollection","features":[]})"},
                   CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION},
        std::tuple{"empty.geojsonl", std::string{" \n"}, CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE},
        std::tuple{"zero.geojsonl", std::string{}, CUGEO_GEOMETRY_CUDF_GEOJSON_SEQUENCE}}) {
    Source source{context, write(name, content), static_cast<std::uint32_t>(format)};
    assert(source.info.feature_count == 0 && source.info.column_count == 1);
    assert(source.info.file_bytes == content.size());
    expect_cells(source, {}, {});
    assert(decode(source, CUGEO_GEOMETRY_CUDA_POINT).rows == 0);
  }
  // A BOM and a root CRS84: the flags are reported; SRID 4326 is the only
  // binding either way.
  Source crs84{context,
               write("crs84.geojson",
                     "\xef\xbb\xbf{\"type\":\"FeatureCollection\",\"crs\":{\"type\":\"name\","
                     "\"properties\":{\"name\":\"urn:ogc:def:crs:OGC:1.3:CRS84\"}},\"features\":"
                     "[{\"type\":\"Feature\",\"geometry\":{\"type\":\"Point\",\"coordinates\":"
                     "[1,2]},\"properties\":{\"k\":true}}]}")};
  assert(crs84.info.document_flags ==
         (CUGEO_GEOMETRY_CUDF_GEOJSON_DOCUMENT_BOM | CUGEO_GEOMETRY_CUDF_GEOJSON_DOCUMENT_CRS84));
  assert(decode(crs84, CUGEO_GEOMETRY_CUDA_POINT).rows == 1);
  decode(crs84, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, 3857, "identity.srid must be 4326");
}

// The same document with and without redundant CRS84 members (root, and
// on one geometry) reads and decodes identically; only the informational
// flag differs.
void redundant_crs84(cugeo_geometry_cudf_context* context) {
  std::string const crs =
      R"({"type":"name","properties":{"name":"urn:ogc:def:crs:OGC::CRS84"}})";
  auto document = [&](bool named) {
    std::string const root = named ? R"("crs":)" + crs + "," : "";
    std::string const row = named ? R"(,"crs":)" + crs : "";
    return R"({"type":"FeatureCollection",)" + root + R"("features":[
{"type":"Feature","id":1,"geometry":{"type":"Polygon","coordinates":[[[179,-1],[-179,-1],[-179,1],[179,1],[179,-1]]])" +
           row + R"(},"properties":{"n":"a","v":1.25}},
{"type":"Feature","id":2,"geometry":null,"properties":{"n":null,"v":-3}},
{"type":"Feature","id":3,"geometry":{"type":"MultiPolygon","coordinates":[[[[0,0,1],[1,0,1],[1,1,2],[0,0,1]]]]},"properties":{"n":"c"}}
]})";
  };
  Source plain{context, write("crs-absent.geojson", document(false))};
  Source named{context, write("crs-named.geojson", document(true))};
  assert(plain.info.document_flags == 0 &&
         named.info.document_flags == CUGEO_GEOMETRY_CUDF_GEOJSON_DOCUMENT_CRS84);
  assert(plain.info.feature_count == 3 && named.info.feature_count == 3);
  assert(plain.names() == named.names());
  for (std::size_t k = 0; k < plain.columns.size(); ++k) {
    auto const& a = plain.columns[k];
    auto const& b = named.columns[k];
    assert(a.logical_type == b.logical_type && a.source_type == b.source_type &&
           a.geometry_srid == b.geometry_srid &&
           std::memcmp(&a.type_digest, &b.type_digest, sizeof(a.type_digest)) == 0);
  }
  std::vector<std::string> const names{"id", "n", "v"};
  cugeo_geometry_cudf_table* tables[2]{};
  Source const* sources[2]{&plain, &named};
  for (int s = 0; s < 2; ++s) {
    auto diag = diagnostic();
    require(read(*sources[s], names, &tables[s], diag), diag);
  }
  for (std::uint64_t column = 0; column < names.size(); ++column)
    assert(cells(tables[0], column) == cells(tables[1], column));
  cugeo_geometry_cudf_table_release(tables[0]);
  cugeo_geometry_cudf_table_release(tables[1]);
  for (auto const kind : {CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDA_ANY}) {
    auto const a = decode(plain, kind);
    auto const b = decode(named, kind);
    assert(a.kind == b.kind && a.family_mask == b.family_mask && a.axes_mask == b.axes_mask &&
           a.rows == b.rows && a.parts == b.parts && a.rings == b.rings &&
           a.vertices == b.vertices && a.identity.srid == 4326 && b.identity.srid == 4326);
    assert(a.rows == 3 && a.vertices == 9 &&
           a.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON) &&
           a.axes_mask == (CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ));
    decode(plain, kind, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, 3857, "identity.srid must be 4326");
    decode(named, kind, CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, 3857, "identity.srid must be 4326");
  }
}

void srid_oracle(cugeo_geometry_cudf_context* context) {
  auto const feature = [](char const* geometry) {
    return std::string{R"({"type":"FeatureCollection","features":[{"type":"Feature","geometry":)"} +
           geometry + R"(,"properties":{}}]})";
  };
  for (auto const* name :
       {"geojson_declared_srid", "geojson_crs_member", "geojson_match", "geojson_declared_0"}) {
    auto const& entry = srid_mismatch_oracle::find(name);
    auto const want = srid_mismatch_expectations::expected_status(entry);
    Source source{context, write(std::string{name} + ".geojson", feature(entry.input))};
    auto const info = decode(source, CUGEO_GEOMETRY_CUDA_POINT, want,
                             static_cast<std::uint32_t>(entry.declared_srid));
    assert(want != CUGEO_GEOMETRY_CUDF_SUCCESS || (info.rows == 1 && info.identity.srid == entry.srid));
  }
  assert(srid_mismatch_expectations::expected_status(
             srid_mismatch_oracle::find("geojson_declared_srid")) == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH);
  assert(srid_mismatch_expectations::expected_status(
             srid_mismatch_oracle::find("geojson_declared_0")) == CUGEO_GEOMETRY_CUDF_DATA_CONTRACT);
  auto const& member = srid_mismatch_oracle::find("geojson_crs_member");
  assert(srid_mismatch_expectations::expected_status(member) == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH);
  expect_open_failure(context, "document-crs.geojson",
                      R"({"type":"FeatureCollection","crs":{"type":"name","properties":)"
                      R"({"name":"EPSG:3857"}},"features":[{"type":"Feature","geometry":)"
                      R"({"type":"Point","coordinates":[1,2]},"properties":{}}]})",
                      srid_mismatch_expectations::expected_status(member), "crs");
}

void open_failures(cugeo_geometry_cudf_context* context) {
  expect_open_failure(context, "truncated.geojson", R"({"type":"FeatureCollection","features":[)",
                      CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid GeoJSON document");
  expect_open_failure(context, "epsg.geojson",
                      R"({"type":"FeatureCollection","crs":{"type":"name","properties":)"
                      R"({"name":"EPSG:3857"}},"features":[]})",
                      CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, "crs");
  expect_open_failure(context, "geometry-name.geojson",
                      R"({"type":"FeatureCollection","features":[{"type":"Feature",)"
                      R"("geometry":null,"properties":{"geometry":1}}]})",
                      CUGEO_GEOMETRY_CUDF_IO_ERROR, "'geometry' collides");
  expect_open_failure(context, "id-name.geojson",
                      R"({"type":"FeatureCollection","features":[{"type":"Feature","id":1,)"
                      R"("geometry":null,"properties":{}},{"type":"Feature","geometry":null,)"
                      R"("properties":{"id":2}}]})",
                      CUGEO_GEOMETRY_CUDF_IO_ERROR, "'id' collides");
  expect_open_failure(context, "duplicate.geojson",
                      R"({"type":"FeatureCollection","features":[{"type":"Feature",)"
                      R"("geometry":null,"properties":{"a":1,"\u0061":2}}]})",
                      CUGEO_GEOMETRY_CUDF_IO_ERROR, "duplicate member");
  expect_open_failure(context, "bad-escape.geojson",
                      R"({"type":"FeatureCollection","features":[{"type":"Feature",)"
                      R"("geometry":null,"properties":{"a":"\q"}}]})",
                      CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid GeoJSON document");
  // A geometry defect is found by the decode, naming its row.
  Source bad{context,
             write("bad-geometry.geojson",
                   R"({"type":"FeatureCollection","features":[{"type":"Feature","geometry":)"
                   R"({"type":"Point","coordinates":[1,2]},"properties":{}},{"type":"Feature",)"
                   R"("geometry":{"type":"GeometryCollection","geometries":[]},"properties":{}}]})")};
  decode(bad, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);

  cugeo_geometry_cudf_geojson_source* source{};
  auto diag = diagnostic();
  assert(open(context, (directory / "absent.geojson").string(), CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION,
              &source, diag) == CUGEO_GEOMETRY_CUDF_IO_ERROR);
  diag = diagnostic();
  assert(open(context, write("x.geojson", "{}"), 3, &source, diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geojson_source_desc);
  auto const path = write("y.geojson", "{}");
  descriptor.path = bytes(path);
  descriptor.format = CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION;
  descriptor.reserved[2] = 1;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_geojson_source_open(context, &descriptor, &source, &diag) ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  descriptor.reserved[2] = 0;
  descriptor.staging = 2;
  diag = diagnostic();
  assert(cugeo_geometry_cudf_geojson_source_open(context, &descriptor, &source, &diag) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(source == nullptr);
}

// The RMM current device resource, replaced for a scope by one that refuses
// every allocation as an exhausted CCCL device pool does: with
// ::cuda::cuda_error carrying cudaErrorMemoryAllocation, which is not a
// std::bad_alloc.
class ExhaustedCurrentResource final {
 public:
  ExhaustedCurrentResource()
      : resource_(allocate, deallocate, this, this),
        previous_(rmm::mr::set_current_device_resource(Any{resource_})) {}
  ExhaustedCurrentResource(ExhaustedCurrentResource const&) = delete;
  ExhaustedCurrentResource& operator=(ExhaustedCurrentResource const&) = delete;
  ~ExhaustedCurrentResource() { rmm::mr::set_current_device_resource(std::move(previous_)); }
  std::uint64_t refusals() const { return refusals_; }

 private:
  using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;
  static void* allocate(std::size_t, ::cuda::stream_ref, void* self) {
    ++static_cast<ExhaustedCurrentResource*>(self)->refusals_;
    throw ::cuda::cuda_error(cudaErrorMemoryAllocation, "exhausted current resource");
  }
  static void deallocate(void*, std::size_t, ::cuda::stream_ref, void*) {}

  std::uint64_t refusals_{};
  rmm::mr::callback_memory_resource resource_;
  Any previous_;
};

// A CUDA exhaustion error from libcudf's JSON read is a resource refusal by
// code, not an I/O error; an absent file stays an I/O error under the same
// exhaustion.
void exhaustion_is_not_io_error(cugeo_geometry_cudf_context* context) {
  auto const path = write("exhaustion.geojson", R"({"type":"FeatureCollection","features":[
{"type":"Feature","geometry":null,"properties":{"name":"a","n":1}},
{"type":"Feature","geometry":null,"properties":{"name":"b","n":2}}]})");
  {
    ExhaustedCurrentResource exhausted;
    cugeo_geometry_cudf_geojson_source* source{};
    cugeo_geometry_cudf_diagnostic diag{};
    auto const status = open(context, path, CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION, &source, diag);
    if (status != CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || diag.status != CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED)
      std::cerr << "exhausted open: status " << status << " diagnostic " << diag.status << ": "
                << diag.message << '\n';
    assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && diag.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
    assert(source == nullptr && exhausted.refusals() != 0);

    auto const absent = (directory / "absent-under-exhaustion.geojson").string();
    diag = diagnostic();
    assert(open(context, absent, CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION, &source, diag) ==
           CUGEO_GEOMETRY_CUDF_IO_ERROR);
    assert(source == nullptr);
  }
  Source recovered{context, path};
  assert(recovered.info.feature_count == 2);
  expect_cells(recovered, {"name", "n"}, {{"s:a", "s:b"}, {"i:1", "i:2"}});
}

// More than one 64 MiB staging chunk: every Feature's properties checked by
// value.
void large(cugeo_geometry_cudf_context* context) {
  constexpr std::uint64_t features = 600'000;
  std::mt19937_64 random(7946);
  std::string document = R"({"type":"FeatureCollection","features":[)";
  document.reserve(features * 140);
  std::vector<std::string> want_k, want_v, want_s;
  for (std::uint64_t k = 0; k < features; ++k) {
    if (k) document += ",\n";
    auto const x = std::to_string(static_cast<double>(k) * 1e-4 - 30.0);
    // Short 6-decimal values, 17 significant digits, and exponent forms.
    char v_text[40];
    double const r = (static_cast<double>(random() >> 11) / 9007199254740992.0 - 0.5) * 720.0;
    switch (k % 3) {
      case 0: std::snprintf(v_text, sizeof v_text, "%.6f", r); break;
      case 1: std::snprintf(v_text, sizeof v_text, "%.17g", r); break;
      default: std::snprintf(v_text, sizeof v_text, "%.16e", r * 1e-200); break;
    }
    std::string const v = v_text;
    document += R"({"type":"Feature","id":)" + std::to_string(k) +
                R"(,"geometry":{"type":"Point","coordinates":[)" + x + ",1.5]}," +
                R"("properties":{"k":)" + std::to_string(k * 3) + R"(,"v":)" + v +
                R"(,"s":"row-)" + std::to_string(k) + R"("}})";
    want_k.push_back("i:" + std::to_string(k * 3));
    want_v.push_back(f(v.c_str()));
    want_s.push_back("s:row-" + std::to_string(k));
  }
  document += "]}";
  assert(document.size() > 64 * kMiB);
  Source source{context, write("large.geojson", document)};
  assert(source.info.feature_count == features && source.info.file_bytes == document.size());
  assert((source.names() == std::vector<std::string>{"id", "k", "v", "s", "geometry"}));
  expect_cells(source, {"k", "v", "s"}, {want_k, want_v, want_s});
  assert(decode(source, CUGEO_GEOMETRY_CUDA_POINT).rows == features);
  // The same document staged through host memory.
  Source host{context, (directory / "large.geojson").string(), CUGEO_GEOMETRY_CUDF_GEOJSON_FEATURE_COLLECTION,
              true};
  assert(host.info.feature_count == features);
  expect_cells(host, {"k", "s"}, {want_k, want_s});
}

}

int main(int argc, char** argv) {
  bool small = false;
  bool admission = false;
  bool large_only = false;
  for (int k = 1; k < argc; ++k) {
    std::string_view const argument{argv[k]};
    if (argument == "small") small = true;
    else if (argument == "admission") admission = true;
    else if (argument == "large") large_only = true;
    else if (argument == "--host-staging") force_host_staging = true;
    else {
      std::cerr << "unknown argument " << argument << '\n';
      return 2;
    }
  }
  if (int(small) + int(admission) + int(large_only) > 1) {
    std::cerr << "small, admission and large are exclusive\n";
    return 2;
  }
  char pattern[] = "/tmp/cugeo-geometry-cudf-geojson-XXXXXX";
  auto* made = ::mkdtemp(pattern);
  assert(made != nullptr);
  directory = made;
  {
    Context context{{.input_device_bytes = 2048 * kMiB, .spatial_device_bytes = 1024 * kMiB}};
    if (large_only) large(context.value);
    else admitted_geometry(context.value);
    if (!admission && !large_only) {
      typed_properties(context.value);
      injected_decode_statuses(context.value);
      exact_numbers(context.value);
      sequence(context.value);
      empty_and_flags(context.value);
      redundant_crs84(context.value);
      srid_oracle(context.value);
      open_failures(context.value);
      exhaustion_is_not_io_error(context.value);
      if (!small) large(context.value);
    }
  }
  std::filesystem::remove_all(directory);
  // KvikIO retains free pinned buffers at exit; release them while CUDA is live.
  require_cuda(cudaDeviceSynchronize());
  kvikio::CudaPinnedBounceBufferPool::instance().clear();
  kvikio::CudaPageAlignedPinnedBounceBufferPool::instance().clear();
  std::cout << (admission ? "GeoJSON admission test passed"
                : large_only ? "large GeoJSON document test passed"
                             : "live GeoJSON source test passed")
            << (small || admission ? "" : " (600,000 FLOAT64 properties bit-exact against strtod)") << '\n';
  return 0;
}
