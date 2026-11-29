// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Live Shapefile source test: every DBF cell of the generated fixtures against
// the independent Python oracle (expected_native.tsv), typed rejections, the
// geometry decode bridge (under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED too), zero-column
// and zero-row reads, and a generated 300k-record file staged in odd-sized
// chunks with deleted records.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/decode_rejections.hpp"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"

#include "sdk_decode_fault.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cuda_runtime_api.h>

#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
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

using Context = cugeo::geometry::cudf::test::NativeContext;
using cugeo::geometry::cudf::test::download;

// --host-staging forces CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_HOST for every source
// (sanitizer runs: initcheck does not track KvikIO's batched copies).
bool force_host_staging = false;

struct Source final {
  Source(cugeo_geometry_cudf_context* context, std::string const& path, std::uint64_t chunk = 0,
         bool host_staging = false) {
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_shapefile_source_desc);
    descriptor.path = bytes(path);
    descriptor.read_chunk_bytes = chunk;
    descriptor.staging = host_staging || force_host_staging
                             ? CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_HOST
                             : CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_AUTO;
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_shapefile_source_open(context, &descriptor, &value, &diag), diag);
    info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_shapefile_source_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_shapefile_source_get_info(value, &info, &diag), diag);
    for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
      auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_shapefile_source_get_column_info(value, ordinal, &column, &diag),
              diag);
      assert(column.ordinal == ordinal);
      columns.push_back(column);
    }
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_shapefile_source_release(value); }

  cugeo_geometry_cudf_parquet_column_info const& column(std::string_view name) const {
    for (auto const& column : columns)
      if (text(column.name) == name) return column;
    std::cerr << "no column " << name << '\n';
    assert(false);
    return columns.front();
  }

  cugeo_geometry_cudf_shapefile_source* value{};
  cugeo_geometry_cudf_shapefile_source_info info{};
  std::vector<cugeo_geometry_cudf_parquet_column_info> columns;
};

cugeo_geometry_cudf_status read(Source const& source, std::vector<std::string> const& names,
                  cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic& diag) {
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto const& name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.empty() ? nullptr : columns.data();
  projection.input_id = bytes("shapefile");
  diag = diagnostic();
  return cugeo_geometry_cudf_shapefile_source_read(source.value, &projection, table, &diag);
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

__extension__ typedef __int128 i128;
__extension__ typedef unsigned __int128 u128;

std::string decimal_text(i128 value) {
  auto magnitude = value < 0 ? -static_cast<u128>(value) : static_cast<u128>(value);
  std::string digits;
  do {
    digits.insert(digits.begin(), static_cast<char>('0' + magnitude % 10));
    magnitude /= 10;
  } while (magnitude != 0);
  return value < 0 ? "-" + digits : digits;
}

// The offsets width and chars bytes of a text column; zero for other columns.
struct TextLayout final {
  std::uint32_t offset_width{};
  std::uint64_t chars_bytes{};
};

// Canonical cells of one table column (see generate.py native_oracle).
std::vector<std::string> cells(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                               TextLayout* layout = nullptr) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_column_info(table, ordinal, &info, &diag), diag);
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  diag = diagnostic();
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
    assert(view.offset_width == 4 || view.offset_width == 8);
    if (layout != nullptr) *layout = {view.offset_width, view.chars_bytes};
    auto const offsets_raw = download(view.offsets, view.offsets_bytes, stream);
    auto const chars = download(view.chars, view.chars_bytes, stream);
    std::vector<std::int64_t> offsets(rows + 1);
    for (std::uint64_t r = 0; r <= rows; ++r) {
      if (view.offset_width == 4) {
        std::int32_t offset;
        std::memcpy(&offset, offsets_raw.data() + r * 4, 4);
        offsets[r] = offset;
      } else {
        std::memcpy(&offsets[r], offsets_raw.data() + r * 8, 8);
      }
    }
    for (std::uint64_t r = 0; r < rows; ++r)
      out[r] = "s:" + hex(chars.data() + offsets[r], offsets[r + 1] - offsets[r]);
  } else {
    auto const values = download(view.values, view.values_bytes, stream);
    auto const width = rows == 0 ? 0 : values.size() / rows;
    for (std::uint64_t r = 0; r < rows; ++r) {
      auto const* p = values.data() + r * width;
      switch (view.source_type) {
        case CUGEO_GEOMETRY_CUDF_SOURCE_INT32: {
          std::int32_t v;
          std::memcpy(&v, p, 4);
          out[r] = "i:" + std::to_string(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_SOURCE_INT64: {
          std::int64_t v;
          std::memcpy(&v, p, 8);
          out[r] = "i:" + std::to_string(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL: {
          if (width == 8) {
            std::int64_t v;
            std::memcpy(&v, p, 8);
            out[r] = "d:" + std::to_string(v);
            break;
          }
          assert(width == 16);
          i128 v;
          std::memcpy(&v, p, 16);
          out[r] = "d:" + decimal_text(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64: out[r] = "f:" + hex(p, 8); break;
        case CUGEO_GEOMETRY_CUDF_SOURCE_DATE32: {
          std::int32_t v;
          std::memcpy(&v, p, 4);
          out[r] = "t:" + std::to_string(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8: out[r] = p[0] ? "b:1" : "b:0"; break;
        default: assert(false);
      }
    }
  }
  for (std::uint64_t r = 0; r < rows; ++r)
    if (!valid[r]) out[r] = "null";
  return out;
}

struct Oracle final {
  // dataset -> field (file order) -> cells
  std::map<std::string, std::vector<std::pair<std::string, std::vector<std::string>>>> values;
  // dataset -> (field, row)
  std::map<std::string, std::vector<std::pair<std::string, std::uint64_t>>> errors;
};

Oracle load_oracle(std::filesystem::path const& file) {
  Oracle oracle;
  std::ifstream in{file};
  assert(in);
  std::string line;
  while (std::getline(in, line)) {
    std::vector<std::string> parts;
    std::stringstream stream{line};
    std::string part;
    while (std::getline(stream, part, '\t')) parts.push_back(part);
    if (parts[0] == "value") {
      auto& fields = oracle.values[parts[1]];
      if (fields.empty() || fields.back().first != parts[3]) fields.push_back({parts[3], {}});
      assert(std::stoull(parts[2]) == fields.back().second.size());
      fields.back().second.push_back(parts[4]);
    } else {
      assert(parts[0] == "error");
      oracle.errors[parts[1]].push_back({parts[2], std::stoull(parts[3])});
    }
  }
  return oracle;
}

void check_dataset(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                   std::string const& name,
                   std::vector<std::pair<std::string, std::vector<std::string>>> const& fields,
                   std::uint64_t chunk, bool host_staging = false) {
  Source source{context, (dir / (name + ".shp")).string(), chunk, host_staging};
  std::vector<std::string> names;
  for (auto const& field : fields) names.push_back(field.first);
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(read(source, names, &table, diag), diag);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(fields.empty() || info.row_count == fields.front().second.size());
  assert(info.column_count == fields.size());
  for (std::size_t index = 0; index < fields.size(); ++index) {
    auto const got = cells(table, index);
    auto const& want = fields[index].second;
    assert(got.size() == want.size());
    for (std::size_t row = 0; row < got.size(); ++row) {
      if (got[row] != want[row]) {
        std::cerr << name << " row " << row << ' ' << fields[index].first
                  << ": got " << got[row] << " want " << want[row] << '\n';
        assert(false);
      }
    }
  }
  cugeo_geometry_cudf_table_release(table);
}

// Each text column of every oracle dataset, read with
// LIBCUDF_LARGE_STRINGS_THRESHOLD one byte above, at and one byte below its
// chars bytes, has Int32, Int64 and Int64 offsets, and every column of the
// dataset keeps its oracle cells.
void text_offsets_widths(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                         Oracle const& oracle) {
  std::size_t checked = 0;
  for (auto const& [name, fields] : oracle.values) {
    Source source{context, (dir / (name + ".shp")).string()};
    std::vector<std::string> names;
    for (auto const& field : fields) names.push_back(field.first);
    auto const read_all = [&](std::vector<TextLayout>& layouts) {
      cugeo_geometry_cudf_table* table{};
      auto diag = diagnostic();
      require(read(source, names, &table, diag), diag);
      layouts.assign(fields.size(), {});
      for (std::size_t index = 0; index < fields.size(); ++index) {
        if (cells(table, index, &layouts[index]) != fields[index].second) {
          std::cerr << name << ' ' << fields[index].first << ": cells differ from the oracle\n";
          assert(false);
        }
      }
      cugeo_geometry_cudf_table_release(table);
    };
    std::vector<TextLayout> base;
    read_all(base);
    for (std::size_t index = 0; index < fields.size(); ++index) {
      auto const bytes = base[index].chars_bytes;
      if (base[index].offset_width == 0 || bytes < 2) continue;
      assert(base[index].offset_width == 4);
      for (auto const& [threshold, width] :
           {std::pair{bytes + 1, 4u}, std::pair{bytes, 8u}, std::pair{bytes - 1, 8u}}) {
        auto const value = std::to_string(threshold);
        auto const set = ::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", value.c_str(), 1);
        assert(set == 0);
        std::vector<TextLayout> layouts;
        read_all(layouts);
        auto const unset = ::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
        assert(unset == 0);
        if (layouts[index].offset_width != width) {
          std::cerr << name << ' ' << fields[index].first << " of " << bytes
                    << " bytes at threshold " << value << ": offsets width "
                    << layouts[index].offset_width << ", want " << width << '\n';
          assert(false);
        }
        ++checked;
      }
    }
  }
  assert(checked >= 3 * 6);
  std::cout << "text offsets widths: " << checked << " checks\n";
}

void expect_failure(Source const& source, std::vector<std::string> const& names,
                    cugeo_geometry_cudf_status status, std::string_view message) {
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_diagnostic diag{};
  auto const got = read(source, names, &table, diag);
  if (got != status || std::string_view{diag.message}.find(message) == std::string_view::npos) {
    std::cerr << "status " << got << " message '" << diag.message << "', want "
              << status << " '" << message << "'\n";
    assert(false);
  }
  assert(table == nullptr);
}

// The diagnostic of a read of `field` that fails with `status`.
std::string failure_message(Source const& source, std::string const& field,
                            cugeo_geometry_cudf_status status) {
  cugeo_geometry_cudf_table* table{};
  cugeo_geometry_cudf_diagnostic diag{};
  auto const got = read(source, {field}, &table, diag);
  if (got != status) {
    std::cerr << field << ": status " << got << " '" << diag.message << "', want " << status
              << '\n';
    assert(false);
  }
  assert(table == nullptr);
  return diag.message;
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value) {
  cugeo_geometry_cuda_geometry_identity result{};
  result.hi = 0x5348;
  result.lo = value;
  result.assurance_hi = result.hi;
  result.assurance_lo = result.lo;
  result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  result.srid = 0;
  return result;
}

cugeo_geometry_cuda_geometry_info decode(Source const& source, std::uint32_t kind,
                           cugeo_geometry_cudf_status expected = CUGEO_GEOMETRY_CUDF_SUCCESS) {
  auto const id = identity(source.info.record_count + kind + 1);
  void* geometry{};
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_shapefile_source_decode_geometry(
      source.value, kind, &id, 0, nullptr, &geometry, &info, &diag);
  if (status != expected) {
    std::cerr << "decode status " << status << ": " << diag.message << '\n';
    assert(false);
  }
  if (geometry) cugeo_geometry_cudf_spatial_geometry_release(geometry);
  return info;
}

// Every SDK status, and a status the SDK does not define, maps to the
// cugeo_geometry_cudf_status of its undeclared_decode row in contracts/status-classes.toml,
// the decode is declared with SRID 0; a genuine rejection stays a data error.
void injected_decode_statuses(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir) {
  Source regions{context, (dir / "regions.shp").string()};
  for (auto const& fault : sdk_decode_fault::kFaults) {
    sdk_decode_fault::Armed const armed{fault};
    auto const id = identity(regions.info.record_count + CUGEO_GEOMETRY_CUDA_ANY + 1);
    void* geometry{};
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_shapefile_source_decode_geometry(regions.value, CUGEO_GEOMETRY_CUDA_ANY, &id, 0,
                                                               nullptr, &geometry, &info, &diag);
    sdk_decode_fault::expect(fault, &cugeo::geometry::cudf::detail::SdkStatusMap::undeclared_decode,
                             status, diag.message);
    assert(geometry == nullptr);
  }
  assert(decode(regions, CUGEO_GEOMETRY_CUDA_ANY).rows == 6);
}

void fixtures(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir) {
  auto const oracle = load_oracle(dir / "expected_native.tsv");
  text_offsets_widths(context, dir, oracle);
  for (auto const& [name, fields] : oracle.values) {
    // Default chunks, then 7-byte chunks that split every record and header.
    check_dataset(context, dir, name, fields, 0);
    check_dataset(context, dir, name, fields, 7);
    // Host staging through the pinned double buffer, many chunks deep.
    check_dataset(context, dir, name, fields, 7, true);
  }
  for (auto const& [name, errors] : oracle.errors) {
    Source source{context, (dir / (name + ".shp")).string(), 5};
    for (auto const& [field, row] : errors)
      expect_failure(source, {field}, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                     "field " + field + " at row " + std::to_string(row) + ":");
  }

  {
    Source regions{context, (dir / "regions.shp").string()};
    assert(regions.info.record_count == 6);
    assert(regions.info.column_count == 8 && regions.info.shape_type == 5);
    assert(regions.info.codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UTF8);
    assert(text(regions.info.codepage_name) == "UTF-8");
    assert(regions.column("ID").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64);
    assert(regions.column("CODE").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
    auto const& ratio = regions.column("RATIO");
    assert(ratio.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && ratio.decimal_precision == 11 &&
           ratio.decimal_scale == 4);
    assert(regions.column("NAME").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
    assert(regions.column("FLAG").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
    assert(regions.column("DAY").source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DATE32 &&
           regions.column("DAY").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DATE);
    auto const& wide = regions.column("WIDE");
    assert(wide.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && wide.decimal_precision == 20);
    auto const& geometry = regions.columns.back();
    assert(text(geometry.name) == "geometry" && geometry.is_geometry == 1);
    assert(geometry.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY && geometry.nullable == 1);
    assert(text(geometry.geometry_encoding) == "Shapefile");
    assert(geometry.geometry_family_mask ==
           (CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON));
    for (auto const& column : regions.columns) assert(column.nullable == 1);
    expect_failure(regions, {"geometry"}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry");
    expect_failure(regions, {"MISSING"}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "");
    expect_failure(regions, {"ID", "ID"}, CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "");
    auto const any = decode(regions, CUGEO_GEOMETRY_CUDA_ANY);
    assert(any.rows == 6);
    assert(any.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON));
    auto const region = decode(regions, CUGEO_GEOMETRY_CUDA_REGION);
    assert(region.rows == 6);
    decode(regions, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  }
  {
    // DECIMAL128 fields; one digit past a field's precision is the same data
    // error for a DECIMAL64 field (N18) and the DECIMAL128 ones.
    Source wide{context, (dir / "wide_decimals.shp").string()};
    auto const& w38s = wide.column("W38S");
    assert(w38s.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && w38s.decimal_precision == 38 &&
           w38s.decimal_scale == 10);
    Source bad{context, (dir / "bad_wide_decimals.shp").string()};
    auto const narrow = failure_message(bad, "N18", CUGEO_GEOMETRY_CUDF_IO_ERROR);
    auto const at = narrow.find("N18");
    assert(at != std::string::npos);
    for (std::string const field : {"W19", "W19S", "W38", "W38S"})
      assert(failure_message(bad, field, CUGEO_GEOMETRY_CUDF_IO_ERROR) ==
             narrow.substr(0, at) + field + narrow.substr(at + 3));
  }
  {
    Source deleted{context, (dir / "deleted.shp").string()};
    assert(deleted.info.record_count == 5);
    auto const points = decode(deleted, CUGEO_GEOMETRY_CUDA_POINT);
    assert(points.rows == 3 && points.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT);
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    require(read(deleted, {}, &table, diag), diag);
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
    assert(info.row_count == 3);
    cugeo_geometry_cudf_table_release(table);
  }
  {
    // Zero-column read: rows and identities only.
    Source points{context, (dir / "points.shp").string()};
    assert(points.info.codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_CP1252);
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    require(read(points, {}, &table, diag), diag);
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
    assert(info.row_count == 40 && info.column_count == 0);
    assert(info.table_version.hi != 0 || info.table_version.lo != 0);
    cugeo_geometry_cudf_table_release(table);
    assert(decode(points, CUGEO_GEOMETRY_CUDA_POINT).rows == 40);
  }
  {
    Source lines{context, (dir / "lines_z.shp").string()};
    assert(lines.info.codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_LATIN1);
    auto const any = decode(lines, CUGEO_GEOMETRY_CUDA_ANY);
    assert(any.rows == 4);
    assert(any.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING));
    Source multipoints{context, (dir / "multipoint_m.shp").string()};
    assert(multipoints.info.codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_ASCII);
    assert(multipoints.columns.back().geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XYM);
    assert(decode(multipoints, CUGEO_GEOMETRY_CUDA_ANY).rows == 3);
  }
  {
    Source unknown{context, (dir / "unknown_cpg.shp").string()};
    assert(unknown.info.codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED);
    assert(text(unknown.info.codepage_name) == "KOI8-R");
    expect_failure(unknown, {"NAME"}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "KOI8-R");
    Source ascii{context, (dir / "nocpg_nonascii.shp").string()};
    expect_failure(ascii, {"NAME"}, CUGEO_GEOMETRY_CUDF_IO_ERROR, "field NAME at row 1: non-ASCII");
    Source bad{context, (dir / "bad_numeric.shp").string()};
    expect_failure(bad, {"ID"}, CUGEO_GEOMETRY_CUDF_IO_ERROR, "field ID at row 1: malformed number");
  }
}

void put_be32(std::string& out, std::uint32_t v) {
  for (int shift = 24; shift >= 0; shift -= 8) out.push_back(static_cast<char>(v >> shift));
}
void put_le32(std::string& out, std::uint32_t v) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>(v >> shift));
}
void put_le16(std::string& out, std::uint16_t v) {
  out.push_back(static_cast<char>(v));
  out.push_back(static_cast<char>(v >> 8));
}
void put_f64(std::string& out, double v) {
  char raw[8];
  std::memcpy(raw, &v, 8);
  out.append(raw, 8);
}

std::string shp_header(std::uint64_t file_bytes) {
  std::string out;
  put_be32(out, 9994);
  for (int i = 0; i < 5; ++i) put_be32(out, 0);
  put_be32(out, static_cast<std::uint32_t>(file_bytes / 2));
  put_le32(out, 1000);
  put_le32(out, 1);  // Point
  for (int i = 0; i < 8; ++i) put_f64(out, 0.0);
  return out;
}

std::string pad_left(std::string value, std::size_t width) {
  return std::string(width - value.size(), ' ') + value;
}
std::string pad_right(std::string value, std::size_t width) {
  return value + std::string(width - value.size(), ' ');
}

// A random decimal with 1-19 significant digits (the last one nonzero), up
// to 16 fraction digits and an optional exponent in [-3, 3]: always inside the
// reader's exact domain, so host strtod (correctly rounded) is the oracle.
std::string random_decimal(std::uint64_t i) {
  auto state = i * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E5ull;
  auto const next = [&state] {
    state += 0x9E3779B97F4A7C15ull;
    auto z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  auto const digits = 1 + static_cast<int>(next() % 19);
  std::string mantissa;
  for (int k = 0; k < digits; ++k)
    mantissa.push_back(static_cast<char>('0' + (k + 1 == digits ? 1 + next() % 9 : next() % 10)));
  auto const fraction = static_cast<int>(next() % (std::min(digits, 16) + 1));
  std::string out = next() % 2 ? "-" : "";
  out += mantissa.substr(0, digits - fraction);
  if (fraction != 0) out += "." + mantissa.substr(digits - fraction);
  if (next() % 3 == 0) out += "e" + std::to_string(static_cast<int>(next() % 7) - 3);
  return out;
}

std::string big_name(std::uint64_t i) {
  // CP1252 0x80 is U+20AC; 0xE9 is U+00E9.
  return "n" + std::to_string(i) + (i % 7 == 0 ? "\x80\xE9" : "");
}

// Points with ID N(10,0), NAME C(12) (CP1252), VAL F(20,6) = i / 8 and
// RND F(24,0) = random_decimal(i).
void write_points(std::filesystem::path const& stem, std::uint64_t rows,
                  std::uint64_t delete_every) {
  std::string shp, shx;
  for (std::uint64_t i = 0; i < rows; ++i) {
    put_be32(shx, static_cast<std::uint32_t>((100 + shp.size()) / 2));
    put_be32(shx, 10);
    put_be32(shp, static_cast<std::uint32_t>(i + 1));
    put_be32(shp, 10);
    put_le32(shp, 1);
    put_f64(shp, static_cast<double>(i));
    put_f64(shp, -static_cast<double>(i) / 4.0);
  }
  std::ofstream{stem.string() + ".shp", std::ios::binary}
      << shp_header(100 + shp.size()) << shp;
  std::ofstream{stem.string() + ".shx", std::ios::binary}
      << shp_header(100 + shx.size()) << shx;
  std::string dbf;
  dbf.push_back(0x03);
  dbf += std::string("\x7E\x09\x1D", 3);
  put_le32(dbf, static_cast<std::uint32_t>(rows));
  put_le16(dbf, 32 + 4 * 32 + 1);
  put_le16(dbf, 1 + 10 + 12 + 20 + 24);
  dbf += std::string(20, '\0');
  auto const field = [&](char const* name, char type, int width, int decimals) {
    std::string d(32, '\0');
    std::memcpy(d.data(), name, std::strlen(name));
    d[11] = type;
    d[16] = static_cast<char>(width);
    d[17] = static_cast<char>(decimals);
    dbf += d;
  };
  field("ID", 'N', 10, 0);
  field("NAME", 'C', 12, 0);
  field("VAL", 'F', 20, 6);
  field("RND", 'F', 24, 0);
  dbf.push_back(0x0D);
  for (std::uint64_t i = 0; i < rows; ++i) {
    dbf.push_back(delete_every != 0 && i % delete_every == 3 ? '*' : ' ');
    dbf += pad_left(std::to_string(i), 10);
    dbf += pad_right(big_name(i), 12);
    char value[32];
    std::snprintf(value, sizeof(value), "%.6f", static_cast<double>(i) / 8.0);
    dbf += pad_left(value, 20);
    dbf += pad_left(random_decimal(i), 24);
  }
  dbf.push_back(0x1A);
  std::ofstream{stem.string() + ".dbf", std::ios::binary} << dbf;
  std::ofstream{stem.string() + ".cpg"} << "1252";
}

std::string utf8_name(std::uint64_t i) {
  return "n" + std::to_string(i) + (i % 7 == 0 ? "\xE2\x82\xAC\xC3\xA9" : "");
}

void generated(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
               std::uint64_t const rows) {
  constexpr std::uint64_t kDeleteEvery = 1000;
  auto const stem = dir / "big";
  write_points(stem, rows, kDeleteEvery);
  std::vector<std::uint64_t> live;
  for (std::uint64_t i = 0; i < rows; ++i)
    if (i % kDeleteEvery != 3) live.push_back(i);
  // 1 MiB + 3: chunk edges land inside records of both files. Both staging
  // modes must produce identical tables and geometry.
  for (bool host_staging : {false, true}) {
    Source source{context, stem.string() + ".shp", kMiB + 3, host_staging};
    assert(source.info.record_count == rows);
    assert(source.column("ID").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64);
    assert(source.column("VAL").logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64);
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    require(read(source, {"VAL", "NAME", "ID", "RND"}, &table, diag), diag);
    auto const values = cells(table, 0);
    auto const names = cells(table, 1);
    auto const ids = cells(table, 2);
    auto const randoms = cells(table, 3);
    assert(ids.size() == live.size());
    for (std::size_t row = 0; row < live.size(); ++row) {
      auto const i = live[row];
      auto const value = static_cast<double>(i) / 8.0;
      assert(ids[row] == "i:" + std::to_string(i));
      assert(values[row] == "f:" + hex(&value, 8));
      auto const name = utf8_name(i);
      assert(names[row] == "s:" + hex(name.data(), name.size()));
      auto const text = random_decimal(i);
      auto const expected = std::strtod(text.c_str(), nullptr);
      if (randoms[row] != "f:" + hex(&expected, 8)) {
        std::cerr << "RND " << text << ": got " << randoms[row] << '\n';
        assert(false);
      }
    }
    cugeo_geometry_cudf_table_release(table);
    auto const points = decode(source, CUGEO_GEOMETRY_CUDA_POINT);
    assert(points.rows == live.size());
    assert(points.vertices == live.size());
  }
  Source source{context, stem.string() + ".shp", kMiB + 3};
  // A component rewritten after open is refused, not decoded at stale offsets.
  std::filesystem::last_write_time(
      stem.string() + ".dbf",
      std::filesystem::last_write_time(stem.string() + ".dbf") + std::chrono::seconds(5));
  expect_failure(source, {"ID"}, CUGEO_GEOMETRY_CUDF_IO_ERROR, "changed");

  // Zero records: every column, text included, is an empty column.
  auto const empty = dir / "empty";
  write_points(empty, 0, 0);
  Source zero{context, empty.string() + ".shp"};
  assert(zero.info.record_count == 0);
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(read(zero, {"ID", "NAME", "VAL", "RND"}, &table, diag), diag);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(info.row_count == 0 && info.column_count == 4);
  assert(cells(table, 1).empty());
  cugeo_geometry_cudf_table_release(table);
  assert(decode(zero, CUGEO_GEOMETRY_CUDA_POINT).rows == 0);
}

void copy_dataset(std::filesystem::path const& from, std::string const& name,
                  std::filesystem::path const& stem) {
  for (auto const* extension : {".shp", ".shx", ".dbf", ".cpg"})
    std::filesystem::copy_file(from / (name + extension), stem.string() + extension,
                               std::filesystem::copy_options::overwrite_existing);
}

void patch(std::filesystem::path const& file, std::uint64_t offset, char value) {
  std::fstream out{file, std::ios::in | std::ios::out | std::ios::binary};
  out.seekp(static_cast<std::streamoff>(offset));
  out.put(value);
}

// Deletion flags are validated on the device by reads and decodes; the held
// .dbf keeps the data a source opened even when the path is replaced; a
// truncated component fails.
void integrity(cugeo_geometry_cudf_context* context, std::filesystem::path const& fixtures_dir,
               std::filesystem::path const& dir) {
  Source reference{context, (fixtures_dir / "points.shp").string()};
  auto const header = 32 + 2 * 32 + 1;
  auto const record_bytes = 1 + 18 + 16;
  {
    auto const stem = dir / "flags";
    copy_dataset(fixtures_dir, "points", stem);
    patch(stem.string() + ".dbf", header + 5 * record_bytes, 'x');
    Source source{context, stem.string() + ".shp"};
    assert(source.info.record_count == 40);
    expect_failure(source, {}, CUGEO_GEOMETRY_CUDF_IO_ERROR, "deletion flag at record 5");
    decode(source, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_IO_ERROR);
  }
  {
    auto const stem = dir / "swap";
    copy_dataset(fixtures_dir, "points", stem);
    Source source{context, stem.string() + ".shp"};
    auto const replacement = dir / "replacement.dbf";
    std::filesystem::copy_file(stem.string() + ".dbf", replacement);
    patch(replacement, header + 1 * record_bytes + 1 + 18, 'Z');
    std::filesystem::rename(replacement, stem.string() + ".dbf");
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    require(read(source, {"NAME"}, &table, diag), diag);
    auto const names = cells(table, 0);
    std::string const pt1 = "pt1";
    assert(names.at(1) == "s:" + hex(pt1.data(), pt1.size()));
    cugeo_geometry_cudf_table_release(table);
    assert(decode(source, CUGEO_GEOMETRY_CUDA_POINT).rows == 40);
  }
  {
    auto const stem = dir / "truncated";
    copy_dataset(fixtures_dir, "points", stem);
    Source source{context, stem.string() + ".shp"};
    std::filesystem::resize_file(stem.string() + ".dbf",
                                 std::filesystem::file_size(stem.string() + ".dbf") - 40);
    expect_failure(source, {"ID"}, CUGEO_GEOMETRY_CUDF_IO_ERROR, "");
    std::filesystem::resize_file(stem.string() + ".shp",
                                 std::filesystem::file_size(stem.string() + ".shp") + 8);
    decode(source, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_IO_ERROR);
  }
}

void patch_le32(std::filesystem::path const& file, std::uint64_t offset, std::uint32_t value) {
  std::fstream out{file, std::ios::in | std::ios::out | std::ios::binary};
  out.seekp(static_cast<std::streamoff>(offset));
  for (int shift = 0; shift < 32; shift += 8) out.put(static_cast<char>(value >> shift));
}

// A geometry decode with its options and rejections, its geometry's row
// states copied to the host and the geometry released.
struct Admitted final {
  cugeo_geometry_cudf_status status{};
  std::string message;
  cugeo_geometry_cuda_geometry_info info{};
  std::vector<std::uint8_t> states;
  cugeo_geometry_cudf_decode_rejections rejections{};
};

Admitted decode_with(Source const& source, std::uint32_t kind, cugeo_geometry_cudf_decode_options options,
                     bool with_record) {
  Admitted out;
  out.rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  out.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  auto const id = identity(source.info.record_count + kind + 101);
  void* geometry{};
  auto diag = diagnostic();
  out.status = cugeo_geometry_cudf_shapefile_source_decode_geometry(
      source.value, kind, &id, options, with_record ? &out.rejections : nullptr, &geometry,
      &out.info, &diag);
  out.message = diag.message;
  assert((out.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (geometry != nullptr));
  if (geometry) {
    out.states = cugeo::geometry::cudf::test::geometry_row_states(geometry);
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
  return out;
}

// CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED: a malformed record decodes as a NULL row,
// reported with the status and message the decode without the option fails
// with. The oracle is the same file with those records rewritten as Null
// records. A deleted record that is malformed is not a live row and is
// never decoded; live rows are what the mask and the row numbers count.
void admitted_rejections(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir) {
  // Point records of write_points: an 8-byte header, the shape type, X, Y.
  auto const record = [](std::uint64_t i) { return 100 + i * 28; };
  auto const damaged = dir / "admit_damaged", cleared = dir / "admit_cleared";
  // Records 3 and 8 deleted: live rows 0 1 2 4 5 6 7 9 10 11.
  write_points(damaged, 12, 5);
  write_points(cleared, 12, 5);
  auto const shp = [](std::filesystem::path const& stem) { return stem.string() + ".shp"; };
  patch_le32(shp(damaged), record(4) + 8, 3);  // live row 3: SHAPE_TYPE
  patch_le32(shp(damaged), record(9), 0x2a000000);  // live row 7: RECORD_HEADER
  patch_le32(shp(damaged), record(8) + 8, 3);  // deleted
  patch_le32(shp(cleared), record(4) + 8, 0);
  patch_le32(shp(cleared), record(9) + 8, 0);
  Source source{context, shp(damaged)}, oracle{context, shp(cleared)};

  auto const failed = decode_with(source, CUGEO_GEOMETRY_CUDA_POINT, 0, false);
  assert(failed.status != CUGEO_GEOMETRY_CUDF_SUCCESS &&
         failed.message.find("invalid Shapefile row 3: ") == 0);
  // Under the option the records decode as without it, and decode again
  // under CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED only when that decode fails on a
  // malformed record: the SDK Shapefile decode calls, each as its flag.
  auto const admitted_with_calls = [](Source const& from, std::vector<std::uint32_t> const& want) {
    sdk_decode_fault::Recording recording;
    auto out = decode_with(from, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
    std::vector<std::uint32_t> calls;
    for (auto const& [name, flags] : recording.calls)
      if (name == "cugeo_geometry_cuda_geometry_decode_shapefile_device")
        calls.push_back(flags & CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED);
    assert(calls == want);
    return out;
  };
  auto admitted = admitted_with_calls(source, {0, CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED});
  if (admitted.status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << "admitted: " << admitted.message << '\n';
  assert(admitted.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto& r = admitted.rejections;
  assert(r.rejected_rows == 2 && r.first_rejected_row == 3 && r.rejected_bytes == 10 &&
         r.status == failed.status && failed.message == r.message);
  assert((cugeo::geometry::cudf::test::take_rejection_mask(r) ==
          std::vector<std::uint8_t>{0, 0, 0, 1, 0, 0, 0, 1, 0, 0}));
  auto const want = decode_with(oracle, CUGEO_GEOMETRY_CUDA_POINT, 0, false);
  assert(want.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const& a = admitted.info;
  auto const& b = want.info;
  assert(a.kind == b.kind && a.rows == b.rows && a.family_mask == b.family_mask &&
         a.axes_mask == b.axes_mask && a.parts == b.parts && a.rings == b.rings &&
         a.vertices == b.vertices && a.empty_parts == b.empty_parts);
  assert(admitted.states == want.states);

  // Without a malformed record the option reports none.
  auto const clean = admitted_with_calls(oracle, {0});
  assert(clean.status == CUGEO_GEOMETRY_CUDF_SUCCESS && clean.states == want.states &&
         cugeo::geometry::cudf::test::no_rejections(clean.rejections));
  // A layout the file cannot take still fails, as without the option.
  auto const refused = decode_with(source, CUGEO_GEOMETRY_CUDA_REGION, 0, false);
  auto const admitted_refused =
      decode_with(source, CUGEO_GEOMETRY_CUDA_REGION, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  assert(refused.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && admitted_refused.status == refused.status &&
         admitted_refused.message == refused.message &&
         cugeo::geometry::cudf::test::no_rejections(admitted_refused.rejections));
  // The option word and its record.
  assert(decode_with(oracle, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED << 1, false).status ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  assert(decode_with(oracle, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, false).status ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(decode_with(oracle, CUGEO_GEOMETRY_CUDA_POINT, 0, true).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  std::puts("admitted rejections: ok");
}

// One C(254) text column of `rows` records, each 254 letters, past
// 2^31 - 1 bytes in total, written to `dir` (emptied first; its ctest
// fixture removes it however the case ends): read with Int64 offsets, every
// row addressed. Offsets and bytes are compared at the first rows, the rows
// around byte 2^31 and the last rows.
void text_past_int32(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir) {
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  constexpr std::uint64_t kRows = 8'500'000;
  constexpr std::uint64_t kWidth = 254;
  static_assert(kRows * kWidth > std::uint64_t{0x7FFFFFFF});
  auto const letter = [](std::uint64_t row, std::uint64_t k) {
    return static_cast<char>('a' + (row + k) % 26);
  };
  auto const stem = dir / "long_text";
  {
    std::string shp, shx;
    for (std::uint64_t i = 0; i < kRows; ++i) {
      put_be32(shx, static_cast<std::uint32_t>((100 + shp.size()) / 2));
      put_be32(shx, 10);
      put_be32(shp, static_cast<std::uint32_t>(i + 1));
      put_be32(shp, 10);
      put_le32(shp, 1);
      put_f64(shp, static_cast<double>(i));
      put_f64(shp, 0.0);
    }
    std::ofstream{stem.string() + ".shp", std::ios::binary}
        << shp_header(100 + shp.size()) << shp;
    std::ofstream{stem.string() + ".shx", std::ios::binary}
        << shp_header(100 + shx.size()) << shx;
  }
  {
    std::string header;
    header.push_back(0x03);
    header += std::string("\x7E\x09\x1D", 3);
    put_le32(header, static_cast<std::uint32_t>(kRows));
    put_le16(header, 32 + 32 + 1);
    put_le16(header, 1 + kWidth);
    header += std::string(20, '\0');
    std::string field(32, '\0');
    std::memcpy(field.data(), "TEXT", 4);
    field[11] = 'C';
    field[16] = static_cast<char>(kWidth);
    header += field;
    header.push_back(0x0D);
    std::ofstream dbf{stem.string() + ".dbf", std::ios::binary};
    dbf << header;
    std::string record(1 + kWidth, ' ');
    for (std::uint64_t i = 0; i < kRows; ++i) {
      for (std::uint64_t k = 0; k < kWidth; ++k) record[1 + k] = letter(i, k);
      dbf.write(record.data(), static_cast<std::streamsize>(record.size()));
    }
    dbf.put(0x1A);
    assert(dbf.good());
  }
  Source source{context, stem.string() + ".shp"};
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(read(source, {"TEXT"}, &table, diag), diag);
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag);
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  assert(view.row_count == kRows && view.offset_width == 8);
  assert(view.offsets_bytes == (kRows + 1) * 8 && view.chars_bytes == kRows * kWidth);
  assert(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  auto const crossing = (std::uint64_t{1} << 31) / kWidth;
  std::size_t checked = 0;
  for (auto const first : {std::uint64_t{0}, crossing - 2, kRows - 3}) {
    auto const raw = download(
        reinterpret_cast<std::uint8_t const*>(view.offsets) + first * 8, 4 * 8, stream);
    for (std::uint64_t r = 0; r < 4; ++r) {
      std::int64_t offset;
      std::memcpy(&offset, raw.data() + r * 8, 8);
      assert(static_cast<std::uint64_t>(offset) == (first + r) * kWidth);
    }
    for (std::uint64_t r = 0; r < 3; ++r) {
      auto const row = first + r;
      auto const chars = download(
          reinterpret_cast<std::uint8_t const*>(view.chars) + row * kWidth, kWidth, stream);
      for (std::uint64_t k = 0; k < kWidth; ++k) assert(chars[k] == letter(row, k));
      ++checked;
    }
  }
  cugeo_geometry_cudf_table_release(table);
  std::filesystem::remove_all(dir);
  std::cout << "text past int32: " << view.chars_bytes << " bytes, " << checked
            << " rows compared\n";
}

}

// argv[2] optionally overrides the generated file's record count (default
// 300000); sanitizer runs use a smaller file that still spans chunks. A
// trailing --host-staging forces host staging for every source.
// `text_past_int32 DIR` as argv[2] and argv[3] runs that case only: 2.2 GB of
// DBF text written to DIR, in a context of 8192 MiB of input device memory.
int main(int argc, char** argv) {
  if (argc > 2 && std::string_view{argv[argc - 1]} == "--host-staging") {
    force_host_staging = true;
    --argc;
  }
  if (argc == 4 && std::string_view{argv[2]} == "text_past_int32") {
    Context context{{.input_device_bytes = 8192 * kMiB, .spatial_device_bytes = 256 * kMiB}};
    text_past_int32(context.value, argv[3]);
    std::puts("live shapefile source text_past_int32: ok");
    return 0;
  }
  assert(argc == 2 || argc == 3);
  std::uint64_t const rows = argc == 3 ? std::stoull(argv[2]) : 300'000;
  assert(rows > 20'000);
  auto const scratch = std::filesystem::temp_directory_path() /
                       ("cugeo_geometry_cudf-shapefile-" + std::to_string(::getpid()));
  std::filesystem::create_directories(scratch);
  {
    Context context{{.input_device_bytes = 512 * kMiB, .spatial_device_bytes = 256 * kMiB}};
    fixtures(context.value, argv[1]);
    injected_decode_statuses(context.value, argv[1]);
    integrity(context.value, argv[1], scratch);
    generated(context.value, scratch, rows);
  }
  {
    // Its row-state copies lease SDK host output from a pinned-host
    // envelope, which a process holds for one envelope at a time.
    Context admitting{{.input_device_bytes = 512 * kMiB,
                       .spatial_device_bytes = 256 * kMiB,
                       .pinned_host_bytes = 64 * kMiB}};
    admitted_rejections(admitting.value, scratch);
  }
  std::filesystem::remove_all(scratch);
  std::puts("live shapefile source: ok");
  return 0;
}
