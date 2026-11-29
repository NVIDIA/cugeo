// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Live FlatGeobuf source test: every property cell and the decoded geometry
// layout counts of the GDAL-written fixtures against the
// oracle (expected_native.tsv, derived from the GDAL-checked expected.json),
// R-tree bbox selections against the brute-force oracle, the "pruned features
// are not decoded" contract, CRS binding, typed rejections of corrupt
// files, projections and selections, and CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED.
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "support/decode_rejections.hpp"
#include "support/host_io.hpp"
#include "support/native_test_context.hpp"

#include "api_boundary.hpp"
#include "fgb_format.hpp"
#include "fgb_properties.hpp"
#include "sdk_decode_fault.hpp"
#include "srid_mismatch_expectations.hpp"
#include "status_classes.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>
#include <rmm/mr/per_device_resource.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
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

void require_cuda(cudaError_t status) {
  if (status != cudaSuccess) std::cerr << cudaGetErrorString(status) << '\n';
  assert(status == cudaSuccess);
}

void expect_status_and_message(cugeo_geometry_cudf_status got, cugeo_geometry_cudf_diagnostic const& diag, cugeo_geometry_cudf_status want,
                               std::string_view message, char const* what) {
  if (got != want || std::string_view{diag.message}.find(message) == std::string_view::npos) {
    std::cerr << what << ": status " << got << " '" << diag.message << "', want " << want
              << " '" << message << "'\n";
    std::abort();
  }
}

using Context = cugeo::geometry::cudf::test::NativeContext;
using cugeo::geometry::cudf::test::download;
using cugeo::geometry::cudf::test::write_file;

cugeo_geometry_cudf_status open(cugeo_geometry_cudf_context* context, std::string const& path,
                  cugeo_geometry_cudf_flatgeobuf_source** out, cugeo_geometry_cudf_diagnostic& diag) {
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_flatgeobuf_source_desc);
  descriptor.path = bytes(path);
  diag = diagnostic();
  return cugeo_geometry_cudf_flatgeobuf_source_open(context, &descriptor, out, &diag);
}

struct Source final {
  Source(cugeo_geometry_cudf_context* context, std::string const& path) {
    auto diag = diagnostic();
    require(open(context, path, &value, diag), diag);
    info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_flatgeobuf_source_info);
    diag = diagnostic();
    require(cugeo_geometry_cudf_flatgeobuf_source_get_info(value, &info, &diag), diag);
    for (std::uint64_t ordinal = 0; ordinal < info.column_count; ++ordinal) {
      auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
      diag = diagnostic();
      require(cugeo_geometry_cudf_flatgeobuf_source_get_column_info(value, ordinal, &column, &diag), diag);
      assert(column.ordinal == ordinal);
      columns.push_back(column);
    }
  }
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_flatgeobuf_source_release(value); }

  cugeo_geometry_cudf_parquet_column_info const& column(std::string_view name) const {
    for (auto const& column : columns)
      if (text(column.name) == name) return column;
    std::cerr << "no column " << name << '\n';
    std::abort();
  }

  cugeo_geometry_cudf_flatgeobuf_source* value{};
  cugeo_geometry_cudf_flatgeobuf_source_info info{};
  std::vector<cugeo_geometry_cudf_parquet_column_info> columns;
};

cugeo_geometry_cudf_flatgeobuf_selection box(double min_x, double min_y, double max_x, double max_y) {
  auto selection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_flatgeobuf_selection);
  selection.kind = CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_BBOX;
  selection.min_x = min_x;
  selection.min_y = min_y;
  selection.max_x = max_x;
  selection.max_y = max_y;
  return selection;
}

cugeo_geometry_cudf_status read(Source const& source, std::vector<std::string> const& names,
                  cugeo_geometry_cudf_flatgeobuf_selection const* selection, cugeo_geometry_cudf_table** table,
                  cugeo_geometry_cudf_diagnostic& diag) {
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto const& name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.empty() ? nullptr : columns.data();
  projection.input_id = bytes("flatgeobuf");
  diag = diagnostic();
  return cugeo_geometry_cudf_flatgeobuf_source_read(source.value, &projection, selection, 0, 0, nullptr, 0,
                                      nullptr, table, nullptr, nullptr, &diag);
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

// The offsets width and chars bytes of a text or binary column; zero for
// other columns.
struct TextLayout final {
  std::uint32_t offset_width{};
  std::uint64_t chars_bytes{};
};

// Canonical cells of one table column (see native_oracle.py).
std::vector<std::string> cells(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                               TextLayout* layout = nullptr) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag);
  require_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(view.cuda.producer_handle)));
  auto const rows = view.row_count;
  std::vector<bool> valid(rows, true);
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
    auto const mask = download(view.validity.data, view.validity.byte_length);
    for (std::uint64_t r = 0; r < rows; ++r) {
      auto const bit = view.validity.bit_offset + r;
      valid[r] = (mask[bit / 8] >> (bit % 8)) & 1;
    }
  } else {
    assert(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  }
  std::vector<std::string> out(rows);
  if (view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT || view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY) {
    assert(view.offset_width == 4 || view.offset_width == 8);
    if (layout != nullptr) *layout = {view.offset_width, view.chars_bytes};
    auto const offsets_raw = download(view.offsets, view.offsets_bytes);
    auto const chars = download(view.chars, view.chars_bytes);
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
    auto const values = download(view.values, view.values_bytes);
    for (std::uint64_t r = 0; r < rows; ++r) {
      switch (view.logical_type) {
        case CUGEO_GEOMETRY_CUDF_TYPE_INT32: {
          std::int32_t v;
          std::memcpy(&v, values.data() + 4 * r, 4);
          out[r] = "i:" + std::to_string(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_TYPE_INT64: {
          std::int64_t v;
          std::memcpy(&v, values.data() + 8 * r, 8);
          out[r] = "i:" + std::to_string(v);
          break;
        }
        case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: out[r] = "f:" + hex(values.data() + 8 * r, 8); break;
        case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: out[r] = values[r] ? "b:1" : "b:0"; break;
        default: std::abort();
      }
    }
  }
  for (std::uint64_t r = 0; r < rows; ++r)
    if (!valid[r]) out[r] = "null";
  return out;
}

struct Oracle final {
  // file -> column (file order) -> cells
  std::map<std::string, std::vector<std::pair<std::string, std::vector<std::string>>>> values;
  std::map<std::string, std::pair<std::string, std::uint64_t>> errors;
  std::map<std::string, std::vector<std::uint64_t>> geometry;  // rows parts rings vertices mask axes
  std::map<std::string, std::vector<std::uint64_t>> points;    // rows mask axes
  struct Select {
    std::string file;
    double box[4];
    std::vector<std::string> ids;
  };
  std::vector<Select> selects;
};

std::vector<std::string> split(std::string const& line, char separator) {
  std::vector<std::string> parts;
  std::string part;
  std::stringstream stream{line};
  while (std::getline(stream, part, separator)) parts.push_back(part);
  return parts;
}

Oracle load_oracle(std::filesystem::path const& file) {
  Oracle oracle;
  std::ifstream in{file};
  assert(in);
  std::string line;
  while (std::getline(in, line)) {
    auto parts = split(line, '\t');
    auto const& kind = parts[0];
    if (kind == "value") {
      auto& columns = oracle.values[parts[1]];
      if (columns.empty() || columns.back().first != parts[3]) columns.push_back({parts[3], {}});
      assert(std::stoull(parts[2]) == columns.back().second.size());
      columns.back().second.push_back(parts[4]);
    } else if (kind == "error") {
      oracle.errors[parts[1]] = {parts[2], std::stoull(parts[3])};
    } else if (kind == "geometry" || kind == "points") {
      std::vector<std::uint64_t> numbers;
      for (std::size_t i = 2; i < parts.size(); ++i) numbers.push_back(std::stoull(parts[i]));
      (kind == "geometry" ? oracle.geometry : oracle.points)[parts[1]] = numbers;
    } else {
      assert(kind == "select");
      Oracle::Select select;
      select.file = parts[1];
      for (int i = 0; i < 4; ++i) select.box[i] = std::stod(parts[2 + i]);
      if (parts.size() > 6) select.ids = split(parts[6], ',');
      oracle.selects.push_back(select);
    }
  }
  return oracle;
}

cugeo_geometry_cuda_geometry_identity identity(std::uint64_t value, std::int32_t srid = 0) {
  cugeo_geometry_cuda_geometry_identity result{};
  result.hi = 0x4647;
  result.lo = value;
  result.assurance_hi = result.hi;
  result.assurance_lo = result.lo;
  result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  result.srid = srid;
  return result;
}

std::uint64_t next_identity = 1;

struct Decoded {
  cugeo_geometry_cudf_status status{};
  std::string message;
  cugeo_geometry_cuda_geometry_info info{};
};

// One read of the projected names and the geometry (both from one staging).
Decoded read_with_geometry(Source const& source, std::vector<std::string> const& names,
                           std::uint32_t kind, cugeo_geometry_cudf_flatgeobuf_selection const* selection,
                           std::int32_t srid, std::uint64_t* table_rows = nullptr,
                           cugeo_geometry_cudf_source_geometry_decode_flags flags = 0) {
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto const& name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.empty() ? nullptr : columns.data();
  auto const id = identity(next_identity++, srid);
  void* geometry{};
  cugeo_geometry_cudf_table* table{};
  Decoded out;
  out.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  auto diag = diagnostic();
  out.status = cugeo_geometry_cudf_flatgeobuf_source_read(source.value, &projection, selection, kind, flags, &id, 0,
                                            nullptr, &table, &geometry, &out.info, &diag);
  out.message = diag.message;
  assert((out.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (geometry != nullptr));
  assert((out.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (table != nullptr));
  if (geometry) {
    assert(out.info.identity.srid == srid);
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
  if (table) {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
    assert(info.row_count == out.info.rows && info.column_count == names.size());
    if (table_rows) *table_rows = info.row_count;
    cugeo_geometry_cudf_table_release(table);
  }
  return out;
}

Decoded decode(Source const& source, std::uint32_t kind,
               cugeo_geometry_cudf_flatgeobuf_selection const* selection = nullptr, std::int32_t srid = 0) {
  return read_with_geometry(source, {}, kind, selection, srid);
}

using OracleColumns = std::vector<std::pair<std::string, std::vector<std::string>>>;

// Reads every oracle column of file `name` and compares its cells; returns
// each column's text layout.
std::vector<TextLayout> check_file_values(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                                          std::string const& name, OracleColumns const& columns) {
  Source source{context, (dir / name).string()};
  std::vector<std::string> names;
  for (auto const& column : columns) names.push_back(column.first);
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(read(source, names, nullptr, &table, diag), diag);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(info.column_count == columns.size());
  assert(info.row_count == columns.front().second.size());
  std::vector<TextLayout> layouts(columns.size());
  for (std::size_t index = 0; index < columns.size(); ++index) {
    auto const got = cells(table, index, &layouts[index]);
    auto const& want = columns[index].second;
    assert(got.size() == want.size());
    for (std::size_t row = 0; row < got.size(); ++row) {
      if (got[row] != want[row]) {
        std::cerr << name << " row " << row << ' ' << columns[index].first << ": got "
                  << got[row] << " want " << want[row] << '\n';
        std::abort();
      }
    }
  }
  cugeo_geometry_cudf_table_release(table);
  return layouts;
}

// Each text and binary column of every oracle file, read with
// LIBCUDF_LARGE_STRINGS_THRESHOLD one byte above, at and one byte below its
// chars bytes, has Int32, Int64 and Int64 offsets, and every column of the
// file keeps its oracle cells.
void text_offsets_widths(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                         Oracle const& oracle) {
  std::size_t checked = 0;
  for (auto const& [name, columns] : oracle.values) {
    auto const base = check_file_values(context, dir, name, columns);
    for (std::size_t index = 0; index < columns.size(); ++index) {
      auto const bytes = base[index].chars_bytes;
      if (base[index].offset_width == 0 || bytes < 2) continue;
      assert(base[index].offset_width == 4);
      for (auto const& [threshold, width] :
           {std::pair{bytes + 1, 4u}, std::pair{bytes, 8u}, std::pair{bytes - 1, 8u}}) {
        auto const value = std::to_string(threshold);
        auto const set = ::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", value.c_str(), 1);
        assert(set == 0);
        auto const layouts = check_file_values(context, dir, name, columns);
        auto const unset = ::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD");
        assert(unset == 0);
        if (layouts[index].offset_width != width) {
          std::cerr << name << ' ' << columns[index].first << " of " << bytes
                    << " bytes at threshold " << value << ": offsets width "
                    << layouts[index].offset_width << ", want " << width << '\n';
          std::abort();
        }
        ++checked;
      }
    }
  }
  assert(checked >= 3 * 2);
  std::printf("text offsets widths: %zu checks\n", checked);
}

void check_values(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir, Oracle const& oracle) {
  for (auto const& [name, columns] : oracle.values)
    (void)check_file_values(context, dir, name, columns);
  for (auto const& [name, error] : oracle.errors) {
    Source source{context, (dir / name).string()};
    cugeo_geometry_cudf_table* table{};
    cugeo_geometry_cudf_diagnostic diag{};
    auto const status = read(source, {error.first}, nullptr, &table, diag);
    expect_status_and_message(status, diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                              "invalid FlatGeobuf feature " + std::to_string(error.second) +
                                  " (selected row " + std::to_string(error.second) + "): ULong",
                              "ULong range");
    assert(table == nullptr);
  }
  std::puts("property oracle PASS");
}

void check_geometry(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir, Oracle const& oracle) {
  for (auto const& [name, want] : oracle.geometry) {
    Source source{context, (dir / name).string()};
    auto const got = decode(source, CUGEO_GEOMETRY_CUDA_ANY);
    if (got.status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << name << ": " << got.message << '\n';
    assert(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto const& i = got.info;
    if (i.rows != want[0] || i.parts != want[1] || i.rings != want[2] || i.vertices != want[3] ||
        i.family_mask != want[4] || i.axes_mask != want[5] || i.kind != CUGEO_GEOMETRY_CUDA_REGION) {
      std::cerr << name << ": got rows " << i.rows << " parts " << i.parts << " rings " << i.rings
                << " vertices " << i.vertices << " mask " << i.family_mask << " axes "
                << i.axes_mask << '\n';
      std::abort();
    }
    // CUGEO_GEOMETRY_CUDA_REGION agrees with CUGEO_GEOMETRY_CUDA_ANY.
    auto const region = decode(source, CUGEO_GEOMETRY_CUDA_REGION);
    assert(region.status == CUGEO_GEOMETRY_CUDF_SUCCESS && region.info.vertices == i.vertices);
    // A region file cannot be laid out as Points.
    auto const point = decode(source, CUGEO_GEOMETRY_CUDA_POINT);
    assert(point.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  }
  for (auto const& [name, want] : oracle.points) {
    Source source{context, (dir / name).string()};
    auto const got = decode(source, CUGEO_GEOMETRY_CUDA_ANY);
    if (got.status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << name << ": " << got.message << '\n';
    assert(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS && got.info.kind == CUGEO_GEOMETRY_CUDA_POINT);
    assert(got.info.rows == want[0] && got.info.family_mask == want[1] &&
           got.info.axes_mask == want[2]);
    auto const region = decode(source, CUGEO_GEOMETRY_CUDA_REGION);
    expect_status_and_message(region.status, cugeo_geometry_cudf_diagnostic{}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "",
                              "Point as region");
  }
  // Point mixed with regions under an Unknown header: the region layout,
  // each Point one part of one single-vertex sequence (2 Points, a Polygon
  // with a hole and a triangle: 4 parts, 5 rings, 16 vertices).
  Source mixed{context, (dir / "mixed_point_region.fgb").string()};
  auto const mixed_any = decode(mixed, CUGEO_GEOMETRY_CUDA_ANY);
  if (mixed_any.status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << "mixed: " << mixed_any.message << '\n';
  assert(mixed_any.status == CUGEO_GEOMETRY_CUDF_SUCCESS && mixed_any.info.kind == CUGEO_GEOMETRY_CUDA_REGION &&
         mixed_any.info.rows == 4 &&
         mixed_any.info.family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON) &&
         mixed_any.info.parts == 4 && mixed_any.info.rings == 5 &&
         mixed_any.info.vertices == 16);
  // CUGEO_GEOMETRY_CUDA_POINT and CUGEO_GEOMETRY_CUDA_REGION stay strict: the other side is refused.
  assert(decode(mixed, CUGEO_GEOMETRY_CUDA_POINT).status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  assert(decode(mixed, CUGEO_GEOMETRY_CUDA_REGION).status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  std::puts("geometry oracle PASS");
}

void check_selections(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir, Oracle const& oracle) {
  for (auto const& select : oracle.selects) {
    Source source{context, (dir / select.file).string()};
    auto const selection = box(select.box[0], select.box[1], select.box[2], select.box[3]);
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    require(read(source, {"id"}, &selection, &table, diag), diag);
    auto const got = cells(table, 0);
    if (got != select.ids) {
      std::cerr << select.file << " selection: got " << got.size() << " rows, want "
                << select.ids.size() << '\n';
      std::abort();
    }
    cugeo_geometry_cudf_table_release(table);
    // The decode selects the same rows, alone and with the properties.
    auto const decoded = decode(source, CUGEO_GEOMETRY_CUDA_ANY, &selection);
    assert(decoded.status == CUGEO_GEOMETRY_CUDF_SUCCESS && decoded.info.rows == select.ids.size());
    std::uint64_t rows = 0;
    auto const both = read_with_geometry(source, {"id"}, CUGEO_GEOMETRY_CUDA_ANY, &selection, 0, &rows);
    assert(both.status == CUGEO_GEOMETRY_CUDF_SUCCESS && rows == select.ids.size());
  }
  std::puts("bbox selection oracle PASS");
}

std::vector<std::uint8_t> file_bytes(std::filesystem::path const& path) {
  std::ifstream in{path, std::ios::binary};
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Pruned features are not decoded: a corrupt feature outside the box fails a
// full scan but not a bbox selection that the index excludes it from.
void pruned_not_decoded(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                        std::filesystem::path const& scratch) {
  using namespace cugeo::geometry::cudf::detail::fgb;
  auto data = file_bytes(dir / "points.fgb");
  auto const size = parse_prefix(data, data.size());
  auto header = parse_header(std::span<std::uint8_t const>{data}.subspan(kPrefixBytes, size));
  header.header_end = kPrefixBytes + size;
  auto const layout = file_layout(header, data.size());
  auto const& tree = *layout.tree;
  auto const index = header.header_end;
  auto const data_start = layout.data_start;
  // Feature 0 is id 18 at (93.3183, 8.0067), outside [10, 40] x [10, 30].
  auto const leaf = decode_node(data.data() + index + tree.levels[0][0] * kNodeItemBytes);
  assert(leaf.offset == 0 && leaf.min_x > 90);
  auto const feature = data_start + leaf.offset;
  std::uint32_t const bad_root = 0xFFFFFFF0u;
  std::memcpy(data.data() + feature + 4, &bad_root, 4);
  auto const path = scratch / "points_corrupt_feature0.fgb";
  write_file(path, data);
  Source source{context, path.string()};
  auto const selection = box(10, 10, 40, 30);
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  require(read(source, {"id", "name"}, &selection, &table, diag), diag);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(info.row_count == 12);
  cugeo_geometry_cudf_table_release(table);
  assert(decode(source, CUGEO_GEOMETRY_CUDA_POINT, &selection).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  expect_status_and_message(
      read(source, {"id"}, nullptr, &table, diag), diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
      "invalid FlatGeobuf feature 0 (selected row 0): malformed Feature FlatBuffer",
      "full scan read");
  auto const full = decode(source, CUGEO_GEOMETRY_CUDA_POINT);
  assert(full.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
         full.message.find("invalid FlatGeobuf feature 0 (selected row 0): ") == 0);
  // A box that selects the corrupt feature fails.
  auto const around = box(93, 8, 94, 9);
  expect_status_and_message(read(source, {"id"}, &around, &table, diag), diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                            "invalid FlatGeobuf feature 0 (selected row 0)",
                            "selected corrupt feature");
  std::puts("pruned features are not decoded PASS");
}

// A corrupt feature inside a selection: the property read and the geometry
// decode name the same file-order feature and selected row.
void consistent_row_names(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                          std::filesystem::path const& scratch) {
  using namespace cugeo::geometry::cudf::detail::fgb;
  auto data = file_bytes(dir / "points.fgb");
  auto const size = parse_prefix(data, data.size());
  auto header = parse_header(std::span<std::uint8_t const>{data}.subspan(kPrefixBytes, size));
  header.header_end = kPrefixBytes + size;
  auto const layout = file_layout(header, data.size());
  NodeReader const nodes = [&](std::uint64_t first, std::uint64_t count, NodeItem* out) {
    for (std::uint64_t i = 0; i < count; ++i)
      out[i] = decode_node(data.data() + header.header_end + (first + i) * kNodeItemBytes);
  };
  std::array<double, 4> const area{10, 10, 40, 30};
  auto const hits = search(*layout.tree, header.index_node_size, area, layout.data_bytes, nodes);
  assert(hits.size() == 12);
  auto const target = hits[2];
  assert(target.index != 2);
  std::uint32_t const bad_root = 0xFFFFFFF0u;
  std::memcpy(data.data() + layout.data_start + target.offset + 4, &bad_root, 4);
  auto const path = scratch / "points_corrupt_hit2.fgb";
  write_file(path, data);
  Source source{context, path.string()};
  auto const selection = box(area[0], area[1], area[2], area[3]);
  auto const name = "invalid FlatGeobuf feature " + std::to_string(target.index) +
                    " (selected row 2): ";
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  expect_status_and_message(read(source, {"id"}, &selection, &table, diag), diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                            name, "property row name");
  auto const geometry = decode(source, CUGEO_GEOMETRY_CUDA_POINT, &selection);
  if (geometry.status != CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH || geometry.message.find(name) != 0) {
    std::cerr << "geometry row name: " << geometry.message << '\n';
    std::abort();
  }
  // Together, the geometry is decoded (and fails) first.
  auto const both = read_with_geometry(source, {"id"}, CUGEO_GEOMETRY_CUDA_POINT, &selection, 0);
  assert(both.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && both.message.find(name) == 0);
  std::puts("consistent row names PASS");
}

// Overwrites the header's features_count (field 8) in place.
void patch_features_count(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
  std::uint32_t root{};
  std::memcpy(&root, bytes.data() + 12, 4);
  auto const table = 12 + std::uint64_t{root};
  std::int32_t soffset{};
  std::memcpy(&soffset, bytes.data() + table, 4);
  auto const vtable = table - soffset;
  std::uint16_t field{};
  std::memcpy(&field, bytes.data() + vtable + 4 + 2 * 8, 2);
  assert(field != 0);
  std::memcpy(bytes.data() + table + field, &value, 8);
}

// Crafted features_count values are rejected at open, promptly and without
// allocating (UINT64_MAX once wrapped the index layout into an endless
// loop); 0 (unknown) opens as an unindexed file whose index bytes then fail
// the feature walk.
void crafted_counts(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                    std::filesystem::path const& scratch) {
  constexpr auto kMax = std::numeric_limits<std::uint64_t>::max();
  auto const base = file_bytes(dir / "points.fgb");
  auto const path = scratch / "points_crafted_count.fgb";
  for (std::uint64_t const count : {kMax, kMax - 1, kMax - 15, kMax / 40, kMax / 40 + 1,
                                    std::uint64_t{1} << 40, std::uint64_t{201}}) {
    auto data = base;
    patch_features_count(data, count);
    write_file(path, data);
    cugeo_geometry_cudf_flatgeobuf_source* raw{};
    auto diag = diagnostic();
    auto const status = open(context, path.string(), &raw, diag);
    if (status != CUGEO_GEOMETRY_CUDF_IO_ERROR || raw != nullptr) {
      std::cerr << "count " << count << ": status " << status << " " << diag.message << '\n';
      std::abort();
    }
  }
  auto data = base;
  patch_features_count(data, 0);
  write_file(path, data);
  Source source{context, path.string()};
  assert(source.info.features_count == 0 && source.info.flags == 0);
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  auto const status = read(source, {"id"}, nullptr, &table, diag);
  assert(status == CUGEO_GEOMETRY_CUDF_IO_ERROR && table == nullptr);
  std::puts("crafted features_count PASS");
}

// The row and byte budgets bound a read before its features are staged.
void budgets(std::filesystem::path const& dir) {
  {
    Context small_rows{
        {.maximum_rows = 100, .input_device_bytes = 512 * kMiB, .spatial_device_bytes = 256 * kMiB}};
    Source points{small_rows.value, (dir / "points.fgb").string()};
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    expect_status_and_message(read(points, {"id"}, nullptr, &table, diag), diag,
                              CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                              "read of 200 features exceeds the per-table row limit", "row budget");
    auto const selection = box(10, 10, 40, 30);
    require(read(points, {"id"}, &selection, &table, diag), diag);
    cugeo_geometry_cudf_table_release(table);
  }
  {
    Context small_bytes{{.input_device_bytes = 128 * 1024, .spatial_device_bytes = 256 * kMiB}};
    Source grid{small_bytes.value, (dir / "grid_indexed.fgb").string()};
    cugeo_geometry_cudf_table* table{};
    auto diag = diagnostic();
    expect_status_and_message(read(grid, {"id"}, nullptr, &table, diag), diag, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                              "exceeds the input byte budget", "byte budget");
    auto const selection = box(100, 100, 180, 160);
    require(read(grid, {"id"}, &selection, &table, diag), diag);
    cugeo_geometry_cudf_table_release(table);
  }
  std::puts("budgets PASS");
}

// Byte mutations of single features, each staged alone in an allocation of
// exactly its size (so the feature ends at the allocation end and memcheck
// sees any read past it), through the device property decoder: every run
// decodes or fails with CUGEO_GEOMETRY_CUDF_IO_ERROR.
void property_fuzz(std::filesystem::path const& dir, unsigned iterations) {
  using namespace cugeo::geometry::cudf::detail::fgb;
  auto resource = rmm::mr::get_current_device_resource_ref();
  cudaStream_t stream{};
  require_cuda(cudaStreamCreate(&stream));
  unsigned failures = 0, runs = 0;
  for (auto const* name : {"all_types.fgb", "points.fgb"}) {
    auto const data = file_bytes(dir / name);
    auto const size = parse_prefix(data, data.size());
    auto header = parse_header(std::span<std::uint8_t const>{data}.subspan(kPrefixBytes, size));
    header.header_end = kPrefixBytes + size;
    auto const layout = file_layout(header, data.size());
    auto const section = std::span<std::uint8_t const>{data}.subspan(layout.data_start);
    auto const offsets = walk_features(section);
    std::vector<Projected> projected;
    for (std::uint32_t c = 0; c < header.columns.size(); ++c) projected.push_back({c});
    std::mt19937_64 random{20260930};
    for (unsigned i = 0; i < iterations; ++i, ++runs) {
      auto const feature = random() % offsets.size();
      auto const end = feature + 1 < offsets.size() ? offsets[feature + 1] : section.size();
      std::vector<std::uint8_t> bytes(section.begin() + offsets[feature], section.begin() + end);
      auto const flips = 1 + random() % 4;
      for (std::uint64_t k = 0; k < flips; ++k)
        bytes[random() % bytes.size()] ^= static_cast<std::uint8_t>(1u << (random() % 8));
      void* device{};
      void* device_offsets{};
      require_cuda(cudaMalloc(&device, bytes.size()));
      require_cuda(cudaMalloc(&device_offsets, sizeof(std::uint64_t)));
      require_cuda(cudaMemcpy(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
      require_cuda(cudaMemset(device_offsets, 0, sizeof(std::uint64_t)));
      try {
        auto const columns = read_properties(
            DeviceFeatures{static_cast<std::uint8_t const*>(device), bytes.size(),
                           static_cast<std::uint64_t const*>(device_offsets), 1},
            header.columns, projected, {feature}, ::cuda::stream_ref{stream}, resource);
        assert(columns.size() == projected.size());
      } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
        if (error.status() != CUGEO_GEOMETRY_CUDF_IO_ERROR) {
          std::cerr << "property fuzz: status " << error.status() << " " << error.what() << '\n';
          std::abort();
        }
        ++failures;
      }
      require_cuda(cudaStreamSynchronize(stream));
      require_cuda(cudaFree(device));
      require_cuda(cudaFree(device_offsets));
    }
  }
  require_cuda(cudaStreamDestroy(stream));
  assert(failures > 0);
  std::cout << "property fuzz: " << runs << " single-feature runs (" << failures
            << " typed failures) PASS\n";
}

// A read of the projected names and the geometry with its options and
// rejections, the geometry's row states copied to the host.
struct Admitted final {
  cugeo_geometry_cudf_status status{};
  std::string message;
  cugeo_geometry_cuda_geometry_info info{};
  std::vector<std::uint8_t> states;
  cugeo_geometry_cudf_decode_rejections rejections{};
};

Admitted read_admitted(Source const& source, std::vector<std::string> const& names,
                       std::uint32_t kind, cugeo_geometry_cudf_decode_options options, bool with_record) {
  std::vector<cugeo_geometry_cudf_bytes> columns;
  for (auto const& name : names) columns.push_back(bytes(name));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = columns.size();
  projection.columns = columns.empty() ? nullptr : columns.data();
  auto const id = identity(next_identity++, 0);
  Admitted out;
  out.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  out.rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  void* geometry{};
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  out.status = cugeo_geometry_cudf_flatgeobuf_source_read(source.value, &projection, nullptr, kind, 0, &id,
                                            options, with_record ? &out.rejections : nullptr,
                                            &table, &geometry, &out.info, &diag);
  out.message = diag.message;
  assert((out.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (geometry != nullptr));
  assert((out.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (table != nullptr));
  if (geometry) {
    out.states = cugeo::geometry::cudf::test::geometry_row_states(geometry);
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
  if (table) cugeo_geometry_cudf_table_release(table);
  return out;
}

// CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED: a malformed feature geometry decodes as a NULL
// row, reported with the status and message the read without the option
// fails with; the properties are read as without it. The oracle of
// corrupt_xy_length.fgb (feature 5's xy length overwritten) is
// points_noindex.fgb, the file it was copied from, with row 5 NULL.
void admitted_rejections(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                         std::filesystem::path const& scratch) {
  using cugeo::geometry::cudf::test::no_rejections;
  using cugeo::geometry::cudf::test::take_rejection_mask;
  Source source{context, (dir / "corrupt_xy_length.fgb").string()};
  Source oracle{context, (dir / "points_noindex.fgb").string()};
  auto const failed = read_admitted(source, {"id"}, CUGEO_GEOMETRY_CUDA_ANY, 0, false);
  assert(failed.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
         failed.message.find("invalid FlatGeobuf feature 5 (selected row 5): ") == 0);
  auto admitted = read_admitted(source, {"id"}, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  if (admitted.status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << "admitted: " << admitted.message << '\n';
  assert(admitted.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto& r = admitted.rejections;
  auto const rows = admitted.info.rows;
  assert(r.rejected_rows == 1 && r.first_rejected_row == 5 && r.rejected_bytes == rows &&
         r.status == failed.status && failed.message == r.message);
  std::vector<std::uint8_t> mask(rows, 0);
  mask[5] = 1;
  assert(take_rejection_mask(r) == mask);
  auto want = read_admitted(oracle, {"id"}, CUGEO_GEOMETRY_CUDA_ANY, 0, false);
  assert(want.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  want.states[5] = CUGEO_GEOMETRY_CUDA_NULL;
  assert(admitted.states == want.states);
  assert(admitted.info.kind == want.info.kind && admitted.info.rows == want.info.rows &&
         admitted.info.family_mask == want.info.family_mask &&
         admitted.info.axes_mask == want.info.axes_mask);
  auto const clean = read_admitted(oracle, {"id"}, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  assert(clean.status == CUGEO_GEOMETRY_CUDF_SUCCESS && no_rejections(clean.rejections));

  // A malformed feature the properties read reports still fails the read,
  // and the record stays as for no rejected row.
  Source vtable{context, (dir / "corrupt_vtable.fgb").string()};
  auto const properties = read_admitted(vtable, {"id"}, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  assert(properties.status == CUGEO_GEOMETRY_CUDF_IO_ERROR && no_rejections(properties.rejections));

  // A feature refused after a malformed one fails as the file without the
  // malformed feature does: mixed_point_region.fgb (Point, Polygon, Point,
  // Polygon) read as Points, with feature 0's root offset corrupted.
  using namespace cugeo::geometry::cudf::detail::fgb;
  auto data = file_bytes(dir / "mixed_point_region.fgb");
  auto const size = parse_prefix(data, data.size());
  auto header = parse_header(std::span<std::uint8_t const>{data}.subspan(kPrefixBytes, size));
  header.header_end = kPrefixBytes + size;
  auto const layout = file_layout(header, data.size());
  assert(!layout.tree);
  std::uint32_t const bad_root = 0xFFFFFFF0u;
  std::memcpy(data.data() + layout.data_start + 4, &bad_root, 4);
  auto const path = scratch / "mixed_corrupt_feature0.fgb";
  write_file(path, data);
  Source mixed{context, path.string()};
  Source original{context, (dir / "mixed_point_region.fgb").string()};
  auto const refused = read_admitted(original, {}, CUGEO_GEOMETRY_CUDA_POINT, 0, false);
  auto const malformed_first = read_admitted(mixed, {}, CUGEO_GEOMETRY_CUDA_POINT, 0, false);
  auto const admitted_refused =
      read_admitted(mixed, {}, CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  assert(refused.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE &&
         refused.message.find("invalid FlatGeobuf feature 1 (selected row 1): ") == 0);
  assert(malformed_first.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
         malformed_first.message.find("invalid FlatGeobuf feature 0 (selected row 0): ") == 0);
  if (admitted_refused.status != refused.status || admitted_refused.message != refused.message)
    std::cerr << "admitted refusal: " << admitted_refused.message << '\n';
  assert(admitted_refused.status == refused.status &&
         admitted_refused.message == refused.message &&
         no_rejections(admitted_refused.rejections));

  // The options need a geometry request; the option word and its record.
  cugeo_geometry_cudf_table* table{};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  auto diag = diagnostic();
  auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  assert(cugeo_geometry_cudf_flatgeobuf_source_read(oracle.value, &projection, nullptr, 0, 0, nullptr,
                                      CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &record, &table, nullptr,
                                      nullptr, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
         table == nullptr);
  assert(read_admitted(oracle, {}, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED << 1, false).status ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  assert(read_admitted(oracle, {}, CUGEO_GEOMETRY_CUDA_ANY, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, false).status ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(read_admitted(oracle, {}, CUGEO_GEOMETRY_CUDA_ANY, 0, true).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  std::puts("admitted rejections PASS");
}

void corrupt_files(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                   std::filesystem::path const& scratch) {
  cugeo_geometry_cudf_flatgeobuf_source* raw{};
  auto diag = diagnostic();
  expect_status_and_message(open(context, (dir / "corrupt_header.fgb").string(), &raw, diag), diag,
                            CUGEO_GEOMETRY_CUDF_IO_ERROR, "header extends past the file", "corrupt header");
  assert(raw == nullptr);
  expect_status_and_message(open(context, (dir / "truncated.fgb").string(), &raw, diag), diag,
                            CUGEO_GEOMETRY_CUDF_IO_ERROR, "features extends past the file", "truncated");
  expect_status_and_message(open(context, (dir / "missing.fgb").string(), &raw, diag), diag,
                            CUGEO_GEOMETRY_CUDF_IO_ERROR, "open FlatGeobuf file", "missing");
  {
    Source source{context, (dir / "corrupt_xy_length.fgb").string()};
    cugeo_geometry_cudf_table* table{};
    require(read(source, {"id"}, nullptr, &table, diag), diag);
    cugeo_geometry_cudf_table_release(table);
    auto const got = decode(source, CUGEO_GEOMETRY_CUDA_ANY);
    assert(got.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
           got.message.find("invalid FlatGeobuf feature 5 (selected row 5): ") == 0);
  }
  {
    Source source{context, (dir / "corrupt_vtable.fgb").string()};
    cugeo_geometry_cudf_table* table{};
    expect_status_and_message(read(source, {"id"}, nullptr, &table, diag), diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                              "invalid FlatGeobuf feature 7 (selected row 7): ",
                              "corrupt vtable read");
    auto const got = decode(source, CUGEO_GEOMETRY_CUDA_ANY);
    assert(got.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
           got.message.find("invalid FlatGeobuf feature 7 (selected row 7): ") == 0);
  }
  {
    Source source{context, (dir / "corrupt_feature_size.fgb").string()};
    cugeo_geometry_cudf_table* table{};
    expect_status_and_message(read(source, {}, nullptr, &table, diag), diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                              "extends past the file", "corrupt feature size");
  }
  // A file rewritten after open fails the next read.
  {
    auto const path = scratch / "rewritten.fgb";
    write_file(path, file_bytes(dir / "points.fgb"));
    Source source{context, path.string()};
    auto data = file_bytes(path);
    data.push_back(0);
    write_file(path, data);
    cugeo_geometry_cudf_table* table{};
    expect_status_and_message(read(source, {"id"}, nullptr, &table, diag), diag, CUGEO_GEOMETRY_CUDF_IO_ERROR,
                              "changed after source open", "rewritten file");
  }
  std::puts("corrupt files PASS");
}

// Every SDK status, and a status the SDK does not define, maps to the
// cugeo_geometry_cudf_status of its decode row in contracts/status-classes.toml, or of its
// undeclared_decode row under a declared SRID of 0; a genuine rejection stays a
// data error.
void injected_decode_statuses(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir) {
  using cugeo::geometry::cudf::detail::SdkStatusMap;
  Source points{context, (dir / "points.fgb").string()};
  for (auto const& [srid, row] : {std::pair{std::int32_t{0}, &SdkStatusMap::undeclared_decode},
                                 std::pair{std::int32_t{4326}, &SdkStatusMap::decode}}) {
    for (auto const& fault : sdk_decode_fault::kFaults) {
      sdk_decode_fault::Armed const armed{fault};
      auto const got = decode(points, CUGEO_GEOMETRY_CUDA_POINT, nullptr, srid);
      sdk_decode_fault::expect(fault, row, got.status, got.message);
    }
    assert(decode(points, CUGEO_GEOMETRY_CUDA_POINT, nullptr, srid).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
}

void contracts(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir) {
  Source points{context, (dir / "points.fgb").string()};
  assert(points.info.features_count == 200 && points.info.geometry_type == 1);
  assert(points.info.flags == CUGEO_GEOMETRY_CUDF_FLATGEOBUF_INDEXED && points.info.srid == 0);
  assert(points.info.column_count == 11);
  auto const& geometry = points.column("geometry");
  assert(geometry.is_geometry == 1 && text(geometry.geometry_encoding) == "FlatGeobuf");
  assert(geometry.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY && geometry.bbox_prunable == 1);
  assert(geometry.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(points.column("id").bbox_prunable == 0);

  Source types{context, (dir / "all_types.fgb").string()};
  std::uint32_t const logical[15] = {
      CUGEO_GEOMETRY_CUDF_TYPE_INT32, CUGEO_GEOMETRY_CUDF_TYPE_INT32, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_INT32,
      CUGEO_GEOMETRY_CUDF_TYPE_INT32, CUGEO_GEOMETRY_CUDF_TYPE_INT32, CUGEO_GEOMETRY_CUDF_TYPE_INT64,   CUGEO_GEOMETRY_CUDF_TYPE_INT64,
      CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
      CUGEO_GEOMETRY_CUDF_TYPE_TEXT,  CUGEO_GEOMETRY_CUDF_TYPE_TEXT,  CUGEO_GEOMETRY_CUDF_TYPE_BINARY};
  std::uint32_t const source[15] = {
      CUGEO_GEOMETRY_CUDF_SOURCE_INT8,    CUGEO_GEOMETRY_CUDF_SOURCE_UINT8,   CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8,  CUGEO_GEOMETRY_CUDF_SOURCE_INT16,
      CUGEO_GEOMETRY_CUDF_SOURCE_UINT16,  CUGEO_GEOMETRY_CUDF_SOURCE_INT32,   CUGEO_GEOMETRY_CUDF_SOURCE_UINT32, CUGEO_GEOMETRY_CUDF_SOURCE_INT64,
      CUGEO_GEOMETRY_CUDF_SOURCE_UINT64,  CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32, CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64, CUGEO_GEOMETRY_CUDF_SOURCE_TEXT,
      CUGEO_GEOMETRY_CUDF_SOURCE_TEXT,    CUGEO_GEOMETRY_CUDF_SOURCE_TEXT,    CUGEO_GEOMETRY_CUDF_SOURCE_BINARY};
  for (int i = 0; i < 15; ++i)
    assert(types.columns[i].logical_type == logical[i] && types.columns[i].source_type == source[i]);
  assert(types.column("geometry").bbox_prunable == 0);

  Source polygons{context, (dir / "multipolygons.fgb").string()};
  assert(polygons.info.srid == 4326 && text(polygons.info.crs).starts_with("GEOGCRS["));
  assert(polygons.column("geometry").geometry_srid == 4326);
  assert(polygons.column("geometry").geometry_crs_format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT);
  assert(text(polygons.column("geometry").geometry_crs) == text(polygons.info.crs));
  for (auto const* name : {"fgb_header_srid", "fgb_header_match", "fgb_declared_0"}) {
    auto const& entry = srid_mismatch_oracle::find(name);
    assert(std::to_string(polygons.info.srid) == entry.input);
    auto const want = srid_mismatch_expectations::expected_status(entry);
    auto const got = decode(polygons, CUGEO_GEOMETRY_CUDA_REGION, nullptr, entry.declared_srid);
    if (got.status != want) {
      std::cerr << name << ": status " << got.status << " " << got.message << ", want " << want
                << '\n';
      assert(false);
    }
    assert(want != CUGEO_GEOMETRY_CUDF_SUCCESS || got.info.identity.srid == entry.srid);
    assert(want == CUGEO_GEOMETRY_CUDF_SUCCESS || got.message.find("4326") != std::string::npos);
  }
  assert(srid_mismatch_expectations::expected_status(
             srid_mismatch_oracle::find("fgb_header_srid")) == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH);
  assert(decode(points, CUGEO_GEOMETRY_CUDA_POINT, nullptr, 4326).status == CUGEO_GEOMETRY_CUDF_SUCCESS);  // no CRS: inherits

  // Projections and selections.
  cugeo_geometry_cudf_table* table{};
  auto diag = diagnostic();
  expect_status_and_message(read(points, {"geometry"}, nullptr, &table, diag), diag,
                            CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "no byte representation", "geometry projection");
  expect_status_and_message(read(points, {"nope"}, nullptr, &table, diag), diag,
                            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing", "unknown column");
  expect_status_and_message(read(points, {"id", "id"}, nullptr, &table, diag), diag,
                            CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate", "duplicate column");
  auto bad = box(1, 1, 0, 2);
  expect_status_and_message(read(points, {"id"}, &bad, &table, diag), diag, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                            "min <= max", "inverted box");
  bad = box(0, 0, 1, 1);
  bad.kind = 7;
  expect_status_and_message(read(points, {"id"}, &bad, &table, diag), diag, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                            "selection kind", "selection kind");
  bad = box(0, 0, 1, 1);
  bad.reserved[1] = 1;
  expect_status_and_message(read(points, {"id"}, &bad, &table, diag), diag, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
                            "selection", "selection reserved");
  // Zero columns carry the row count; an empty selection has zero rows.
  require(read(points, {}, nullptr, &table, diag), diag);
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(info.row_count == 200 && info.column_count == 0);
  cugeo_geometry_cudf_table_release(table);
  auto const nowhere = box(-50, -50, -10, -10);
  require(read(points, {"id", "name", "blob"}, &nowhere, &table, diag), diag);
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag);
  assert(info.row_count == 0 && info.column_count == 3);
  cugeo_geometry_cudf_table_release(table);
  auto const empty = decode(points, CUGEO_GEOMETRY_CUDA_POINT, &nowhere);
  assert(empty.status == CUGEO_GEOMETRY_CUDF_SUCCESS && empty.info.rows == 0);
  // The geometry request is all or nothing.
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  auto const id = identity(next_identity++, 0);
  void* partial{};
  diag = diagnostic();
  expect_status_and_message(cugeo_geometry_cudf_flatgeobuf_source_read(points.value, &projection, nullptr,
                                                         CUGEO_GEOMETRY_CUDA_POINT, 0, &id, 0, nullptr, &table,
                                                         &partial, nullptr, &diag),
                            diag, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry request",
                            "partial geometry request");
  diag = diagnostic();
  expect_status_and_message(cugeo_geometry_cudf_flatgeobuf_source_read(points.value, &projection, nullptr,
                                                         CUGEO_GEOMETRY_CUDA_POINT, 0, nullptr, 0, nullptr,
                                                         &table, nullptr, nullptr, &diag),
                            diag, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "geometry request",
                            "kind without geometry");
  assert(partial == nullptr);
  for (auto flags : {std::uint32_t{1} << 31,
                     (std::uint32_t{1} << 31) | CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID}) {
    auto const invalid = read_with_geometry(points, {}, CUGEO_GEOMETRY_CUDA_POINT, nullptr, 0, nullptr, flags);
    assert(invalid.status == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  }
  table = nullptr;
  diag = diagnostic();
  auto const flags_without_geometry = cugeo_geometry_cudf_flatgeobuf_source_read(
      points.value, &projection, nullptr, 0, CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID, nullptr, 0,
      nullptr, &table, nullptr, nullptr, &diag);
  bool const unpublished = table == nullptr;
  if (table) cugeo_geometry_cudf_table_release(table);
  assert(flags_without_geometry == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && unpublished);
  std::puts("contracts PASS");
}

void crs_binding(cugeo_geometry_cudf_context* context, std::filesystem::path const& dir,
                 std::filesystem::path const& scratch) {
  std::ifstream cases{dir / "crs/cases.tsv"};
  assert(cases);
  std::string line;
  std::size_t checked = 0;
  while (std::getline(cases, line)) {
    auto const entry = split(line, '\t');
    assert(entry.size() == 7);
    auto const source_srid = std::stoi(entry[1]);
    auto const declared = std::stoi(entry[2]);
    auto const& outcome = entry[3];
    cugeo_geometry_cudf_table* table = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
    void* geometry = reinterpret_cast<void*>(std::uintptr_t{1});
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto diag = diagnostic();
    cugeo_geometry_cudf_status status{};
    {
      Source source{context, (dir / "crs" / entry[0]).string()};
      assert(source.info.srid == source_srid);
      assert(source.column("geometry").geometry_srid == std::max(source_srid, 0));
      cugeo_geometry_cudf_bytes columns[]{bytes("id"), bytes("payload")};
      auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
      projection.columns = columns;
      projection.column_count = std::size(columns);
      auto const id = identity(next_identity++, declared);
      status = cugeo_geometry_cudf_flatgeobuf_source_read(source.value, &projection, nullptr, CUGEO_GEOMETRY_CUDA_POINT,
                                             0, &id, 0, nullptr, &table, &geometry, &info, &diag);
    }
    if (outcome != "success") {
      auto const want = outcome == "unresolved" ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_SRID_MISMATCH;
      assert(outcome == "unresolved" || outcome == "contradiction");
      assert(status == want && diag.status == want);
      assert(diag.reason == CUGEO_GEOMETRY_CUDF_REASON_NONE);
      assert(!cugeo::geometry::cudf::detail::status_exhausts_resources(status));
      assert(table == nullptr && geometry == nullptr);
    } else {
      require(status, diag);
      assert(table != nullptr && geometry != nullptr && info.identity.srid == declared);
      assert(cells(table, 0) == std::vector<std::string>{"i:" + entry[5]});
      assert(cells(table, 1) == std::vector<std::string>{"s:" + entry[6]});
      cugeo_geometry_cudf_table_release(table);
      cugeo_geometry_cuda_context* spatial{};
      require(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context, &spatial, &diag), diag);
      cugeo_geometry_cuda_cuda_geometry_export_desc descriptor = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_export_desc);
      descriptor.encoding = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB;
      descriptor.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
      descriptor.row_count = info.rows;
      ArrowSchema schema{};
      ArrowDeviceArray array{};
      cugeo_geometry_cuda_diagnostic spatial_diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
      auto const exported = cugeo_geometry_cuda_geometry_export_arrow_device(
          spatial, static_cast<cugeo_geometry_cuda_geometry*>(geometry), &descriptor, &schema, &array,
          nullptr, nullptr, &spatial_diag);
      assert(exported == CUGEO_GEOMETRY_CUDA_SUCCESS);
      cugeo_geometry_cudf_spatial_geometry_release(geometry);
      assert(array.array.length == 1 && array.array.null_count == 0);
      auto const offsets = cugeo::geometry::cudf::test::download<std::int64_t>(array.array.buffers[1], 2);
      assert(offsets[0] == 0 && offsets[1] >= 0);
      auto const data = download(array.array.buffers[2], static_cast<std::uint64_t>(offsets[1]));
      assert(hex(data.data(), data.size()) == entry[4]);
      array.array.release(&array.array);
      schema.release(&schema);
    }
    ++checked;
  }
  assert(checked != 0);
  for (auto const* name : {"non_epsg_authority.fgb", "wkt_only.fgb"}) {
    Source valid{context, (dir / "crs" / name).string()};
    auto data = file_bytes(dir / "crs" / name);
    auto const wkt = text(valid.info.crs);
    auto const at = std::search(data.begin(), data.end(), wkt.begin(), wkt.end());
    assert(!wkt.empty() && at != data.end());
    *at = 0xff;
    auto const path = scratch / name;
    write_file(path, data);
    cugeo_geometry_cudf_flatgeobuf_source* invalid = reinterpret_cast<cugeo_geometry_cudf_flatgeobuf_source*>(std::uintptr_t{1});
    auto diag = diagnostic();
    assert(open(context, path.string(), &invalid, diag) == CUGEO_GEOMETRY_CUDF_IO_ERROR);
    assert(invalid == nullptr && diag.status == CUGEO_GEOMETRY_CUDF_IO_ERROR);
  }
}

}

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::cerr << "usage: " << argv[0] << " <flatgeobuf fixtures> [fuzz iterations]\n";
    return 2;
  }
  auto const iterations =
      argc == 3 ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)) : 400u;
  std::filesystem::path const dir{argv[1]};
  auto const scratch = std::filesystem::temp_directory_path() /
                       ("cugeo_geometry_cudf-fgb-" + std::to_string(::getpid()));
  std::filesystem::create_directories(scratch);
  {
    Context context{{.input_device_bytes = 512 * kMiB, .spatial_device_bytes = 256 * kMiB}};
    auto const oracle = load_oracle(dir / "expected_native.tsv");
    check_values(context.value, dir, oracle);
    text_offsets_widths(context.value, dir, oracle);
    check_geometry(context.value, dir, oracle);
    check_selections(context.value, dir, oracle);
    injected_decode_statuses(context.value, dir);
    pruned_not_decoded(context.value, dir, scratch);
    consistent_row_names(context.value, dir, scratch);
    crafted_counts(context.value, dir, scratch);
    corrupt_files(context.value, dir, scratch);
    contracts(context.value, dir);
    crs_binding(context.value, dir, scratch);
  }
  {
    // Its row-state copies lease SDK host output from a pinned-host
    // envelope, which a process holds for one envelope at a time.
    Context admitting{{.input_device_bytes = 512 * kMiB,
                       .spatial_device_bytes = 256 * kMiB,
                       .pinned_host_bytes = 64 * kMiB}};
    admitted_rejections(admitting.value, dir, scratch);
  }
  budgets(dir);
  property_fuzz(dir, iterations);
  std::filesystem::remove_all(scratch);
  std::puts("live FlatGeobuf source PASS");
  return 0;
}
