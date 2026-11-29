// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CSV sources: libcudf's CSV reader supplies rows and attribute text, and the
// declared geometry mapping (POINT_XY, WKT, HEX_WKB) builds provider geometry
// on the device. Checked against host references: strtod bits for every
// ordinate and FLOAT64 attribute, the WKB decode of the same geometry for WKT
// and hex WKB, typed row statuses for malformed, CRS-mismatched and
// non-finite rows, those rows under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, quoted
// fields holding delimiters, quotes and line breaks, and (unless --small) a
// file larger than libcudf's 64 MiB CSV chunk.
// Exceptions libcudf's CSV reader raises: typed CUDA device exhaustion and
// std::bad_alloc are CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, other CUDA errors and parse
// failures CUGEO_GEOMETRY_CUDF_IO_ERROR, with no source published and the context's device
// memory released.
// Also measures libcudf's own FLOAT64 CSV parse against strtod on 17-digit
// coordinates: the reason ordinates are parsed by cugeo-geometry-cuda instead.
#include "live_stage_support.hpp"

#include "point_row_geometry.hpp"
#include "sdk_decode_fault.hpp"
#include "srid_mismatch_expectations.hpp"
#include "support/decode_rejections.hpp"
#include "support/host_io.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/csv.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <chrono>
#include <cinttypes>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <sstream>
#include <iterator>
#include <tuple>
#include <utility>

extern "C" void cuda_error_producer_raise(int kind, int code);

namespace {

// An exception libcudf's CSV reader raises: a CUDA error of
// cuda_error_producer_raise's `kind` carrying `code`, or, for the negative
// kinds, a parse failure (::cudf::logic_error) or host exhaustion.
struct ReaderFault final {
  int kind;
  cudaError_t code;
  cugeo_geometry_cudf_status expected;
};
constexpr int kLogicError = -1;
constexpr int kBadAlloc = -2;

ReaderFault const* g_reader_fault = nullptr;
bool g_reader_fault_raised = false;

}

// libcudf's read_csv, found under the name dladdr reports for it. While a
// fault is armed, the real read runs and its table is then discarded by the
// armed exception, raised from the hidden-visibility producer library as
// libcudf raises a failed CUDA call.
::cudf::io::table_with_metadata cudf::io::read_csv(
    ::cudf::io::csv_reader_options options, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  using Read = decltype(&::cudf::io::read_csv);
  static auto const real = [] {
    Dl_info self{};
    CHECK(::dladdr(reinterpret_cast<void const*>(static_cast<Read>(&::cudf::io::read_csv)),
                   &self) != 0 &&
              self.dli_sname != nullptr,
          "dladdr found no name for read_csv");
    return cugeo::geometry::cuda::test_support::next_symbol<Read>(self.dli_sname);
  }();
  auto result = real(std::move(options), stream, mr);
  if (auto const* fault = g_reader_fault) {
    g_reader_fault_raised = true;
    if (fault->kind == kLogicError) throw ::cudf::logic_error("injected CSV parse failure");
    if (fault->kind == kBadAlloc) throw std::bad_alloc{};
    cuda_error_producer_raise(fault->kind, static_cast<int>(fault->code));
    std::abort();
  }
  return result;
}

namespace {

namespace fs = std::filesystem;

fs::path g_directory;

// The shared harness defines helpers this binary does not call.
[[maybe_unused]] auto const kSharedImportTrip = &import_trip;

// An explicit (nondefault) stream, as the SDK requires for borrows.
CUstream borrow_stream() {
  static cudaStream_t stream = [] {
    cudaStream_t created{};
    CHECK(cudaStreamCreate(&created) == cudaSuccess, "create stream");
    return created;
  }();
  return reinterpret_cast<CUstream>(stream);
}

// Writes `text` to `name` in the test directory and returns its path.
fs::path csv_file(std::string const& name, std::string const& text) {
  auto const path = g_directory / name;
  cugeo::geometry::cudf::test::write_file(path, text);
  return path;
}

std::uint64_t bits(double value) {
  std::uint64_t result{};
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

double host_parse(std::string const& text) { return std::strtod(text.c_str(), nullptr); }

std::string hex_of(std::vector<std::uint8_t> const& bytes, bool upper) {
  char const* digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
  std::string out;
  for (auto byte : bytes) {
    out.push_back(digits[byte >> 4]);
    out.push_back(digits[byte & 15]);
  }
  return out;
}

struct Wkb final {
  std::vector<std::uint8_t> out;
  void u32(std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  }
  void f64(double v) {
    auto const b = bits(v);
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(b >> (8 * i)));
  }
  void header(std::uint32_t type, std::optional<std::int32_t> srid) {
    out.push_back(1);
    u32(type | (srid ? 0x20000000u : 0u));
    if (srid) u32(static_cast<std::uint32_t>(*srid));
  }
};

using Ring = std::vector<std::pair<double, double>>;

std::vector<std::uint8_t> wkb_polygon(std::vector<Ring> const& rings,
                                      std::optional<std::int32_t> srid = {}) {
  Wkb w;
  w.header(3, srid);
  w.u32(static_cast<std::uint32_t>(rings.size()));
  for (auto const& ring : rings) {
    w.u32(static_cast<std::uint32_t>(ring.size()));
    for (auto const& [x, y] : ring) {
      w.f64(x);
      w.f64(y);
    }
  }
  return w.out;
}

std::vector<std::uint8_t> wkb_point(double x, double y, std::optional<std::int32_t> srid = {}) {
  Wkb w;
  w.header(1, srid);
  w.f64(x);
  w.f64(y);
  return w.out;
}

cugeo_geometry_cuda_geometry_identity identity_for(std::int32_t srid) {
  auto const version = next_identity();
  cugeo_geometry_cuda_geometry_identity identity{};
  identity.hi = identity.assurance_hi = version.hi;
  identity.lo = identity.assurance_lo = version.lo;
  identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  identity.srid = srid;
  return identity;
}

std::vector<std::uint8_t> row_states(cugeo_geometry_cuda_geometry* geometry) {
  cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
  cugeo_geometry_cuda_device_lease* lease{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  CHECK(cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry, borrow_stream(), &view, &lease, &diag) ==
            CUGEO_GEOMETRY_CUDA_SUCCESS,
        "borrow states %s", diag.message);
  std::vector<std::uint8_t> out(view.length);
  if (view.length != 0)
    CHECK(cudaMemcpy(out.data(), view.states, view.length, cudaMemcpyDeviceToHost) == cudaSuccess,
          "copy states");
  CHECK(cugeo_geometry_cuda_device_lease_release(lease, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS, "release lease");
  return out;
}

// XY of every row of a decoded Point geometry (defined for NONEMPTY rows).
std::pair<std::vector<double>, std::vector<double>> point_xy(Context const& context,
                                                             cugeo_geometry_cuda_geometry* points,
                                                             std::uint64_t rows) {
  std::vector<double> x(rows), y(rows);
  if (rows == 0) return {x, y};
  std::vector<std::uint64_t> ids(rows);
  for (std::uint64_t i = 0; i < rows; ++i) ids[i] = i;
  rmm::device_buffer device_ids(ids.data(), rows * 8, ::cudf::get_default_stream());
  cudaStream_t stream{};
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
  CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync ids");
  auto quarantine = cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease>{};
  auto gathered = cugeo::geometry::cudf::detail::gather_point_rows(
      context.spatial, points, static_cast<std::uint64_t const*>(device_ids.data()), rows,
      context.cuda(), context.info.device_ordinal, ::cuda::stream_ref{stream},
      rmm::mr::get_current_device_resource_ref(), quarantine);
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gather");
  auto const view = gathered->view();
  CHECK(cudaMemcpy(x.data(), view.column(0).data<double>(), rows * 8, cudaMemcpyDeviceToHost) ==
                cudaSuccess &&
            cudaMemcpy(y.data(), view.column(1).data<double>(), rows * 8,
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        "copy gathered XY");
  gathered.reset();
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "gather release");
  CHECK(cudaStreamDestroy(stream) == cudaSuccess, "stream destroy");
  return {x, y};
}

// Optional text: empty is {nullptr, 0}.
cugeo_geometry_cudf_bytes optional_bytes(std::string const& value) {
  return value.empty() ? cugeo_geometry_cudf_bytes{} : bytes(value);
}

struct Source final {
  cugeo_geometry_cudf_csv_source* value{};
  Source() = default;
  Source(Source const&) = delete;
  Source& operator=(Source const&) = delete;
  ~Source() { cugeo_geometry_cudf_csv_source_release(value); }
};

struct Declaration final {
  std::uint32_t mode{CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE};
  std::int32_t srid{};
  std::string geometry, x, y, z, name;
  std::uint8_t delimiter{}, quote{};
};

cugeo_geometry_cudf_status open(Context const& context, fs::path const& path, Declaration const& d,
                  Source& source, std::string* message = nullptr) {
  auto const text = path.string();
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_csv_source_desc);
  desc.path = bytes(text);
  desc.geometry_mode = d.mode;
  desc.srid = d.srid;
  desc.geometry_column = optional_bytes(d.geometry);
  desc.x_column = optional_bytes(d.x);
  desc.y_column = optional_bytes(d.y);
  desc.z_column = optional_bytes(d.z);
  desc.geometry_name = optional_bytes(d.name);
  desc.delimiter = d.delimiter;
  desc.quote = d.quote;
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_csv_source_open(context.value, &desc, &source.value, &diag);
  if (message) *message = diag.message;
  CHECK((status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (source.value != nullptr), "open handle contract");
  return status;
}

void open_ok(Context const& context, fs::path const& path, Declaration const& d, Source& source) {
  std::string message;
  auto const status = open(context, path, d, source, &message);
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "open %s: %d %s", path.c_str(), status, message.c_str());
}

struct Decode final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_geometry_info info{};
  cugeo_geometry_cudf_csv_geometry_report report{};
  std::string message;
  Decode() = default;
  Decode(Decode const&) = delete;
  Decode& operator=(Decode const&) = delete;
  Decode(Decode&& other) noexcept
      : status(other.status), geometry(std::exchange(other.geometry, nullptr)),
        info(other.info), report(other.report), message(std::move(other.message)) {}
  ~Decode() {
    if (geometry) cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
};

Decode decode(Source const& source, std::uint32_t kind, std::int32_t srid,
              cugeo_geometry_cudf_source_geometry_decode_flags flags = 0) {
  Decode result;
  auto const identity = identity_for(srid);
  result.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  result.report = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_csv_geometry_report);
  void* geometry{};
  auto diag = diagnostic();
  result.status = cugeo_geometry_cudf_csv_source_decode_geometry(source.value, kind, flags, &identity, 0, nullptr,
                                                   &geometry, &result.info, &result.report,
                                                   &diag);
  result.geometry = static_cast<cugeo_geometry_cuda_geometry*>(geometry);
  result.message = diag.message;
  CHECK((result.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (geometry != nullptr), "decode handle contract");
  return result;
}

Decode decode_ok(Source const& source, std::uint32_t kind, std::int32_t srid) {
  auto result = decode(source, kind, srid);
  CHECK(result.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "decode: %d %s", result.status, result.message.c_str());
  CHECK(result.report.row_statuses_final == 1 && result.report.failed_rows == 0,
        "successful report");
  return result;
}

cugeo_geometry_cudf_csv_source_info source_info(Source const& source) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_csv_source_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_csv_source_get_info(source.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "info %s",
        diag.message);
  return info;
}

cugeo_geometry_cudf_parquet_column_info column_info(Source const& source, std::uint64_t ordinal) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_csv_source_get_column_info(source.value, ordinal, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "column info %s", diag.message);
  return info;
}

std::string name_of(cugeo_geometry_cudf_bytes value) {
  return {reinterpret_cast<char const*>(value.data), static_cast<std::size_t>(value.size)};
}

struct Table final {
  cugeo_geometry_cudf_table* value{};
  Table() = default;
  Table(Table const&) = delete;
  Table& operator=(Table const&) = delete;
  ~Table() { cugeo_geometry_cudf_table_release(value); }
};

cugeo_geometry_cudf_status read(Source const& source, std::vector<std::string> const& columns, Table& table,
                  std::string* message = nullptr) {
  std::vector<cugeo_geometry_cudf_bytes> names;
  for (auto const& column : columns) names.push_back(bytes(column));
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.column_count = names.size();
  projection.columns = names.empty() ? nullptr : names.data();
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_csv_source_read(source.value, &projection, &table.value, &diag);
  if (message) *message = diag.message;
  return status;
}

// One projected column copied to the host on the view's producer stream, the
// stream the table's release frees the column on, so that free is ordered
// after the copies: its validity and, per type, its values (INT64/FLOAT64 as
// 8-byte words, TEXT as strings).
struct CsvColumn final {
  std::uint32_t logical_type{};
  std::uint32_t offset_width{};
  std::vector<bool> valid;
  std::vector<std::uint64_t> words;
  std::vector<std::string> text;
};

CsvColumn csv_column(Table const& table, std::uint64_t ordinal) {
  CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync before borrow");
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
  view.cuda = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_table_borrow_column_cuda(table.value, ordinal, &view, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "borrow column %s", diag.message);
  CHECK(view.cuda.producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM && view.cuda.producer_handle != 0,
        "output column view names its producer stream");
  auto const stream = reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
  using cugeo::geometry::cudf::test::download;
  CsvColumn result;
  result.logical_type = view.logical_type;
  auto const rows = view.row_count;
  result.valid.assign(rows, true);
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0 && view.validity.data != nullptr) {
    auto const mask = download(view.validity.data, view.validity.byte_length, stream);
    for (std::uint64_t i = 0; i < rows; ++i) {
      auto const bit = view.validity.bit_offset + i;
      result.valid[i] = (mask[bit / 8] >> (bit % 8)) & 1u;
    }
  }
  if (view.offsets != nullptr) {
    result.offset_width = view.offset_width;
    std::vector<std::int64_t> offsets(rows + 1);
    if (view.offset_width == 8) {
      offsets = download<std::int64_t>(view.offsets, rows + 1, stream);
    } else {
      auto const narrow = download<std::int32_t>(view.offsets, rows + 1, stream);
      std::copy(narrow.begin(), narrow.end(), offsets.begin());
    }
    auto const bytes = download<char>(view.chars, view.chars_bytes, stream);
    std::string const chars(bytes.begin(), bytes.end());
    for (std::uint64_t i = 0; i < rows; ++i)
      result.text.push_back(chars.substr(offsets[i], offsets[i + 1] - offsets[i]));
  } else {
    result.words = download<std::uint64_t>(view.values, rows, stream);
  }
  return result;
}

constexpr char const* kPointsCsv =
    "id,name,lon,lat,note\n"
    "1,\"Smith, John\",-73.98765432109876,40.748440500000001,plain\n"
    "2,\"multi\nline\",1e-5,-0.1,\n"
    "3,,,,x\n"
    "-4,\"say \"\"hi\"\"\",179.99999999999997,-89.999999999999986,\"\"\n";

// Every row of kPointsCsv in file order, each column's values and NULLs
// against the text above: INT64 ids, unquoted text, FLOAT64 bits from
// strtod. An empty field, quoted or not, is NULL.
void expect_points_rows(Source const& source, char const* where) {
  Table table;
  std::string message;
  CHECK(read(source, {"id", "name", "lon", "lat", "note"}, table, &message) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "%s: read %s", where, message.c_str());
  auto const id = csv_column(table, 0);
  auto const name = csv_column(table, 1);
  auto const lon = csv_column(table, 2);
  auto const lat = csv_column(table, 3);
  auto const note = csv_column(table, 4);
  CHECK(id.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && name.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
            lon.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && lat.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            note.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        "%s: column types", where);
  CHECK(id.valid.size() == 4 && name.valid.size() == 4 && lon.valid.size() == 4 &&
            lat.valid.size() == 4 && note.valid.size() == 4,
        "%s: four rows", where);
  std::int64_t const ids[] = {1, 2, 3, -4};
  std::optional<std::string> const names[] = {"Smith, John", "multi\nline", std::nullopt,
                                              "say \"hi\""};
  std::string const lons[] = {"-73.98765432109876", "1e-5", "", "179.99999999999997"};
  std::string const lats[] = {"40.748440500000001", "-0.1", "", "-89.999999999999986"};
  std::optional<std::string> const notes[] = {"plain", std::nullopt, "x", std::nullopt};
  for (std::size_t i = 0; i < 4; ++i) {
    CHECK(id.valid[i] && static_cast<std::int64_t>(id.words[i]) == ids[i], "%s: id %zu", where,
          i);
    CHECK(name.valid[i] == names[i].has_value() && (!names[i] || name.text[i] == *names[i]),
          "%s: name %zu", where, i);
    CHECK(note.valid[i] == notes[i].has_value() && (!notes[i] || note.text[i] == *notes[i]),
          "%s: note %zu", where, i);
    CHECK(lon.valid[i] == !lons[i].empty() &&
              (lons[i].empty() || lon.words[i] == bits(host_parse(lons[i]))),
          "%s: lon %zu", where, i);
    CHECK(lat.valid[i] == !lats[i].empty() &&
              (lats[i].empty() || lat.words[i] == bits(host_parse(lats[i]))),
          "%s: lat %zu", where, i);
  }
}

void points_and_attributes(Context const& context) {
  auto const path = csv_file("points.csv", kPointsCsv);
  Source source;
  open_ok(context, path,
          {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 4326, "", "lon", "lat", "", "", 0, 0}, source);
  for (auto flags : {std::uint32_t{1} << 31,
                     (std::uint32_t{1} << 31) | CUGEO_GEOMETRY_CUDF_SOURCE_GEOMETRY_EXPLICIT_SRID}) {
    auto const invalid = decode(source, CUGEO_GEOMETRY_CUDA_POINT, 4326, flags);
    CHECK(invalid.status == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "unknown decode flags: %d",
          invalid.status);
  }
  auto const info = source_info(source);
  CHECK(info.row_count == 4 && info.column_count == 6 &&
            info.geometry_mode == CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY && info.srid == 4326,
        "source info rows %" PRIu64 " columns %" PRIu64, info.row_count, info.column_count);
  std::uint32_t const types[] = {CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
                                 CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, CUGEO_GEOMETRY_CUDF_TYPE_TEXT};
  char const* names[] = {"id", "name", "lon", "lat", "note"};
  for (std::uint64_t i = 0; i < 5; ++i) {
    auto const column = column_info(source, i);
    CHECK(column.logical_type == types[i] && name_of(column.name) == names[i] &&
              column.is_geometry == 0 && column.nullable == 1,
          "column %" PRIu64 " type %u", i, column.logical_type);
  }
  auto const geometry = column_info(source, 5);
  CHECK(geometry.is_geometry == 1 && name_of(geometry.name) == "geometry" &&
            geometry.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
            geometry.geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT &&
            geometry.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY && geometry.geometry_srid == 4326 &&
            geometry.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER &&
            geometry.geometry_crs_format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON &&
            name_of(geometry.geometry_crs) == "\"EPSG:4326\"" &&
            name_of(geometry.geometry_encoding) == "CSV",
        "geometry column record");

  auto decoded = decode_ok(source, CUGEO_GEOMETRY_CUDA_POINT, 4326);
  CHECK(decoded.report.status_domain == CUGEO_GEOMETRY_CUDF_CSV_STATUS_DECIMAL, "decimal domain");
  CHECK(decoded.info.kind == CUGEO_GEOMETRY_CUDA_POINT && decoded.info.rows == 4 &&
            decoded.info.identity.srid == 4326,
        "point info");
  CHECK((row_states(decoded.geometry) ==
         std::vector<std::uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY}),
        "point states");
  auto const [x, y] = point_xy(context, decoded.geometry, 4);
  std::string const xs[] = {"-73.98765432109876", "1e-5", "", "179.99999999999997"};
  std::string const ys[] = {"40.748440500000001", "-0.1", "", "-89.999999999999986"};
  for (int i : {0, 1, 3})
    CHECK(bits(x[i]) == bits(host_parse(xs[i])) && bits(y[i]) == bits(host_parse(ys[i])),
          "point %d bits", i);
  auto any = decode_ok(source, CUGEO_GEOMETRY_CUDA_ANY, 4326);
  CHECK(any.info.kind == CUGEO_GEOMETRY_CUDA_POINT, "ANY lays Points out as Points");
  CHECK(decode(source, CUGEO_GEOMETRY_CUDA_REGION, 4326).status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "POINT_XY as REGION");
  CHECK(decode(source, CUGEO_GEOMETRY_CUDA_POINT, 3857).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "identity SRID differs from the declared SRID");

  Table table;
  std::string message;
  CHECK(read(source, {"note", "id", "name", "lon"}, table, &message) == CUGEO_GEOMETRY_CUDF_SUCCESS, "read %s",
        message.c_str());
  auto const note = csv_column(table, 0);
  auto const id = csv_column(table, 1);
  auto const name = csv_column(table, 2);
  auto const lon = csv_column(table, 3);
  CHECK(note.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && id.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
            name.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && lon.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64,
        "read types");
  CHECK((note.valid == std::vector<bool>{true, false, true, false}) && note.text[0] == "plain" &&
            note.text[2] == "x",
        "note values");
  std::int64_t const ids[] = {1, 2, 3, -4};
  for (int i = 0; i < 4; ++i)
    CHECK(id.valid[i] && static_cast<std::int64_t>(id.words[i]) == ids[i], "id %d", i);
  CHECK((name.valid == std::vector<bool>{true, true, false, true}) &&
            name.text[0] == "Smith, John" && name.text[1] == "multi\nline" &&
            name.text[3] == "say \"hi\"",
        "quoted text '%s' '%s' '%s'", name.text[0].c_str(), name.text[1].c_str(),
        name.text[3].c_str());
  for (int i : {0, 1, 3})
    CHECK(lon.valid[i] && lon.words[i] == bits(host_parse(xs[i])), "lon %d", i);
  CHECK(!lon.valid[2], "lon NULL");

  Table refused;
  CHECK(read(source, {"geometry"}, refused) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "geometry projection");
  CHECK(read(source, {"id", "id"}, refused) == CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate projection");
  expect_points_rows(source, "points");
  CHECK(read(source, {"missing"}, refused) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing projection");
  Table empty;
  CHECK(read(source, {}, empty) == CUGEO_GEOMETRY_CUDF_SUCCESS, "empty projection");
  std::printf("points and attributes: ok\n");
}

void point_rejections(Context const& context) {
  auto const path = csv_file("bad_points.csv",
                             "x,y,z\n"
                             "1,2,3\n"
                             "4,abc,6\n"
                             "1e999,2,3\n"
                             ",,\n");
  Source source;
  open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "z", "pt", 0, 0}, source);
  CHECK(column_info(source, 1).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT, "y inferred TEXT");
  CHECK(column_info(source, 0).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT, "x (1e999) inferred TEXT");
  CHECK(column_info(source, 3).geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XYZ, "XYZ geometry record");
  auto const failed = decode(source, CUGEO_GEOMETRY_CUDA_POINT, 0);
  CHECK(failed.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "rejected ordinate %d %s", failed.status,
        failed.message.c_str());
  auto const& r = failed.report;
  CHECK(r.status_domain == CUGEO_GEOMETRY_CUDF_CSV_STATUS_DECIMAL && r.row_statuses_final == 1 &&
            r.failed_rows == 2 && r.first_failure_row == 1 &&
            r.first_failure_status == CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_INVALID_NUMBER &&
            r.first_failure_column == 1,
        "point report %" PRIu64 " %" PRIu64 " %u %u", r.failed_rows, r.first_failure_row,
        r.first_failure_status, r.first_failure_column);
  CHECK(failed.message.find("invalid CSV point row 1: y ordinate") != std::string::npos,
        "point message %s", failed.message.c_str());

  auto const nonfinite = csv_file("nonfinite.csv", "x,y\n1,2\n3,-1e400\n");
  Source second;
  open_ok(context, nonfinite, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "", "", 0, 0},
          second);
  auto const rejected = decode(second, CUGEO_GEOMETRY_CUDA_POINT, 0);
  CHECK(rejected.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
            rejected.report.first_failure_status == CUGEO_GEOMETRY_CUDA_DECIMAL_ROW_NONFINITE &&
            rejected.report.first_failure_row == 1 && rejected.report.first_failure_column == 1,
        "non-finite ordinate");

  // XYZ with a z column decodes Z (axes XYZ).
  auto const xyz = csv_file("xyz.csv", "x,y,z\n1,2,3\n4,5,\n");
  Source third;
  open_ok(context, xyz, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "z", "", 0, 0}, third);
  auto const z = decode_ok(third, CUGEO_GEOMETRY_CUDA_POINT, 0);
  CHECK(z.info.axes_mask != 0 && z.info.rows == 2, "XYZ decode");
  CHECK((row_states(z.geometry) == std::vector<std::uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL}),
        "XYZ NULL row");
  std::printf("point rejections: ok\n");
}

void declared_srid_case(Context const& context, srid_mismatch_oracle::Case const& entry,
                        std::uint32_t mode, std::uint32_t row_srid_failure) {
  auto const path =
      csv_file(std::string{entry.name} + ".csv", std::string{"g\n"} + entry.input + "\n");
  Source source;
  open_ok(context, path, {mode, entry.declared_srid, "g", "", "", "", "", 0, 0}, source);
  auto const want = srid_mismatch_expectations::expected_status(
      entry, srid_mismatch_expectations::SridSource::EncodedRow);
  auto const got = decode(source, CUGEO_GEOMETRY_CUDA_POINT, entry.declared_srid);
  CHECK(got.status == want, "%s: %d, expected %d: %s", entry.name, got.status, want,
        got.message.c_str());
  if (want == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    CHECK(got.info.rows == 1 && got.info.identity.srid == entry.srid, "%s: SRID %d", entry.name,
          got.info.identity.srid);
  } else {
    CHECK(got.report.first_failure_status == row_srid_failure &&
              got.report.first_failure_row == 0 && got.report.failed_rows == 1,
          "%s: row status %u", entry.name, got.report.first_failure_status);
  }
}

void wkt(Context const& context) {
  Ring const square{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
  Ring const hole{{1, 1}, {1, 2}, {2, 2}, {2, 1}, {1, 1}};
  auto const path = csv_file(
      "wkt.csv",
      "id;wkt;label\n"
      "1;\"POLYGON((0 0, 4 0, 4 4, 0 4, 0 0),(1 1, 1 2, 2 2, 2 1, 1 1))\";a\n"
      "2;;b\n"
      "3;POLYGON EMPTY;c\n"
      "4;\"SRID=4326;POLYGON((0 0,\n4 0, 4 4, 0 4, 0 0))\";\"line\nbreak\"\n");
  Source source;
  open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 4326, "wkt", "", "", "", "", ';', 0}, source);
  CHECK(column_info(source, 1).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT, "wkt attribute");
  auto const decoded = decode_ok(source, CUGEO_GEOMETRY_CUDA_REGION, 4326);
  CHECK(decoded.report.status_domain == CUGEO_GEOMETRY_CUDF_CSV_STATUS_WKT, "wkt domain");
  auto const one = hex_of(wkb_polygon({square, hole}), false);
  auto const empty = hex_of(wkb_polygon({}), false);
  auto const four = hex_of(wkb_polygon({square}, 4326), false);
  auto const reference =
      decode_wkb(context, {one.c_str(), nullptr, empty.c_str(), four.c_str()}, CUGEO_GEOMETRY_CUDA_REGION, 4326);
  auto const& a = decoded.info;
  auto const& b = reference.info;
  CHECK(a.kind == CUGEO_GEOMETRY_CUDA_REGION && a.rows == b.rows && a.parts == b.parts && a.rings == b.rings &&
            a.vertices == b.vertices,
        "wkt extents");
  CHECK(row_states(decoded.geometry) == row_states(reference.geometry), "wkt states");
  cugeo_geometry_cuda_geometry_release(reference.geometry);

  // Points by WKT, compared bit for bit with strtod.
  auto const points = csv_file("wkt_points.csv",
                               "g\n"
                               "POINT(0.30000000000000004 -122.41941550000001)\n"
                               "\"POINT (1e-300 2.2250738585072014e-308)\"\n"
                               "POINT EMPTY\n");
  Source point_source;
  open_ok(context, points, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "g", "", "", "", "shape", 0, 0},
          point_source);
  auto const p = decode_ok(point_source, CUGEO_GEOMETRY_CUDA_POINT, 0);
  auto const [x, y] = point_xy(context, p.geometry, 3);
  CHECK(bits(x[0]) == bits(host_parse("0.30000000000000004")) &&
            bits(y[0]) == bits(host_parse("-122.41941550000001")) &&
            bits(x[1]) == bits(host_parse("1e-300")) &&
            bits(y[1]) == bits(host_parse("2.2250738585072014e-308")),
        "wkt point bits");
  CHECK((row_states(p.geometry) ==
         std::vector<std::uint8_t>{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY}),
        "wkt point states");

  // Malformed rows: the lowest names the failure; the report counts both.
  auto const malformed = csv_file("wkt_bad.csv",
                                  "g\n"
                                  "POINT(1 2)\n"
                                  "\"LINESTRING(0 0)\"\n"
                                  "POINT(1 2\n"
                                  "\n"
                                  "POINT(3 4)\n");
  Source bad;
  open_ok(context, malformed, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "g", "", "", "", "", 0, 0}, bad);
  CHECK(source_info(bad).row_count == 4, "blank line skipped");
  auto const failed = decode(bad, CUGEO_GEOMETRY_CUDA_REGION, 0);
  CHECK(failed.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH || failed.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
        "malformed wkt %d %s", failed.status, failed.message.c_str());
  auto const failed_region = decode(bad, CUGEO_GEOMETRY_CUDA_ANY, 0);
  CHECK(failed_region.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "malformed wkt ANY %d %s",
        failed_region.status, failed_region.message.c_str());
  CHECK(failed_region.report.row_statuses_final == 1 && failed_region.report.failed_rows == 2 &&
            failed_region.report.first_failure_row == 1 &&
            failed_region.report.first_failure_status == CUGEO_GEOMETRY_CUDA_WKT_ROW_CARDINALITY,
        "wkt report %" PRIu64 " %" PRIu64 " %u", failed_region.report.failed_rows,
        failed_region.report.first_failure_row, failed_region.report.first_failure_status);

  auto const& wkt_crs = srid_mismatch_oracle::find("csv_ewkt_row_srid");
  auto const crs = csv_file("wkt_crs.csv", std::string{"g\nPOINT(1 2)\n"} + wkt_crs.input + "\n");
  Source mismatch;
  open_ok(context, crs, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, wkt_crs.declared_srid, "g", "", "", "", "", 0, 0},
          mismatch);
  auto const crs_failed = decode(mismatch, CUGEO_GEOMETRY_CUDA_POINT, wkt_crs.declared_srid);
  CHECK(crs_failed.status == srid_mismatch_expectations::expected_status(wkt_crs) &&
            crs_failed.status == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH &&
            crs_failed.report.first_failure_status == CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH &&
            crs_failed.report.first_failure_row == 1 && crs_failed.report.failed_rows == 1,
        "EWKT CRS mismatch %d %s", crs_failed.status, crs_failed.message.c_str());
  auto const& wkt_match = srid_mismatch_oracle::find("csv_ewkt_match");
  auto const agreeing =
      csv_file("wkt_crs_match.csv", std::string{"g\nPOINT(1 2)\n"} + wkt_match.input + "\n");
  Source matching;
  open_ok(context, agreeing,
          {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, wkt_match.declared_srid, "g", "", "", "", "", 0, 0}, matching);
  CHECK(srid_mismatch_expectations::expected_status(wkt_match) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "EWKT SRID match oracle");
  auto const matched = decode_ok(matching, CUGEO_GEOMETRY_CUDA_POINT, wkt_match.declared_srid);
  CHECK(matched.info.rows == 2 && matched.info.identity.srid == wkt_match.srid, "EWKT SRID match");
  CHECK(srid_mismatch_expectations::expected_status(
            srid_mismatch_oracle::find("csv_ewkt_declared_0"),
            srid_mismatch_expectations::SridSource::EncodedRow) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
        "EWKT declared SRID 0 oracle");
  for (auto const* name : {"csv_ewkt_declared_0", "csv_ewkt_plain_declared_0"})
    declared_srid_case(context, srid_mismatch_oracle::find(name), CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT,
                       CUGEO_GEOMETRY_CUDA_WKT_ROW_SRID_MISMATCH);
  std::printf("wkt: ok\n");
}

void hex_wkb(Context const& context) {
  Ring const square{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
  std::vector<std::vector<std::uint8_t>> rows{wkb_polygon({square}),
                                              wkb_polygon({square}, 4326),
                                              {},
                                              wkb_point(1, 2)};
  std::string text = "k,wkb\n";
  for (std::size_t i = 0; i < 3; ++i)
    text += std::to_string(i) + "," + (i == 2 ? "" : hex_of(rows[i], i == 0)) + "\n";
  auto const path = csv_file("hex.csv", text);
  Source source;
  open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, 4326, "wkb", "", "", "", "", 0, 0}, source);
  auto const decoded = decode_ok(source, CUGEO_GEOMETRY_CUDA_REGION, 4326);
  CHECK(decoded.report.status_domain == CUGEO_GEOMETRY_CUDF_CSV_STATUS_WKB, "wkb domain");
  auto const h0 = hex_of(rows[0], false), h1 = hex_of(rows[1], false);
  auto const reference = decode_wkb(context, {h0.c_str(), h1.c_str(), nullptr}, CUGEO_GEOMETRY_CUDA_REGION, 4326);
  CHECK(decoded.info.rows == 3 && decoded.info.rings == reference.info.rings &&
            decoded.info.vertices == reference.info.vertices,
        "hex extents");
  CHECK(row_states(decoded.geometry) == row_states(reference.geometry), "hex states");
  cugeo_geometry_cuda_geometry_release(reference.geometry);

  // Odd length, a non-hex digit, and an EWKB SRID mismatch.
  auto const point = hex_of(wkb_point(1, 2), false);
  auto const other_crs = hex_of(wkb_point(1, 2, 3857), false);
  auto const bad = csv_file("hex_bad.csv", "g\n" + point + "\n" + point + "0\n" + "zz" +
                                               point.substr(2) + "\n" + other_crs + "\n");
  Source bad_source;
  open_ok(context, bad, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, 4326, "g", "", "", "", "", 0, 0}, bad_source);
  auto const failed = decode(bad_source, CUGEO_GEOMETRY_CUDA_POINT, 4326);
  CHECK(failed.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && failed.report.row_statuses_final == 1 &&
            failed.report.failed_rows == 3 && failed.report.first_failure_row == 1 &&
            failed.report.first_failure_status == CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX,
        "hex rejection %d %s", failed.status, failed.message.c_str());
  auto const& wkb_crs = srid_mismatch_oracle::find("csv_ewkb_row_srid");
  CHECK(std::string{wkb_crs.input} == other_crs, "EWKB oracle input %s", wkb_crs.input);
  auto const crs = csv_file("hex_crs.csv", "g\n" + point + "\n" + wkb_crs.input + "\n");
  Source crs_source;
  open_ok(context, crs,
          {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, wkb_crs.declared_srid, "g", "", "", "", "", 0, 0},
          crs_source);
  auto const mismatch = decode(crs_source, CUGEO_GEOMETRY_CUDA_POINT, wkb_crs.declared_srid);
  CHECK(mismatch.status == srid_mismatch_expectations::expected_status(wkb_crs) &&
            mismatch.status == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH &&
            mismatch.report.first_failure_status == CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH &&
            mismatch.report.first_failure_row == 1,
        "EWKB CRS mismatch %d %s", mismatch.status, mismatch.message.c_str());
  auto const& wkb_match = srid_mismatch_oracle::find("csv_ewkb_match");
  auto const agreeing = csv_file("hex_crs_match.csv", "g\n" + point + "\n" + wkb_match.input + "\n");
  Source matching;
  open_ok(context, agreeing,
          {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, wkb_match.declared_srid, "g", "", "", "", "", 0, 0},
          matching);
  CHECK(srid_mismatch_expectations::expected_status(wkb_match) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "EWKB SRID match oracle");
  auto const matched = decode_ok(matching, CUGEO_GEOMETRY_CUDA_POINT, wkb_match.declared_srid);
  CHECK(matched.info.rows == 2 && matched.info.identity.srid == wkb_match.srid, "EWKB SRID match");
  declared_srid_case(context, srid_mismatch_oracle::find("csv_ewkb_declared_0"),
                     CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH);
  std::printf("hex wkb: ok\n");
}

// A decode with its options and rejections, its geometry's row states copied
// to the host.
struct Admitted final {
  cugeo_geometry_cudf_status status{};
  std::string message;
  cugeo_geometry_cuda_geometry_info info{};
  cugeo_geometry_cudf_csv_geometry_report report{};
  std::vector<std::uint8_t> states;
  cugeo_geometry_cudf_decode_rejections rejections{};
};

Admitted decode_with(Source const& source, std::uint32_t kind, std::int32_t srid,
                     cugeo_geometry_cudf_decode_options options, bool with_record) {
  Admitted out;
  auto const identity = identity_for(srid);
  out.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  out.report = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_csv_geometry_report);
  out.rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  void* geometry{};
  auto diag = diagnostic();
  out.status = cugeo_geometry_cudf_csv_source_decode_geometry(source.value, kind, 0, &identity, options,
                                                with_record ? &out.rejections : nullptr,
                                                &geometry, &out.info, &out.report, &diag);
  out.message = diag.message;
  CHECK((out.status == CUGEO_GEOMETRY_CUDF_SUCCESS) == (geometry != nullptr), "decode handle contract");
  if (geometry) {
    out.states = cugeo::geometry::cudf::test::geometry_row_states(geometry);
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
  return out;
}

bool same_report(cugeo_geometry_cudf_csv_geometry_report const& a, cugeo_geometry_cudf_csv_geometry_report const& b) {
  return a.status_domain == b.status_domain && a.row_statuses_final == b.row_statuses_final &&
         a.failed_rows == b.failed_rows && a.first_failure_row == b.first_failure_row &&
         a.first_failure_status == b.first_failure_status &&
         a.first_failure_column == b.first_failure_column;
}

// One file of a mode under CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED: each rejected row
// decodes as a NULL row, reported with the status, message and report the
// decode without the option fails with. The oracle is the same file with
// those rows' geometry fields empty (NULL).
void admitted_case(Context const& context, char const* name, Declaration const& declaration,
                   std::uint32_t kind, std::string const& damaged, std::string const& cleared,
                   std::vector<std::uint8_t> const& mask) {
  Source source, oracle;
  open_ok(context, csv_file(std::string{name} + ".csv", damaged), declaration, source);
  open_ok(context, csv_file(std::string{name} + "_cleared.csv", cleared), declaration, oracle);
  auto const failed = decode_with(source, kind, declaration.srid, 0, false);
  CHECK(failed.status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "%s: without the option %d %s", name,
        failed.status, failed.message.c_str());
  auto admitted =
      decode_with(source, kind, declaration.srid, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  CHECK(admitted.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "%s: admitted %d %s", name, admitted.status,
        admitted.message.c_str());
  auto& r = admitted.rejections;
  std::uint64_t rejected = 0, first = 0;
  for (std::size_t row = mask.size(); row-- > 0;)
    if (mask[row]) ++rejected, first = row;
  CHECK(r.rejected_rows == rejected && r.first_rejected_row == first &&
            r.rejected_bytes == mask.size() && r.status == failed.status &&
            failed.message == r.message,
        "%s: rejections %" PRIu64 " %" PRIu64 " %d %s", name, r.rejected_rows,
        r.first_rejected_row, r.status, r.message);
  CHECK(same_report(admitted.report, failed.report), "%s: report", name);
  CHECK(cugeo::geometry::cudf::test::take_rejection_mask(r) == mask, "%s: mask", name);
  auto const want = decode_with(oracle, kind, declaration.srid, 0, false);
  CHECK(want.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "%s: oracle %s", name, want.message.c_str());
  auto const& a = admitted.info;
  auto const& b = want.info;
  CHECK(a.kind == b.kind && a.rows == b.rows && a.family_mask == b.family_mask &&
            a.axes_mask == b.axes_mask && a.parts == b.parts && a.rings == b.rings &&
            a.vertices == b.vertices && a.empty_parts == b.empty_parts &&
            admitted.states == want.states,
        "%s: geometry differs from the oracle", name);
  auto const clean = decode_with(oracle, kind, declaration.srid, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  CHECK(clean.status == CUGEO_GEOMETRY_CUDF_SUCCESS && clean.states == want.states &&
            cugeo::geometry::cudf::test::no_rejections(clean.rejections) &&
            same_report(clean.report, want.report),
        "%s: clean file under the option", name);
}

// Under the option a WKT column decodes as without it, and decodes again
// under CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED only when that decode fails on malformed
// text: the SDK WKT decode calls, each as its flag.
std::vector<std::uint32_t> wkt_admit_calls(Source const& source, std::uint64_t rejected) {
  std::vector<std::uint32_t> calls;
  sdk_decode_fault::Recording recording;
  auto out = decode_with(source, CUGEO_GEOMETRY_CUDA_ANY, 0, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  CHECK(out.status == CUGEO_GEOMETRY_CUDF_SUCCESS && out.rejections.rejected_rows == rejected,
        "WKT under the option: %d %s, %" PRIu64 " rejected", out.status, out.message.c_str(),
        out.rejections.rejected_rows);
  if (rejected != 0) cugeo::geometry::cudf::test::take_rejection_mask(out.rejections);
  for (auto const& [name, flags] : recording.calls)
    if (name == "cugeo_geometry_cuda_geometry_decode_wkt_device")
      calls.push_back(flags & CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED);
  return calls;
}

void admitted_rejections(Context const& context) {
  // POINT_XY: both ordinates rejected somewhere (TEXT), then only y.
  admitted_case(context, "admit_points",
                {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "", "", 0, 0}, CUGEO_GEOMETRY_CUDA_POINT,
                "x,y\n1,2\n4,abc\n1e999,2\n,\n5,6\n", "x,y\n1,2\n,\n,\n,\n5,6\n",
                {0, 1, 1, 0, 0});
  admitted_case(context, "admit_points_y",
                {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "", "", 0, 0}, CUGEO_GEOMETRY_CUDA_POINT,
                "x,y\n1,2\n3,abc\n4,5\n", "x,y\n1,2\n3,\n4,5\n", {0, 1, 0});
  // WKT: a cardinality and a grammar rejection.
  admitted_case(context, "admit_wkt", {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "g", "", "", "", "", 0, 0},
                CUGEO_GEOMETRY_CUDA_ANY, "g\nPOINT(1 2)\n\"LINESTRING(0 0)\"\nPOINT(1 2\nPOINT(3 4)\n",
                "g\nPOINT(1 2)\n\"\"\n\"\"\nPOINT(3 4)\n", {0, 1, 1, 0});
  Declaration const wkt_points{CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "g", "", "", "", "", 0, 0};
  Source wkt_clean, wkt_damaged;
  open_ok(context, csv_file("admit_wkt_calls.csv", "g\nPOINT(1 2)\nPOINT(3 4)\n"), wkt_points,
          wkt_clean);
  open_ok(context, csv_file("admit_wkt_calls_damaged.csv", "g\nPOINT(1 2)\nPOINT(3 4\n"),
          wkt_points, wkt_damaged);
  CHECK(wkt_admit_calls(wkt_clean, 0) == std::vector<std::uint32_t>{0},
        "a WKT column without malformed text decodes once, without CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED");
  CHECK(wkt_admit_calls(wkt_damaged, 1) ==
            (std::vector<std::uint32_t>{0, CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED}),
        "a WKT column with malformed text decodes again under CUGEO_GEOMETRY_CUDA_WKT_ADMIT_REJECTED");
  // Hex WKB: an odd length and a non-hex digit.
  auto const point = hex_of(wkb_point(1, 2), false);
  admitted_case(context, "admit_hex",
                {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, 4326, "g", "", "", "", "", 0, 0}, CUGEO_GEOMETRY_CUDA_POINT,
                "g\n" + point + "\n" + point + "0\nzz" + point.substr(2) + "\n" + point + "\n",
                "g\n" + point + "\n\"\"\n\"\"\n" + point + "\n", {0, 1, 1, 0});

  // A capability gap after a malformed row still fails, as the file without
  // the malformed row does.
  Declaration const wkt{CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "g", "", "", "", "", 0, 0};
  Source gap, gap_cleared;
  open_ok(context, csv_file("admit_gap.csv", "g\nPOINT(1 2\n\"GEOMETRYCOLLECTION(POINT(1 2))\"\n"),
          wkt, gap);
  open_ok(context,
          csv_file("admit_gap_cleared.csv", "g\n\"\"\n\"GEOMETRYCOLLECTION(POINT(1 2))\"\n"),
          wkt, gap_cleared);
  auto const refused = decode_with(gap_cleared, CUGEO_GEOMETRY_CUDA_ANY, 0, 0, false);
  auto const admitted_gap = decode_with(gap, CUGEO_GEOMETRY_CUDA_ANY, 0, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, true);
  CHECK(refused.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && admitted_gap.status == refused.status &&
            admitted_gap.message == refused.message &&
            cugeo::geometry::cudf::test::no_rejections(admitted_gap.rejections),
        "capability gap under the option %d %s, want %s", admitted_gap.status,
        admitted_gap.message.c_str(), refused.message.c_str());
  // The option word and its record.
  CHECK(decode_with(gap_cleared, CUGEO_GEOMETRY_CUDA_ANY, 0, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED << 1, false).status ==
                CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO &&
            decode_with(gap_cleared, CUGEO_GEOMETRY_CUDA_ANY, 0, CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, false).status ==
                CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
            decode_with(gap_cleared, CUGEO_GEOMETRY_CUDA_ANY, 0, 0, true).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "option word and record");
  std::printf("admitted rejections: ok\n");
}

// Every SDK status, and a status the SDK does not define, that the WKT or hex
// WKB decode reports maps to the cugeo_geometry_cudf_status of its decode row in
// contracts/status-classes.toml, or of its undeclared_decode row under a
// declared SRID of 0.
void injected_decode_statuses(Context const& context) {
  auto const point = hex_of(wkb_point(1, 2), false);
  auto const wkt_path = csv_file("fault_wkt.csv", "g\nPOINT (1 2)\n");
  auto const wkb_path = csv_file("fault_wkb.csv", "g\n" + point + "\n");
  using cugeo::geometry::cudf::detail::SdkStatusMap;
  for (auto const& [srid, row] : {std::pair{std::int32_t{4326}, &SdkStatusMap::decode},
                                 std::pair{std::int32_t{0}, &SdkStatusMap::undeclared_decode}}) {
    Source wkt_source, wkb_source;
    open_ok(context, wkt_path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, srid, "g", "", "", "", "", 0, 0},
            wkt_source);
    open_ok(context, wkb_path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, srid, "g", "", "", "", "", 0, 0},
            wkb_source);
    for (auto const* source : {&wkt_source, &wkb_source}) {
      for (auto const& fault : sdk_decode_fault::kFaults) {
        sdk_decode_fault::Armed const armed{fault};
        auto const got = decode(*source, CUGEO_GEOMETRY_CUDA_POINT, srid);
        sdk_decode_fault::expect(fault, row, got.status, got.message);
      }
      decode_ok(*source, CUGEO_GEOMETRY_CUDA_POINT, srid);
    }
  }
  std::printf("injected decode statuses: ok\n");
}

// An exception libcudf's CSV reader raises while a source opens: typed CUDA
// device exhaustion (libcudf, Thrust's CUDA category, CCCL) is
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, a resource limit (cugeo-geometry-cudf AGENTS.md, status
// taxonomy); other CUDA codes, Thrust's system category and a parse failure
// stay CUGEO_GEOMETRY_CUDF_IO_ERROR, as an absent file is (declarations); host
// std::bad_alloc stays CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED.
// Each failure publishes no source and returns the context's device memory
// to its baseline; a clean open of the same file then reads every row.
void reader_failures(Context const& context) {
  auto const path = csv_file("reader_fault.csv", kPointsCsv);
  Declaration const declared{CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 4326, "", "lon", "lat", "", "", 0, 0};
  auto used_bytes = [&] {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "device memory %s", diag.message);
    return info.used_bytes;
  };
  auto const baseline = used_bytes();
  for (auto const& fault : {
           ReaderFault{2, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED},
           ReaderFault{0, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED},
           ReaderFault{3, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED},
           ReaderFault{2, cudaErrorIllegalAddress, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           ReaderFault{0, cudaErrorInvalidConfiguration, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           ReaderFault{3, cudaErrorIllegalAddress, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           ReaderFault{1, cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           ReaderFault{kLogicError, cudaSuccess, CUGEO_GEOMETRY_CUDF_IO_ERROR},
           ReaderFault{kBadAlloc, cudaSuccess, CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED}}) {
    g_reader_fault_raised = false;
    g_reader_fault = &fault;
    Source failed;
    std::string message;
    auto const status = open(context, path, declared, failed, &message);
    g_reader_fault = nullptr;
    CHECK(g_reader_fault_raised, "kind %d code %d: the open reached libcudf's CSV reader",
          fault.kind, static_cast<int>(fault.code));
    CHECK(status == fault.expected, "kind %d code %d: status %d, expected %d: %s", fault.kind,
          static_cast<int>(fault.code), status, fault.expected, message.c_str());
    CHECK(failed.value == nullptr, "kind %d code %d: failure publishes no source", fault.kind,
          static_cast<int>(fault.code));
    CHECK(used_bytes() == baseline, "kind %d code %d: failure releases device memory",
          fault.kind, static_cast<int>(fault.code));
    {
      Source recovered;
      open_ok(context, path, declared, recovered);
      expect_points_rows(recovered, "recovery");
    }
    CHECK(used_bytes() == baseline, "kind %d code %d: recovery releases device memory",
          fault.kind, static_cast<int>(fault.code));
  }
  std::printf("reader failures: ok\n");
}

void declarations(Context const& context) {
  auto const path = csv_file("decl.csv", "a,b,a2\n1,2,3\n");
  auto const status = [&](Declaration const& d) {
    Source source;
    return open(context, path, d, source);
  };
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "a", "missing", "", "", 0, 0}) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "missing column");
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "a", "a", "", "", 0, 0}) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "repeated role");
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "a", "b", "", "a2", 0, 0}) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "geometry name collision");
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "a", "b", "", "", "", 0, 0}) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "WKT with ordinates");
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE, 4326, "", "", "", "", "", 0, 0}) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "NONE with SRID");
  CHECK(status({7, 0, "", "", "", "", "", 0, 0}) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "unknown mode");
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, -1, "a", "", "", "", "", 0, 0}) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "negative SRID");
  CHECK(status({CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_NONE, 0, "", "", "", "", "", ',', ','}) ==
            CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
        "delimiter equals quote");
  auto const duplicate = csv_file("dup.csv", "a,b,a\n1,2,3\n");
  Source dup;
  CHECK(open(context, duplicate, {}, dup) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "duplicate header");
  auto const blank = csv_file("blank.csv", "a,,c\n1,2,3\n");
  Source blank_source;
  CHECK(open(context, blank, {}, blank_source) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "empty header name");
  Source missing;
  CHECK(open(context, g_directory / "absent.csv", {}, missing) == CUGEO_GEOMETRY_CUDF_IO_ERROR, "absent file");
  auto const nothing = csv_file("empty.csv", "");
  Source empty;
  CHECK(open(context, nothing, {}, empty) == CUGEO_GEOMETRY_CUDF_IO_ERROR, "empty file");

  // Header only: zero rows; NONE mode has no geometry.
  auto const header = csv_file("header.csv", "a,b\n");
  Source only;
  open_ok(context, header, {}, only);
  CHECK(source_info(only).row_count == 0 && source_info(only).column_count == 2, "header only");
  CHECK(column_info(only, 0).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT, "all-NULL column is TEXT");
  CHECK(decode(only, CUGEO_GEOMETRY_CUDA_POINT, 0).status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "NONE decode");
  Table table;
  CHECK(read(only, {"a", "b"}, table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "zero-row read");
  auto const zero = csv_column(table, 0);
  CHECK(zero.text.empty(), "zero-row text");

  // Integers beyond int64 stay TEXT; a mix of integers and decimals is FLOAT64.
  auto const types = csv_file("types.csv",
                              "big,mixed,ints\n"
                              "99999999999999999999,1,+7\n"
                              "1,2.5,-9223372036854775808\n");
  Source typed;
  open_ok(context, types, {}, typed);
  CHECK(column_info(typed, 0).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT &&
            column_info(typed, 1).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            column_info(typed, 2).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64,
        "inferred types %u %u %u", column_info(typed, 0).logical_type,
        column_info(typed, 1).logical_type, column_info(typed, 2).logical_type);
  Table typed_table;
  CHECK(read(typed, {"ints", "mixed"}, typed_table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "typed read");
  auto const ints = csv_column(typed_table, 0);
  CHECK(static_cast<std::int64_t>(ints.words[0]) == 7 &&
            static_cast<std::int64_t>(ints.words[1]) == std::numeric_limits<std::int64_t>::min(),
        "int64 values");
  // Leading zeros keep codes as TEXT ("0" and "-0" are numbers); values
  // are trimmed of ASCII whitespace for both INT64 and FLOAT64; an
  // integer-looking value beyond int64 keeps even a decimal column TEXT.
  auto const rules = csv_file("rules.csv",
                              "zip,zero,spaced,wide,dotted,fine\n"
                              "007,0,  5,1.5,00.5,0.25\n"
                              "12,-0, 6 ,99999999999999999999,1.5,-0.5\n");
  Source ruled;
  open_ok(context, rules, {}, ruled);
  std::uint32_t const expected_types[] = {CUGEO_GEOMETRY_CUDF_TYPE_TEXT,  CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_INT64,
                                          CUGEO_GEOMETRY_CUDF_TYPE_TEXT,  CUGEO_GEOMETRY_CUDF_TYPE_TEXT,  CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64};
  for (std::uint64_t ordinal = 0; ordinal < 6; ++ordinal)
    CHECK(column_info(ruled, ordinal).logical_type == expected_types[ordinal],
          "inference rule column %" PRIu64 ": %u", ordinal,
          column_info(ruled, ordinal).logical_type);
  Table ruled_table;
  CHECK(read(ruled, {"spaced", "zip", "zero"}, ruled_table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "rules read");
  auto const spaced = csv_column(ruled_table, 0), zip = csv_column(ruled_table, 1),
             zeros = csv_column(ruled_table, 2);
  CHECK(spaced.words[0] == 5 && spaced.words[1] == 6, "trimmed integers");
  CHECK(zip.text[0] == "007" && zip.text[1] == "12", "codes stay text");
  CHECK(zeros.words[0] == 0 && zeros.words[1] == 0, "zero integers");
  // Declared geometry columns are not inferred: integer ordinates are
  // FLOAT64, a WKT column is TEXT.
  auto const roles = csv_file("roles.csv", "x,y,w\n1,2,POINT(1 2)\n3,4,POINT(3 4)\n");
  Source ordinates;
  open_ok(context, roles, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "", "", 0, 0},
          ordinates);
  CHECK(column_info(ordinates, 0).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            column_info(ordinates, 1).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            column_info(ordinates, 2).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        "ordinate types");
  Source shapes;
  open_ok(context, roles, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "w", "", "", "", "", 0, 0}, shapes);
  CHECK(column_info(shapes, 0).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
            column_info(shapes, 2).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
        "WKT column types");
  // CRLF line ends: no carriage return reaches a name or a value.
  auto const crlf = csv_file("crlf.csv", "a,b\r\n1,x\r\n2,\"y\r\nz\"\r\n");
  Source windows;
  open_ok(context, crlf, {}, windows);
  CHECK(name_of(column_info(windows, 1).name) == "b", "CRLF header name");
  Table crlf_table;
  CHECK(read(windows, {"b", "a"}, crlf_table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "CRLF read");
  auto const b = csv_column(crlf_table, 0);
  auto const a = csv_column(crlf_table, 1);
  CHECK(b.text.size() == 2 && b.text[0] == "x" && b.text[1] == "y\r\nz" && a.words[1] == 2,
        "CRLF values '%s'", b.text.empty() ? "" : b.text[0].c_str());
  std::printf("declarations: ok\n");
}

// Record structure fails closed where libcudf would silently NULL-fill,
// drop fields, close a quote at the end of the file or drop a record.
void structure(Context const& context) {
  auto const refused = [&](char const* name, std::string const& text, char const* expected) {
    Source source;
    std::string message;
    auto const path = csv_file(name, text);
    auto const status = open(context, path, {}, source, &message);
    CHECK(status == CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, "%s: %d %s", name, status, message.c_str());
    auto const capacity = CUGEO_GEOMETRY_CUDF_DIAGNOSTIC_MESSAGE_BYTES - 1;
    CHECK(!message.empty() && message.size() <= capacity, "%s: diagnostic '%s'", name,
          message.c_str());
    auto const prefix_size = std::string{"CSV "}.size() + path.string().size() + 2;
    if (prefix_size < capacity) {
      auto const detail = std::string_view{expected};
      auto const visible = detail.substr(0, capacity - prefix_size);
      CHECK(message.compare(prefix_size, visible.size(), visible) == 0, "%s: %d %s", name, status,
            message.c_str());
    }
  };
  refused("short.csv", "a,b,c\n1,2,3\n4,5\n6,7,8\n",
          "data row 1 (byte 12) has 2 fields but the header has 3 (1 records differ)");
  refused("long.csv", "a,b\n1,2\n3,4,5\n6,7,8,9\n",
          "data row 1 (byte 8) has 3 fields but the header has 2 (2 records differ)");
  refused("unterminated.csv", "a,b\n1,2\n\"open,3\n4,5\n",
          "the quoted field opened in data row 1 (byte 8) is not closed");
  refused("after_quote.csv", "a,b\n\"ab\"x,2\n", "malformed quoting in data row 0 (byte 8)");
  refused("carriage.csv", "a,b\n1,2\n\rq,2\n", "data row 1 (byte 8) starts with a carriage return");
  refused("header_quote.csv", "\"a\"b,c\n1,2\n", "malformed quoting in the header record");

  // Accepted: literal quotes inside unquoted fields, blank records, CRLF and
  // no final line feed.
  auto const good = csv_file("literal.csv", "\na,b\r\n\r\nab\"c,x\"\"y\n\n1,\"q,\"\"\"\r\n2,z");
  Source source;
  open_ok(context, good, {}, source);
  CHECK(source_info(source).row_count == 3, "accepted rows %" PRIu64, source_info(source).row_count);
  Table table;
  CHECK(read(source, {"a", "b"}, table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "literal read");
  auto const a = csv_column(table, 0), b = csv_column(table, 1);
  CHECK(a.text.size() == 3 && a.text[0] == "ab\"c" && a.text[1] == "1" && a.text[2] == "2",
        "literal quote field '%s'", a.text.empty() ? "" : a.text[0].c_str());
  CHECK(b.text[0] == "x\"\"y" && b.text[1] == "q,\"" && b.text[2] == "z",
        "quoted fields '%s' '%s'", b.text[0].c_str(), b.text[1].c_str());
  std::printf("structure: ok\n");
}

// int64 string offsets end to end: libcudf switches a strings column to int64
// offsets above LIBCUDF_LARGE_STRINGS_THRESHOLD bytes (read on every use), so
// a threshold of 1 byte exercises every wide-offset path without a 2 GiB file.
void wide_offsets(Context const& context) {
  Ring const square{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
  auto const hex = hex_of(wkb_polygon({square}), false);
  std::string text = "id,label,x,y,shape,wkb\n";
  for (int i = 0; i < 40; ++i)
    text += std::to_string(i) + ",\"l, " + std::to_string(i) + "\"," + std::to_string(i) +
            ".25,-" + std::to_string(i) + ".5,\"POLYGON((0 0,4 0,4 4,0 4,0 0))\"," + hex + "\n";
  auto const path = csv_file("wide.csv", text);
  struct Observed final {
    std::uint32_t offset_width{};
    std::vector<std::string> labels;
    std::vector<double> x, y;
    std::vector<std::uint8_t> shapes, hexes;
  };
  auto const observe = [&] {
    Observed result;
    Source points, shapes, hexes;
    open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 0, "", "x", "y", "", "", 0, 0}, points);
    open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 0, "shape", "", "", "", "", 0, 0}, shapes);
    open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_HEX_WKB, 0, "wkb", "", "", "", "", 0, 0}, hexes);
    Table table;
    CHECK(read(points, {"label", "id"}, table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "wide read");
    auto const label = csv_column(table, 0);
    CHECK(csv_column(table, 1).words[39] == 39, "wide ids");
    result.offset_width = label.offset_width;
    result.labels = label.text;
    auto const decoded = decode_ok(points, CUGEO_GEOMETRY_CUDA_POINT, 0);
    std::tie(result.x, result.y) = point_xy(context, decoded.geometry, 40);
    result.shapes = row_states(decode_ok(shapes, CUGEO_GEOMETRY_CUDA_REGION, 0).geometry);
    result.hexes = row_states(decode_ok(hexes, CUGEO_GEOMETRY_CUDA_REGION, 0).geometry);
    return result;
  };
  auto const narrow = observe();
  CHECK(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", "1", 1) == 0, "set threshold");
  auto const wide = observe();
  CHECK(::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD") == 0, "unset threshold");
  CHECK(narrow.offset_width == 4 && wide.offset_width == 8, "offset widths %u %u",
        narrow.offset_width, wide.offset_width);
  CHECK(wide.labels == narrow.labels && wide.shapes == narrow.shapes &&
            wide.hexes == narrow.hexes && wide.labels[7] == "l, 7",
        "wide text and geometry");
  for (int i = 0; i < 40; ++i)
    CHECK(bits(wide.x[i]) == bits(narrow.x[i]) && bits(wide.y[i]) == bits(narrow.y[i]) &&
              wide.x[i] == i + 0.25,
          "wide point %d", i);
  std::printf("wide offsets: ok\n");
}

// 17-significant-digit coordinates: cugeo-geometry-cuda's parse (the source's
// FLOAT64 attributes and POINT_XY ordinates) must equal strtod bit for bit;
// libcudf's own FLOAT64 CSV conversion is measured against the same oracle.
void exactness(Context const& context, std::uint64_t rows) {
  std::mt19937_64 random(0xc5f);
  std::uniform_real_distribution<double> lon(-180, 180), lat(-90, 90);
  std::vector<std::string> xs, ys;
  std::string text = "x,y\n";
  char buffer[64];
  for (std::uint64_t i = 0; i < rows; ++i) {
    std::snprintf(buffer, sizeof(buffer), "%.16e", lon(random));
    xs.emplace_back(buffer);
    // Decimal (not exponent) spellings with 17 significant digits.
    std::snprintf(buffer, sizeof(buffer), "%.15f", lat(random));
    ys.emplace_back(buffer);
    text += xs.back() + "," + ys.back() + "\n";
  }
  auto const path = csv_file("exact.csv", text);
  Source source;
  open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 4326, "", "x", "y", "", "", 0, 0}, source);
  auto const decoded = decode_ok(source, CUGEO_GEOMETRY_CUDA_POINT, 4326);
  auto const [x, y] = point_xy(context, decoded.geometry, rows);
  Table table;
  CHECK(read(source, {"x", "y"}, table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "exact read");
  auto const ax = csv_column(table, 0), ay = csv_column(table, 1);
  std::uint64_t sdk_mismatch = 0;
  for (std::uint64_t i = 0; i < rows; ++i) {
    auto const ex = bits(host_parse(xs[i])), ey = bits(host_parse(ys[i]));
    sdk_mismatch += (bits(x[i]) != ex) + (bits(y[i]) != ey) + (ax.words[i] != ex) +
                    (ay.words[i] != ey);
  }
  CHECK(sdk_mismatch == 0, "cugeo-geometry-cuda ordinates differ from strtod: %" PRIu64, sdk_mismatch);

  // libcudf's reader with FLOAT64 columns, on the same bytes.
  auto options = ::cudf::io::csv_reader_options::builder(
                     ::cudf::io::source_info{::cudf::host_span<char const>{text.data(), text.size()}})
                     .dtypes(std::vector<::cudf::data_type>{::cudf::data_type{::cudf::type_id::FLOAT64}})
                     .build();
  auto const cudf_table = ::cudf::io::read_csv(options).tbl;
  std::vector<double> cx(rows), cy(rows);
  CHECK(cudaMemcpy(cx.data(), cudf_table->view().column(0).data<double>(), rows * 8,
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(cy.data(), cudf_table->view().column(1).data<double>(), rows * 8,
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        "copy libcudf floats");
  std::uint64_t cudf_mismatch = 0;
  for (std::uint64_t i = 0; i < rows; ++i)
    cudf_mismatch += (bits(cx[i]) != bits(host_parse(xs[i]))) +
                     (bits(cy[i]) != bits(host_parse(ys[i])));
  std::printf("exactness: %" PRIu64 " ordinates; cugeo-geometry-cuda differs from strtod in 0, "
              "libcudf read_csv FLOAT64 in %" PRIu64 " (%.3f%%)\n",
              2 * rows, cudf_mismatch, 100.0 * static_cast<double>(cudf_mismatch) /
                                           static_cast<double>(2 * rows));
}

// A file past libcudf's 64 MiB CSV read chunk: every row (quoted multi-line
// fields included) survives the chunk boundaries in order.
void large(Context const& context) {
  constexpr std::uint64_t rows = 1'100'000;
  std::mt19937_64 random(0x1a26e);
  std::uniform_real_distribution<double> lon(-180, 180), lat(-90, 90);
  std::vector<std::string> xs, ys;
  xs.reserve(rows);
  ys.reserve(rows);
  std::string text = "id,x,y,label,wkt\n";
  text.reserve(rows * 96);
  char buffer[64];
  for (std::uint64_t i = 0; i < rows; ++i) {
    std::snprintf(buffer, sizeof(buffer), "%.17g", lon(random));
    xs.emplace_back(buffer);
    std::snprintf(buffer, sizeof(buffer), "%.17g", lat(random));
    ys.emplace_back(buffer);
    text += std::to_string(i) + "," + xs.back() + "," + ys.back() + ",";
    text += (i % 97 == 0) ? "\"a, \"\"quoted\"\"\nlabel\"" : "plain";
    text += ",\"POINT(" + xs.back() + " " + ys.back() + ")\"\n";
  }
  CHECK(text.size() > (std::uint64_t{64} << 20), "large file is %zu bytes", text.size());
  auto const path = csv_file("large.csv", text);
  text.clear();
  text.shrink_to_fit();

  // The structure scan's share of an open: the scan alone over the same
  // device bytes, against the whole open (read, scan, libcudf, inference).
  double scan_ms = 0;
  {
    std::ifstream in(path, std::ios::binary);
    std::string file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    void* device{};
    CHECK(cudaMalloc(&device, file.size()) == cudaSuccess &&
              cudaMemcpy(device, file.data(), file.size(), cudaMemcpyHostToDevice) == cudaSuccess,
          "upload large file");
    cugeo_geometry_cuda_cuda_csv_structure_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_report);
    cugeo_geometry_cuda_cuda_csv_structure_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_csv_structure_desc);
    desc.delimiter = ',';
    desc.quote = '"';
    desc.chars = static_cast<std::uint8_t const*>(device);
    desc.chars_bytes = file.size();
    desc.report = &report;
    desc.cuda_context = context.cuda();
    desc.producer_stream = borrow_stream();
    desc.device_ordinal = context.info.device_ordinal;
    for (int repeat = 0; repeat < 3; ++repeat) {
      cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
      cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
      auto const begin = std::chrono::steady_clock::now();
      CHECK(cugeo_geometry_cuda_csv_structure_device(context.spatial, &desc, &stats, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
            "structure scan %s", diag.message);
      scan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count();
    }
    CHECK(report.status == CUGEO_GEOMETRY_CUDA_CSV_STRUCTURE_OK && report.records == rows + 1 &&
              report.fields == 5,
          "large structure %u %" PRIu64, report.status, report.records);
    CHECK(cudaFree(device) == cudaSuccess, "free large file");
  }
  Source points;
  auto const opened = std::chrono::steady_clock::now();
  open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_POINT_XY, 4326, "", "x", "y", "", "", 0, 0}, points);
  auto const open_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - opened).count();
  std::printf("large: structure scan %.1f ms of a %.1f ms open\n", scan_ms, open_ms);
  CHECK(source_info(points).row_count == rows, "large rows %" PRIu64,
        source_info(points).row_count);
  {
    Table table;
    CHECK(read(points, {"id", "label"}, table) == CUGEO_GEOMETRY_CUDF_SUCCESS, "large read");
    auto const id = csv_column(table, 0);
    auto const label = csv_column(table, 1);
    for (std::uint64_t i = 0; i < rows; ++i) {
      CHECK(id.words[i] == i, "large id %" PRIu64, i);
      CHECK(label.text[i] == ((i % 97 == 0) ? "a, \"quoted\"\nlabel" : "plain"),
            "large label %" PRIu64, i);
    }
  }
  auto const decoded = decode_ok(points, CUGEO_GEOMETRY_CUDA_POINT, 4326);
  auto const [x, y] = point_xy(context, decoded.geometry, rows);
  for (std::uint64_t i = 0; i < rows; ++i)
    CHECK(bits(x[i]) == bits(host_parse(xs[i])) && bits(y[i]) == bits(host_parse(ys[i])),
          "large point %" PRIu64, i);

  Source shapes;
  open_ok(context, path, {CUGEO_GEOMETRY_CUDF_CSV_GEOMETRY_WKT, 4326, "wkt", "", "", "", "", 0, 0}, shapes);
  auto const wkt = decode_ok(shapes, CUGEO_GEOMETRY_CUDA_POINT, 4326);
  auto const [wx, wy] = point_xy(context, wkt.geometry, rows);
  for (std::uint64_t i = 0; i < rows; ++i)
    CHECK(bits(wx[i]) == bits(x[i]) && bits(wy[i]) == bits(y[i]), "large wkt point %" PRIu64, i);
  std::printf("large (%" PRIu64 " rows, multi-chunk): ok\n", rows);
}

}

int main(int argc, char** argv) {
  bool const small = argc > 1 && std::string_view{argv[1]} == "--small";
  g_directory = fs::temp_directory_path() / ("cugeo_geometry_cudf-csv-test-" + std::to_string(::getpid()));
  fs::create_directories(g_directory);
  {
    ContextResources resources;
    resources.maximum_rows = 2'000'000;
    resources.input_device_bytes = 1536 * kMiB;
    resources.spatial_device_bytes = 768 * kMiB;
    resources.relational_device_bytes = 64 * kMiB;
    resources.export_device_bytes = 16 * kMiB;
    resources.composite_device_bytes = resources.input_device_bytes +
                                       resources.spatial_device_bytes +
                                       resources.relational_device_bytes +
                                       resources.export_device_bytes + 16;
    Context context{resources};
    points_and_attributes(context);
    point_rejections(context);
    wkt(context);
    hex_wkb(context);
    admitted_rejections(context);
    injected_decode_statuses(context);
    reader_failures(context);
    declarations(context);
    structure(context);
    wide_offsets(context);
    exactness(context, small ? 2000 : 200000);
    if (!small) large(context);
  }
  std::error_code error;
  fs::remove_all(g_directory, error);
  std::printf("CSV source: ok\n");
  return 0;
}
