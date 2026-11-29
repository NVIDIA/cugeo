// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GeoParquet 1.1 writer (cugeo_geometry_cudf_geoparquet_write): attribute columns of a
// table plus CugeoGeometryCuda geometries, encoded on device as WKB and per-row
// bbox coverings by cugeo_geometry_cuda_geometry_export_arrow_device, written in chunks
// through libcudf's chunked Parquet writer. The `geo` footer is fixed when the
// writer opens, so a bbox pre-pass computes the global bounds and types first.
#include "cuda_failure.hpp"
#include "runtime_bridge.hpp"

#include "api_boundary.hpp"
#include "json_validate.hpp"
#include "wkb_dimension_scan.hpp"
#include "context_core.hpp"
#include "geometry_export.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "process_identity.hpp"
#include "source_metadata.hpp"
#include "spatial_status.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <random>
#include <thread>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint64_t kDefaultChunkRows = 65536;
constexpr std::uint64_t kMaximumChunkBytes =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

std::string_view view_of(cugeo_geometry_cudf_bytes bytes) noexcept {
  return {reinterpret_cast<char const*>(bytes.data), static_cast<std::size_t>(bytes.size)};
}

void append_json_string(std::string& out, std::string_view text) {
  out += '"';
  for (unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          static char const hex[] = "0123456789abcdef";
          out += "\\u00";
          out += hex[c >> 4];
          out += hex[c & 15];
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
}

void append_double(std::string& out, double value) {
  char buffer[32];
  auto const result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  out.append(buffer, result.ptr);
}

std::string_view trimmed(std::string_view text) noexcept {
  auto const space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
  while (!text.empty() && space(text.front())) text.remove_prefix(1);
  while (!text.empty() && space(text.back())) text.remove_suffix(1);
  return text;
}

struct GeometryColumn final {
  std::string name;
  std::string covering;
  std::string crs;  // empty: `"crs": null` unless omit_crs
  bool omit_crs{};
  cugeo_geometry_cuda_geometry* geometry{};
  std::uint32_t type_mask{};
  double bounds[4]{std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity()};
};

struct AttributeColumn final {
  std::string name;
  ::cudf::column_view view;
  bool nullable{};
  bool binary{};
  std::uint32_t timestamp_adjusted_to_utc{CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE};
};

std::string geo_metadata(std::vector<GeometryColumn> const& columns, std::uint64_t primary) {
  static char const *const families[7] = {
      "Point",           "LineString",   "Polygon",           "MultiPoint",
      "MultiLineString", "MultiPolygon", "GeometryCollection"};
  static char const* const suffixes[4] = {"", " Z", " M", " ZM"};
  std::string out = R"({"version":"1.1.0","primary_column":)";
  append_json_string(out, columns[primary].name);
  out += R"(,"columns":{)";
  for (std::size_t c = 0; c < columns.size(); ++c) {
    auto const& column = columns[c];
    if (c != 0) out += ',';
    append_json_string(out, column.name);
    out += R"(:{"encoding":"WKB","geometry_types":[)";
    bool first = true;
    for (unsigned family = 0; family < 7; ++family) {
      for (unsigned dimension = 0; dimension < 4; ++dimension) {
        if ((column.type_mask & (1u << (family * 4 + dimension))) == 0) continue;
        if (!first) out += ',';
        first = false;
        append_json_string(out, std::string(families[family]) + suffixes[dimension]);
      }
    }
    out += ']';
    bool const finite = std::all_of(std::begin(column.bounds), std::end(column.bounds),
                                    [](double value) { return std::isfinite(value); });
    if (finite && column.bounds[0] <= column.bounds[2] &&
        column.bounds[1] <= column.bounds[3]) {
      out += R"(,"bbox":[)";
      for (unsigned k = 0; k < 4; ++k) {
        if (k != 0) out += ',';
        append_double(out, column.bounds[k]);
      }
      out += ']';
    }
    out += R"(,"edges":"planar")";
    if (!column.covering.empty()) {
      out += R"(,"covering":{"bbox":{)";
      static char const* const leaves[4] = {"xmin", "ymin", "xmax", "ymax"};
      for (unsigned k = 0; k < 4; ++k) {
        if (k != 0) out += ',';
        append_json_string(out, leaves[k]);
        out += ":[";
        append_json_string(out, column.covering);
        out += ',';
        append_json_string(out, leaves[k]);
        out += ']';
      }
      out += "}}";
    }
    if (!column.omit_crs) {
      out += R"(,"crs":)";
      out += column.crs.empty() ? std::string_view{"null"} : std::string_view{column.crs};
    }
    out += '}';
  }
  out += "}}";
  return out;
}

std::vector<AttributeColumn> attribute_columns(cugeo_geometry_cudf_context* context,
                                               cugeo_geometry_cudf_geoparquet_write_desc const& descriptor) {
  std::vector<AttributeColumn> result;
  bool const all = (descriptor.flags & CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_ALL_ATTRIBUTES) != 0;
  if (descriptor.attributes == nullptr) {
    if (all || descriptor.attribute_columns != nullptr || descriptor.attribute_column_count != 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet attributes without a table");
    return result;
  }
  auto* table = descriptor.attributes;
  if (table->context() != context || table->creator_pid() != current_process_id())
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "GeoParquet attribute table context");
  if (all ? (descriptor.attribute_columns != nullptr || descriptor.attribute_column_count != 0)
          : ((descriptor.attribute_columns == nullptr) !=
             (descriptor.attribute_column_count == 0)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "GeoParquet attribute columns");
  auto const* state = static_cast<NativeTableState const*>(table->native_state());
  if (state == nullptr)
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "GeoParquet attribute table state");
  auto const& fields = state->fields();
  auto const* source = state->source_metadata();
  auto const& preflight = table->metadata();
  auto const count = all ? fields.size() : static_cast<std::size_t>(descriptor.attribute_column_count);
  for (std::size_t i = 0; i < count; ++i) {
    auto const ordinal = all ? i : descriptor.attribute_columns[i];
    if (ordinal >= fields.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet attribute column ordinal");
    auto const& field = fields[ordinal];
    if (field.storage_released)
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "table column storage was released");
    if (field.decoded)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "a decoded GeoArrow column is read through cugeo_geometry_cudf_table_select_source_columns");
    AttributeColumn column;
    column.view = field.view;
    column.nullable = field.nullable;
    if (source != nullptr && ordinal < source->columns.size()) {
      column.name = source->columns[ordinal].name;
      column.binary = source->columns[ordinal].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
      column.timestamp_adjusted_to_utc = source->columns[ordinal].timestamp_adjusted_to_utc;
    } else if (ordinal < preflight.columns.size() &&
               preflight.columns[ordinal].field_id == field.field_id) {
      auto const& text = preflight.columns[ordinal].field_name;
      column.name.assign(reinterpret_cast<char const*>(preflight.text.data()) + text.offset,
                         text.size);
      column.binary = preflight.columns[ordinal].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
      column.timestamp_adjusted_to_utc = preflight.columns[ordinal].timestamp_adjusted_to_utc;
    } else {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "GeoParquet attribute column name");
    }
    result.push_back(std::move(column));
  }
  return result;
}

std::vector<GeometryColumn> geometry_columns(cugeo_geometry_cudf_geoparquet_write_desc const& descriptor,
                                             cugeo_geometry_cuda_context* spatial, std::uint64_t& rows) {
  if (descriptor.geometry_columns == nullptr || descriptor.geometry_column_count == 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet geometry columns");
  if (descriptor.primary_column >= descriptor.geometry_column_count)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet primary column");
  std::vector<GeometryColumn> result;
  for (std::uint64_t c = 0; c < descriptor.geometry_column_count; ++c) {
    auto const& input = descriptor.geometry_columns[c];
    require_header(input, "GeoParquet geometry column ABI");
    if ((input.flags & ~std::uint32_t(CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS)) != 0 ||
        input.reserved0 != 0 || input.geometry == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet geometry column");
    require_bytes(input.name, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, true, "GeoParquet geometry name");
    require_bytes(input.covering_name, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, false,
                  "GeoParquet covering name");
    require_bytes(input.crs, std::uint64_t{1} << 24, false, "GeoParquet crs");
    GeometryColumn column;
    column.name = view_of(input.name);
    column.covering = view_of(input.covering_name);
    column.crs = trimmed(view_of(input.crs));
    column.omit_crs = (input.flags & CUGEO_GEOMETRY_CUDF_GEOPARQUET_COLUMN_OMIT_CRS) != 0;
    if (column.omit_crs && !column.crs.empty())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet crs given with the omit flag");
    if (!column.crs.empty() &&
        !((column.crs == "null" || column.crs.front() == '{') && valid_json(column.crs)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet crs must be a JSON object or null");
    column.geometry = static_cast<cugeo_geometry_cuda_geometry*>(input.geometry);
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto const status = cugeo_geometry_cuda_geometry_get_info(spatial, column.geometry, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
      throw StatusError(map_spatial_status(status),
                        spatial_diagnostic_message(diagnostic, "GeoParquet geometry info"));
    if (c == 0) rows = info.rows;
    else if (info.rows != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "GeoParquet geometry row counts differ");
    result.push_back(std::move(column));
  }
  return result;
}

// A uniquely named output file created exclusively (never through a symlink)
// in the target directory. Removed unless published.
class TemporaryFile final {
 public:
  explicit TemporaryFile(std::filesystem::path const& target) {
    static std::atomic<std::uint64_t> counter{};
    auto const directory = target.parent_path().empty() ? std::filesystem::path{"."}
                                                        : target.parent_path();
    std::random_device random;
    for (int attempt = 0; attempt < 16; ++attempt) {
      char suffix[96];
      std::snprintf(suffix, sizeof(suffix), ".cugeo_geometry_cudf-%llu-%zx-%llu-%08x.tmp",
                    static_cast<unsigned long long>(current_process_id()),
                    std::hash<std::thread::id>{}(std::this_thread::get_id()),
                    static_cast<unsigned long long>(counter.fetch_add(1)),
                    static_cast<unsigned>(random()));
      auto candidate = directory / ("." + target.filename().string() + suffix);
      fd_ = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
      if (fd_ >= 0) {
        path_ = std::move(candidate);
        return;
      }
      if (errno != EEXIST) break;
    }
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet temporary output file");
  }
  TemporaryFile(TemporaryFile const&) = delete;
  TemporaryFile& operator=(TemporaryFile const&) = delete;
  ~TemporaryFile() {
    if (fd_ >= 0) ::close(fd_);
    if (!published_) ::unlink(path_.c_str());
  }
  [[nodiscard]] int fd() const noexcept { return fd_; }
  [[nodiscard]] std::filesystem::path const& path() const noexcept { return path_; }

  // fsync, close, then publish at target: replacing it, or failing without
  // touching an existing target.
  void publish(std::filesystem::path const& target, bool replace) {
    if (::fsync(fd_) != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output fsync");
    auto const fd = std::exchange(fd_, -1);
    if (::close(fd) != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output close");
    if (replace) {
      if (::rename(path_.c_str(), target.c_str()) != 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output rename");
    } else if (::renameat2(AT_FDCWD, path_.c_str(), AT_FDCWD, target.c_str(),
                           RENAME_NOREPLACE) != 0) {
      if (errno == EEXIST) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output path exists");
      if (errno != EINVAL && errno != ENOSYS && errno != ENOTSUP)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output rename");
      // No RENAME_NOREPLACE on this filesystem: link fails on an existing
      // target, then the temporary name is dropped.
      if (::link(path_.c_str(), target.c_str()) != 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, errno == EEXIST ? "GeoParquet output path exists"
                                                          : "GeoParquet output link");
      published_ = true;
      ::unlink(path_.c_str());
    }
    published_ = true;
    // Make the new directory entry durable.
    auto const directory = target.parent_path().empty() ? std::filesystem::path{"."}
                                                        : target.parent_path();
    auto const handle = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (handle >= 0) {
      (void)::fsync(handle);
      ::close(handle);
    }
  }

 private:
  std::filesystem::path path_;
  int fd_{-1};
  bool published_{};
};

// libcudf sink over the temporary file's descriptor.
class FileSink final : public ::cudf::io::data_sink {
 public:
  explicit FileSink(int fd) : fd_(fd) {}
  void host_write(void const* data, std::size_t size) override {
    auto const* bytes = static_cast<char const*>(data);
    while (size != 0) {
      auto const written = ::write(fd_, bytes, size);
      if (written < 0) {
        if (errno == EINTR) continue;
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output write");
      }
      bytes += written;
      size -= static_cast<std::size_t>(written);
      bytes_ += static_cast<std::size_t>(written);
    }
  }
  void flush() override {}
  std::size_t bytes_written() override { return bytes_; }

 private:
  int fd_;
  std::size_t bytes_{};
};

// Owns the chunked writer. A successful write closes it explicitly; on any
// failure the destructor closes it inside a catch-all, so a footer write
// against a failed stream or sink can never throw from a destructor. The
// temporary output is removed afterwards regardless.
struct WriterGuard final {
  std::unique_ptr<::cudf::io::chunked_parquet_writer> writer;
  ~WriterGuard() {
    if (!writer) return;
    try {
      writer->close();
    } catch (...) {
    }
    writer.reset();  // already closed: the destructor writes nothing
  }
};

void write_geoparquet(cugeo_geometry_cudf_context* context, NativeContextState& native,
                      cugeo_geometry_cudf_geoparquet_write_desc const& descriptor,
                      cugeo_geometry_cudf_geoparquet_write_info& info) {
  require_header(descriptor, "GeoParquet write descriptor ABI");
  if ((descriptor.flags &
       ~std::uint32_t(CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE | CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_ALL_ATTRIBUTES)) !=
          0 ||
      descriptor.reserved0 != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet write flags");
  require_bytes(descriptor.path, std::uint64_t{1} << 16, true, "GeoParquet path");
  std::filesystem::path const path{std::string(view_of(descriptor.path))};
  auto* spatial = native.spatial_context();
  std::uint64_t rows{};
  auto geometries = geometry_columns(descriptor, spatial, rows);
  auto attributes = attribute_columns(context, descriptor);
  for (auto const& attribute : attributes) {
    if (static_cast<std::uint64_t>(attribute.view.size()) != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "GeoParquet attribute and geometry row counts");
  }
  // libcudf writes one UTC adjustment for every timestamp column; preserve
  // the attributes' common declaration and refuse a mix it cannot express.
  bool utc_timestamps = true;
  {
    bool adjusted{}, unadjusted{};
    for (auto const& attribute : attributes) {
      adjusted |= attribute.timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE;
      unadjusted |= attribute.timestamp_adjusted_to_utc == CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
    }
    if (adjusted && unadjusted)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "GeoParquet attributes mix UTC-adjusted and local timestamps");
    utc_timestamps = !unadjusted;
  }
  {
    std::set<std::string> names;
    auto unique = [&](std::string const& name) {
      if (!names.insert(name).second)
        throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "GeoParquet output column names");
    };
    for (auto const& attribute : attributes) unique(attribute.name);
    for (auto const& geometry : geometries) {
      unique(geometry.name);
      if (!geometry.covering.empty()) unique(geometry.covering);
    }
  }
  std::uint64_t const chunk_rows = std::min<std::uint64_t>(
      descriptor.chunk_rows == 0 ? kDefaultChunkRows : descriptor.chunk_rows,
      static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) - 1);
  std::uint64_t const chunk_bytes = descriptor.chunk_bytes == 0
                                        ? kMaximumChunkBytes
                                        : std::min(descriptor.chunk_bytes, kMaximumChunkBytes);
  bool const replace = (descriptor.flags & CUGEO_GEOMETRY_CUDF_GEOPARQUET_WRITE_REPLACE) != 0;
  {
    // Early refusal only; publication is the authoritative no-replace check.
    std::error_code error;
    auto const exists = std::filesystem::exists(std::filesystem::symlink_status(path, error));
    if (error && error != std::errc::no_such_file_or_directory)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output path");
    if (exists && !replace) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoParquet output path exists");
  }

  auto scope = native.primary_scope();
  // Pre-pass: global bounds and geometry types for the footer.
  for (auto& geometry : geometries) {
    cugeo::geometry::cudf_interop::geometry_export bbox;
    for (std::uint64_t first = 0; first < rows; first += chunk_rows) {
      run_geometry_export(bbox, spatial, geometry.geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX, 0, first,
                          std::min(chunk_rows, rows - first), {});
      auto const& part = bbox.info();
      geometry.type_mask |= part.type_mask;
      geometry.bounds[0] = std::min(geometry.bounds[0], part.bounds[0]);
      geometry.bounds[1] = std::min(geometry.bounds[1], part.bounds[1]);
      geometry.bounds[2] = std::max(geometry.bounds[2], part.bounds[2]);
      geometry.bounds[3] = std::max(geometry.bounds[3], part.bounds[3]);
      bbox.reset();
    }
  }
  // GeoParquet 1.1 geometry_types allow only an optional " Z" suffix.
  constexpr std::uint32_t kMeasuredTypes = 0x0cccccccu; // XYM and XYZM bits
  for (auto const& geometry : geometries) {
    if ((geometry.type_mask & kMeasuredTypes) != 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "GeoParquet 1.1 cannot declare M or ZM geometries (column " +
                            geometry.name + ")");
  }
  auto const geo = geo_metadata(geometries, descriptor.primary_column);

  TemporaryFile temporary{path};
  FileSink sink{temporary.fd()};
  auto const stream =
      ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
  WriterGuard guard;
  auto& writer = guard.writer;
  std::uint64_t first = 0;
  std::uint64_t chunks = 0;
  std::uint64_t wkb_bytes = 0;
  do {
    auto count = std::min(chunk_rows, rows - first);
    std::vector<std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export>> exports;
    // Encode every geometry column over the range, halving it until each
    // column's WKB payload fits the chunk byte bound.
    for (;;) {
      exports.clear();
      bool fits = true;
      for (auto const& geometry : geometries) {
        auto wkb = std::make_unique<cugeo::geometry::cudf_interop::geometry_export>();
        run_geometry_export(*wkb, spatial, geometry.geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, first,
                            count, {});
        if (wkb->info().payload_bytes > chunk_bytes) {
          fits = false;
          break;
        }
        exports.push_back(std::move(wkb));
        if (!geometry.covering.empty()) {
          auto bbox = std::make_unique<cugeo::geometry::cudf_interop::geometry_export>();
          run_geometry_export(*bbox, spatial, geometry.geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BBOX, 0,
                              first, count, {});
          exports.push_back(std::move(bbox));
        }
      }
      if (fits) break;
      if (count <= 1)
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                          "GeoParquet row WKB exceeds the chunk byte bound");
      count = (count + 1) / 2;
    }
    std::vector<::cudf::column_view> columns;
    auto const begin = static_cast<::cudf::size_type>(first);
    auto const end = static_cast<::cudf::size_type>(first + count);
    for (auto const& attribute : attributes)
      columns.push_back(::cudf::slice(attribute.view, {begin, end}).front());
    std::size_t next = 0;
    for (auto const& geometry : geometries) {
      columns.push_back(cugeo::geometry::cudf_interop::export_wkb_view(exports[next++]->array(),
                                                                ::cudf::type_id::INT64));
      if (!geometry.covering.empty()) columns.push_back(cugeo::geometry::cudf_interop::export_bbox_view(exports[next++]->array()));
    }
    ::cudf::table_view const table{columns};
    if (!writer) {
      ::cudf::io::table_input_metadata metadata{table};
      std::size_t index = 0;
      for (auto const& attribute : attributes) {
        auto& column = metadata.column_metadata[index++];
        column.set_name(attribute.name).set_nullability(attribute.nullable);
        if (attribute.binary) column.set_output_as_binary(true);
      }
      for (auto const& geometry : geometries) {
        metadata.column_metadata[index++]
            .set_name(geometry.name)
            .set_nullability(true)
            .set_output_as_binary(true);
        if (!geometry.covering.empty()) {
          auto& bbox = metadata.column_metadata[index++].set_name(geometry.covering)
                           .set_nullability(true);
          static char const* const leaves[4] = {"xmin", "ymin", "xmax", "ymax"};
          for (int k = 0; k < 4; ++k) bbox.child(k).set_name(leaves[k]).set_nullability(true);
        }
      }
      auto options =
          ::cudf::io::chunked_parquet_writer_options::builder(
              ::cudf::io::sink_info{&sink})
              .metadata(std::move(metadata))
              .key_value_metadata({{{"geo", geo}}})
              .stats_level(::cudf::io::statistics_freq::STATISTICS_ROWGROUP)
              .utc_timestamps(utc_timestamps)
              .row_group_size_rows(static_cast<::cudf::size_type>(chunk_rows))
              .build();
      writer = std::make_unique<::cudf::io::chunked_parquet_writer>(options, stream);
    }
    writer->write(table);
    // The export buffers are released below; the writer must be done with them.
    require_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(native.execution_stream())),
                 "GeoParquet write stream");
    next = 0;
    for (auto const& geometry : geometries) {
      wkb_bytes += exports[next++]->info().payload_bytes;
      if (!geometry.covering.empty()) ++next;
    }
    first += count;
    ++chunks;
  } while (first < rows);
  writer->close();
  writer.reset();
  temporary.publish(path, replace);
  scope.finish();
  info.rows = rows;
  info.chunks = chunks;
  info.wkb_bytes = wkb_bytes;
}

}

cugeo_geometry_cudf_status runtime_geoparquet_write(cugeo_geometry_cudf_context* context,
                                      cugeo_geometry_cudf_geoparquet_write_desc const* descriptor,
                                      cugeo_geometry_cudf_geoparquet_write_info* info,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || descriptor == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoParquet write");
    if (info != nullptr) {
      require_output_header(*info, "GeoParquet write info ABI");
      clear_payload_preserve_header(info);
    }
    if (context->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "GeoParquet write process");
    context->retain();
    struct Release final {
      cugeo_geometry_cudf_context* value;
      ~Release() { value->release(); }
    } release{context};
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "GeoParquet write context");
    auto result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geoparquet_write_info);
    write_geoparquet(context, *native, *descriptor, result);
    if (info != nullptr) {
      info->rows = result.rows;
      info->chunks = result.chunks;
      info->wkb_bytes = result.wkb_bytes;
    }
  });
}

cugeo_geometry_cudf_status runtime_table_scan_wkb_dimensions(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
                                               std::uint32_t* dimension_mask,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (table == nullptr || dimension_mask == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "WKB dimension scan");
    *dimension_mask = 0;
    if (table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "WKB dimension scan process");
    auto const* state = static_cast<NativeTableState const*>(table->native_state());
    auto* context = table->context();
    auto* native = context != nullptr
                       ? static_cast<NativeContextState*>(context->native_state())
                       : nullptr;
    if (state == nullptr || native == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "WKB dimension scan table state");
    auto const& fields = state->fields();
    if (ordinal >= fields.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "WKB dimension scan column ordinal");
    auto const& field = fields[ordinal];
    if (field.storage_released)
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "table column storage was released");
    if (field.decoded)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "a decoded GeoArrow column is read through cugeo_geometry_cudf_table_select_source_columns");
    auto scope = native->primary_scope();
    *dimension_mask =
        scan_wkb_dimensions(field.view, reinterpret_cast<cudaStream_t>(native->execution_stream()),
                            native->input_resource());
    scope.finish();
  });
}

}
