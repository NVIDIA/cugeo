// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "shapefile_source.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "dbf_columns.hpp"
#include "dbf_format.hpp"
#include "decode_rejections.hpp"
#include "identity.hpp"
#include "file_staging.hpp"
#include "kvikio_setup.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "pinned_staging_router.hpp"
#include "process_identity.hpp"
#include "runtime_bridge.hpp"
#include "sha256.hpp"
#include "source_metadata.hpp"
#include "spatial_status.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Identity and version of an open component: device, inode, size and
// modification time (ns).
struct ShapefileFileStamp final {
  std::uint64_t device{};
  std::uint64_t inode{};
  std::uint64_t size{};
  std::int64_t modified_seconds{};
  std::int64_t modified_nanoseconds{};
  bool operator==(ShapefileFileStamp const&) const = default;
};

// A component kept open for the source's lifetime: every read goes through
// `source`, which reads the inode `descriptor` holds (checked at open).
struct ShapefileHeldFile final {
  std::string path;
  int descriptor{-1};
  ShapefileFileStamp stamp;
  std::unique_ptr<::cudf::io::datasource> source;
  ShapefileHeldFile() = default;
  ShapefileHeldFile(ShapefileHeldFile const&) = delete;
  ShapefileHeldFile& operator=(ShapefileHeldFile const&) = delete;
  ~ShapefileHeldFile() {
    if (descriptor >= 0) ::close(descriptor);
  }
};

struct ShapefileOpened final {
  ShapefileHeldFile shp;
  ShapefileHeldFile dbf_file;
  std::string shx_path;
  std::string cpg_text;
  dbf::ShapeHeader shape;
  dbf::Header dbf;
  std::uint32_t codepage{};
  std::vector<std::uint8_t> shx;
  std::uint64_t chunk_bytes{};
  bool host_staging{};
  // DBF fields in file order, then the geometry column.
  std::vector<SourceColumnMetadata> columns;
};

}

using cugeo::geometry::cudf::detail::ShapefileOpened;
using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::StatusError;

cugeo_geometry_cudf_shapefile_source::cugeo_geometry_cudf_shapefile_source(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    std::shared_ptr<ShapefileOpened> opened)
    : RefCounted(resource), context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      opened_(std::move(opened)) {
  if (resource == nullptr || context_ == nullptr || opened_ == nullptr ||
      context_->creator_pid() != creator_pid_)
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Shapefile source context");
  context_->retain();
}

void cugeo_geometry_cudf_shapefile_source::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint64_t kDefaultChunkBytes = kFileStagingChunkBytes;
constexpr std::uint64_t kMaximumChunkBytes = std::uint64_t{1} << 30;
constexpr std::uint64_t kMaximumCpgBytes = 4096;
constexpr std::string_view kGeometryName = "geometry";

bool process_usable(cugeo_geometry_cudf_context const* context) noexcept {
  return context != nullptr && context->creator_pid() == current_process_id();
}

ShapefileFileStamp stamp_of(struct stat const& value) {
  ShapefileFileStamp stamp;
  stamp.device = static_cast<std::uint64_t>(value.st_dev);
  stamp.inode = static_cast<std::uint64_t>(value.st_ino);
  stamp.size = static_cast<std::uint64_t>(value.st_size);
  stamp.modified_seconds = static_cast<std::int64_t>(value.st_mtim.tv_sec);
  stamp.modified_nanoseconds = static_cast<std::int64_t>(value.st_mtim.tv_nsec);
  return stamp;
}

// Fails unless the held component still has its open-time stamp. Called
// after every staging, once the file reads have completed.
void require_unchanged(ShapefileHeldFile const& file) {
  struct stat value{};
  if (::fstat(file.descriptor, &value) != 0 || !(stamp_of(value) == file.stamp))
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      "Shapefile component " + file.path + " changed after source open");
}

std::optional<std::string> find_sibling(std::string_view shp,
                                        std::string_view extension) {
  for (auto const& candidate : dbf::sibling_paths(shp, extension)) {
    std::error_code error;
    if (std::filesystem::is_regular_file(candidate, error)) return candidate;
  }
  return std::nullopt;
}

std::unique_ptr<::cudf::io::datasource> open_datasource(std::string const& path) {
  try {
    return ::cudf::io::datasource::create(path);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (...) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "open Shapefile component " + path);
  }
}

void hold(ShapefileHeldFile& file, std::string const& path) {
  file.path = path;
  file.descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  struct stat value{};
  if (file.descriptor < 0 || ::fstat(file.descriptor, &value) != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "open Shapefile component " + path);
  if (!S_ISREG(value.st_mode))
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Shapefile component " + path + " is not a regular file");
  file.stamp = stamp_of(value);
  file.source = open_datasource(path);
  // The datasource opened the path separately: it must reach the same inode.
  struct stat named{};
  if (::stat(path.c_str(), &named) != 0 || !(stamp_of(named) == file.stamp) ||
      file.source->size() != file.stamp.size)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      "Shapefile component " + path + " changed while opening");
}

void host_read(::cudf::io::datasource& source, std::uint64_t offset,
               std::uint64_t size, std::uint8_t* destination) {
  if (size == 0) return;
  std::size_t read = 0;
  try {
    read = source.host_read(offset, size, destination);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (...) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "read Shapefile component");
  }
  if (read != size)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "short read of a Shapefile component");
}

std::vector<std::uint8_t> read_all(::cudf::io::datasource& source,
                                   std::uint64_t offset, std::uint64_t size) {
  std::vector<std::uint8_t> bytes(size);
  host_read(source, offset, size, bytes.data());
  return bytes;
}

// [offset, offset + size) of a held component, staged to a new device buffer
// in chunk_bytes pieces, then the component's stamp re-checked.
rmm::device_buffer stage_to_device(ShapefileHeldFile const& file,
                                   std::uint64_t offset, std::uint64_t size,
                                   std::uint64_t chunk_bytes, bool host_staging,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref resource) {
  rmm::device_buffer device{size, stream, resource};
  if (size != 0) {
    if (file.source->size() < offset + size)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Shapefile component is truncated");
    auto* destination = static_cast<std::uint8_t*>(device.data());
    FileStager stager{*file.source, std::min(size, chunk_bytes), host_staging, stream, "Shapefile staging", FileStager::Destination::reused};
    for (std::uint64_t done = 0; done < size;) {
      auto const count = std::min(chunk_bytes, size - done);
      stager.copy(offset + done, count, destination + done);
      done += count;
    }
    stager.finish();
  }
  require_unchanged(file);
  return device;
}

// The live-row map of the .dbf, from its deletion flags staged chunk by chunk
// through one reused device chunk (the record area is never whole on the
// device), then the .dbf stamp re-checked.
dbf::LiveRows stage_live_rows(ShapefileOpened const& opened,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource) {
  auto const records = opened.dbf.records;
  auto const area = records * opened.dbf.record_bytes;
  if (area == 0) {
    require_unchanged(opened.dbf_file);
    return {};
  }
  if (opened.dbf_file.source->size() < opened.dbf.header_bytes + area)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Shapefile component is truncated");
  auto const chunk = std::min(area, opened.chunk_bytes);
  rmm::device_buffer staged{chunk, stream, resource};
  rmm::device_buffer flags{records, stream, resource};
  {
    FileStager stager{*opened.dbf_file.source, chunk, opened.host_staging, stream, "Shapefile staging", FileStager::Destination::reused};
    for (std::uint64_t done = 0; done < area;) {
      auto const count = std::min(chunk, area - done);
      stager.copy(opened.dbf.header_bytes + done, count,
                  static_cast<std::uint8_t*>(staged.data()));
      dbf::extract_flags(static_cast<std::uint8_t const*>(staged.data()), done,
                         count, opened.dbf.record_bytes, records,
                         static_cast<std::uint8_t*>(flags.data()), stream);
      done += count;
    }
    stager.finish();
  }
  require_unchanged(opened.dbf_file);
  return dbf::select_live(static_cast<std::uint8_t const*>(flags.data()), records,
                          stream, resource);
}

cugeo_geometry_cudf_digest256 type_digest(SourceColumnMetadata const& value) {
  if (auto const digest = canonical_value_type_digest(
          value.logical_type, value.decimal_precision, value.decimal_scale,
          value.time_unit, value.timestamp_adjusted_to_utc,
          value.nullable ? 1u : 0u))
    return *digest;
  // The same opaque identity Parquet sources publish for a source type.
  auto const preimage =
      std::string{R"({"domain":"spatial-execution/value-type","value":{"data":)"} +
      R"({"kind":"Opaque","detail":{"namespace":"parquet","name":"source-type-)" +
      std::to_string(value.source_type) + R"(","version":1}})" +
      R"(,"nullable":)" + (value.nullable ? "true" : "false") + "}}";
  auto const digest = Sha256::hash(preimage);
  cugeo_geometry_cudf_digest256 result{};
  std::memcpy(result.bytes, digest.data(), digest.size());
  return result;
}

SourceColumnMetadata field_metadata(dbf::Field const& field) {
  SourceColumnMetadata value;
  value.name = field.name;
  value.nullable = true;
  switch (field.kind) {
    case dbf::FieldKind::Int32:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT32;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
      break;
    case dbf::FieldKind::Int64:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
      break;
    case dbf::FieldKind::Decimal64:
    case dbf::FieldKind::Decimal128:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
      value.decimal_precision = field.precision;
      value.decimal_scale = field.scale;
      break;
    case dbf::FieldKind::Float64:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
      break;
    case dbf::FieldKind::Date:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_DATE32;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DATE;
      break;
    case dbf::FieldKind::Logical:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
      break;
    case dbf::FieldKind::Text:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
      break;
    case dbf::FieldKind::Opaque:
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_OTHER;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
      break;
  }
  value.type_digest = type_digest(value);
  return value;
}

SourceColumnMetadata geometry_metadata(std::uint32_t shape_type) {
  SourceColumnMetadata value;
  value.name = std::string{kGeometryName};
  value.nullable = true;
  value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
  value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  value.geometry = true;
  value.geometry_family_mask = dbf::shape_family_mask(shape_type);
  value.geometry_axes = dbf::shape_axes(shape_type);
  value.geometry_srid = 0;
  value.geometry_encoding = "Shapefile";
  value.type_digest = type_digest(value);
  return value;
}

std::shared_ptr<ShapefileOpened> inspect(std::string const& shp_path,
                                         std::uint64_t chunk_bytes,
                                         bool host_staging) {
  auto opened = std::make_shared<ShapefileOpened>();
  opened->chunk_bytes = chunk_bytes;
  opened->host_staging = host_staging;
  auto shx = find_sibling(shp_path, ".shx");
  auto dbf_path = find_sibling(shp_path, ".dbf");
  if (!shx) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Shapefile .shx sibling is missing");
  if (!dbf_path) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Shapefile .dbf sibling is missing");
  opened->shx_path = *shx;
  hold(opened->shp, shp_path);
  hold(opened->dbf_file, *dbf_path);

  auto& shp_source = *opened->shp.source;
  if (shp_source.size() < 100)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".shp is shorter than its 100-byte header");
  auto const shp_header = read_all(shp_source, 0, 100);
  opened->shape = dbf::parse_shape_header(shp_header);

  // The .shx and .cpg are read completely here and never again.
  auto shx_source = open_datasource(opened->shx_path);
  auto const shx_bytes = shx_source->size();
  if (shx_bytes < 100 || (shx_bytes - 100) % 8 != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".shx is not a 100-byte header plus 8-byte entries");
  opened->shx = read_all(*shx_source, 0, shx_bytes);
  auto const shx_records = (shx_bytes - 100) / 8;

  auto const cpg = find_sibling(shp_path, ".cpg");
  if (cpg) {
    auto cpg_source = open_datasource(*cpg);
    auto const size = cpg_source->size();
    if (size > kMaximumCpgBytes)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".cpg is implausibly large");
    auto const bytes = read_all(*cpg_source, 0, size);
    opened->cpg_text = dbf::trim_cpg(
        std::string_view{reinterpret_cast<char const*>(bytes.data()), bytes.size()});
    if (!valid_utf8(reinterpret_cast<std::uint8_t const*>(opened->cpg_text.data()),
                    opened->cpg_text.size()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".cpg is not text");
  }

  // The .dbf header only; records are staged by reads and decodes.
  auto& dbf_source = *opened->dbf_file.source;
  auto const dbf_bytes = dbf_source.size();
  auto const prefix_bytes = read_all(
      dbf_source, 0, std::min<std::uint64_t>(dbf_bytes, dbf::kHeaderPrefixBytes));
  auto const prefix = dbf::parse_prefix(prefix_bytes);
  opened->codepage = dbf::resolve_codepage(
      cpg ? std::optional<std::string_view>{opened->cpg_text}
          : std::optional<std::string_view>{},
      prefix.language_driver);
  if (dbf_bytes < prefix.header_bytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, ".dbf header is truncated");
  auto const header_bytes = read_all(dbf_source, 0, prefix.header_bytes);
  opened->dbf = dbf::parse_header(header_bytes, dbf_bytes, opened->codepage);
  if (opened->dbf.records != shx_records)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      ".dbf record count differs from the .shx record count");
  require_unchanged(opened->shp);
  require_unchanged(opened->dbf_file);

  for (auto const& field : opened->dbf.fields)
    opened->columns.push_back(field_metadata(field));
  opened->columns.push_back(geometry_metadata(opened->shape.shape_type));
  return opened;
}

std::string copy_text(cugeo_geometry_cudf_bytes value, char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, true, subject);
  return {reinterpret_cast<char const*>(value.data),
          static_cast<std::size_t>(value.size)};
}

TableTextIndex append_text(TablePreflight& result, std::string_view value) {
  auto const offset = result.text.size();
  result.text.insert(result.text.end(), value.begin(), value.end());
  return {offset, value.size()};
}

NativeDeviceAllocationEvidence evidence(void const* pointer,
                                        std::uint64_t bytes) noexcept {
  if (pointer == nullptr || bytes == 0) return {};
  auto const base = reinterpret_cast<std::uintptr_t>(pointer);
  return {base, bytes, base};
}

struct Projection final {
  std::string input_id;
  std::string row_domain_name;
  std::vector<std::size_t> fields;  // DBF field ordinals, projection order
};

Projection validate_projection(ShapefileOpened const& opened,
                               cugeo_geometry_cudf_parquet_projection const& descriptor) {
  require_header(descriptor, "Shapefile projection");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Shapefile projection");
  if ((descriptor.column_count == 0) != (descriptor.columns == nullptr))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile projected columns");
  if (descriptor.column_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Shapefile projected columns");
  Projection result;
  result.input_id = descriptor.input_id.size == 0
                        ? opened.shp.path
                        : copy_text(descriptor.input_id, "Shapefile input id");
  result.row_domain_name =
      descriptor.row_domain_name.size == 0
          ? result.input_id
          : copy_text(descriptor.row_domain_name, "Shapefile row domain");
  std::unordered_map<std::string_view, std::size_t> by_name;
  for (std::size_t index = 0; index < opened.dbf.fields.size(); ++index)
    by_name.emplace(opened.dbf.fields[index].name, index);
  std::vector<bool> seen(opened.dbf.fields.size());
  for (std::uint64_t index = 0; index < descriptor.column_count; ++index) {
    auto const name = copy_text(descriptor.columns[index], "Shapefile column name");
    if (name == kGeometryName)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "the Shapefile geometry column has no byte "
                        "representation; decode it with "
                        "cugeo_geometry_cudf_shapefile_source_decode_geometry");
    auto const found = by_name.find(name);
    if (found == by_name.end())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing Shapefile projected column");
    if (seen[found->second])
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate Shapefile projected column");
    seen[found->second] = true;
    auto const& field = opened.dbf.fields[found->second];
    if (field.kind == dbf::FieldKind::Opaque)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "unsupported .dbf field type in projection");
    if (field.kind == dbf::FieldKind::Text &&
        opened.codepage == CUGEO_GEOMETRY_CUDF_DBF_CODEPAGE_UNSUPPORTED)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "unsupported .dbf codepage '" +
                            (opened.cpg_text.empty()
                                 ? "LDID " + std::to_string(opened.dbf.language_driver)
                                 : opened.cpg_text) +
                            "' for a projected character field");
    result.fields.push_back(found->second);
  }
  return result;
}

Unpublished<cugeo_geometry_cudf_table> projected_table(cugeo_geometry_cudf_context* context, NativeContextState& native,
                                         ShapefileOpened const& opened,
                                         Projection const& projection,
                                         std::vector<std::unique_ptr<::cudf::column>> columns,
                                         std::uint64_t rows, ::cuda::stream_ref stream) {
  auto table = std::make_unique<::cudf::table>(std::move(columns));
  if (rows == 0 && table->num_columns() != 0)
    table = attach_empty_text_offsets(std::move(table), stream,
                                      native.input_resource());
  SourceTableMetadata selected;
  selected.path = opened.shp.path;
  selected.paths = {opened.shp.path};
  selected.source_row_count = rows;
  TablePreflight preflight{std::pmr::get_default_resource()};
  preflight.row_count = rows;
  preflight.input_id = append_text(preflight, projection.input_id);
  preflight.row_domain_name = append_text(preflight, projection.row_domain_name);
  preflight.table_version = next_identity();
  preflight.table_owner = next_identity();
  preflight.row_domain_version = next_identity();
  preflight.row_domain_owner = next_identity();
  std::vector<NativeOrdinaryField> fields;
  for (std::size_t index = 0; index < projection.fields.size(); ++index) {
    auto const& meta = opened.columns[projection.fields[index]];
    auto const view = table->view().column(static_cast<::cudf::size_type>(index));
    if (static_cast<std::uint64_t>(view.size()) != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "DBF column row count");
    selected.columns.push_back(meta);
    auto const field_id = static_cast<std::uint32_t>(index + 1);
    auto const mask_bytes =
        view.nullable() ? static_cast<std::uint64_t>(
                              ::cudf::bitmask_allocation_size_bytes(
                                  view.offset() + view.size()))
                        : 0;
    NativeOrdinaryField field{field_id, meta.logical_type, meta.nullable,
                              static_cast<std::uint64_t>(view.null_count()), view};
    auto const bytes = parquet_byte_span(view, false, stream);
    if (bytes.offsets != nullptr) {
      field.text_offsets_allocation = evidence(bytes.offsets, bytes.offsets_bytes);
      field.text_chars_allocation = evidence(bytes.chars, bytes.chars_bytes);
    } else if (::cudf::is_fixed_width(view.type())) {
      field.values_allocation = evidence(
          view.head(), static_cast<std::uint64_t>(view.size()) *
                           ::cudf::size_of(view.type()));
    }
    field.validity_allocation = evidence(view.null_mask(), mask_bytes);
    fields.push_back(field);

    ColumnPreflight record{};
    record.field_id = field_id;
    record.logical_type = meta.logical_type;
    record.decimal_precision = meta.decimal_precision;
    record.decimal_scale = meta.decimal_scale;
    record.time_unit = meta.time_unit;
    record.timestamp_adjusted_to_utc = meta.timestamp_adjusted_to_utc;
    record.type_digest = meta.type_digest;
    record.nullable = meta.nullable;
    record.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.layout = bytes.offsets != nullptr ? CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT
                                             : CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    record.field_name = append_text(preflight, meta.name);
    record.row_count = rows;
    record.column_version = next_identity();
    record.column_owner = preflight.table_owner;
    preflight.field_index.emplace(field_id, TableFieldIndexEntry{false, index});
    preflight.columns.push_back(record);
  }
  auto native_table = adopt_parquet_table(native, std::move(table),
                                          std::move(selected), std::move(fields));
  return Unpublished<cugeo_geometry_cudf_table>{
      copy_native_table(context, preflight, std::move(native_table))};
}

}

cugeo_geometry_cudf_status runtime_shapefile_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_shapefile_source_desc const* descriptor,
    cugeo_geometry_cudf_shapefile_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || output == nullptr || !process_usable(context))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile source open");
    if (descriptor == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Shapefile source descriptor");
    require_header(*descriptor, "Shapefile source descriptor");
    if (descriptor->reserved0 != 0 ||
        !reserved_zero(descriptor->reserved, std::size(descriptor->reserved)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Shapefile source descriptor");
    if (descriptor->staging != CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_AUTO &&
        descriptor->staging != CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_HOST)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile staging mode");
    if (descriptor->read_chunk_bytes > kMaximumChunkBytes)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Shapefile read chunk bytes");
    auto const path = copy_text(descriptor->path, "Shapefile path");
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Shapefile context");
    configure_kvikio_once(*native);
    auto opened = inspect(path,
                          descriptor->read_chunk_bytes == 0
                              ? kDefaultChunkBytes
                              : descriptor->read_chunk_bytes,
                          descriptor->staging == CUGEO_GEOMETRY_CUDF_SHAPEFILE_STAGING_HOST);
    *output = allocate_object<cugeo_geometry_cudf_shapefile_source>(
        context->memory_resource(), context, std::move(opened));
  });
}

void runtime_shapefile_source_retain(cugeo_geometry_cudf_shapefile_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->retain();
}
void runtime_shapefile_source_release(cugeo_geometry_cudf_shapefile_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->release();
}

cugeo_geometry_cudf_status runtime_shapefile_source_get_info(
    cugeo_geometry_cudf_shapefile_source* source, cugeo_geometry_cudf_shapefile_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile source info");
    auto const& opened = source->opened();
    output->record_count = opened.dbf.records;
    output->column_count = opened.columns.size();
    output->shape_type = opened.shape.shape_type;
    output->codepage = opened.codepage;
    output->dbf_version = opened.dbf.version;
    output->dbf_language_driver = opened.dbf.language_driver;
    output->path = borrowed_bytes(opened.shp.path);
    output->codepage_name = borrowed_bytes(opened.cpg_text);
  });
}

cugeo_geometry_cudf_status runtime_shapefile_source_get_column_info(
    cugeo_geometry_cudf_shapefile_source* source, std::uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        ordinal >= source->opened().columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile source column");
    auto const& column = source->opened().columns[ordinal];
    output->ordinal = ordinal;
    output->source_type = column.source_type;
    output->logical_type = column.logical_type;
    output->nullable = static_cast<std::uint32_t>(column.nullable);
    output->is_geometry = static_cast<std::uint32_t>(column.geometry);
    output->geometry_family_mask = column.geometry_family_mask;
    output->geometry_axes = column.geometry_axes;
    output->geometry_srid = column.geometry_srid;
    output->decimal_precision = column.decimal_precision;
    output->decimal_scale = column.decimal_scale;
    output->time_unit = column.time_unit;
    output->timestamp_adjusted_to_utc = column.timestamp_adjusted_to_utc;
    output->type_digest = column.type_digest;
    output->name = borrowed_bytes(column.name);
    output->geometry_encoding = borrowed_bytes(column.geometry_encoding);
    output->geometry_crs = borrowed_bytes(column.geometry_crs);
    output->geometry_crs_format = column.geometry_crs_format;
    output->primary_geometry = column.primary_geometry ? 1u : 0u;
    output->geometry_record_labels = 0;
    output->geometry_crs_state = column.geometry_crs_state;
    output->bbox_prunable = 0;
  });
}

cugeo_geometry_cudf_status runtime_shapefile_source_read(
    cugeo_geometry_cudf_shapefile_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !output ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile source read");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_shapefile_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const& opened = source->opened();
    auto const projection = validate_projection(opened, *descriptor);
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Shapefile context");
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{
        reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto const resource = native->input_resource();
    // The whole record area: the projected fields need every live record.
    auto const area = opened.dbf.records * opened.dbf.record_bytes;
    auto records = stage_to_device(opened.dbf_file, opened.dbf.header_bytes, area,
                                   opened.chunk_bytes, opened.host_staging, stream,
                                   resource);
    dbf::LiveRows live;
    if (opened.dbf.records != 0) {
      rmm::device_buffer flags{opened.dbf.records, stream, resource};
      dbf::extract_flags(static_cast<std::uint8_t const*>(records.data()), 0, area,
                         opened.dbf.record_bytes, opened.dbf.records,
                         static_cast<std::uint8_t*>(flags.data()), stream);
      live = dbf::select_live(static_cast<std::uint8_t const*>(flags.data()),
                              opened.dbf.records, stream, resource);
    }
    auto const rows = live.rows;
    if (rows > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) ||
        rows > native->maximum_rows())
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "Shapefile read exceeds the per-table row limit");
    std::vector<std::unique_ptr<::cudf::column>> columns;
    if (!projection.fields.empty()) {
      dbf::DeviceRecords const device_records{
          static_cast<std::uint8_t const*>(records.data()), opened.dbf.record_bytes,
          live.live.is_empty() ? nullptr
                               : static_cast<std::uint64_t const*>(live.live.data()),
          rows};
      std::vector<dbf::Field const*> fields;
      for (auto const ordinal : projection.fields)
        fields.push_back(&opened.dbf.fields[ordinal]);
      columns = dbf::read_columns(device_records, fields, opened.codepage,
                                  stream, resource);
      // The staged record area and live map are released stream-ordered
      // after the text writes that read them.
    }
    auto table = projected_table(context, *native, opened, projection, std::move(columns), rows,
                                 stream);
    scope.finish();
    table.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_shapefile_source_decode_geometry(
    cugeo_geometry_cudf_shapefile_source* source, std::uint32_t kind, void const* identity,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* geometry_info,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !identity || !geometry || !geometry_info ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Shapefile geometry decode");
    auto const admit = admit_rejected(options, rejections, "Shapefile geometry decode");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_shapefile_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const& opened = source->opened();
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "Shapefile geometry context");
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{
        reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto const resource = native->input_resource();
    auto shp = stage_to_device(opened.shp, 0, opened.shp.stamp.size,
                               opened.chunk_bytes, opened.host_staging, stream,
                               resource);
    auto const live = stage_live_rows(opened, stream, resource);
    cugeo_geometry_cuda_cuda_shapefile_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_shapefile_desc);
    desc.kind = kind;
    desc.shp = static_cast<std::uint8_t const*>(shp.data());
    desc.shp_bytes = shp.size();
    desc.shx = opened.shx.data();
    desc.shx_bytes = opened.shx.size();
    // A device-resident selection of the live records (none: all records).
    if (!live.live.is_empty()) {
      desc.records = static_cast<std::uint64_t const*>(live.live.data());
      desc.record_count = live.rows;
    }
    std::memcpy(&desc.identity, identity, sizeof(desc.identity));
    desc.cuda_context = native->cuda_context();
    desc.producer_stream = native->execution_stream();
    desc.device_ordinal = native->device_ordinal();
    // The live rows the decode lays out.
    auto const rows = desc.records != nullptr ? desc.record_count : opened.dbf.records;
    auto* info = static_cast<cugeo_geometry_cuda_geometry_info*>(geometry_info);
    cugeo_geometry_cuda_geometry* decoded{};
    cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    cugeo_geometry_cuda_diagnostic spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto status = cugeo_geometry_cuda_geometry_decode_shapefile_device(
        native->spatial_context(), &desc, &decoded, &stats, &spatial_diagnostic);
    // Under the option a decode a malformed record failed decodes again,
    // returning each such record as a Null record with one status byte per
    // live row; a decode that rejects none runs as without the option.
    std::unique_ptr<rmm::device_buffer> statuses;
    if (admit && rows != 0 && status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) {
      statuses = std::make_unique<rmm::device_buffer>(rows, stream, resource);
      desc.flags |= CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED;
      desc.row_status = static_cast<cugeo_geometry_cuda_shapefile_row_status*>(statuses->data());
      desc.row_status_bytes = rows;
      decoded = nullptr;
      stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
      spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
      status = cugeo_geometry_cuda_geometry_decode_shapefile_device(native->spatial_context(), &desc,
                                                      &decoded, &stats, &spatial_diagnostic);
    }
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded == nullptr) {
      throw StatusError(
          map_geometry_decode_status(status, desc.identity.srid),
          spatial_diagnostic.message[0] == '\0' ? "CugeoGeometryCuda Shapefile decode"
                                                : spatial_diagnostic.message);
    }
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> unpublished{decoded};
    PendingRejections pending;
    if (statuses) {
      // Every status is final; a status other than VALID is a malformed
      // record decoded as a Null record.
      auto const flagged = complete_rejected_rows(enqueue_rejected_rows(*native, *statuses, rows,
                                              CUGEO_GEOMETRY_CUDA_SHAPEFILE_ROW_RECORD_BOUNDS, false, 0, stream).get(), stream);
      if (flagged.rows == 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "Shapefile decode under CUGEO_GEOMETRY_CUDA_SHAPEFILE_ADMIT_REJECTED rejected no row");
      pending.hold(*context, std::move(statuses), rows, flagged,
                   map_geometry_decode_status(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, desc.identity.srid),
                   spatial_diagnostic.message);
    }
    spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    status = cugeo_geometry_cuda_geometry_get_info(native->spatial_context(), decoded, info,
                                     &spatial_diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        spatial_diagnostic.message[0] == '\0'
                            ? "CugeoGeometryCuda Shapefile geometry info"
                            : spatial_diagnostic.message);
    }
    scope.finish();
    if (admit) pending.publish(*rejections);
    unpublished.publish(geometry);
  });
}

}
