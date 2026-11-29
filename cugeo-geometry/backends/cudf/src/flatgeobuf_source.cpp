// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "source_geometry_decode.hpp"
#include "flatgeobuf_source.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "decode_rejections.hpp"
#include "fgb_format.hpp"
#include "fgb_properties.hpp"
#include "identity.hpp"
#include "kvikio_setup.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "process_identity.hpp"
#include "runtime_bridge.hpp"
#include "sha256.hpp"
#include "source_metadata.hpp"
#include "source_columns_table.hpp"
#include "spatial_status.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/column/column.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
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

// Identity and version of the open file: device, inode, size and
// modification time (ns).
struct FlatGeobufFileStamp final {
  std::uint64_t device{};
  std::uint64_t inode{};
  std::uint64_t size{};
  std::int64_t modified_seconds{};
  std::int64_t modified_nanoseconds{};
  bool operator==(FlatGeobufFileStamp const&) const = default;
};

struct FlatGeobufOpened final {
  std::string path;
  int descriptor{-1};
  FlatGeobufFileStamp stamp;
  std::unique_ptr<::cudf::io::datasource> source;
  fgb::Header header;
  // Index (when present) and the features section.
  fgb::FileLayout layout;
  // Header columns, then the geometry column.
  std::vector<SourceColumnMetadata> columns;
  FlatGeobufOpened() = default;
  FlatGeobufOpened(FlatGeobufOpened const&) = delete;
  FlatGeobufOpened& operator=(FlatGeobufOpened const&) = delete;
  ~FlatGeobufOpened() {
    if (descriptor >= 0) ::close(descriptor);
  }
};

}

using cugeo::geometry::cudf::detail::FlatGeobufOpened;
using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::StatusError;

cugeo_geometry_cudf_flatgeobuf_source::cugeo_geometry_cudf_flatgeobuf_source(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    std::shared_ptr<FlatGeobufOpened> opened)
    : RefCounted(resource), context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      opened_(std::move(opened)) {
  if (resource == nullptr || context_ == nullptr || opened_ == nullptr ||
      context_->creator_pid() != creator_pid_)
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "FlatGeobuf source context");
  context_->retain();
}

void cugeo_geometry_cudf_flatgeobuf_source::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::string_view kGeometryName = "geometry";

bool process_usable(cugeo_geometry_cudf_context const* context) noexcept {
  return context != nullptr && context->creator_pid() == current_process_id();
}

FlatGeobufFileStamp stamp_of(struct stat const& value) {
  FlatGeobufFileStamp stamp;
  stamp.device = static_cast<std::uint64_t>(value.st_dev);
  stamp.inode = static_cast<std::uint64_t>(value.st_ino);
  stamp.size = static_cast<std::uint64_t>(value.st_size);
  stamp.modified_seconds = static_cast<std::int64_t>(value.st_mtim.tv_sec);
  stamp.modified_nanoseconds = static_cast<std::int64_t>(value.st_mtim.tv_nsec);
  return stamp;
}

// Fails unless the held file still has its open-time stamp. Called after
// every staging, once the file reads have completed.
void require_unchanged(FlatGeobufOpened const& opened) {
  struct stat value{};
  if (::fstat(opened.descriptor, &value) != 0 || !(stamp_of(value) == opened.stamp))
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      "FlatGeobuf file " + opened.path + " changed after source open");
}

void host_read(FlatGeobufOpened const& opened, std::uint64_t offset,
               std::uint64_t size, std::uint8_t* destination) {
  if (size == 0) return;
  if (offset > opened.stamp.size || size > opened.stamp.size - offset)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FlatGeobuf read past the end of the file");
  std::size_t read = 0;
  try {
    read = opened.source->host_read(offset, size, destination);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (...) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "read FlatGeobuf file");
  }
  if (read != size) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "short read of a FlatGeobuf file");
}

std::vector<std::uint8_t> read_all(FlatGeobufOpened const& opened,
                                   std::uint64_t offset, std::uint64_t size) {
  std::vector<std::uint8_t> bytes(size);
  host_read(opened, offset, size, bytes.data());
  return bytes;
}

// Node items of the index, which starts at the header end.
fgb::NodeReader node_reader(FlatGeobufOpened const& opened) {
  return [&opened, scratch = std::vector<std::uint8_t>{}](
             std::uint64_t first, std::uint64_t count, fgb::NodeItem* out) mutable {
    scratch.resize(count * fgb::kNodeItemBytes);
    host_read(opened, opened.header.header_end + first * fgb::kNodeItemBytes,
              scratch.size(), scratch.data());
    for (std::uint64_t i = 0; i < count; ++i)
      out[i] = fgb::decode_node(scratch.data() + i * fgb::kNodeItemBytes);
  };
}

// Bytes of the features section.
fgb::ByteReader byte_reader(FlatGeobufOpened const& opened) {
  return [&opened](std::uint64_t offset, std::uint64_t size, std::uint8_t* out) {
    if (offset > opened.layout.data_bytes || size > opened.layout.data_bytes - offset)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FlatGeobuf read past the features section");
    host_read(opened, opened.layout.data_start + offset, size, out);
  };
}

cugeo_geometry_cudf_digest256 type_digest(SourceColumnMetadata const& value) {
  if (auto const digest = canonical_value_type_digest(
          value.logical_type, value.decimal_precision, value.decimal_scale,
          value.time_unit, value.timestamp_adjusted_to_utc,
          value.nullable ? 1u : 0u))
    return *digest;
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "FlatGeobuf column type digest");
}

SourceColumnMetadata column_metadata(fgb::Column const& column) {
  using fgb::ColumnType;
  SourceColumnMetadata value;
  value.name = column.name;
  value.nullable = column.nullable;
  switch (column.type) {
    case ColumnType::Byte: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT8; break;
    case ColumnType::UByte: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_UINT8; break;
    case ColumnType::Bool: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8; break;
    case ColumnType::Short: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT16; break;
    case ColumnType::UShort: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_UINT16; break;
    case ColumnType::Int: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT32; break;
    case ColumnType::UInt: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_UINT32; break;
    case ColumnType::Long: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT64; break;
    case ColumnType::ULong: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_UINT64; break;
    case ColumnType::Float: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32; break;
    case ColumnType::Double: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64; break;
    case ColumnType::String:
    case ColumnType::Json:
    case ColumnType::DateTime: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT; break;
    case ColumnType::Binary: value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY; break;
  }
  switch (column.type) {
    case ColumnType::Bool: value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN; break;
    case ColumnType::Byte:
    case ColumnType::UByte:
    case ColumnType::Short:
    case ColumnType::UShort:
    case ColumnType::Int: value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32; break;
    case ColumnType::UInt:
    case ColumnType::Long:
    case ColumnType::ULong: value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64; break;
    case ColumnType::Float:
    case ColumnType::Double: value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64; break;
    case ColumnType::String:
    case ColumnType::Json:
    case ColumnType::DateTime: value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT; break;
    case ColumnType::Binary: value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY; break;
  }
  value.type_digest = type_digest(value);
  return value;
}

SourceColumnMetadata geometry_metadata(fgb::Header const& header) {
  SourceColumnMetadata value;
  value.name = std::string{kGeometryName};
  value.nullable = true;
  value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
  value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  value.geometry = true;
  value.geometry_family_mask = fgb::header_family_mask(header);
  value.geometry_axes = fgb::header_axes(header);
  value.geometry_srid = std::max(header.srid, 0);
  value.geometry_encoding = "FlatGeobuf";
  value.geometry_crs = header.crs;
  value.geometry_crs_state = header.crs.empty() ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
  value.geometry_crs_format = header.crs_format;
  resolve_source_srid(value);
  value.type_digest = type_digest(value);
  return value;
}

std::shared_ptr<FlatGeobufOpened> inspect(std::string const& path) {
  auto opened = std::make_shared<FlatGeobufOpened>();
  opened->path = path;
  opened->descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  struct stat value{};
  if (opened->descriptor < 0 || ::fstat(opened->descriptor, &value) != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "open FlatGeobuf file " + path);
  if (!S_ISREG(value.st_mode))
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FlatGeobuf file " + path + " is not a regular file");
  opened->stamp = stamp_of(value);
  try {
    opened->source = ::cudf::io::datasource::create(path);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (...) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "open FlatGeobuf file " + path);
  }
  // The datasource opened the path separately: it must reach the same inode.
  struct stat named{};
  if (::stat(path.c_str(), &named) != 0 || !(stamp_of(named) == opened->stamp) ||
      opened->source->size() != opened->stamp.size)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FlatGeobuf file " + path + " changed while opening");

  auto const file_bytes = opened->stamp.size;
  auto const prefix =
      read_all(*opened, 0, std::min<std::uint64_t>(file_bytes, fgb::kPrefixBytes));
  auto const header_size = fgb::parse_prefix(prefix, file_bytes);
  auto const header_bytes = read_all(*opened, fgb::kPrefixBytes, header_size);
  opened->header = fgb::parse_header(header_bytes);
  opened->header.header_end = fgb::kPrefixBytes + header_size;
  // Bounded by the file size before any index level is computed.
  opened->layout = fgb::file_layout(opened->header, file_bytes);
  fgb::check_index_span(opened->layout, opened->header.features_count,
                        node_reader(*opened), byte_reader(*opened));
  require_unchanged(*opened);
  for (auto const& column : opened->header.columns)
    opened->columns.push_back(column_metadata(column));
  opened->columns.push_back(geometry_metadata(opened->header));
  return opened;
}

std::string copy_text(cugeo_geometry_cudf_bytes value, char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, true, subject);
  return {reinterpret_cast<char const*>(value.data),
          static_cast<std::size_t>(value.size)};
}

// A validated selection: nullopt reads every feature.
std::optional<std::array<double, 4>> validate_selection(
    cugeo_geometry_cudf_flatgeobuf_selection const* selection) {
  if (selection == nullptr) return std::nullopt;
  require_header(*selection, "FlatGeobuf selection");
  if (selection->reserved0 != 0 ||
      !reserved_zero(selection->reserved, std::size(selection->reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "FlatGeobuf selection");
  if (selection->kind == CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_ALL) return std::nullopt;
  if (selection->kind != CUGEO_GEOMETRY_CUDF_FLATGEOBUF_SELECT_BBOX)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf selection kind");
  std::array<double, 4> const box{selection->min_x, selection->min_y, selection->max_x,
                                  selection->max_y};
  if (!std::all_of(box.begin(), box.end(), [](double v) { return std::isfinite(v); }) ||
      box[0] > box[2] || box[1] > box[3])
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "FlatGeobuf selection box must be finite with min <= max");
  return box;
}

// Selected features staged to the device: size-prefixed features packed in
// file order, with one byte offset per row.
struct Staged final {
  rmm::device_buffer features;
  rmm::device_buffer offsets;
  std::vector<std::uint64_t> feature_index;  // file-order ordinal per row
  std::uint64_t rows{};
};

Staged stage(FlatGeobufOpened const& opened, cugeo_geometry_cudf_flatgeobuf_selection const* selection,
             fgb::Budget const& budget, ::cuda::stream_ref stream,
             rmm::device_async_resource_ref resource) {
  auto const box = validate_selection(selection);
  auto const& header = opened.header;
  auto host =
      box && opened.layout.tree
          ? fgb::select_box(opened.layout, header.features_count, header.index_node_size,
                            *box, budget, node_reader(opened), byte_reader(opened))
          : fgb::select_all(opened.layout, header.features_count, budget,
                            byte_reader(opened));
  require_unchanged(opened);
  auto const rows = static_cast<std::uint64_t>(host.offsets.size());
  Staged staged{rmm::device_buffer{host.bytes.size(), stream, resource},
                rmm::device_buffer{rows * sizeof(std::uint64_t), stream, resource},
                std::move(host.feature_index), rows};
  if (!host.bytes.empty())
    require_cuda(cudaMemcpyAsync(staged.features.data(), host.bytes.data(), host.bytes.size(),
                                 cudaMemcpyHostToDevice, stream.get()),
                 "FlatGeobuf feature staging");
  if (rows != 0)
    require_cuda(cudaMemcpyAsync(staged.offsets.data(), host.offsets.data(),
                                 rows * sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                                 stream.get()),
                 "FlatGeobuf offset staging");
  // The pageable host copies are released when this returns.
  require_cuda(cudaStreamSynchronize(stream.get()), "FlatGeobuf staging");
  return staged;
}

struct Projection final {
  std::string input_id;
  std::string row_domain_name;
  std::vector<std::size_t> fields;  // header column ordinals, projection order
};

Projection validate_projection(FlatGeobufOpened const& opened,
                               cugeo_geometry_cudf_parquet_projection const& descriptor) {
  require_header(descriptor, "FlatGeobuf projection");
  if (!reserved_zero(descriptor.reserved, std::size(descriptor.reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "FlatGeobuf projection");
  if ((descriptor.column_count == 0) != (descriptor.columns == nullptr))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf projected columns");
  if (descriptor.column_count > CUGEO_GEOMETRY_CUDF_MAX_PROGRAM_RECORDS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "FlatGeobuf projected columns");
  Projection result;
  result.input_id = descriptor.input_id.size == 0
                        ? opened.path
                        : copy_text(descriptor.input_id, "FlatGeobuf input id");
  result.row_domain_name =
      descriptor.row_domain_name.size == 0
          ? result.input_id
          : copy_text(descriptor.row_domain_name, "FlatGeobuf row domain");
  std::unordered_map<std::string_view, std::size_t> by_name;
  auto const& columns = opened.header.columns;
  for (std::size_t index = 0; index < columns.size(); ++index)
    by_name.emplace(columns[index].name, index);
  std::vector<bool> seen(columns.size());
  for (std::uint64_t index = 0; index < descriptor.column_count; ++index) {
    auto const name = copy_text(descriptor.columns[index], "FlatGeobuf column name");
    if (name == kGeometryName)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "the FlatGeobuf geometry column has no byte representation; "
                        "decode it with cugeo_geometry_cudf_flatgeobuf_source_decode_geometry");
    auto const found = by_name.find(name);
    if (found == by_name.end())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "missing FlatGeobuf projected column");
    if (seen[found->second])
      throw StatusError(CUGEO_GEOMETRY_CUDF_DUPLICATE_FIELD, "duplicate FlatGeobuf projected column");
    seen[found->second] = true;
    result.fields.push_back(found->second);
  }
  return result;
}

Unpublished<cugeo_geometry_cudf_table> projected_table(cugeo_geometry_cudf_context* context, NativeContextState& native,
                                         FlatGeobufOpened const& opened,
                                         Projection const& projection,
                                         std::vector<std::unique_ptr<::cudf::column>> columns,
                                         std::uint64_t rows, ::cuda::stream_ref stream) {
  SourceTableMetadata selected;
  selected.path = opened.path;
  selected.paths = {opened.path};
  for (auto field : projection.fields) selected.columns.push_back(opened.columns[field]);
  return source_columns_table(context, native, std::move(selected), projection.input_id,
                              projection.row_domain_name, std::move(columns), rows, stream);
}

}

cugeo_geometry_cudf_status runtime_flatgeobuf_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_flatgeobuf_source_desc const* descriptor,
    cugeo_geometry_cudf_flatgeobuf_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || output == nullptr || !process_usable(context))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf source open");
    if (descriptor == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null FlatGeobuf source descriptor");
    require_header(*descriptor, "FlatGeobuf source descriptor");
    if (!reserved_zero(descriptor->reserved, std::size(descriptor->reserved)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "FlatGeobuf source descriptor");
    auto const path = copy_text(descriptor->path, "FlatGeobuf path");
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "FlatGeobuf context");
    configure_kvikio_once(*native);
    auto opened = inspect(path);
    *output = allocate_object<cugeo_geometry_cudf_flatgeobuf_source>(context->memory_resource(),
                                                       context, std::move(opened));
  });
}

void runtime_flatgeobuf_source_retain(cugeo_geometry_cudf_flatgeobuf_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->retain();
}
void runtime_flatgeobuf_source_release(cugeo_geometry_cudf_flatgeobuf_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->release();
}

cugeo_geometry_cudf_status runtime_flatgeobuf_source_get_info(
    cugeo_geometry_cudf_flatgeobuf_source* source, cugeo_geometry_cudf_flatgeobuf_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf source info");
    auto const& opened = source->opened();
    auto const& header = opened.header;
    output->features_count = header.features_count;
    output->column_count = opened.columns.size();
    output->geometry_type = header.geometry_type;
    output->index_node_size = header.index_node_size;
    output->srid = header.srid;
    auto const flag = [](bool set, unsigned value) { return set ? value : 0u; };
    output->flags = flag(header.has_z, CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_Z) |
                    flag(header.has_m, CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_M) |
                    flag(header.has_t, CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_T) |
                    flag(header.has_tm, CUGEO_GEOMETRY_CUDF_FLATGEOBUF_HAS_TM) |
                    flag(opened.layout.tree.has_value(), CUGEO_GEOMETRY_CUDF_FLATGEOBUF_INDEXED);
    output->path = borrowed_bytes(opened.path);
    output->crs = borrowed_bytes(header.crs);
  });
}

cugeo_geometry_cudf_status runtime_flatgeobuf_source_get_column_info(
    cugeo_geometry_cudf_flatgeobuf_source* source, std::uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        ordinal >= source->opened().columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf source column");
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
    output->bbox_prunable = column.geometry && source->opened().layout.tree ? 1u : 0u;
  });
}

namespace {

// The staging budget: the context's row limit (and libcudf's size_type
// bound) and its input device budget, which the staged bytes occupy on the
// device and mirror on the host.
fgb::Budget staging_budget(NativeContextState& native) {
  return {std::min<std::uint64_t>(
              native.maximum_rows(),
              static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max())),
          native.memory().telemetry().bootstrap.input_device_limit_bytes};
}

// "feature F (selected row R)": the file-order feature and its row in the
// selection, as both the property and the geometry errors name them.
std::string feature_name(Staged const& staged, std::uint64_t row) {
  return "feature " + std::to_string(staged.feature_index.at(row)) + " (selected row " +
         std::to_string(row) + ")";
}

struct GeometryOutput final {
  Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> value;
  cugeo_geometry_cuda_geometry_info info{};
};

// A feature the SDK refuses under CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED: a capability
// gap or a resource limit, not a malformed feature.
bool refused_feature(std::uint8_t status) noexcept {
  return status == CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_TYPE ||
         status == CUGEO_GEOMETRY_CUDA_FGB_ROW_UNSUPPORTED_ORDINATE ||
         status == CUGEO_GEOMETRY_CUDA_FGB_ROW_FAMILY_NOT_REQUESTED || status == CUGEO_GEOMETRY_CUDA_FGB_ROW_CAPACITY;
}

// Under admit, a decode that fails with a malformed feature decodes again
// under CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED, and rejections holds the rows it returned
// as NULL rows with the first decode's status and message.
void decode_geometry(cugeo_geometry_cudf_context& context, NativeContextState& native,
                     FlatGeobufOpened const& opened, Staged const& staged, std::uint32_t kind,
                     cugeo_geometry_cuda_geometry_identity const& identity, bool explicit_srid, bool admit,
                     ::cuda::stream_ref stream, rmm::device_async_resource_ref resource,
                     GeometryOutput& output, PendingRejections& rejections) {
  auto const& header = opened.header;
  cugeo_geometry_cuda_cuda_flatgeobuf_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_flatgeobuf_desc);
  desc.identity = identity;
  // Display metadata clamps unresolved CRS identities to 0; only the
  // original header distinguishes an unavailable comparison from inheritance.
  if (!explicit_srid && desc.identity.srid != 0) {
    if (header.srid < 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "FlatGeobuf CRS numeric identity is unresolved for binding to SRID " +
                            std::to_string(desc.identity.srid));
    desc.source_srid = header.srid;
  }
  auto row_status = std::make_unique<rmm::device_buffer>(staged.rows, stream, resource);
  // A decode refused before its row scan writes no statuses; zero (NULL) is
  // never a failure.
  auto const clear_statuses = [&] {
    if (staged.rows != 0)
      require_cuda(cudaMemsetAsync(row_status->data(), 0, staged.rows, stream.get()),
                   "FlatGeobuf row status clear");
  };
  clear_statuses();
  desc.kind = kind;
  desc.features = static_cast<std::uint8_t const*>(staged.features.data());
  desc.features_bytes = staged.features.size();
  desc.feature_offsets = static_cast<std::uint64_t const*>(staged.offsets.data());
  desc.rows = staged.rows;
  desc.row_status = static_cast<std::uint8_t*>(row_status->data());
  desc.row_status_bytes = staged.rows;
  desc.geometry_type = header.geometry_type;
  desc.dimension = (header.has_z ? 1u : 0u) | (header.has_m ? 2u : 0u);
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = native.execution_stream();
  desc.device_ordinal = native.device_ordinal();
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  cugeo_geometry_cuda_geometry* decoded{};
  auto status = cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(
      native.spatial_context(), &desc, &decoded, &stats, &spatial_diagnostic);
  output.value = Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release>{decoded};
  // The SDK's message, naming the lowest row whose status `failing` selects
  // as the property errors do: its file-order feature and its selected row.
  auto const failure_message = [&](auto failing) {
    std::string message = spatial_diagnostic.message[0] == '\0'
                              ? "CugeoGeometryCuda FlatGeobuf decode"
                              : spatial_diagnostic.message;
    std::vector<std::uint8_t> statuses(staged.rows);
    if (staged.rows != 0 &&
        cudaMemcpyAsync(statuses.data(), row_status->data(), staged.rows,
                        cudaMemcpyDeviceToHost, stream.get()) == cudaSuccess &&
        cudaStreamSynchronize(stream.get()) == cudaSuccess) {
      auto const row = std::find_if(statuses.begin(), statuses.end(), failing);
      if (row != statuses.end())
        message = "invalid FlatGeobuf " +
                  feature_name(staged, static_cast<std::uint64_t>(row - statuses.begin())) +
                  ": " + message;
    }
    return message;
  };
  auto const failed = [](std::uint8_t value) { return value >= CUGEO_GEOMETRY_CUDA_FGB_ROW_FIRST_FAILURE; };
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded == nullptr) {
    auto const mapped = map_geometry_decode_status(status, identity.srid);
    auto const message = failure_message(failed);
    if (!admit || status != CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR) throw StatusError(mapped, message.c_str());
    clear_statuses();
    desc.flags |= CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED;
    stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    decoded = nullptr;
    auto const admitted = cugeo_geometry_cuda_geometry_decode_flatgeobuf_device(
        native.spatial_context(), &desc, &decoded, &stats, &spatial_diagnostic);
    output.value = Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release>{decoded};
    // The rows returned as NULL keep their malformed statuses; the decode
    // fails only on a refused feature (or a column-level failure).
    if (admitted != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded == nullptr)
      throw StatusError(map_geometry_decode_status(admitted, identity.srid),
                        failure_message(refused_feature).c_str());
    auto const flagged = complete_rejected_rows(enqueue_rejected_rows(native, *row_status, staged.rows,
                                            CUGEO_GEOMETRY_CUDA_FGB_ROW_FIRST_FAILURE, false, 0, stream).get(), stream);
    if (flagged.rows == 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "FlatGeobuf decode under CUGEO_GEOMETRY_CUDA_FGB_ADMIT_REJECTED rejected no row");
    rejections.hold(context, std::move(row_status), staged.rows, flagged, mapped, message);
  }
  spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  status = cugeo_geometry_cuda_geometry_get_info(native.spatial_context(), decoded, &output.info,
                                   &spatial_diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, spatial_diagnostic.message[0] == '\0'
                                                  ? "CugeoGeometryCuda FlatGeobuf geometry info"
                                                  : spatial_diagnostic.message);
}

}

cugeo_geometry_cudf_status runtime_flatgeobuf_source_read(
    cugeo_geometry_cudf_flatgeobuf_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_flatgeobuf_selection const* selection, std::uint32_t geometry_kind,
    cugeo_geometry_cudf_source_geometry_decode_flags decode_flags, void const* geometry_identity,
    cugeo_geometry_cudf_decode_options geometry_options, cugeo_geometry_cudf_decode_rejections* geometry_rejections,
    cugeo_geometry_cudf_table** output, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !output ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf source read");
    auto const explicit_srid = source_geometry_explicit_srid(decode_flags);
    // The geometry request is all or nothing.
    auto const decode = geometry != nullptr;
    if (decode != (geometry_identity != nullptr) || decode != (geometry_info != nullptr) ||
        (!decode && (geometry_kind != 0 || decode_flags != 0 || geometry_options != 0 ||
                     geometry_rejections != nullptr)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FlatGeobuf geometry request");
    auto const admit =
        admit_rejected(geometry_options, geometry_rejections, "FlatGeobuf geometry decode");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_flatgeobuf_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const& opened = source->opened();
    auto const projection = validate_projection(opened, *descriptor);
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "FlatGeobuf context");
    if (decode && native->spatial_context() == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "FlatGeobuf geometry context");
    GeometryOutput decoded;
    PendingRejections rejections;
    if (decode) {
      // The caller's record carries the linked SDK's struct_size.
      std::memcpy(&decoded.info, geometry_info, sizeof(decoded.info));
    }
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{
        reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto const resource = native->input_resource();
    // One staging serves both the geometry decode and the property read.
    auto staged = stage(opened, selection, staging_budget(*native), stream, resource);
    if (decode) {
      cugeo_geometry_cuda_geometry_identity identity{};
      std::memcpy(&identity, geometry_identity, sizeof(identity));
      decode_geometry(*context, *native, opened, staged, geometry_kind, identity, explicit_srid,
                      admit, stream, resource, decoded, rejections);
    }
    std::vector<fgb::Projected> projected;
    for (auto const ordinal : projection.fields)
      projected.push_back({static_cast<std::uint32_t>(ordinal)});
    auto columns = fgb::read_properties(
        fgb::DeviceFeatures{static_cast<std::uint8_t const*>(staged.features.data()),
                            staged.features.size(),
                            static_cast<std::uint64_t const*>(staged.offsets.data()),
                            staged.rows},
        opened.header.columns, projected, staged.feature_index, stream, resource);
    // The staged features are released stream-ordered after the string
    // gathers that read them.
    auto table = projected_table(context, *native, opened, projection, std::move(columns),
                                 staged.rows, stream);
    scope.finish();
    table.publish(output);
    if (decode) {
      std::memcpy(geometry_info, &decoded.info, sizeof(decoded.info));
      if (admit) rejections.publish(*geometry_rejections);
      decoded.value.publish(geometry);
    }
  });
}

}
