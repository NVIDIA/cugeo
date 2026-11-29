// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_source.hpp"
#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "decode_rejections.hpp"
#include "filegdb_catalog.hpp"
#include "filegdb_columns.hpp"
#include "filegdb_spans.hpp"
#include "file_staging.hpp"
#include "kvikio_setup.hpp"
#include "native_context_state.hpp"
#include "process_identity.hpp"
#include "runtime_bridge.hpp"
#include "source_columns_table.hpp"
#include "source_metadata.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>
#include <rmm/error.hpp>
#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace fg = filegdb;
namespace {
std::string text(cugeo_geometry_cudf_bytes value, char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, true, subject);
  std::string result{reinterpret_cast<char const*>(value.data), static_cast<std::size_t>(value.size)};
  if (result.find('\0') != result.npos) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  return result;
}
std::uint32_t family(fg::Schema const& schema) {
  switch (schema.geometry_type()) {
    case 1: return 1;
    case 2: return 4;
    case 3: return 5;
    case 4: return 6;
    default: return 0;
  }
}
std::uint32_t declared_axes(fg::Schema const& schema) {
  std::uint32_t result = CUGEO_GEOMETRY_CUDF_AXES_XY;
  if (schema.has_z()) result |= CUGEO_GEOMETRY_CUDF_AXES_XYZ;
  if (schema.has_m()) result |= CUGEO_GEOMETRY_CUDF_AXES_XYM;
  if (schema.has_z() && schema.has_m()) result |= CUGEO_GEOMETRY_CUDF_AXES_XYZM;
  return result;
}
SourceColumnMetadata metadata(fg::Field const& field, fg::Schema const& schema, int wkid) {
  SourceColumnMetadata result;
  result.name = field.name;
  result.nullable = field.nullable;
  switch (field.type) {
    case fg::FieldType::Int16:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT16; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32; break;
    case fg::FieldType::Int32:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT32; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32; break;
    case fg::FieldType::ObjectID:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT64; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64; break;
    case fg::FieldType::Float32:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64; break;
    case fg::FieldType::Float64:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64; break;
    case fg::FieldType::String: case fg::FieldType::Xml:
    case fg::FieldType::Guid: case fg::FieldType::GlobalID:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TEXT; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT; break;
    case fg::FieldType::DateTime:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
      result.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
      result.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE; break;
    case fg::FieldType::Geometry:
      result.geometry = true;
      result.geometry_family_mask = family(schema) ? 1u << (family(schema) - 1) : 0;
      result.geometry_axes = declared_axes(schema);
      result.geometry_srid = wkid;
      result.geometry_encoding = "FileGDB";
      result.geometry_edges = CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR;
      result.geometry_crs = field.geometry->crs_wkt;
      result.geometry_crs_format = result.geometry_crs.empty() ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT;
      result.geometry_crs_state = field.geometry->crs_known ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
      resolve_source_srid(result);
      [[fallthrough]];
    case fg::FieldType::Binary:
      result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY; result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY; break;
    default: break;
  }
  if (result.geometry && field.geometry->crs_known && (wkid == 0 || wkid > 32767)) {
    result.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_OTHER;
    result.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
  }
  result.type_digest = source_type_digest(result);
  return result;
}
}
struct FileGdbOpened final {
  std::string path, layer, crs;
  fg::Binding binding;
  std::vector<SourceColumnMetadata> columns;
  std::optional<std::uint32_t> geometry;
  std::int32_t wkid{};
  FileGdbOpened(std::string directory, std::string logical)
      : path(std::move(directory)), layer(std::move(logical)),
        binding(fg::Catalog(path).bind(layer)) {
    auto const& schema = binding.schema();
    for (std::size_t i = 0; i < schema.fields.size(); ++i) {
      auto const& field = schema.fields[i];
      if (field.type == fg::FieldType::Geometry) {
        geometry = static_cast<std::uint32_t>(i);
        crs = field.geometry->crs_wkt;
        if (field.geometry->crs_known) wkid = binding.wkid().value_or(0);
      }
    }
    for (auto const& field : schema.fields) columns.push_back(metadata(field, schema, wkid));
    binding.check_unchanged();
  }
};
}

cugeo_geometry_cudf_filegdb_source::cugeo_geometry_cudf_filegdb_source(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    std::shared_ptr<cugeo::geometry::cudf::detail::FileGdbOpened> opened)
    : RefCounted(resource), context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()), opened_(std::move(opened)) {
  if (!resource || !context || !opened_ || context->creator_pid() != creator_pid_)
    throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "FileGDB source context");
  context_->retain();
}
void cugeo_geometry_cudf_filegdb_source::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {
namespace {
struct Projection final {
  std::string input, domain;
  std::vector<fg::FieldRequest> requests;
  SourceTableMetadata metadata;
};
Projection project(FileGdbOpened const& opened, cugeo_geometry_cudf_parquet_projection const& desc) {
  require_header(desc, "FileGDB projection");
  if (!reserved_zero(desc.reserved, std::size(desc.reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "FileGDB projection");
  if ((desc.column_count == 0) != (desc.columns == nullptr))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB projected fields");
  if (desc.column_count > opened.columns.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB projection extent");
  Projection result;
  result.input = desc.input_id.size ? text(desc.input_id, "FileGDB input identity") : opened.path + "/" + opened.layer;
  result.domain = desc.row_domain_name.size ? text(desc.row_domain_name, "FileGDB row domain") : result.input;
  result.metadata.path = opened.path;
  result.metadata.paths = {opened.path};
  for (std::uint64_t i = 0; i < desc.column_count; ++i) {
    auto name = text(desc.columns[i], "FileGDB projected field");
    auto field = std::find_if(opened.columns.begin(), opened.columns.end(), [&](auto const& c) { return c.name == name; });
    if (field == opened.columns.end()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "absent FileGDB field " + name);
    if (field->geometry) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "FileGDB geometry has no raw-byte representation");
    result.requests.push_back({static_cast<std::uint32_t>(field - opened.columns.begin()), false});
    result.metadata.columns.push_back(*field);
  }
  return result;
}
std::span<fg::RowSpan const> select(FileGdbOpened const& opened, cugeo_geometry_cudf_filegdb_selection const* desc) {
  auto const& rows = opened.binding.rows();
  if (!desc) return rows;
  require_header(*desc, "FileGDB row selection");
  if (!reserved_zero(desc->reserved, std::size(desc->reserved)))
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "FileGDB row selection");
  if (desc->first_row > rows.size() || desc->row_count > rows.size() - desc->first_row)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB row selection outside live rows");
  return std::span(rows).subspan(desc->first_row, desc->row_count);
}
struct Staged final {
  rmm::device_buffer bytes, rows;
};
Staged stage(NativeContextState& native, fg::Binding const& binding,
             std::span<fg::RowSpan const> selected, ::cuda::stream_ref stream) {
  binding.check_unchanged();
  std::uint64_t total{};
  for (auto const& row : selected) {
    if (row.offset > binding.schema().table.file_bytes ||
        row.bytes > binding.schema().table.file_bytes - row.offset ||
        row.bytes > std::numeric_limits<std::uint64_t>::max() - total)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FileGDB selected record span overflows");
    total += row.bytes;
  }
  struct Run { std::uint64_t offset, bytes, destination; };
  std::vector<std::size_t> order(selected.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](auto a, auto b) {
    return selected[a].offset < selected[b].offset;
  });
  std::vector<Run> runs;
  runs.reserve(selected.size());
  std::vector<fg::RowSpan> rows(selected.size());
  std::uint64_t coalesced{};
  for (auto index : order) {
    auto const& row = selected[index];
    // Adjacent payloads have only the next record's four-byte length between them.
    bool const adjacent = !runs.empty() && row.offset - runs.back().offset >= runs.back().bytes &&
        row.offset - runs.back().offset - runs.back().bytes == sizeof(std::int32_t);
    auto const gap = adjacent ? sizeof(std::int32_t) : 0;
    if (gap > std::numeric_limits<std::uint64_t>::max() - coalesced ||
        row.bytes > std::numeric_limits<std::uint64_t>::max() - coalesced - gap)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FileGDB coalesced record spans overflow");
    if (adjacent) runs.back().bytes += gap + row.bytes;
    else runs.push_back({row.offset, row.bytes, coalesced});
    coalesced += gap + row.bytes;
    auto const& run = runs.back();
    rows[index] = {row.object_id, run.destination + row.offset - run.offset, row.bytes};
  }
  auto resource = native.input_resource();
  Staged result{{}, rmm::device_buffer{selected.size_bytes(), stream, resource}};
  auto const limit = native.memory().telemetry().bootstrap.input_device_limit_bytes;
  auto const available = std::min(limit > result.rows.size() ? limit - result.rows.size() : 0,
                                  native.available_device_bytes());
  bool ranged = coalesced <= available;
  if (ranged) {
    try { result.bytes = rmm::device_buffer{coalesced, stream, resource}; }
    catch (rmm::out_of_memory const&) { ranged = false; }
  }
  if (!ranged) result.bytes = rmm::device_buffer{total, stream, resource};
  auto source = ::cudf::io::datasource::create("/proc/self/fd/" + std::to_string(binding.table_descriptor()));
  if (source->size() != binding.schema().table.file_bytes)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FileGDB held component size changed");
  auto const chunk = std::min<std::uint64_t>(result.bytes.size(), kFileStagingChunkBytes);
  FileStager transfer{*source, chunk, false, stream, "FileGDB record staging",
                      FileStager::Destination::disjoint};
  if (ranged) {
    for (auto const& run : runs) {
      for (std::uint64_t done = 0; done < run.bytes;) {
        auto count = std::min(chunk, run.bytes - done);
        transfer.copy(run.offset + done, count,
                      static_cast<std::uint8_t*>(result.bytes.data()) + run.destination + done);
        done += count;
      }
    }
  } else {
    std::uint64_t at{};
    for (std::size_t i = 0; i < selected.size(); ++i) {
      auto const& row = selected[i];
      rows[i] = {row.object_id, at, row.bytes};
      for (std::uint64_t done = 0; done < row.bytes;) {
        auto count = std::min(chunk, row.bytes - done);
        transfer.copy(row.offset + done, count, static_cast<std::uint8_t*>(result.bytes.data()) + at + done);
        done += count;
      }
      at += row.bytes;
    }
  }
  transfer.finish();
  if (!rows.empty()) require_cuda(cudaMemcpyAsync(result.rows.data(), rows.data(), rows.size() * sizeof(fg::RowSpan),
                                      cudaMemcpyHostToDevice, stream.get()), "FileGDB row-map upload");
  require_cuda(cudaStreamSynchronize(stream.get()), "FileGDB row-map upload retire");
  binding.check_unchanged();
  return result;
}

}

cugeo_geometry_cudf_status runtime_filegdb_source_open(cugeo_geometry_cudf_context* context,
    cugeo_geometry_cudf_filegdb_source_desc const* desc, cugeo_geometry_cudf_filegdb_source** out,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    try {
      if (!context || !desc || !out || context->creator_pid() != current_process_id())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB source open");
      require_header(*desc, "FileGDB source descriptor");
      if (!reserved_zero(desc->reserved, std::size(desc->reserved)))
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "FileGDB source descriptor");
      auto path = text(desc->path, "FileGDB directory");
      auto layer = text(desc->layer, "FileGDB logical layer");
      if (!context->native_state()) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "FileGDB native context");
      auto opened = std::make_shared<FileGdbOpened>(std::move(path), std::move(layer));
      *out = allocate_object<cugeo_geometry_cudf_filegdb_source>(context->memory_resource(), context, std::move(opened));
    } catch (HostAllocationFailed const&) { throw; }
      catch (std::bad_alloc const&) { throw HostAllocationFailed("FileGDB source metadata allocation failed"); }
  });
}
void runtime_filegdb_source_retain(cugeo_geometry_cudf_filegdb_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->retain();
}
void runtime_filegdb_source_release(cugeo_geometry_cudf_filegdb_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->release();
}
cugeo_geometry_cudf_status runtime_filegdb_source_get_info(cugeo_geometry_cudf_filegdb_source* source,
    cugeo_geometry_cudf_filegdb_source_info* out, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !out || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB source info");
    auto const& opened = source->opened();
    auto const& binding = opened.binding;
    out->row_count = binding.rows().size();
    out->column_count = opened.columns.size();
    for (auto const& row : binding.rows()) out->record_bytes += row.bytes;
    out->geometry_type = binding.schema().geometry_type();
    out->axes = opened.geometry ? declared_axes(binding.schema()) : 0;
    out->wkid = opened.wkid;
    out->schema_identity = binding.schema_identity();
    out->row_identity = binding.row_identity();
    out->geometry_identity = binding.geometry_identity();
    out->cache_identity = binding.cache_identity();
    out->path = borrowed_bytes(opened.path);
    out->layer = borrowed_bytes(opened.layer);
    out->crs = borrowed_bytes(opened.crs);
  });
}
cugeo_geometry_cudf_status runtime_filegdb_source_get_column_info(cugeo_geometry_cudf_filegdb_source* source,
    std::uint64_t ordinal, cugeo_geometry_cudf_parquet_column_info* out, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !out || source->creator_pid() != current_process_id() || ordinal >= source->opened().columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB source column");
    write_source_column_info(source->opened().columns[ordinal], ordinal, out);
  });
}
namespace {
struct GeometryOutput final {
  Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> value;
  cugeo_geometry_cuda_geometry_info info{};
  std::unique_ptr<rmm::device_buffer> rejected, rejection_summary;
};
void decode(NativeContextState& native, FileGdbOpened const& opened, Staged const& staged,
            fg::ValueSpan const* values, std::span<fg::RowSpan const> selected, std::uint32_t kind,
            cugeo_geometry_cuda_geometry_identity const& identity, ::cuda::stream_ref stream,
            bool admit, GeometryOutput& out) {
  auto resource = native.input_resource();
  auto rows = selected.size();
  auto spans = fg::geometry_spans(values, rows, stream, resource);
  auto statuses = std::make_unique<rmm::device_buffer>(rows, stream, resource);
  if (rows) require_cuda(cudaMemsetAsync(statuses->data(), 0, rows, stream.get()), "FileGDB geometry status clear");
  cugeo_geometry_cuda_cuda_filegdb_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_filegdb_desc);
  desc.kind = kind;
  desc.flags = admit ? CUGEO_GEOMETRY_CUDA_FILEGDB_ADMIT_REJECTED : 0;
  desc.geometry_type = family(opened.binding.schema());
  desc.allowed_axes = CUGEO_GEOMETRY_CUDA_XYZM;
  desc.rows = rows;
  desc.data = static_cast<std::uint8_t const*>(staged.bytes.data());
  desc.data_bytes = staged.bytes.size();
  desc.offsets = static_cast<std::uint64_t const*>(spans.offsets.data());
  desc.lengths = static_cast<std::uint64_t const*>(spans.lengths.data());
  desc.span_bytes = spans.offsets.size();
  desc.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
  desc.validity = static_cast<std::uint8_t const*>(spans.validity.data());
  desc.validity_bytes = (rows + 7) / 8;
  auto const& grid = opened.binding.schema().fields[*opened.geometry].geometry->grid;
  double origin[]{grid.x_origin, grid.y_origin, grid.z_origin.value_or(0), grid.m_origin.value_or(0)};
  double scale[]{grid.xy_scale, grid.xy_scale, grid.z_scale.value_or(1), grid.m_scale.value_or(1)};
  std::copy(std::begin(origin), std::end(origin), desc.origin);
  std::copy(std::begin(scale), std::end(scale), desc.scale);
  desc.identity = identity;
  desc.source_srid = opened.wkid;
  desc.device_ordinal = native.device_ordinal();
  desc.cuda_context = native.cuda_context();
  desc.producer_stream = native.execution_stream();
  desc.row_status = static_cast<std::uint8_t*>(statuses->data());
  desc.row_status_bytes = statuses->size();
  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto status = cugeo_geometry_cuda_geometry_decode_filegdb_device(native.spatial_context(), &desc, &geometry, &stats, &diagnostic);
  out.value = Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release>{geometry};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || !geometry) {
    if (status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
      std::vector<std::uint8_t> result(rows);
      if (rows) {
        require_cuda(cudaMemcpyAsync(result.data(), statuses->data(), rows, cudaMemcpyDeviceToHost, stream.get()), "FileGDB geometry status download");
        require_cuda(cudaStreamSynchronize(stream.get()), "FileGDB rejected geometry retire");
      }
      auto first = std::find_if(result.begin(), result.end(), [admit](auto code) {
        return admit ? code == CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_BOUNDS || code >= CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE
                     : code != CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_DECODED;
      });
      if (first != result.end()) {
        auto row = static_cast<std::size_t>(first - result.begin());
        throw StatusError(*first >= CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_UNSUPPORTED_TYPE ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_IO_ERROR,
                          "FileGDB ObjectID " + std::to_string(selected[row].object_id) + ": " + diagnostic.message);
      }
    }
    throw StatusError(map_geometry_decode_status(status, identity.srid), diagnostic.message[0] ? diagnostic.message : "FileGDB geometry decode");
  }
  status = cugeo_geometry_cuda_geometry_get_info(native.spatial_context(), geometry, &out.info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw StatusError(map_spatial_status(status), diagnostic.message);
  if (admit) {
    out.rejection_summary = enqueue_rejected_rows(native, *statuses, rows,
        CUGEO_GEOMETRY_CUDA_FILEGDB_ROW_TRUNCATED, false, 0, stream);
    out.rejected = std::move(statuses);
  }
}
}
cugeo_geometry_cudf_status runtime_filegdb_source_read(cugeo_geometry_cudf_filegdb_source* source,
    cugeo_geometry_cudf_parquet_projection const* desc, cugeo_geometry_cudf_filegdb_selection const* selection,
    std::uint32_t kind, void const* identity,
    cugeo_geometry_cudf_decode_options geometry_options, cugeo_geometry_cudf_decode_rejections* geometry_rejections,
    cugeo_geometry_cudf_table** output, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    try {
      if (!source || !desc || !output || source->creator_pid() != current_process_id())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB source read");
      bool const wants_geometry = geometry != nullptr;
      if (wants_geometry != (identity != nullptr) || wants_geometry != (geometry_info != nullptr) || (!wants_geometry && kind != 0))
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB geometry request");
      auto const admit = admit_rejected(geometry_options, geometry_rejections, "FileGDB geometry decode");
      if (admit && !wants_geometry)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "FileGDB rejection admission requires geometry");
      PendingRejections rejections;
      source->retain();
      struct Release { cugeo_geometry_cudf_filegdb_source* source; ~Release() { source->release(); } } release{source};
      auto const& opened = source->opened();
      auto projection = project(opened, *desc);
      auto selected = select(opened, selection);
      auto const ordinary = projection.requests.size();
      cugeo_geometry_cuda_geometry_identity id{};
      if (wants_geometry) {
        std::memcpy(&id, identity, sizeof(id));
        if (!opened.geometry)
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "FileGDB nonspatial table has no geometry");
        auto const& field = opened.binding.schema().fields[*opened.geometry];
        if (field.geometry->crs_known && (opened.wkid == 0 || opened.wkid > 32767))
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "FileGDB known CRS has no supported EPSG catalog identifier");
        if (id.srid != opened.wkid)
          throw StatusError(CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, "FileGDB identity disagrees with the declared source CRS");
        auto declared = family(opened.binding.schema());
        if (!opened.geometry || !declared || (kind != CUGEO_GEOMETRY_CUDA_ANY && kind != (declared == 1 ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION)))
          throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "FileGDB declared family cannot satisfy geometry request");
        projection.requests.push_back({*opened.geometry, true});
      }
      fg::validate_columns(opened.binding.schema(), projection.requests, selected.size());
      auto* context = source->context();
      auto* native = static_cast<NativeContextState*>(context->native_state());
      if (!native || (wants_geometry && !native->spatial_context()))
        throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "FileGDB native context");
      if (selected.size() > native->maximum_rows())
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "FileGDB selection exceeds context row extent");
      GeometryOutput decoded;
      if (wants_geometry) std::memcpy(&decoded.info, geometry_info, sizeof(decoded.info));
      auto scope = native->primary_scope();
      auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
      auto resource = native->input_resource();
      Staged staged{rmm::device_buffer{0, stream, resource},
                    rmm::device_buffer{0, stream, resource}};
      fg::DecodedColumns columns;
      if (!projection.requests.empty()) {
        configure_kvikio_once(*native);
        staged = stage(*native, opened.binding, selected, stream);
        columns = fg::read_columns(opened.binding.schema(),
            {static_cast<std::uint8_t const*>(staged.bytes.data()), staged.bytes.size(),
             static_cast<fg::RowSpan const*>(staged.rows.data()), selected.size()},
            projection.requests, stream, resource);
      }
      if (wants_geometry) {
        auto const* values = static_cast<fg::ValueSpan const*>(columns.spans.data());
        decode(*native, opened, staged, values ? values + ordinary * selected.size() : nullptr,
               selected, kind, id, stream, admit, decoded);
        columns.columns.pop_back();
      }
      if (columns.text_contains_nul)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FileGDB SQL text contains U+0000");
      projection.metadata.row_range = true;
      projection.metadata.dataset_row_count = opened.binding.rows().size();
      projection.metadata.first_source_row = selection ? selection->first_row : 0;
      auto table = source_columns_table(context, *native, std::move(projection.metadata),
          projection.input, projection.domain, std::move(columns.columns), selected.size(), stream);
      auto flagged = complete_rejected_rows(decoded.rejection_summary.get(), stream, true);
      opened.binding.check_unchanged();
      if (flagged.rows) {
        auto message = "FileGDB ObjectID " + std::to_string(selected[flagged.first_row].object_id) +
            ": malformed geometry (row status " + std::to_string(flagged.first_status) + ")";
        rejections.hold(*context, std::move(decoded.rejected), selected.size(), flagged, CUGEO_GEOMETRY_CUDF_IO_ERROR, message);
      }
      scope.finish();
      table.publish(output);
      if (wants_geometry) {
        std::memcpy(geometry_info, &decoded.info, sizeof(decoded.info));
        decoded.value.publish(geometry);
      }
      if (admit) rejections.publish(*geometry_rejections);
    } catch (rmm::out_of_memory const&) { throw; }
      catch (HostAllocationFailed const&) { throw; }
      catch (std::bad_alloc const&) { throw HostAllocationFailed("FileGDB source host allocation failed"); }
  });
}
}
