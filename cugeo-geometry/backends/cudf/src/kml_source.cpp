// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "api_boundary.hpp"
#include "context_core.hpp"
#include "cuda_failure.hpp"
#include "decode_rejections.hpp"
#include "file_staging.hpp"
#include "kml_columns.hpp"
#include "kvikio_setup.hpp"
#include "native_context_state.hpp"
#include "process_identity.hpp"
#include "ref_counted.hpp"
#include "runtime_bridge.hpp"
#include "source_columns_table.hpp"
#include "source_metadata.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>
#include <rmm/error.hpp>
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <sys/stat.h>
#include <unistd.h>

namespace cugeo::geometry::cudf::detail {
namespace {
template <class Work>
cugeo_geometry_cudf_status kml_boundary(cugeo_geometry_cudf_diagnostic* diagnostic, Work&& work) noexcept {
  return boundary(diagnostic, [&] {
    try { work(); }
    catch (rmm::out_of_memory const&) { throw; }
    catch (HostAllocationFailed const&) { throw; }
    catch (std::bad_alloc const&) { throw HostAllocationFailed("KML source host allocation failed"); }
  });
}
std::string text(cugeo_geometry_cudf_bytes bytes, char const* subject, bool required = true) {
  require_bytes(bytes, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, required, subject);
  std::string value;
  if (bytes.size) value.assign(reinterpret_cast<char const*>(bytes.data), bytes.size);
  if (value.find('\0') != value.npos) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  return value;
}
struct KmlStorage {
  rmm::device_buffer bytes;
  kml::Features features;
};
struct KmlOpened {
  std::string path, layer;
  int fd{-1}; struct stat snapshot{};
  kml::Catalog catalog;
  NativeContextState* native{};
  std::unique_ptr<KmlStorage> storage;
  std::vector<SourceColumnMetadata> columns;
  std::vector<std::uint32_t> field_ids;
  ~KmlOpened() {
    if (fd >= 0) close(fd);
    if (!storage) return;
    try {
      auto scope = native->primary_scope();
      require_cuda(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(native->execution_stream())), "KML source retirement");
      storage.reset();
      scope.finish();
    } catch (...) {
      native->quarantine_pending_work();
      (void)storage.release();
    }
  }
  void check() const {
    struct stat current{};
    if (fstat(fd, &current) || current.st_dev != snapshot.st_dev || current.st_ino != snapshot.st_ino ||
        current.st_size != snapshot.st_size || current.st_mtim.tv_sec != snapshot.st_mtim.tv_sec ||
        current.st_mtim.tv_nsec != snapshot.st_mtim.tv_nsec || current.st_ctim.tv_sec != snapshot.st_ctim.tv_sec ||
        current.st_ctim.tv_nsec != snapshot.st_ctim.tv_nsec)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "KML held source changed");
  }
};
SourceColumnMetadata metadata(kml::Field const& field) {
  SourceColumnMetadata out; out.name = field.name; out.logical_type = field.type;
  out.source_type = field.type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT ? CUGEO_GEOMETRY_CUDF_SOURCE_TEXT : field.type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8 :
      field.type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ? CUGEO_GEOMETRY_CUDF_SOURCE_INT32 : field.type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ? CUGEO_GEOMETRY_CUDF_SOURCE_INT64 : CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64;
  out.type_digest = source_type_digest(out); return out;
}
}
}
struct cugeo_geometry_cudf_kml_source final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_context* context;
  std::uint64_t creator_pid;
  std::unique_ptr<cugeo::geometry::cudf::detail::KmlOpened> opened;
  cugeo_geometry_cudf_kml_source(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* owner,
                   std::unique_ptr<cugeo::geometry::cudf::detail::KmlOpened> state)
      : RefCounted(resource), context(owner), creator_pid(cugeo::geometry::cudf::detail::current_process_id()), opened(std::move(state)) { context->retain(); }
  std::pmr::memory_resource* resource_for_destroy() const noexcept { return resource(); }
  void destroy() noexcept override {
    auto* owner = context;
    cugeo::geometry::cudf::detail::destroy_object(this); owner->release();
  }
};
namespace cugeo::geometry::cudf::detail {
cugeo_geometry_cudf_status runtime_kml_source_open(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_kml_source_desc const* desc,
                                    cugeo_geometry_cudf_kml_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return kml_boundary(diagnostic, [&] {
    if (!context || !desc || !output || context->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML source open");
    require_header(*desc, "KML source descriptor");
    if (!reserved_zero(desc->reserved, std::size(desc->reserved))) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "KML source descriptor");
    auto opened = std::make_unique<KmlOpened>();
    opened->path = text(desc->path, "KML file path");
    auto requested = text(desc->layer, "KML layer", false);
    opened->fd = ::open(opened->path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (opened->fd < 0 || fstat(opened->fd, &opened->snapshot) || !S_ISREG(opened->snapshot.st_mode))
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "KML local file cannot be opened");
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "KML native context");
    opened->native = native;
    opened->storage = std::make_unique<KmlStorage>();
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    configure_kvikio_once(*native);
    auto source = ::cudf::io::datasource::create("/proc/self/fd/" + std::to_string(opened->fd));
    if (opened->snapshot.st_size < 0) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "KML file size");
    auto bytes = static_cast<std::uint64_t>(opened->snapshot.st_size);
    opened->storage->bytes = rmm::device_buffer{bytes, stream, native->input_resource()};
    auto chunk = std::min(bytes, kFileStagingChunkBytes);
    FileStager transfer{*source, chunk, false, stream, "KML payload staging", FileStager::Destination::disjoint};
    for (std::uint64_t at = 0; at < bytes;) {
      auto count = std::min(chunk, bytes - at);
      transfer.copy(at, count, static_cast<std::uint8_t*>(opened->storage->bytes.data()) + at); at += count;
    }
    transfer.finish();
    auto planned = kml::plan(opened->fd, opened->path, static_cast<std::uint8_t const*>(opened->storage->bytes.data()), bytes,
                             stream, native->input_resource());
    opened->catalog = std::move(planned.catalog);
    auto const& layers = opened->catalog.layers;
    std::size_t layer{};
    if (requested.empty()) {
      if (layers.size() != 1) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML requires an exact layer for an ambiguous or empty dataset");
    } else {
      auto found = std::find(layers.begin(), layers.end(), requested);
      if (found == layers.end()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML exact layer is absent: " + requested);
      layer = found - layers.begin();
    }
    opened->layer = layers[layer];
    opened->storage->features = kml::features(std::move(planned.nodes), planned.node_count, layer,
        static_cast<std::uint8_t const*>(opened->storage->bytes.data()), stream, native->input_resource());
    for (std::uint32_t i = 0; i < opened->catalog.fields.size(); ++i) {
      auto const& field = opened->catalog.fields[i];
      if (field.declared || std::find(field.layers.begin(), field.layers.end(), layer) != field.layers.end()) {
        opened->field_ids.push_back(i);
        opened->columns.push_back(metadata(field));
      }
    }
    SourceColumnMetadata geometry;
    geometry.name = "geometry"; geometry.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY; geometry.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
    geometry.geometry = true; geometry.geometry_family_mask = opened->storage->features.info.families;
    geometry.geometry_axes = opened->storage->features.info.axes; geometry.geometry_srid = 4326;
    geometry.geometry_encoding = "KML"; geometry.geometry_crs = "OGC:CRS84";
    geometry.geometry_crs_format = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_TEXT;
    geometry.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER; geometry.geometry_edges = CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR;
    geometry.type_digest = source_type_digest(geometry); opened->columns.push_back(std::move(geometry));
    opened->check(); scope.finish();
    *output = allocate_object<cugeo_geometry_cudf_kml_source>(context->memory_resource(), context, std::move(opened));
  });
}
void runtime_kml_source_retain(cugeo_geometry_cudf_kml_source* source) noexcept {
  if (source && source->creator_pid == current_process_id()) source->retain();
}
void runtime_kml_source_release(cugeo_geometry_cudf_kml_source* source) noexcept {
  if (source && source->creator_pid == current_process_id()) source->release();
}
cugeo_geometry_cudf_status runtime_kml_source_get_info(cugeo_geometry_cudf_kml_source* source, cugeo_geometry_cudf_kml_source_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return kml_boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid != current_process_id()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML source info");
    auto const& state = *source->opened;
    output->row_count = state.storage->features.info.rows; output->column_count = state.columns.size();
    output->file_bytes = state.catalog.file_bytes; output->family_mask = state.storage->features.info.families;
    output->axes = state.storage->features.info.axes; output->path = borrowed_bytes(state.path); output->layer = borrowed_bytes(state.layer);
  });
}
cugeo_geometry_cudf_status runtime_kml_source_get_column_info(cugeo_geometry_cudf_kml_source* source, std::uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return kml_boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid != current_process_id() || ordinal >= source->opened->columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML column info");
    write_source_column_info(source->opened->columns[ordinal], ordinal, output);
  });
}
cugeo_geometry_cudf_status runtime_kml_source_read(cugeo_geometry_cudf_kml_source* source, cugeo_geometry_cudf_parquet_projection const* projection,
    cugeo_geometry_cudf_parquet_row_range const* range, std::uint32_t kind, void const* identity,
    cugeo_geometry_cudf_decode_options geometry_options, cugeo_geometry_cudf_decode_rejections* geometry_rejections, cugeo_geometry_cudf_table** output,
    void** geometry, void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return kml_boundary(diagnostic, [&] {
    if (!source || !projection || !output || source->creator_pid != current_process_id()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML source read");
    bool wants = geometry != nullptr;
    if (wants != (identity != nullptr) || wants != (geometry_info != nullptr) || (!wants && kind))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML geometry request");
    auto const admit = admit_rejected(geometry_options, geometry_rejections, "KML geometry decode");
    if (admit && !wants) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML rejection admission requires geometry");
    PendingRejections rejections;
    require_header(*projection, "KML projection");
    if (!reserved_zero(projection->reserved, std::size(projection->reserved))) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "KML projection");
    auto const& state = *source->opened; state.check();
    auto first = range ? range->first_row : 0; auto count = range ? range->row_count : state.storage->features.info.rows;
    if (range) {
      require_header(*range, "KML row range");
      if (!reserved_zero(range->reserved, std::size(range->reserved))) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "KML row range");
    }
    if (first > state.storage->features.info.rows || count > state.storage->features.info.rows - first ||
        (projection->column_count == 0) != (projection->columns == nullptr) || projection->column_count > state.columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML projection or row range");
    auto* native = static_cast<NativeContextState*>(source->context->native_state());
    auto scope = native->primary_scope(); auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    if (count > native->maximum_rows()) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "KML rows exceed context extent");
    auto input = projection->input_id.size ? text(projection->input_id, "KML input identity") : state.path + ":" + state.layer;
    auto domain = projection->row_domain_name.size ? text(projection->row_domain_name, "KML row domain") : input;
    SourceTableMetadata selected; selected.path = state.path; selected.paths = {state.path};
    selected.row_range = true; selected.dataset_row_count = state.storage->features.info.rows; selected.first_source_row = first;
    std::vector<kml::ColumnRequest> requests;
    auto bytes = static_cast<std::uint8_t const*>(state.storage->bytes.data());
    for (std::uint64_t i = 0; i < projection->column_count; ++i) {
      auto name = text(projection->columns[i], "KML projected field");
      auto field = std::find_if(state.columns.begin(), state.columns.end(), [&](auto const& c) { return c.name == name; });
      if (field == state.columns.end()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML projected field is absent");
      if (field->geometry) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "KML geometry has no raw byte representation");
      if (std::any_of(selected.columns.begin(), selected.columns.end(), [&](auto const& c) { return c.name == name; }))
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "KML duplicate projected field");
      auto id = state.field_ids[field - state.columns.begin()];
      requests.push_back({id, field->logical_type});
      selected.columns.push_back(*field);
    }
    auto columns = kml::columns(bytes, state.storage->features, first, count, requests, stream, native->input_resource());
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> decoded;
    std::unique_ptr<rmm::device_buffer> rejected, rejection_summary;
    cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    if (wants) {
      auto id = *static_cast<cugeo_geometry_cuda_geometry_identity const*>(identity);
      if (id.srid != 4326) throw StatusError(CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, "KML source CRS is longitude/latitude SRID 4326");
      auto wkb = kml::wkb(bytes, state.storage->features, first, count, stream, native->input_resource(), admit);
      auto desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
      desc.kind = kind; desc.flags = CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64; desc.rows = count;
      desc.payload = static_cast<std::uint8_t const*>(wkb.chars.data()); desc.payload_bytes = wkb.chars.size();
      desc.offsets = static_cast<std::int32_t const*>(wkb.offsets.data()); desc.offsets_bytes = wkb.offsets.size();
      desc.validity = static_cast<std::uint8_t const*>(wkb.validity.data()); desc.validity_bytes = (count + 7) / 8;
      desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP; desc.identity = id;
      desc.cuda_context = native->cuda_context(); desc.producer_stream = native->execution_stream(); desc.device_ordinal = native->device_ordinal();
      void* raw{}; auto decode_diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
      WkbRejections wkb_rejections;
      cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
      if (admit) raw = decode_wkb_admitted(*native, desc, &info, wkb_rejections);
      else status = runtime_context_decode_wkb_device(source->context, &desc, 0,
          nullptr, &raw, &info, &decode_diag);
      decoded = Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release>{static_cast<cugeo_geometry_cuda_geometry*>(raw)};
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, decode_diag.message);
      if (admit) {
        kml::rejection_codes(wkb.rejected,
            wkb_rejections.mask ? static_cast<std::uint8_t const*>(wkb_rejections.mask->data()) : nullptr,
            stream, native->input_resource());
        rejected = std::make_unique<rmm::device_buffer>(std::move(wkb.rejected));
        rejection_summary = enqueue_rejected_rows(*native, *rejected, count, 1, true, 0, stream);
      }
    }
    auto table = source_columns_table(source->context, *native, std::move(selected), input, domain, std::move(columns), count, stream);
    auto flagged = complete_rejected_rows(rejection_summary.get(), stream, true);
    state.check();
    if (flagged.rows) rejections.hold(*source->context, std::move(rejected), count, flagged,
        static_cast<cugeo_geometry_cudf_status>(flagged.first_status),
        "KML geometry " + state.path + ":" + state.layer, CUGEO_GEOMETRY_CUDF_REJECTION_NATIVE_STATUS);
    scope.finish();
    table.publish(output);
    if (wants) { std::memcpy(geometry_info, &info, sizeof(info)); decoded.publish(geometry); }
    if (admit) rejections.publish(*geometry_rejections);
  });
}
}
