// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "geopackage_decode.hpp"
#include "decode_rejections.hpp"
#include "context_core.hpp"
#include "native_context_state.hpp"
#include "process_identity.hpp"
#include "ref_counted.hpp"
#include "runtime_bridge.hpp"
#include "source_columns_table.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iostream>

namespace cugeo::geometry::cudf::detail {
namespace {
template<class Work> cugeo_geometry_cudf_status gpkg_boundary(cugeo_geometry_cudf_diagnostic* diagnostic, Work&& work) noexcept {
  return boundary(diagnostic, [&] {
    try { work(); }
    catch (gpkg::Error const& error) {
      throw StatusError(error.code == gpkg::Fault::unsupported ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_IO_ERROR, error.what());
    }
    catch (std::invalid_argument const&) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoPackage catalog integer"); }
    catch (std::out_of_range const&) { throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoPackage catalog integer extent"); }
    catch (rmm::out_of_memory const&) { throw; }
    catch (HostAllocationFailed const&) { throw; }
    catch (std::bad_alloc const&) { throw HostAllocationFailed("GeoPackage host metadata allocation"); }
  });
}
std::string text(cugeo_geometry_cudf_bytes value, char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_PROGRAM_TEXT_BYTES, true, subject);
  std::string result(reinterpret_cast<char const*>(value.data), value.size);
  if (result.find('\0') != result.npos) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, subject);
  return result;
}
struct Opened {
  std::string path, layer;
  gpkg::File file;
  gpkg::Plan plan;
  std::vector<SourceColumnMetadata> columns;
  Opened(std::string name, std::string selected) : path(std::move(name)), layer(std::move(selected)), file(path), plan(file.plan(layer)) {
    for (std::size_t i = 0; i < plan.names.size(); ++i) {
      SourceColumnMetadata c; c.name = plan.names[i]; c.nullable = int(i) != plan.primary_key;
      auto type = plan.types[i];
      c.source_type = type == 1 ? CUGEO_GEOMETRY_CUDF_SOURCE_INT64 : type == 2 ? CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64 : type == 3 ? CUGEO_GEOMETRY_CUDF_SOURCE_TEXT : type == 4 ? CUGEO_GEOMETRY_CUDF_SOURCE_BINARY : CUGEO_GEOMETRY_CUDF_SOURCE_OTHER;
      c.logical_type = type == 1 ? CUGEO_GEOMETRY_CUDF_TYPE_INT64 : type == 2 ? CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 : type == 3 ? CUGEO_GEOMETRY_CUDF_TYPE_TEXT : type == 4 ? CUGEO_GEOMETRY_CUDF_TYPE_BINARY : CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
      if (int(i) == plan.geometry) {
        c.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY; c.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
        c.geometry = true; c.geometry_family_mask = plan.families;
        c.geometry_axes = plan.axes; c.geometry_srid = plan.authority_srid;
        c.geometry_encoding = "GeoPackage"; c.geometry_crs = plan.crs_defined ? plan.crs : std::string{};
        c.geometry_crs_format = plan.crs_defined ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_WKT : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_NONE;
        c.geometry_edges = CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR;
        c.geometry_crs_state = plan.crs_defined ? CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER : CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
        if (!plan.families || plan.axes != CUGEO_GEOMETRY_CUDF_AXES_XY || (plan.crs_defined && !plan.authority_srid)) { c.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_OTHER; c.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE; }
      }
      c.type_digest = source_type_digest(c); columns.push_back(std::move(c));
    }
  }
};
}
}
struct cugeo_geometry_cudf_geopackage_source final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_context* context;
  std::uint64_t creator_pid;
  std::unique_ptr<cugeo::geometry::cudf::detail::Opened> opened;
  cugeo_geometry_cudf_geopackage_source(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* owner,
                        std::unique_ptr<cugeo::geometry::cudf::detail::Opened> state)
      : RefCounted(resource), context(owner), creator_pid(cugeo::geometry::cudf::detail::current_process_id()), opened(std::move(state)) { context->retain(); }
  std::pmr::memory_resource* resource_for_destroy() const noexcept { return resource(); }
  void destroy() noexcept override { auto* owner = context; cugeo::geometry::cudf::detail::destroy_object(this); owner->release(); }
};
namespace cugeo::geometry::cudf::detail {
cugeo_geometry_cudf_status runtime_geopackage_source_open(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_geopackage_source_desc const* desc,
    cugeo_geometry_cudf_geopackage_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return gpkg_boundary(diagnostic, [&] {
    if (!context || !desc || !output || context->creator_pid() != current_process_id()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage source open");
    require_header(*desc, "GeoPackage descriptor");
    if (!reserved_zero(desc->reserved, std::size(desc->reserved))) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "GeoPackage descriptor");
    if (!context->native_state()) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "GeoPackage native context");
    auto start = std::chrono::steady_clock::now();
    auto state = std::make_unique<Opened>(text(desc->path, "GeoPackage path"), text(desc->layer, "GeoPackage exact layer"));
    if (auto profile = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE"); profile && std::string(profile) == "1")
      std::cerr << "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"geopackage_open\",\"planning_ms\":"
        << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
        << ",\"planning_bytes\":" << state->plan.planning_bytes << "}\n";
    *output = allocate_object<cugeo_geometry_cudf_geopackage_source>(context->memory_resource(), context, std::move(state));
  });
}
void runtime_geopackage_source_retain(cugeo_geometry_cudf_geopackage_source* source) noexcept { if (source && source->creator_pid == current_process_id()) source->retain(); }
void runtime_geopackage_source_release(cugeo_geometry_cudf_geopackage_source* source) noexcept { if (source && source->creator_pid == current_process_id()) source->release(); }
cugeo_geometry_cudf_status runtime_geopackage_source_get_info(cugeo_geometry_cudf_geopackage_source* source, cugeo_geometry_cudf_geopackage_source_info* out, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return gpkg_boundary(diagnostic, [&] {
    if (!source || !out || source->creator_pid != current_process_id()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage source info");
    auto const& state = *source->opened; state.file.unchanged();
    out->row_count = state.plan.rows.size(); out->column_count = state.columns.size(); out->record_bytes = state.plan.payload_bytes;
    out->family_mask = state.plan.families; out->axes = state.plan.axes;
    out->source_srs_id = state.plan.srid; out->srid = state.plan.authority_srid;
    out->path = borrowed_bytes(state.path); out->layer = borrowed_bytes(state.layer); out->crs = borrowed_bytes(state.plan.crs);
  });
}
cugeo_geometry_cudf_status runtime_geopackage_source_get_column_info(cugeo_geometry_cudf_geopackage_source* source, std::uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* out, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return gpkg_boundary(diagnostic, [&] {
    if (!source || !out || source->creator_pid != current_process_id() || ordinal >= source->opened->columns.size()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage source column");
    source->opened->file.unchanged(); write_source_column_info(source->opened->columns[ordinal], ordinal, out);
  });
}
cugeo_geometry_cudf_status runtime_geopackage_source_read(cugeo_geometry_cudf_geopackage_source* source, cugeo_geometry_cudf_parquet_projection const* projection,
    cugeo_geometry_cudf_parquet_row_range const* range, std::uint32_t kind, void const* identity,
    cugeo_geometry_cudf_decode_options geometry_options, cugeo_geometry_cudf_decode_rejections* geometry_rejections, cugeo_geometry_cudf_table** output,
    void** geometry, void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return gpkg_boundary(diagnostic, [&] {
    if (!source || !projection || !output || source->creator_pid != current_process_id()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage source read");
    bool wants = geometry != nullptr;
    if (wants != (identity != nullptr) || wants != (geometry_info != nullptr) || (!wants && kind)) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage geometry request");
    auto const admit = admit_rejected(geometry_options, geometry_rejections, "GeoPackage geometry decode");
    if (admit && !wants) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage rejection admission requires geometry");
    PendingRejections rejections;
    require_header(*projection, "GeoPackage projection");
    if (!reserved_zero(projection->reserved, std::size(projection->reserved))) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "GeoPackage projection");
    auto& state = *source->opened; state.file.unchanged();
    auto first = range ? range->first_row : 0, count = range ? range->row_count : state.plan.rows.size();
    if (range) { require_header(*range, "GeoPackage row range"); if (!reserved_zero(range->reserved, std::size(range->reserved))) throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "GeoPackage row range"); }
    if (first > state.plan.rows.size() || count > state.plan.rows.size() - first ||
        (projection->column_count == 0) != (projection->columns == nullptr) || projection->column_count > state.columns.size()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage projection or row range");
    auto* native = static_cast<NativeContextState*>(source->context->native_state());
    auto scope = native->primary_scope(); auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    if (count > native->maximum_rows()) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoPackage context row extent");
    auto input = projection->input_id.size ? text(projection->input_id, "GeoPackage input identity") : state.path + ":" + state.layer;
    auto domain = projection->row_domain_name.size ? text(projection->row_domain_name, "GeoPackage row domain") : input;
    SourceTableMetadata selected; selected.path = state.path; selected.paths = {state.path}; selected.row_range = true; selected.dataset_row_count = state.plan.rows.size(); selected.first_source_row = first;
    std::vector<unsigned> requests;
    for (std::uint64_t i = 0; i < projection->column_count; ++i) {
      auto name = text(projection->columns[i], "GeoPackage projected field");
      auto field = std::find_if(state.columns.begin(), state.columns.end(), [&](auto const& c) { return c.name == name; });
      if (field == state.columns.end()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage field absent");
      if (field->geometry) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoPackage geometry has no raw source representation");
      auto index = static_cast<unsigned>(field - state.columns.begin());
      if (std::find(requests.begin(), requests.end(), index) != requests.end()) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeoPackage duplicate projected field");
      requests.push_back(index); selected.columns.push_back(*field);
    }
    cugeo_geometry_cuda_geometry_identity id{};
    if (wants) {
      std::memcpy(&id, identity, sizeof(id));
      if (!state.plan.families || state.plan.axes != CUGEO_GEOMETRY_CUDF_AXES_XY) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoPackage declared geometry family or axes");
      if (state.plan.crs_defined && !state.plan.authority_srid) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoPackage CRS has no EPSG authority supported by native geometry");
      if (id.srid != state.plan.authority_srid) throw StatusError(CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, "GeoPackage catalog authority differs from geometry identity");
    }
    gpkg::Decoded decoded;
    if (!requests.empty() || wants) decoded = gpkg::read(*source->context, *native, state.file, state.plan, first, count, requests, kind, wants ? &id : nullptr, admit, rejections);
    auto table = source_columns_table(source->context, *native, std::move(selected), input, domain, std::move(decoded.columns), count, stream);
    state.file.unchanged(); scope.finish(); table.publish(output);
    if (wants) { std::memcpy(geometry_info, &decoded.info, sizeof(decoded.info)); decoded.geometry.publish(geometry); }
    if (admit) rejections.publish(*geometry_rejections);
  });
}
}
