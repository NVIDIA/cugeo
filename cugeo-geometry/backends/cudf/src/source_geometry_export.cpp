// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "vendored_nanoarrow.hpp"
#include "runtime_bridge.hpp"
#include "api_boundary.hpp"
#include "arrow_schema_metadata.hpp"
#include "context_core.hpp"
#include "cuda_failure.hpp"
#include "geometry_export.hpp"
#include "geoarrow_result_schema.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "process_identity.hpp"
#include "spatial_status.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {
struct ArrayNode {
  std::vector<std::vector<std::uint8_t>> storage;
  std::vector<void const*> buffers;
  std::vector<ArrowArray*> children;
  ~ArrayNode() {
    for (auto* child : children) {
      if (child->release) child->release(child);
      delete child;
    }
  }
};
struct Copy { void* host; void const* device; std::size_t bytes; };
ArrowArray host_array(ArrowSchema const& schema, ArrowArray const& array,
                      std::uint64_t payload, std::vector<Copy>& copies) {
  if (array.offset != 0 || array.dictionary != nullptr)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "source geometry Arrow extent");
  auto owner = std::make_unique<ArrayNode>();
  owner->storage.resize(array.n_buffers);
  owner->buffers.resize(array.n_buffers);
  owner->children.reserve(array.n_children);
  auto allocate = [&](std::size_t index, std::uint64_t size) {
    if (size == 0 || array.buffers[index] == nullptr) return;
    auto& bytes = owner->storage[index];
    bytes.resize(size);
    owner->buffers[index] = bytes.data();
    copies.push_back({bytes.data(), array.buffers[index], bytes.size()});
  };
  allocate(0, (array.length + 7) / 8);
  auto const format = std::string_view{schema.format};
  if (format == "g") allocate(1, array.length * sizeof(double));
  else if (format == "+L") allocate(1, (array.length + 1) * sizeof(std::int64_t));
  else if (format == "Z") {
    allocate(1, (array.length + 1) * sizeof(std::int64_t));
    allocate(2, payload);
  } else if (format != "+s") {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "source geometry Arrow format");
  }
  for (std::int64_t i = 0; i < array.n_children; ++i) {
    auto child = std::make_unique<ArrowArray>();
    *child = host_array(*schema.children[i], *array.children[i], payload, copies);
    owner->children.push_back(child.release());
  }
  auto output = array;
  output.buffers = owner->buffers.data();
  output.children = owner->children.data();
  output.release = [](ArrowArray* value) {
    if (!value || !value->release) return;
    delete static_cast<ArrayNode*>(value->private_data);
    value->release = nullptr;
  };
  output.private_data = owner.release();
  return output;
}
}

cugeo_geometry_cudf_status runtime_table_export_geometry_arrow(cugeo_geometry_cudf_table* table, std::uint64_t ordinal,
    void* schema_output, void* array_output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (table == nullptr || schema_output == nullptr || table->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "source geometry Arrow export");
    auto* state = static_cast<NativeTableState*>(table->native_state());
    auto const* source = state ? state->source_metadata() : nullptr;
    auto const* kept = state ? state->source_geometry(ordinal) : nullptr;
    if (source == nullptr || ordinal >= source->columns.size() || kept == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "retained source geometry column");
    auto const& meta = source->columns[ordinal];
    auto const family = meta.geometry_family_mask;
    auto const type = family == CUGEO_GEOMETRY_CUDF_FAMILY_POINT ? 1u : family == CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON ? 3u : 0u;
    if (meta.geometry_axes != CUGEO_GEOMETRY_CUDF_AXES_XY ||
        (family & ~(CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING |
                    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON)) != 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "source export requires XY Point, LineString or polygonal geometry");
    auto const& record = table->metadata().columns[ordinal];
    auto const& records = table->metadata();
    auto const name = std::span<std::uint8_t const>{records.text.data() + record.field_name.offset,
                                                   record.field_name.size};
    ArrowFieldMetadataSpec field{record.field_id, CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, meta.nullable, name,
        record.column_owner, record.column_version,
        type ? CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW : CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR,
        0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE, CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE,
        type, type ? meta.geometry_srid : 0, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION};
    ArrowSchemaMetadataPatch metadata{std::pmr::get_default_resource(), {&field, 1}};
    ArrowSchema generated{};
    generated.format = type ? geoarrow_top_format(type) : "Z";
    generated.flags = meta.nullable ? ARROW_FLAG_NULLABLE : 0;
    ArrowSchema* children[4]{};
    if (type) generated.n_children = make_geoarrow_schema_children(std::pmr::get_default_resource(), type, children);
    generated.children = children;
    ArrowSchema schema{};
    try {
      if (ArrowSchemaDeepCopy(&generated, &schema) != 0)
        throw HostAllocationFailed("source Arrow schema allocation failed");
    }
    catch (...) {
      if (schema.release) schema.release(&schema);
      free_geoarrow_schema_children(std::pmr::get_default_resource(), children, generated.n_children);
      throw;
    }
    free_geoarrow_schema_children(std::pmr::get_default_resource(), children, generated.n_children);
    struct ReleaseSchema { ArrowSchema& value; ~ReleaseSchema() { if (value.release) value.release(&value); } } release_schema{schema};
    auto const bytes = metadata.metadata(0);
    if (ArrowSchemaSetName(&schema, meta.name.c_str()) != 0 ||
        ArrowSchemaSetMetadata(&schema, bytes.data()) != 0)
      throw HostAllocationFailed("source Arrow metadata allocation failed");
    if (array_output != nullptr) {
      auto* native = static_cast<NativeContextState*>(table->context()->native_state());
      auto scope = native->primary_scope();
      cugeo::geometry::cudf_interop::geometry_export exported;
      run_geometry_export(exported, native->spatial_context(), kept->geometry(), type ? CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW : CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, type ? 0u : std::uint32_t{CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB}, 0, kept->info().rows, {}, type);
      std::vector<Copy> copies;
      auto array = host_array(exported.schema(), exported.array(), exported.info().payload_bytes, copies);
      struct ReleaseArray { ArrowArray& value; ~ReleaseArray() { if (value.release) value.release(&value); } } release_array{array};
      auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
      cugeo::geometry::cudf_interop::wait_on_unwind const drain{stream};
      for (auto const& copy : copies)
        require_cuda(cudaMemcpyAsync(copy.host, copy.device, copy.bytes, cudaMemcpyDeviceToHost, stream.get()),
                     "copy source geometry Arrow buffer");
      require_cuda(cudaStreamSynchronize(stream.get()), "complete source geometry Arrow export");
      scope.finish();
      *static_cast<ArrowArray*>(array_output) = array;
      array.release = nullptr;
    }
    *static_cast<ArrowSchema*>(schema_output) = schema;
    schema.release = nullptr;
  });
}
}
