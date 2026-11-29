// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_bound_field_resolver.hpp"

#include "api_boundary.hpp"
#include "native_table_state.hpp"

#include <cudf/types.hpp>

namespace cugeo::geometry::cudf::detail {
namespace {

bool ordinary_coherent(void const* opaque, std::size_t ordinal,
                       ColumnPreflight const& metadata) noexcept {
  if (opaque == nullptr) return false;
  auto const& state = *static_cast<NativeTableState const*>(opaque);
  auto const& fields = state.fields();
  if (ordinal >= fields.size()) return false;
  auto const& field = fields[ordinal];
  if (field.storage_released || field.decoded) return false;
  if (field.field_id != metadata.field_id ||
      field.logical_type != metadata.logical_type ||
      field.nullable != metadata.nullable || field.null_count > metadata.row_count ||
      field.view.size() < 0 ||
      static_cast<std::uint64_t>(field.view.size()) != metadata.row_count) {
    return false;
  }
  switch (metadata.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
      return field.view.type().id() == ::cudf::type_id::BOOL8;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      return field.view.type().id() == ::cudf::type_id::INT32;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
      return field.view.type().id() == ::cudf::type_id::INT64;
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      return field.view.type().id() == ::cudf::type_id::FLOAT64;
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      return metadata.decimal_precision >= 1 &&
             metadata.decimal_precision <= 38 &&
             metadata.decimal_scale >= 0 &&
             metadata.decimal_scale <= metadata.decimal_precision &&
             field.view.type().id() ==
                 decimal_type_id(metadata.decimal_precision) &&
             field.view.type().scale() == -metadata.decimal_scale;
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      return (metadata.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND &&
              field.view.type().id() == ::cudf::type_id::TIMESTAMP_MILLISECONDS) ||
             (metadata.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND &&
              field.view.type().id() == ::cudf::type_id::TIMESTAMP_MICROSECONDS);
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
      return field.view.type().id() == ::cudf::type_id::TIMESTAMP_DAYS;
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      // Counts of the declared unit: raw INT64 or the exact cudf duration
      // (a materialized host column), as the result side accepts.
      return field.view.type().id() == ::cudf::type_id::INT64 ||
             (metadata.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND &&
              field.view.type().id() == ::cudf::type_id::DURATION_MILLISECONDS) ||
             (metadata.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND &&
              field.view.type().id() == ::cudf::type_id::DURATION_MICROSECONDS);
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
      return field.view.type().id() == ::cudf::type_id::STRING;
    default: return false;
  }
}

bool geometry_evidence(void const* opaque, std::size_t ordinal,
                       VerifiedGeometryFacts* output) noexcept {
  if (opaque == nullptr || output == nullptr) return false;
  auto const& state = *static_cast<NativeTableState const*>(opaque);
  auto const fields = state.verified_geometries();
  if (ordinal >= fields.size()) return false;
  *output = fields[ordinal].facts;
  return true;
}

constexpr BindingNativeOps kRealBindingOps{ordinary_coherent,
                                            geometry_evidence};

}

BindingNativeOps const& real_binding_native_ops() noexcept {
  return kRealBindingOps;
}

ResolvedNativeField resolve_native_bound_field(
    ProgramTableBinding const& binding, std::size_t read_index,
    std::size_t mapping_index) {
  auto const reads = binding.reads();
  auto const mappings = binding.fields_for_read(read_index);
  if (read_index >= reads.size() || mapping_index >= mappings.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "native bound field index");
  }
  auto const& read = reads[read_index];
  auto const inputs = binding.inputs();
  if (read.input_index >= inputs.size() || inputs[read.input_index].table == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native bound input index");
  }
  auto* opaque = inputs[read.input_index].table->native_state();
  if (opaque == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native bound table state");
  }
  auto const& state = *static_cast<NativeTableState const*>(opaque);
  auto const& mapping = mappings[mapping_index];
  auto resolved = resolve_native_bound_field_parts(mapping, state.fields(),
                                                   state.verified_geometries());
  if (resolved.kind == BoundFieldKind::geometry) {
    resolved.rejections = state.geometry_rejections(mapping.table_field_ordinal);
  }
  return resolved;
}

ResolvedNativeField resolve_native_bound_field_parts(
    BoundFieldMapping const& mapping,
    std::span<NativeOrdinaryField const> ordinary_fields,
    std::span<VerifiedGeometryField const> geometry_fields) {
  if (mapping.kind == BoundFieldKind::ordinary) {
    if (mapping.table_field_ordinal >= ordinary_fields.size() ||
        ordinary_fields[mapping.table_field_ordinal].storage_released ||
        ordinary_fields[mapping.table_field_ordinal].decoded) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native ordinary field index");
    }
    return {mapping.kind, &ordinary_fields[mapping.table_field_ordinal].view,
            nullptr, 0};
  }
  if (mapping.kind == BoundFieldKind::geometry) {
    if (mapping.table_field_ordinal >= geometry_fields.size() ||
        geometry_fields[mapping.table_field_ordinal].borrowed_provider_token == 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native geometry field index");
    }
    auto const& field = geometry_fields[mapping.table_field_ordinal];
    return {mapping.kind, nullptr, &field.facts, field.borrowed_provider_token};
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native bound field kind");
}

}
