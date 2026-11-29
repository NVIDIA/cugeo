// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "date_trunc.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct ProgramExecutionTextRange final {
  std::size_t offset{};
  std::size_t size{};
};

struct ProgramExecutionValue final {
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  cugeo_geometry_cudf_digest256 type_digest{};
};

struct ProgramExecutionParameter final {
  std::size_t operation_index{};
  std::uint64_t occurrence_id{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  ProgramExecutionTextRange name{};
};

struct ProgramExecutionField final {
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  ProgramExecutionTextRange name{};
  cugeo_geometry_cudf_digest256 type_digest{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  // A GEOMETRY_GEOARROW field's declared type (cugeo_geometry_cudf_geometry_type; 0: the
  // rows decide), a GEOMETRY_GEOARROW_OR_WKB field's MultiLineString or
  // MultiPolygon type (never 0); 0 for every other layout.
  std::uint32_t geometry_type{};
  std::int32_t srid{};
  // cugeo_geometry_cudf_program_field.srid_source.
  std::uint32_t srid_source{};
  std::uint32_t geometry_crs_state{CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE};
};

// Whether result metadata takes its uniform SRID from non-NULL rows. Geometry
// EWKB keeps DECLARED field metadata while its unknown CRS leaves that label
// open; a Geography of unknown CRS names no field CRS.
[[nodiscard]] constexpr bool result_srid_from_rows(ProgramExecutionField const& field) noexcept {
  return field.srid_source == CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS ||
         (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
          field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR && field.srid == 0 &&
          field.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL);
}

struct ProgramExecutionOperation final {
  std::uint32_t stage_id{};
  std::uint32_t operation_index{};
  std::uint32_t operation_kind{};
  std::uint32_t semantic_kind{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t value_valid{};
  std::uint64_t value_bits{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  cugeo_geometry_cudf_digest256 type_digest{};
  ProgramExecutionTextRange semantic_name{};
  ProgramExecutionTextRange semantic_detail{};
  std::uint32_t output_boundary_id{};
  std::uint64_t subject_id{};
  std::uint64_t input0{};
  std::uint64_t input1{};
  std::uint64_t input2{};
  std::uint32_t domain{};
  std::uint32_t ordering{};
  std::uint32_t row_behavior{};
  cugeo_geometry_cudf_digest256 semantic_digest{};
  std::size_t parameter_index{};
};

// Validated, pointer-free handoff for the later cugeo-geometry-cuda literal
// materializer. WKT bytes are owned by ProgramExecutionSchema; family, axes,
// and SRID have already been cross-checked against the WKT and type digest.
struct ProgramGeometryLiteral final {
  std::size_t operation_index{};
  std::uint64_t occurrence_id{};
  std::uint32_t family_mask{};
  std::uint32_t axes{};
  std::int32_t srid{};
  cugeo_geometry_cudf_digest256 type_digest{};
  ProgramExecutionTextRange wkt{};
};

struct ProgramDateTrunc final {
  std::size_t operation_index{};
  std::size_t unit_operation_index{};
  std::size_t timestamp_operation_index{};
  DateTruncOperation operation{};
};

struct ProgramExecutionResult final {
  std::size_t operation_index{};
  std::uint32_t shape{};
  std::uint32_t boundary_kind{};
  std::uint32_t boundary_ordering{};
  std::uint32_t domain_kind{};
  std::uint32_t row_identity_kind{};
  std::uint64_t domain0{};
  std::uint64_t domain1{};
  std::uint64_t domain2{};
  std::uint64_t row_identity0{};
  std::uint64_t row_identity1{};
  std::uint64_t row_identity2{};
  std::uint64_t source_subject_id{};
  std::uint32_t source_kind{};
  std::uint32_t row_behavior{};
  std::uint32_t null_conversion{};
  ProgramExecutionValue scalar_value{};
  ProgramExecutionTextRange multiplicity{};
  ProgramExecutionTextRange ordering{};
  ProgramExecutionTextRange restoration{};
};

// Immutable, pointer-free execution metadata copied once from a validated
// physical program. All text is addressed through ranges in the private PMR
// arena; no caller descriptor pointer survives construction.
class ProgramExecutionSchema final {
 public:
  ProgramExecutionSchema(std::pmr::memory_resource* resource,
                         cugeo_geometry_cudf_program_desc const& descriptor);

  [[nodiscard]] std::span<ProgramExecutionParameter const> parameters() const noexcept {
    return parameters_;
  }
  [[nodiscard]] std::span<ProgramExecutionField const> result_fields() const noexcept {
    return result_fields_;
  }
  [[nodiscard]] std::span<ProgramExecutionOperation const> operations() const noexcept {
    return operations_;
  }
  [[nodiscard]] std::span<ProgramGeometryLiteral const> geometry_literals() const noexcept {
    return geometry_literals_;
  }
  [[nodiscard]] std::span<ProgramDateTrunc const>
  date_trunc_calls() const noexcept {
    return date_trunc_calls_;
  }
  [[nodiscard]] ProgramExecutionResult const& result() const noexcept { return result_; }
  [[nodiscard]] cugeo_geometry_cudf_digest256 const& result_contract_digest() const noexcept {
    return result_contract_digest_;
  }
  [[nodiscard]] cugeo_geometry_cudf_digest256 const& physical_program_seal() const noexcept {
    return physical_program_seal_;
  }
  [[nodiscard]] std::span<std::uint8_t const> text(
      ProgramExecutionTextRange range) const noexcept;

 private:
  ProgramExecutionTextRange append(cugeo_geometry_cudf_bytes value);

  std::pmr::vector<ProgramExecutionParameter> parameters_;
  std::pmr::vector<ProgramExecutionField> result_fields_;
  std::pmr::vector<ProgramExecutionOperation> operations_;
  std::pmr::vector<ProgramGeometryLiteral> geometry_literals_;
  std::pmr::vector<ProgramDateTrunc> date_trunc_calls_;
  std::pmr::vector<std::uint8_t> text_;
  ProgramExecutionResult result_{};
  cugeo_geometry_cudf_digest256 result_contract_digest_{};
  cugeo_geometry_cudf_digest256 physical_program_seal_{};
};

}
