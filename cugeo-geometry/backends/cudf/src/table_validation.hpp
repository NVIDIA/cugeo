// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <unordered_map>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Indices into TablePreflight::text. The preflight retains no pointers into
// caller descriptor arrays or text. External resource addresses and opaque
// handles are copied as integer claims so later phases never reread a mutable
// descriptor after preflight.
struct TableTextIndex {
  std::size_t offset{};
  std::size_t size{};
};

struct CudaClaimPreflight {
  std::int32_t device_ordinal{};
  std::uint32_t producer_kind{};
  std::uintptr_t cuda_context{};
  std::uintptr_t producer_handle{};
  cugeo_geometry_cudf_identity context_identity{};
  cugeo_geometry_cudf_identity producer_identity{};
};

struct ValidityPreflight {
  std::uint32_t encoding{};
  std::uint64_t byte_length{};
  std::uint64_t bit_offset{};
  std::uint64_t required_bytes{};
  std::uintptr_t data_address{};
};

struct ColumnPreflight {
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  cugeo_geometry_cudf_digest256 type_digest{};
  bool nullable{};
  std::uint32_t residency{};
  std::uint32_t layout{};
  TableTextIndex field_name{};
  std::uint64_t row_count{};
  std::uint64_t values_bytes{};
  std::uintptr_t values_address{};
  std::uint32_t text_offset_width{};
  std::uint64_t text_offsets_bytes{};
  std::uintptr_t text_offsets_address{};
  std::uint64_t text_chars_bytes{};
  std::uintptr_t text_chars_address{};
  ValidityPreflight validity{};
  cugeo_geometry_cudf_identity column_version{};
  cugeo_geometry_cudf_identity column_owner{};
  std::uintptr_t storage_owner_handle{};
  bool has_cuda_claim{};
  CudaClaimPreflight cuda{};
  std::uint32_t wkb_declared_family_mask{};
};

struct GeometryPreflight {
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  bool nullable{};
  std::uint32_t layout{};
  TableTextIndex field_name{};
  cugeo_geometry_cudf_digest256 type_digest{};
  std::uint32_t family_mask{};
  std::uint32_t axes{};
  std::int32_t srid{};
  std::uint64_t row_count{};
  std::uintptr_t provider_object_handle{};
  std::uint32_t provider_object_kind{};
  std::uint64_t provider_object_version{};
  cugeo_geometry_cudf_digest256 provider_identity{};
  cugeo_geometry_cudf_digest256 qualification_identity{};
  cugeo_geometry_cudf_identity geometry_version{};
  cugeo_geometry_cudf_identity geometry_owner{};
  cugeo_geometry_cudf_identity row_domain_version{};
  cugeo_geometry_cudf_identity row_domain_owner{};
  std::uintptr_t storage_owner_handle{};
  CudaClaimPreflight cuda{};
  // The rows a decode admitted as NULL rows for a malformed record
  // (cugeo_geometry_cudf_provider_geometry_sidecar_desc::rejected): rejected_bytes is 0
  // without them, row_count with them.
  std::uintptr_t rejected_address{};
  std::uint64_t rejected_bytes{};
  cugeo_geometry_cudf_status rejection_status{CUGEO_GEOMETRY_CUDF_SUCCESS};
  cugeo_geometry_cudf_rejection_encoding rejection_encoding{CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM};
  TableTextIndex rejection_message{};
};

inline constexpr std::size_t kNoWkbSource = static_cast<std::size_t>(-1);

struct TableFieldIndexEntry {
  bool geometry{};
  std::size_t ordinal{};
  // A geometry entry decoded from a Binary column the table also carries
  // under the same field id: that column's ordinal.
  std::size_t wkb_source{kNoWkbSource};
};

struct TablePreflight {
  explicit TablePreflight(std::pmr::memory_resource* resource)
      : columns(resource), geometries(resource), field_index(resource), text(resource) {}
  TablePreflight(TablePreflight const& source,
                 std::pmr::memory_resource* resource)
      : input_id(source.input_id),
        row_domain_name(source.row_domain_name),
        row_count(source.row_count),
        table_version(source.table_version),
        table_owner(source.table_owner),
        row_domain_version(source.row_domain_version),
        row_domain_owner(source.row_domain_owner),
        total_value_bytes(source.total_value_bytes),
        total_required_validity_bytes(source.total_required_validity_bytes),
        columns(source.columns.begin(), source.columns.end(), resource),
        geometries(source.geometries.begin(), source.geometries.end(), resource),
        field_index(source.field_index, resource),
        text(source.text.begin(), source.text.end(), resource) {}

  TableTextIndex input_id{};
  TableTextIndex row_domain_name{};
  std::uint64_t row_count{};
  cugeo_geometry_cudf_identity table_version{};
  cugeo_geometry_cudf_identity table_owner{};
  cugeo_geometry_cudf_identity row_domain_version{};
  cugeo_geometry_cudf_identity row_domain_owner{};
  std::uint64_t total_value_bytes{};
  std::uint64_t total_required_validity_bytes{};
  std::pmr::vector<ColumnPreflight> columns;
  std::pmr::vector<GeometryPreflight> geometries;
  std::pmr::unordered_map<std::uint32_t, TableFieldIndexEntry> field_index;
  std::pmr::vector<std::uint8_t> text;
};

TablePreflight validate_table_preflight(cugeo_geometry_cudf_table_desc const& descriptor,
                                        std::pmr::memory_resource* resource);
TablePreflight validate_provider_spatial_table_preflight(
    cugeo_geometry_cudf_provider_spatial_table_desc const& descriptor,
    std::pmr::memory_resource* resource);

}
