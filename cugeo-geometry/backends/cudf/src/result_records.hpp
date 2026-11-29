// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "result_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

enum class ResultStorageKind : std::uint32_t {
  borrowed_projection = 1,
  owned_columns = 2,
};

// A complete physical allocation. Logical column extents may be slices of this
// allocation; aliases must repeat this record exactly.
struct ResultAllocationView final {
  std::uint32_t residency{};
  std::uintptr_t allocation_base{};
  std::uint64_t allocation_bytes{};
  std::uintptr_t owner_key{};
};

// One logical output occurrence in result order. Repeated and aliased outputs
// intentionally remain separate here and may refer to the same allocation.
// Provenance is reconciled against ResultPlan here. The native adapter
// must construct it from resolve_native_bound_field and compare the resolved
// view's pointers/offsets before publication; these storage-independent records
// cannot authenticate a provider pointer by themselves.
struct ResultColumnPublication final {
  std::size_t read_index{};
  std::size_t input_index{};
  std::size_t source_field_offset{};
  std::size_t table_field_ordinal{};
  std::uint32_t source_field_id{};
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  cugeo_geometry_cudf_bytes field_name{};
  std::uint64_t row_count{};
  std::uintptr_t values{};
  std::uint64_t values_bytes{};
  std::uint64_t element_offset{};
  ResultAllocationView values_allocation{};
  std::uint32_t validity_encoding{};
  std::uintptr_t validity{};
  std::uint64_t validity_bytes{};
  std::uint64_t validity_bit_offset{};
  ResultAllocationView validity_allocation{};
  std::uintptr_t text_offsets{};
  std::uint64_t text_offsets_bytes{};
  ResultAllocationView text_offsets_allocation{};
  std::uintptr_t text_chars{};
  std::uint64_t text_chars_bytes{};
  ResultAllocationView text_chars_allocation{};
  // A GEOMETRY_GEOARROW column's type (cugeo_geometry_cudf_geometry_type), whose storage
  // `values` names as one extent of its allocation; 0 for every other
  // layout.
  std::uint32_t geometry_type{};
  // The SRID a row-derived geometry field publishes as uniform metadata.
  std::int32_t srid{};
};

struct ResultPublication final {
  ResultStorageKind storage{ResultStorageKind::borrowed_projection};
  std::uint32_t shape{};
  std::uint64_t row_count{};
  cugeo_geometry_cudf_result_contract_identity contract{};
  cugeo_geometry_cudf_identity result_version{};
  cugeo_geometry_cudf_identity result_owner{};
  cugeo_geometry_cudf_identity row_domain_version{};
  cugeo_geometry_cudf_identity row_domain_owner{};
  std::span<ResultColumnPublication const> columns{};
};

struct ResultIdentityOps final {
  cugeo_geometry_cudf_identity (*next)(void* state) noexcept{};
  void* state{};
};

struct ResultTextRange final {
  std::size_t offset{};
  std::size_t size{};
};

struct ResultColumnRecord final {
  std::size_t read_index{};
  std::size_t input_index{};
  std::size_t source_field_offset{};
  std::size_t table_field_ordinal{};
  std::uint32_t source_field_id{};
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  std::uint32_t nullable{};
  std::uint32_t layout{};
  ResultTextRange name{};
  std::uint64_t row_count{};
  std::uintptr_t values{};
  std::uint64_t values_bytes{};
  std::size_t values_allocation{};
  std::uint32_t validity_encoding{};
  std::uintptr_t validity{};
  std::uint64_t validity_bytes{};
  std::size_t validity_allocation{};
  cugeo_geometry_cudf_identity column_version{};
  cugeo_geometry_cudf_identity column_owner{};
  std::uintptr_t text_offsets{};
  std::uint64_t text_offsets_bytes{};
  std::size_t text_offsets_allocation{};
  std::uintptr_t text_chars{};
  std::uint64_t text_chars_bytes{};
  std::size_t text_chars_allocation{};
  std::int32_t decimal_precision{};
  std::int32_t decimal_scale{};
  std::uint32_t time_unit{};
  std::uint32_t timestamp_adjusted_to_utc{};
  cugeo_geometry_cudf_digest256 type_digest{};
  std::uint32_t geometry_type{};
  std::int32_t srid{};
  std::uint32_t geometry_crs_state{CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE};
  // The declared Multi type of GEOMETRY_GEOARROW_OR_WKB, independent of its published layout.
  std::uint32_t geometry_auto_type{};
};

struct ResultAllocationRecord final {
  std::uint32_t residency{};
  std::uintptr_t allocation_base{};
  std::uint64_t allocation_bytes{};
  std::uintptr_t owner_key{};
};

class ResultRecords final {
 public:
  ResultRecords(ResultRecords const&) = delete;
  ResultRecords& operator=(ResultRecords const&) = delete;
  ResultRecords(ResultRecords&&) = delete;
  ResultRecords& operator=(ResultRecords&&) = delete;

  [[nodiscard]] ResultStorageKind storage() const noexcept { return storage_; }
  [[nodiscard]] cugeo_geometry_cudf_result_info const& info() const noexcept { return info_; }
  [[nodiscard]] std::span<ResultColumnRecord const> columns() const noexcept {
    return columns_;
  }
  [[nodiscard]] std::span<ResultAllocationRecord const> allocations() const noexcept {
    return allocations_;
  }
  [[nodiscard]] std::span<std::uint8_t const> text(ResultTextRange range) const noexcept;
  // Restates column `index`'s published SRID (srid >= 0). A result stream
  // gives a batch it built before its row-derived fields' SRIDs
  // were agreed, whose rows of those fields are all NULL, the agreed SRIDs
  // before it publishes the batch.
  void restate_srid(std::size_t index, std::int32_t srid);

 private:
  friend std::unique_ptr<ResultRecords> build_result_records(
    ProgramExecutionSchema const&, ResultPlan const&,
    ResultPublication const&, std::pmr::memory_resource*,
    ResultIdentityOps const&);

  explicit ResultRecords(std::pmr::memory_resource* resource)
      : columns_(resource), allocations_(resource), text_(resource) {}

  ResultStorageKind storage_{ResultStorageKind::borrowed_projection};
  cugeo_geometry_cudf_result_info info_{};
  std::pmr::vector<ResultColumnRecord> columns_;
  std::pmr::vector<ResultAllocationRecord> allocations_;
  std::pmr::vector<std::uint8_t> text_;
};

// Pure CPU publication validation. The returned records contain no libcudf or
// CUDA ownership and are suitable for either the C++ provider or a future Rust
// provider to place behind the public handle.
[[nodiscard]] std::unique_ptr<ResultRecords> build_result_records(
  ProgramExecutionSchema const& schema, ResultPlan const& plan,
  ResultPublication const& publication, std::pmr::memory_resource* resource,
  ResultIdentityOps const& identities);

[[nodiscard]] ResultIdentityOps default_result_identity_ops() noexcept;

}
