// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>

namespace cugeo::geometry::cudf::detail {

// Provider-independent evidence retained after an adapter has reconciled the
// caller's copied descriptor with immutable provider object information.
struct VerifiedGeometryFacts final {
  std::size_t geometry_ordinal{};
  std::uint32_t field_id{};
  std::uint32_t logical_type{};
  bool nullable{};
  std::uint32_t layout{};
  cugeo_geometry_cudf_digest256 type_digest{};
  std::uint32_t observed_family_mask{};
  std::uint32_t observed_axes{};
  std::uint32_t normalized_family_mask{};
  std::uint32_t normalized_axes{};
  std::int32_t srid{};
  std::uint64_t rows{};
  std::uint32_t provider_object_kind{};
  std::uint64_t provider_object_version{};
  cugeo_geometry_cudf_digest256 provider_identity{};
  cugeo_geometry_cudf_digest256 qualification_identity{};
  cugeo_geometry_cudf_identity geometry_version{};
  cugeo_geometry_cudf_identity geometry_owner{};
  cugeo_geometry_cudf_identity row_domain_version{};
  cugeo_geometry_cudf_identity row_domain_owner{};
  std::uintptr_t storage_owner_handle{};
  bool per_value_srid{};
};

// The provider token is deliberately separated from copyable evidence. Pure
// program/table binding receives VerifiedGeometryFacts only; the native
// resolver may borrow this token while the adapter lease remains alive.
struct VerifiedGeometryField final {
  VerifiedGeometryFacts facts;
  std::uintptr_t borrowed_provider_token{};
};

// Owns the provider-specific retains behind a generic lifetime boundary.
class GeometryAdapterLease {
 public:
  GeometryAdapterLease(GeometryAdapterLease const&) = delete;
  GeometryAdapterLease& operator=(GeometryAdapterLease const&) = delete;
  virtual ~GeometryAdapterLease() noexcept = default;
  [[nodiscard]] virtual std::size_t retained_object_count() const noexcept = 0;

 protected:
  GeometryAdapterLease() = default;
};

struct VerifiedGeometrySet final {
  explicit VerifiedGeometrySet(std::pmr::memory_resource* resource)
      : fields(resource) {}
  std::pmr::vector<VerifiedGeometryField> fields;
  std::unique_ptr<GeometryAdapterLease> lease;
};

}
