// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "native_context_state.hpp"
#include "cugeo_geometry_cuda_table_adapter.hpp"
#include "table_native_ops.hpp"
#include "table_validation.hpp"
#include "verified_geometry.hpp"

#include <memory>
#include <span>
#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Validate the original immutable map span before a query-resource copy reads
// it. Uses ordinary table pointer admission; no allocation or synchronization.
[[nodiscard]] void const* geometry_occurrence_storage(
    NativeContextState const&, cugeo_geometry_cudf_context_info const&, void const*,
    std::uint64_t offset, std::uint64_t rows);

struct NativeTableAdmissionEvidence final {
  std::uint64_t external_device_bytes{};
  std::uint64_t unique_external_allocations{};
  std::uint64_t unique_producers{};
  std::uint64_t private_events{};
  std::uint64_t retained_geometries{};
};

struct NativeTableAdmissionRetirementTelemetry final {
  std::uint64_t calls{};
  std::uint64_t errors{};
  std::uint64_t error_mask{};
};

[[nodiscard]] NativeTableAdmissionRetirementTelemetry
native_table_admission_retirement_telemetry() noexcept;
void reset_native_table_admission_retirement_telemetry() noexcept;

class NativeTableAdmission final {
 public:
  NativeTableAdmission(NativeTableAdmission const&) = delete;
  NativeTableAdmission& operator=(NativeTableAdmission const&) = delete;
  ~NativeTableAdmission() noexcept;

  [[nodiscard]] NativeTableAdmissionEvidence evidence() const noexcept;
  [[nodiscard]] TablePreflight const& snapshot() const noexcept {
    return snapshot_;
  }
  [[nodiscard]] NativeContextState& context() const noexcept {
    return *context_;
  }
  [[nodiscard]] std::span<external_input_allocation const>
  external_allocations() const noexcept {
    return external_allocations_;
  }
  [[nodiscard]] std::span<VerifiedGeometryField const>
  verified_geometries() const noexcept {
    return verified_geometries_;
  }

  // Called exactly once after F3 has completed content validation while holding
  // the context validation lease. External and native-owned bytes enter one
  // atomic persistent-input transaction.
  void finalize_input(std::uint64_t owned_device_bytes);

 private:
  friend std::unique_ptr<NativeTableAdmission> admit_native_table(
      cugeo_geometry_cudf_context_info const&, NativeContextState&, TablePreflight const&,
      TableNativeOps const&, CugeoGeometryCudaAdapterOps const&);
  friend std::unique_ptr<NativeTableAdmission> prepare_native_table(
      cugeo_geometry_cudf_context_info const&, NativeContextState&, TablePreflight const&,
      TableNativeOps const&, CugeoGeometryCudaAdapterOps const&);

  NativeTableAdmission(NativeContextState& context, TableNativeOps const& ops,
                       TablePreflight const& snapshot);

  NativeContextState* context_{};
  TableNativeOps const* ops_{};
  TablePreflight snapshot_;
  std::vector<external_input_allocation> external_allocations_;
  std::vector<external_input_allocation> charged_external_allocations_;
  std::vector<cugeo_geometry_cudf_external_owner*> external_owners_;
  std::vector<CUevent> private_events_;
  std::pmr::vector<VerifiedGeometryField> verified_geometries_;
  std::unique_ptr<GeometryAdapterLease> geometry_lease_;
  std::unique_ptr<persistent_input_reservation> input_reservation_;
  std::uint64_t unique_producers_{};
};

[[nodiscard]] std::unique_ptr<NativeTableAdmission> admit_native_table(
    cugeo_geometry_cudf_context_info const& context_info, NativeContextState& context,
    TablePreflight const& preflight,
    TableNativeOps const& ops = real_table_native_ops(),
    CugeoGeometryCudaAdapterOps const& spatial_ops =
        real_cugeo_geometry_cuda_adapter_ops());

[[nodiscard]] std::unique_ptr<NativeTableAdmission> prepare_native_table(
    cugeo_geometry_cudf_context_info const& context_info, NativeContextState& context,
    TablePreflight const& preflight,
    TableNativeOps const& ops = real_table_native_ops(),
    CugeoGeometryCudaAdapterOps const& spatial_ops =
        real_cugeo_geometry_cuda_adapter_ops());

}
