// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "execution_binding.hpp"
#include "result_columns.hpp"
#include "result_plan.hpp"
#include "result_geoarrow.hpp"
#include "result_records.hpp"
#include "cugeo_geometry_cuda_table_adapter.hpp"
#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <cuda.h>
#include <cuda/stream_ref>
#include <cudf/table/table.hpp>
#include <rmm/device_buffer.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cudf {
class table_view;
}

namespace cugeo::geometry::cudf::detail {

struct NativeResultQuarantineClosure;
struct NativeResultRequest;
struct NativeResultOps;
class NativeResultState;
class NativeProjectionAuxiliary;

struct NativeProjectionSelection final {
  void* owner{};
  ::cudf::table_view const* view{};
};

class NativeProjectionAuxiliary final {
 public:
  NativeProjectionAuxiliary(NativeProjectionAuxiliary const&) = delete;
  NativeProjectionAuxiliary& operator=(NativeProjectionAuxiliary const&) = delete;
  ~NativeProjectionAuxiliary() noexcept;

  // Explicit retirement is used by NativeResultState after its completion
  // stream is synchronized. Failure leaves all leases and dependent masks live
  // so the complete auxiliary closure can be quarantined.
  [[nodiscard]] cugeo_geometry_cudf_status release_geometry_leases() noexcept;
  // Registers the context-level fail-closed action before a transformed stage
  // can submit work. Destruction with uncertain work invokes this callback and
  // retains the complete auxiliary closure rather than freeing in-flight
  // allocations, bindings, or reservations.
  void configure_work_quarantine(GeometryLeaseFailureCallback, void*);
  void mark_work_retired() noexcept;
  void mark_work_may_be_enqueued() noexcept;
  void adopt_query(query_reservation query, cugeo_geometry_cudf_context* context);
  [[nodiscard]] query_reservation& query();
  // Retains the query resource and its context beyond an auxiliary's teardown.
  // Dependent allocations must be destroyed before dropping the last anchor.
  [[nodiscard]] std::shared_ptr<void> query_owner() const noexcept;
  void adopt_binding(std::unique_ptr<ProgramTableBinding> binding);
  [[nodiscard]] ProgramTableBinding& binding();
  void publish_result(std::uint64_t export_device_ceiling_bytes);
  void adopt_result(std::unique_ptr<result_reservation> result);
  // Installs a preallocated transformed-stage owner without allocating. The
  // owner remains under the auxiliary through completion retirement, and is
  // retained with the complete closure when work retirement is uncertain.
  void adopt_deferred_work(void*, void (*)(void*) noexcept) noexcept;
  void adopt_columns(std::unique_ptr<ResultColumns> columns) noexcept;
  [[nodiscard]] ResultColumns* columns() noexcept;
  // Charges the adopted exports of the adopted columns to the query's
  // spatial budget: `before` and `after` are the CugeoGeometryCuda context's memory
  // around the execution and `growth` its peak growth. The charge then stays
  // with the closure: whatever unwinds or publishes it frees those exports
  // and retires exactly that charge before the query or result reservation
  // is released (retire_adopted_spatial).
  void charge_adopted_spatial(spatial_memory_info_snapshot const& before,
                              spatial_memory_info_snapshot const& after, std::uint64_t growth);

 private:
  friend std::unique_ptr<NativeResultState>
  build_native_transformed_table_result_owned(
      cugeo_geometry_cudf_context*, ProgramExecutionSchema const&, NativeResultRequest const&,
      ::cuda::stream_ref, std::pmr::memory_resource*, NativeResultOps const&,
      ResultIdentityOps const&, std::unique_ptr<NativeProjectionAuxiliary>);
  friend std::unique_ptr<NativeProjectionAuxiliary>
  make_native_projection_auxiliary();
  friend std::unique_ptr<NativeProjectionAuxiliary>
  make_native_projection_auxiliary_for_test(
      std::unique_ptr<GeometryRowStateLease>);
  struct Impl;
  NativeProjectionAuxiliary();
  std::unique_ptr<Impl> impl_;
};

// Retires a projection closure's work when a rejection unwinds past it: the
// query orders every operation on `stream`, so a successful synchronization
// proves nothing is in flight and the closure frees normally instead of
// quarantining the context. A failed synchronization leaves it unretired
// (quarantined). Declare it after the ownership it guards; it does nothing
// once that ownership was handed on or on a normal exit.
class RetireWorkOnUnwind final {
 public:
  RetireWorkOnUnwind(std::unique_ptr<NativeProjectionAuxiliary> const& ownership,
                     ::cuda::stream_ref stream) noexcept;
  RetireWorkOnUnwind(RetireWorkOnUnwind const&) = delete;
  RetireWorkOnUnwind& operator=(RetireWorkOnUnwind const&) = delete;
  ~RetireWorkOnUnwind() noexcept;

 private:
  std::unique_ptr<NativeProjectionAuxiliary> const& ownership_;
  ::cuda::stream_ref stream_;
  int exceptions_{};
};

// Allocates the complete pre-promotion transaction owner before query
// admission. The test helper adds a synthetic provider lease without running
// CUDA so failure-injection can verify the same retirement ordering.
[[nodiscard]] std::unique_ptr<NativeProjectionAuxiliary>
make_native_projection_auxiliary();
[[nodiscard]] std::unique_ptr<NativeProjectionAuxiliary>
make_native_projection_auxiliary_for_test(
    std::unique_ptr<GeometryRowStateLease> lease);

// Private, gather-independent portion of the relational seam. G4's checked
// gather adapter remains separate until a later physical executor composes the
// two state machines.
struct NativeResultOps final {
  void (*destroy_selection)(NativeProjectionSelection*) noexcept{};
  cugeo_geometry_cudf_status (*enter_context)(void*) noexcept{};
  cugeo_geometry_cudf_status (*leave_context)(void*) noexcept{};
  cugeo_geometry_cudf_status (*create_event)(void*, CUevent*) noexcept{};
  cugeo_geometry_cudf_status (*record_event)(void*, CUevent, ::cuda::stream_ref) noexcept{};
  cugeo_geometry_cudf_status (*synchronize)(void*, ::cuda::stream_ref) noexcept{};
  cugeo_geometry_cudf_status (*destroy_event)(void*, CUevent) noexcept{};
  void (*quarantine)(void*) noexcept{};
};

struct NativeResultRequest final {
  cugeo_geometry_cudf_result_contract_identity contract{};
  cugeo_geometry_cudf_identity result_version{};
  cugeo_geometry_cudf_identity result_owner{};
  cugeo_geometry_cudf_identity row_domain_version{};
  cugeo_geometry_cudf_identity row_domain_owner{};
};

struct NativeResultRetirementTelemetry final {
  std::uint64_t quarantined{};
  std::uint64_t synchronization_errors{};
  std::uint64_t event_errors{};
  std::uint64_t context_errors{};
  std::uint64_t geometry_lease_errors{};
  std::uint64_t spatial_retirement_errors{};
};

[[nodiscard]] NativeResultRetirementTelemetry
native_result_retirement_telemetry() noexcept;
// The next `count` result publications fail their host allocation with
// std::bad_alloc, as an exhausted host heap would.
void fail_result_publication_allocations_for_test(std::uint64_t count) noexcept;
void reset_native_result_retirement_telemetry() noexcept;

class NativeResultState final {
 public:
  NativeResultState(NativeResultState const&) = delete;
  NativeResultState& operator=(NativeResultState const&) = delete;
  ~NativeResultState() noexcept;

  [[nodiscard]] ResultRecords const& records() const noexcept {
    return *records_;
  }
  // ResultRecords::restate_srid, before the result is published.
  void restate_srid(std::size_t index, std::int32_t srid) {
    records_->restate_srid(index, srid);
  }
  [[nodiscard]] ProgramTableBinding const& binding() const noexcept {
    return *binding_;
  }
  [[nodiscard]] CUevent const& completion_event() const noexcept {
    return completion_event_;
  }
  [[nodiscard]] ::cuda::stream_ref execution_stream() const noexcept {
    return stream_;
  }
  [[nodiscard]] cugeo_geometry_cudf_table_view const& public_view() const noexcept {
    return public_view_;
  }
  // The buffers of each public column in order: a GEOMETRY_GEOARROW column's
  // GeoArrow buffers, a zero entry for every other column.
  [[nodiscard]] std::span<GeoArrowBuffers const> geoarrow_buffers() const noexcept {
    return geoarrow_buffers_;
  }
  [[nodiscard]] cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  [[nodiscard]] void* native_context() const noexcept { return native_context_; }
  // Private terminal libcudf bridge for Arrow publication. Equality may carry
  // null_count == -1 with a physical mask; callers must not feed this view to
  // arbitrary libcudf operators. The view never crosses the public C ABI.
  [[nodiscard]] ::cudf::table_view const& selected_table_view() const noexcept {
    return *selection_.view;
  }
  [[nodiscard]] std::unique_ptr<export_reservation> admit_export(
      std::uint64_t device_bytes) const;
  // Build-tree diagnostics use the coordinator's already-retained snapshot;
  // this does not add an installed result API or inspect libcudf internals.
  [[nodiscard]] result_telemetry memory_telemetry() const;

 private:
  friend std::unique_ptr<NativeResultState>
  build_native_transformed_table_result_owned(
      cugeo_geometry_cudf_context*, ProgramExecutionSchema const&, NativeResultRequest const&,
      ::cuda::stream_ref, std::pmr::memory_resource*, NativeResultOps const&,
      ResultIdentityOps const&, std::unique_ptr<NativeProjectionAuxiliary>);

  NativeResultState(cugeo_geometry_cudf_context* context, void* native_context,
                    ::cuda::stream_ref stream, NativeResultOps const& ops) noexcept;
  void publish_public_view();
  void record_completion();
  void quarantine_pending() noexcept;

  cugeo_geometry_cudf_context* context_{};
  void* native_context_{};
  ::cuda::stream_ref stream_;
  NativeResultOps ops_{};
  std::unique_ptr<ProgramTableBinding> binding_;
  std::unique_ptr<result_reservation> reservation_;
  std::unique_ptr<ResultRecords> records_;
  std::pmr::vector<cugeo_geometry_cudf_column_view> public_columns_;
  std::pmr::vector<GeoArrowBuffers> geoarrow_buffers_;
  cugeo_geometry_cudf_table_view public_view_{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view)};
  NativeProjectionSelection selection_{};
  std::unique_ptr<ResultColumns> columns_;
  std::unique_ptr<NativeProjectionAuxiliary> projection_auxiliary_;
  // The adopted export bytes charged to reservation_'s spatial budget.
  std::uint64_t spatial_charge_{};
  CUevent completion_event_{};
  bool event_live_{};
  bool abandoned_{};
  std::unique_ptr<NativeResultQuarantineClosure> quarantine_closure_;
};

// Publishes result columns that exactly match the terminal result schema:
// libcudf-owned columns, adopted CugeoGeometryCuda geometry exports and GeoArrow
// columns. The
// promoted auxiliary owns the binding, columns, query/result reservation, and
// failure-quarantine closure as one unit.
[[nodiscard]] std::unique_ptr<NativeResultState>
build_native_transformed_table_result_owned(
    cugeo_geometry_cudf_context*, ProgramExecutionSchema const&, NativeResultRequest const&,
    ::cuda::stream_ref, std::pmr::memory_resource*, NativeResultOps const&,
    ResultIdentityOps const&, std::unique_ptr<NativeProjectionAuxiliary>);

[[nodiscard]] NativeResultOps const& real_native_result_ops() noexcept;

}
