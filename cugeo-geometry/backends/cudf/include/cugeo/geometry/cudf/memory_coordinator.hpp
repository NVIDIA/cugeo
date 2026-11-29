// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace cugeo::geometry::cudf {

// Numeric values are part of the native error contract. Append; never renumber.
enum class memory_error_code : std::uint32_t {
  invalid_configuration       = 1,
  arithmetic_overflow         = 2,
  capacity_exceeded           = 3,
  inactive_reservation        = 4,
  invalid_stage_transition    = 5,
  relational_envelope_exceeded = 6,
  spatial_envelope_exceeded   = 7,
  live_allocations            = 8,
  telemetry_mismatch          = 9,
  resource_initialization_failed = 10,
};

enum class memory_category : std::uint32_t {
  process_device = 0,
  query_external = 1,
  query_spatial = 2,
  query_relational = 3,
  process_pinned_host = 4,
  input_owned = 5,
  input_external = 6,
  result_spatial = 7,
  result_relational = 8,
  export_device = 9,
  count = 10,
};

enum class execution_stage : std::uint32_t {
  admitted = 0,
  input = 1,
  decode = 2,
  prune = 3,
  candidates = 4,
  exact_evaluation = 5,
  filter = 6,
  aggregate = 7,
  encode = 8,
  result = 9,
  completed = 10,
  cancelled = 11,
  count = 12,
};

enum class pinned_host_policy : std::uint32_t {
  disabled = 1,
  application_managed = 2,
  libcudf_default_pool = 3,
};

[[nodiscard]] std::string_view name(memory_error_code value) noexcept;
[[nodiscard]] std::string_view name(memory_category value) noexcept;
[[nodiscard]] std::string_view name(execution_stage value) noexcept;
[[nodiscard]] std::string_view name(pinned_host_policy value) noexcept;

class memory_error final : public std::runtime_error {
 public:
  memory_error(memory_error_code code,
               execution_stage stage,
               memory_category category,
               std::uint64_t requested_bytes,
               std::uint64_t available_bytes);

  [[nodiscard]] memory_error_code code() const noexcept { return code_; }
  [[nodiscard]] execution_stage stage() const noexcept { return stage_; }
  [[nodiscard]] memory_category category() const noexcept { return category_; }
  [[nodiscard]] std::uint64_t requested_bytes() const noexcept { return requested_bytes_; }
  [[nodiscard]] std::uint64_t available_bytes() const noexcept { return available_bytes_; }

 private:
  memory_error_code code_;
  execution_stage stage_;
  memory_category category_;
  std::uint64_t requested_bytes_;
  std::uint64_t available_bytes_;
};

// Device bytes participate in the composite device cap. Pinned-host bytes are a
// separately declared, process-lifetime bootstrap envelope and are never charged
// again to an individual query.
struct bootstrap_envelope {
  std::uint64_t device_cap_bytes{};
  std::uint64_t process_device_obligations_bytes{};
  pinned_host_policy pinned_host{pinned_host_policy::disabled};
  std::uint64_t pinned_host_reserved_bytes{};
  std::uint64_t pinned_host_limit_bytes{};
  // Persistent native-owned and external input residency share this cap.
  // These bytes also participate in device_cap_bytes.
  std::uint64_t input_device_limit_bytes{};
  // Simultaneous export allocations share this context-wide limit. An
  // execution's smaller export envelope remains a per-export limit.
  std::uint64_t export_device_limit_bytes{};
};

// One authoritative CUDA allocation. allocation_base/bytes describe the whole
// allocation returned by native pointer inspection, rather than just a column
// slice. owner_key identifies the retained physical-storage obligation. Aliases
// of one allocation must use the same owner key.
struct external_input_allocation {
  std::uintptr_t cuda_context{};
  std::uintptr_t allocation_base{};
  std::uint64_t allocation_bytes{};
  std::uintptr_t owner_key{};
};

struct persistent_input_request {
  std::uint64_t owned_device_bytes{};
  std::span<external_input_allocation const> external_allocations{};
};

struct persistent_input_telemetry {
  std::uint64_t reservation_id{};
  std::uint64_t owned_device_bytes{};
  std::uint64_t external_device_bytes{};
  std::uint64_t unique_external_allocations{};
};

// Per-domain ceilings of one query. Every domain shares the context's device
// cap and may use all of it; admission reserves nothing, and only bytes
// retained by a published result are charged to the cap.
// external_device_bytes covers input residency owned outside both cugeo-geometry-cuda
// and RMM.
struct query_envelope {
  std::uint64_t external_device_bytes{};
  std::uint64_t spatial_device_bytes{};
  std::uint64_t relational_device_bytes{};
};

// device_bytes is the exact new device allocation charge for one export.
// Existing result/input allocations that the export aliases are excluded.
struct export_request {
  std::uint64_t device_bytes{};
};

// Deterministic internal failure seam for allocation-free rollback tests. Zero
// disables a point; otherwise the numbered export attempt fails once.
struct memory_failure_injection {
  std::uint64_t fail_export_resource_initialization_on_attempt{};
  std::uint64_t fail_export_record_insertion_on_attempt{};
};

struct memory_counter_snapshot {
  std::uint64_t live{};
  std::uint64_t peak{};
  std::uint64_t total{};
};

struct coordinator_telemetry {
  bootstrap_envelope bootstrap{};
  std::uint64_t admitted_device_bytes{};
  std::uint64_t available_device_bytes{};
  std::uint64_t live_queries{};
  std::uint64_t peak_live_queries{};
  std::uint64_t admitted_queries{};
  std::uint64_t rejected_queries{};
  std::uint64_t live_input_reservations{};
  std::uint64_t peak_live_input_reservations{};
  std::uint64_t admitted_input_reservations{};
  std::uint64_t rejected_input_reservations{};
  std::uint64_t unique_external_input_allocations{};
  std::uint64_t live_result_reservations{};
  std::uint64_t peak_live_result_reservations{};
  std::uint64_t published_result_reservations{};
  std::uint64_t retired_result_reservations{};
  std::uint64_t live_export_reservations{};
  std::uint64_t peak_live_export_reservations{};
  std::uint64_t admitted_export_reservations{};
  std::uint64_t rejected_export_reservations{};
  std::uint64_t live_export_resource_adaptors{};
  std::uint64_t constructed_export_resource_adaptors{};
  std::uint64_t destroyed_export_resource_adaptors{};
  // Category counters are admitted envelope bytes. Stage counters are query
  // reservation counts; terminal stages retain totals and have zero live count.
  std::array<memory_counter_snapshot, static_cast<std::size_t>(memory_category::count)>
    categories{};
  std::array<memory_counter_snapshot, static_cast<std::size_t>(execution_stage::count)>
    stages{};
};

struct relational_memory_telemetry {
  std::uint64_t envelope_bytes{};
  std::uint64_t charged_live_bytes{};
  std::uint64_t upstream_live_bytes{};
  std::uint64_t upstream_peak_bytes{};
  std::uint64_t upstream_total_bytes{};
  std::uint64_t upstream_live_allocations{};
  std::uint64_t upstream_peak_allocations{};
  std::uint64_t upstream_total_allocations{};
  bool within_envelope{};
  bool fully_retired{};
};

// Field names and widths intentionally mirror cugeo_geometry_cuda_memory_info. A composite
// caller copies a successful cugeo_geometry_cuda_context_get_memory_info result into this POD;
// cugeo-geometry-cudf does not import RMM/libcudf into the independent spatial SDK.
struct spatial_memory_info_snapshot {
  std::uint32_t provider{};
  std::int32_t device_ordinal{};
  std::uint64_t owned_device_bytes{};
  std::uint64_t owned_device_peak_bytes{};
  std::uint64_t owned_device_limit{};
  std::uint64_t host_reserved_bytes{};
  std::uint64_t host_reserved_peak_bytes{};
  std::uint64_t host_limit{};
  std::uint64_t host_kept_bytes{};
  std::uint64_t global_residency_bytes{};
};

// Context-wide deltas are ambiguous under concurrency, so the spatial provider's
// query/lease telemetry supplies attributed live/logical peak explicitly.
// physical_union_peak_bytes is separate evidence for validating that attribution
// against context residency: overlapping retained/scratch pin footprints may be
// added for the conservative logical envelope but must not be added as physical
// commitment. before/after retain the complete public context snapshots.
struct spatial_reconciliation_input {
  spatial_reconciliation_input(
      spatial_memory_info_snapshot before_value,
      spatial_memory_info_snapshot after_value,
      std::uint64_t attributed_live_value,
      std::uint64_t attributed_peak_value,
      std::uint64_t physical_union_peak_value) noexcept
      : before(before_value),
        after(after_value),
        attributed_live_bytes(attributed_live_value),
        attributed_peak_bytes(attributed_peak_value),
        physical_union_peak_bytes(physical_union_peak_value)
  {
  }

  spatial_memory_info_snapshot before{};
  spatial_memory_info_snapshot after{};
  std::uint64_t attributed_live_bytes{};
  std::uint64_t attributed_peak_bytes{};
  std::uint64_t physical_union_peak_bytes{};
};

struct query_telemetry {
  std::uint64_t query_id{};
  query_envelope envelope{};
  execution_stage stage{execution_stage::admitted};
  std::uint64_t spatial_attributed_live_bytes{};
  std::uint64_t spatial_attributed_peak_bytes{};
  relational_memory_telemetry relational{};
};

struct result_telemetry {
  std::uint64_t result_id{};
  query_envelope execution_envelope{};
  std::uint64_t retained_spatial_device_bytes{};
  std::uint64_t peak_spatial_device_bytes{};
  std::uint64_t retained_relational_device_bytes{};
  std::uint64_t unique_relational_allocations{};
  std::uint64_t export_device_ceiling_bytes{};
  relational_memory_telemetry relational{};
};

struct export_telemetry {
  std::uint64_t export_id{};
  std::uint64_t source_result_id{};
  std::uint64_t admitted_device_bytes{};
  relational_memory_telemetry device{};
};

using rmm_upstream_resource = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;

struct coordinator_state;
struct query_resource_state;
class query_reservation;
class persistent_input_reservation;
class result_reservation;
class export_reservation;

class memory_coordinator final {
 public:
  explicit memory_coordinator(bootstrap_envelope bootstrap);
  memory_coordinator(bootstrap_envelope bootstrap,
                     memory_failure_injection failure_injection);

  memory_coordinator(memory_coordinator const&) = delete;
  memory_coordinator& operator=(memory_coordinator const&) = delete;
  memory_coordinator(memory_coordinator&&) noexcept = default;
  memory_coordinator& operator=(memory_coordinator&&) noexcept = default;

  // upstream is explicit and is never installed as RMM's process-wide current
  // resource. Its underlying resource must outlive the returned reservation.
  [[nodiscard]] query_reservation admit(query_envelope envelope,
                                        rmm_upstream_resource upstream);
  [[nodiscard]] persistent_input_reservation admit_input(
    persistent_input_request request);
  [[nodiscard]] coordinator_telemetry telemetry() const;

 private:
  std::shared_ptr<coordinator_state> state_;
};

// Persistent imports retain this reservation for the complete table lifetime.
// Destruction releases owned bytes and reference-counted external allocation
// claims from the context-wide input/composite cap.
class persistent_input_reservation final {
 public:
  persistent_input_reservation(persistent_input_reservation const&) = delete;
  persistent_input_reservation& operator=(persistent_input_reservation const&) = delete;
  persistent_input_reservation(persistent_input_reservation&& other) noexcept;
  persistent_input_reservation& operator=(persistent_input_reservation&&) = delete;
  ~persistent_input_reservation() noexcept;

  [[nodiscard]] bool active() const noexcept { return id_ != 0; }
  [[nodiscard]] persistent_input_telemetry telemetry() const;
  void release();
  // Returns bytes of owned storage the input freed while staying live (for
  // example a column released after its last consumer). bytes must not
  // exceed the reservation's owned bytes; external claims are unchanged.
  void release_owned_bytes(std::uint64_t bytes);

 private:
  friend class memory_coordinator;
  persistent_input_reservation(std::shared_ptr<coordinator_state> state,
                               std::uint64_t id) noexcept;
  std::shared_ptr<coordinator_state> state_;
  std::uint64_t id_{};
};

// The reservation and its resource must outlive every RMM allocation made through
// relational_resource(). Destroy dependent libcudf objects before complete/cancel.
class query_reservation final {
 public:
  query_reservation(query_reservation const&) = delete;
  query_reservation& operator=(query_reservation const&) = delete;
  query_reservation(query_reservation&& other) noexcept;
  query_reservation& operator=(query_reservation&&) = delete;
  ~query_reservation() noexcept;

  [[nodiscard]] std::uint64_t id() const noexcept { return id_; }
  [[nodiscard]] bool active() const noexcept { return id_ != 0; }
  [[nodiscard]] rmm::device_async_resource_ref relational_resource() const;
  [[nodiscard]] relational_memory_telemetry relational_telemetry() const;
  [[nodiscard]] query_telemetry telemetry() const;

  void transition(execution_stage next);
  void reconcile_spatial(spatial_reconciliation_input const& input);
  // Promotion is allocation-free. Callers must stop using relational_resource()
  // before promotion and destroy retained objects before releasing the result.
  [[nodiscard]] result_reservation publish_result(
    std::uint64_t export_device_ceiling_bytes);
  void complete();
  void cancel();

 private:
  friend class memory_coordinator;
  query_reservation(std::shared_ptr<coordinator_state> state,
                    std::uint64_t id,
                    std::unique_ptr<query_resource_state> resource) noexcept;
  void retire(execution_stage final_stage);
  void retire_noexcept(execution_stage final_stage) noexcept;

  std::shared_ptr<coordinator_state> state_;
  std::uint64_t id_{};
  std::unique_ptr<query_resource_state> resource_;
};

// Owns the query RMM adaptor after publication. Result-owned libcudf objects
// must be destroyed before release/destruction of this reservation.
class result_reservation final {
 public:
  result_reservation(result_reservation const&) = delete;
  result_reservation& operator=(result_reservation const&) = delete;
  result_reservation(result_reservation&& other) noexcept;
  result_reservation& operator=(result_reservation&&) = delete;
  ~result_reservation() noexcept;

  [[nodiscard]] std::uint64_t id() const noexcept { return id_; }
  [[nodiscard]] bool active() const noexcept { return id_ != 0; }
  [[nodiscard]] rmm::device_async_resource_ref resource() const;
  [[nodiscard]] result_telemetry telemetry() const;
  void reconcile_spatial(spatial_reconciliation_input const& input);
  [[nodiscard]] export_reservation admit_export(export_request request,
                                                  rmm_upstream_resource upstream) const;
  void release();

 private:
  friend class query_reservation;
  result_reservation(std::shared_ptr<coordinator_state> state,
                     std::uint64_t id,
                     std::unique_ptr<query_resource_state> resource) noexcept;
  void release_noexcept() noexcept;

  std::shared_ptr<coordinator_state> state_;
  std::uint64_t id_{};
  std::unique_ptr<query_resource_state> resource_;
};

// Export allocations use a separate bounded RMM adaptor. Converted Arrow/device
// owners must retire their allocations before releasing this reservation.
class export_reservation final {
 public:
  export_reservation(export_reservation const&) = delete;
  export_reservation& operator=(export_reservation const&) = delete;
  export_reservation(export_reservation&& other) noexcept;
  export_reservation& operator=(export_reservation&&) = delete;
  ~export_reservation() noexcept;

  [[nodiscard]] std::uint64_t id() const noexcept { return id_; }
  [[nodiscard]] bool active() const noexcept { return id_ != 0; }
  [[nodiscard]] rmm::device_async_resource_ref resource() const;
  [[nodiscard]] export_telemetry telemetry() const;
  void release();

 private:
  friend class result_reservation;
  export_reservation(std::shared_ptr<coordinator_state> state,
                     std::uint64_t id,
                     std::unique_ptr<query_resource_state> resource) noexcept;
  void release_noexcept() noexcept;

  std::shared_ptr<coordinator_state> state_;
  std::uint64_t id_{};
  std::unique_ptr<query_resource_state> resource_;
};

}  // namespace cugeo::geometry::cudf
