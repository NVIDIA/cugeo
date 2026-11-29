// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "geometry_export.hpp"
#include "native_context_state.hpp"
#include "native_result_state.hpp"
#include "result_dispatch_fixture.hpp"
#include "result_handle.hpp"
#include "sdk_status_expectations.hpp"
#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <limits>
#include <new>
#include <span>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace cugeo::geometry::cudf::detail;

enum class Failure {
  none,
  create_event,
  record_event,
  synchronize,
  destroy_event,
  construction_leave,
  leave_context,
};

struct FakeState final {
  Failure failure{Failure::none};
  std::uint64_t destroyed_selections{};
  std::uint64_t enters{};
  std::uint64_t leaves{};
  std::uint64_t creates{};
  std::uint64_t records{};
  std::uint64_t synchronizes{};
  std::uint64_t destroys{};
  std::uint64_t quarantines{};
  bool context_quarantined{};
};

struct DeferredProbe final {
  explicit DeferredProbe(std::uint64_t* destroyed_value)
      : destroyed(destroyed_value)
  {
  }
  ~DeferredProbe() { ++*destroyed; }
  std::uint64_t* destroyed{};
};

void destroy_deferred_probe(void* value) noexcept {
  delete static_cast<DeferredProbe*>(value);
}

FakeState* active{};

void fake_destroy_selection(NativeProjectionSelection* selection) noexcept {
  ++active->destroyed_selections;
  delete static_cast<::cudf::table_view const*>(selection->owner);
  *selection = {};
}

cugeo_geometry_cudf_status fake_enter(void*) noexcept {
  ++active->enters;
  return active->context_quarantined ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status fake_leave(void*) noexcept {
  ++active->leaves;
  if (active->failure == Failure::construction_leave && active->leaves == 1) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  return active->failure == Failure::leave_context && active->leaves >= 2
           ? CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status fake_create(void*, CUevent* event) noexcept {
  ++active->creates;
  if (active->failure == Failure::create_event) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  *event = reinterpret_cast<CUevent>(0x1234);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status fake_record(void*, CUevent event, ::cuda::stream_ref) noexcept {
  ++active->records;
  assert(event == reinterpret_cast<CUevent>(0x1234));
  return active->failure == Failure::record_event ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
                                                   : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status fake_synchronize(void*, ::cuda::stream_ref) noexcept {
  ++active->synchronizes;
  return active->failure == Failure::synchronize ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
                                                  : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status fake_destroy_event(void*, CUevent event) noexcept {
  ++active->destroys;
  assert(event == reinterpret_cast<CUevent>(0x1234));
  return active->failure == Failure::destroy_event ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
                                                    : CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void fake_quarantine(void*) noexcept {
  ++active->quarantines;
  active->context_quarantined = true;
}

constexpr NativeResultOps fake_ops{fake_destroy_selection, fake_enter, fake_leave,
                                   fake_create, fake_record, fake_synchronize,
                                   fake_destroy_event, fake_quarantine};

struct AllocationState final {
  std::uint64_t allocations{};
  std::uint64_t deallocations{};
};
void* allocate(std::size_t bytes, ::cuda::stream_ref, void* opaque) {
  ++static_cast<AllocationState*>(opaque)->allocations;
  return ::operator new(bytes, std::align_val_t{256});
}
void deallocate(void* pointer, std::size_t, ::cuda::stream_ref, void* opaque) {
  ++static_cast<AllocationState*>(opaque)->deallocations;
  ::operator delete(pointer, std::align_val_t{256});
}

std::unique_ptr<cugeo::geometry::cudf::result_reservation> make_reservation(
    cugeo::geometry::cudf::memory_coordinator& coordinator,
    rmm::mr::callback_memory_resource& upstream) {
  auto query = coordinator.admit({0, 0, 0},
                                 cugeo::geometry::cudf::rmm_upstream_resource{upstream});
  query.transition(cugeo::geometry::cudf::execution_stage::result);
  return std::make_unique<cugeo::geometry::cudf::result_reservation>(
    query.publish_result(128));
}

template <class Fixture>
NativeResultRequest request(Fixture const& fixture) {
  return {fixture.execute.result_contract, fixture.execute.result_version,
          fixture.execute.result_owner,
          fixture.execute.result_row_domain_version,
          fixture.execute.result_row_domain_owner};
}

cugeo_geometry_cudf_status status(auto&& call) {
  try {
    call();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  } catch (std::bad_alloc const&) {
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  } catch (cugeo::geometry::cudf::memory_error const& error) {
    return error.code() == cugeo::geometry::cudf::memory_error_code::capacity_exceeded
             ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

// A transformed-table result over the fixture's Result schema: one
// all-valid INT32 column of the bound table's rows per Result field.
std::unique_ptr<NativeResultState> transformed_result(
    cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture& fixture,
    std::unique_ptr<cugeo::geometry::cudf::result_reservation> reservation, NativeResultOps const& ops,
    std::unique_ptr<NativeProjectionAuxiliary> ownership = nullptr) {
  if (ownership == nullptr) ownership = make_native_projection_auxiliary();
  auto const& schema = *fixture.program->execution_schema();
  ownership->adopt_binding(fixture.bind());
  if (reservation != nullptr) ownership->adopt_result(std::move(reservation));
  std::vector<std::unique_ptr<::cudf::column>> columns;
  for (std::size_t field = 0; field < schema.result_fields().size(); ++field) {
    columns.push_back(::cudf::make_numeric_column(
        ::cudf::data_type{::cudf::type_id::INT32}, 7));
  }
  ownership->adopt_columns(owned_result_columns(std::make_unique<::cudf::table>(std::move(columns))));
  return build_native_transformed_table_result_owned(
      fixture.context, schema, request(fixture),
      ::cuda::stream_ref{cudaStream_t{nullptr}}, std::pmr::get_default_resource(),
      ops, {}, std::move(ownership));
}

void transformed_stage_post_adoption_failure_quarantines_as_one() {
  auto quarantine = +[](void* opaque) noexcept {
    assert(opaque != nullptr);
    static_cast<NativeContextState*>(opaque)->quarantine_pending_work();
  };
  AllocationState allocations;
  rmm::mr::callback_memory_resource upstream{allocate, deallocate,
                                              &allocations, &allocations};
  cugeo::geometry::cudf::memory_coordinator coordinator{
      {1024, 0, cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 512}};
  NativeContextState context;
  assert(status([&] {
    auto ownership = make_native_projection_auxiliary();
    ownership->configure_work_quarantine(quarantine, &context);
    ownership->mark_work_may_be_enqueued();
    ownership->adopt_query(coordinator.admit(
        {0, 0, 512}, cugeo::geometry::cudf::rmm_upstream_resource{upstream}), nullptr);
    std::vector<std::unique_ptr<::cudf::column>> columns;
    columns.push_back(std::make_unique<::cudf::column>(
        ::cudf::data_type{::cudf::type_id::UINT8}, 3,
        rmm::device_buffer{3, ::cuda::stream_ref{cudaStream_t{nullptr}},
                           ownership->query().relational_resource()},
        rmm::device_buffer{0, ::cuda::stream_ref{cudaStream_t{nullptr}},
                           ownership->query().relational_resource()},
        0));
    ownership->adopt_columns(
        owned_result_columns(std::make_unique<::cudf::table>(std::move(columns))));
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "injected transformed-stage post-adoption failure");
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(context.pending_work_quarantined());
  assert(allocations.allocations == 1 && allocations.deallocations == 0);
  auto const telemetry = coordinator.telemetry();
  assert(telemetry.live_queries == 1);
  assert(telemetry.live_result_reservations == 0);
}

void transformed_stage_work_quarantines_until_completion_retirement() {
  auto quarantine = +[](void* opaque) noexcept {
    assert(opaque != nullptr);
    static_cast<NativeContextState*>(opaque)->quarantine_pending_work();
  };

  AllocationState failed_allocations;
  rmm::mr::callback_memory_resource failed_upstream{
      allocate, deallocate, &failed_allocations, &failed_allocations};
  cugeo::geometry::cudf::memory_coordinator failed_coordinator{
      {1024, 0, cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 512}};
  NativeContextState failed_context;
  auto failed = make_native_projection_auxiliary();
  failed->configure_work_quarantine(quarantine, &failed_context);
  std::uint64_t failed_deferred_destructions{};
  failed->adopt_deferred_work(
      new DeferredProbe{&failed_deferred_destructions},
      destroy_deferred_probe);
  failed->adopt_query(failed_coordinator.admit(
      {0, 0, 512}, cugeo::geometry::cudf::rmm_upstream_resource{failed_upstream}), nullptr);
  failed->mark_work_may_be_enqueued();
  std::vector<std::unique_ptr<::cudf::column>> failed_columns;
  failed_columns.push_back(std::make_unique<::cudf::column>(
      ::cudf::data_type{::cudf::type_id::UINT8}, 3,
      rmm::device_buffer{3, ::cuda::stream_ref{cudaStream_t{nullptr}},
                         failed->query().relational_resource()},
      rmm::device_buffer{0, ::cuda::stream_ref{cudaStream_t{nullptr}},
                         failed->query().relational_resource()},
      0));
  failed->adopt_columns(
      owned_result_columns(std::make_unique<::cudf::table>(std::move(failed_columns))));
  assert(failed->columns() != nullptr);
  failed.reset();
  auto const failed_telemetry = failed_coordinator.telemetry();
  assert(failed_context.pending_work_quarantined());
  assert(failed_deferred_destructions == 0);
  assert(failed_allocations.allocations == 1 &&
         failed_allocations.deallocations == 0);
  assert(failed_telemetry.live_queries == 1);
  assert(failed_telemetry.live_result_reservations == 0);

  cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
  FakeState completion;
  active = &completion;
  AllocationState retired_allocations;
  rmm::mr::callback_memory_resource retired_upstream{
      allocate, deallocate, &retired_allocations, &retired_allocations};
  cugeo::geometry::cudf::memory_coordinator retired_coordinator{
      {1024, 0, cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 128}};
  NativeContextState retired_context;
  auto retired = make_native_projection_auxiliary();
  retired->configure_work_quarantine(quarantine, &retired_context);
  std::uint64_t retired_deferred_destructions{};
  retired->adopt_deferred_work(
      new DeferredProbe{&retired_deferred_destructions},
      destroy_deferred_probe);
  retired->mark_work_may_be_enqueued();
  auto result = transformed_result(fixture, make_reservation(retired_coordinator, retired_upstream), fake_ops, std::move(retired));
  assert(completion.synchronizes == 0);
  assert(!retired_context.pending_work_quarantined());
  assert(retired_coordinator.telemetry().live_result_reservations == 1);
  // NativeResultState synchronizes the completion stream and only then marks
  // the promoted auxiliary retired before destruction.
  result.reset();
  auto const retired_telemetry = retired_coordinator.telemetry();
  assert(completion.synchronizes == 1);
  assert(retired_deferred_destructions == 1);
  assert(!retired_context.pending_work_quarantined());
  assert(retired_telemetry.live_queries == 0);
  assert(retired_telemetry.live_result_reservations == 0);
  assert(retired_telemetry.admitted_device_bytes == 0);
}

void public_native_routing_clears_outputs() {
  auto* result = reinterpret_cast<cugeo_geometry_cudf_result*>(std::uintptr_t{0x1234});
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_execute(nullptr, nullptr, nullptr, &result, &diagnostic) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(result == nullptr && diagnostic.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);

  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_result_info);
  info.row_count = 99;
  assert(cugeo_geometry_cudf_result_get_info(nullptr, &info, &diagnostic) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(info.row_count == 0 && info.struct_size == sizeof(info) &&
         info.struct_size == sizeof(info));
}

void event_failure_rollback_and_quarantine() {
  reset_native_result_retirement_telemetry();
  for (auto failure : {Failure::create_event, Failure::record_event}) {
    cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
    FakeState state;
    state.failure = failure;
    active = &state;
    AllocationState allocations;
    rmm::mr::callback_memory_resource upstream{allocate, deallocate,
                                                &allocations, &allocations};
    cugeo::geometry::cudf::memory_coordinator coordinator{{1024, 0,
      cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 128}};
    assert(status([&] {
      (void)transformed_result(fixture, make_reservation(coordinator, upstream), fake_ops);
    }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(state.synchronizes == 1);
    assert(state.destroyed_selections == 1);
    assert(coordinator.telemetry().live_result_reservations == 0);
  }

  for (auto failure : {Failure::synchronize, Failure::destroy_event,
                       Failure::leave_context}) {
    cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
    FakeState state;
    state.failure = failure;
    active = &state;
    AllocationState allocations;
    rmm::mr::callback_memory_resource upstream{allocate, deallocate,
                                                &allocations, &allocations};
    cugeo::geometry::cudf::memory_coordinator coordinator{{1024, 0,
      cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 128}};
    auto native = transformed_result(fixture, make_reservation(coordinator, upstream), fake_ops);
    native.reset();
    assert(state.quarantines == 1);
    assert(coordinator.telemetry().live_result_reservations == 1);
  }
  auto telemetry = native_result_retirement_telemetry();
  assert(telemetry.quarantined == 3);
  assert(telemetry.synchronization_errors == 1);
  assert(telemetry.event_errors == 1);
  assert(telemetry.context_errors >= 1);
}

void construction_leave_failure_never_pops_twice() {
  reset_native_result_retirement_telemetry();
  cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
  FakeState state;
  state.failure = Failure::construction_leave;
  active = &state;
  AllocationState allocations;
  rmm::mr::callback_memory_resource upstream{allocate, deallocate,
                                              &allocations, &allocations};
  cugeo::geometry::cudf::memory_coordinator coordinator{{1024, 0,
    cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 128}};
  assert(status([&] {
    (void)transformed_result(fixture, make_reservation(coordinator, upstream), fake_ops);
  }) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  assert(state.leaves == 1);
  assert(state.synchronizes == 0 && state.destroys == 0);
  assert(state.destroyed_selections == 0 && state.quarantines == 1);
  assert(coordinator.telemetry().live_result_reservations == 1);
  auto telemetry = native_result_retirement_telemetry();
  assert(telemetry.quarantined == 1 && telemetry.context_errors == 1);
}

void one_failed_result_contains_later_retirement() {
  reset_native_result_retirement_telemetry();
  cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
  FakeState state;
  active = &state;
  AllocationState allocations;
  rmm::mr::callback_memory_resource upstream{allocate, deallocate,
                                              &allocations, &allocations};
  cugeo::geometry::cudf::memory_coordinator coordinator{{2048, 0,
    cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 256}};
  auto first = transformed_result(fixture, make_reservation(coordinator, upstream), fake_ops);
  auto second = transformed_result(fixture, make_reservation(coordinator, upstream), fake_ops);
  state.failure = Failure::synchronize;
  first.reset();
  auto const synchronized = state.synchronizes;
  assert(state.context_quarantined && state.quarantines == 1);
  second.reset();
  assert(state.synchronizes == synchronized);
  assert(state.quarantines == 2);
  assert(coordinator.telemetry().live_result_reservations == 2);
}

// A stand-in for a CugeoGeometryCuda WKB export of `rows` rows: release callbacks
// that count their calls and, unless `keep_live`, release their root.
struct FakeExport final {
  std::uint64_t array_releases{};
  std::uint64_t schema_releases{};
  bool keep_live{};
  void const* buffers[3]{};
};

void fake_export_array_release(ArrowArray* array) {
  auto* state = static_cast<FakeExport*>(array->private_data);
  ++state->array_releases;
  if (!state->keep_live) array->release = nullptr;
}

void fake_export_schema_release(ArrowSchema* schema) {
  auto* state = static_cast<FakeExport*>(schema->private_data);
  ++state->schema_releases;
  if (!state->keep_live) schema->release = nullptr;
}

// Three rows, no nulls, 63 payload bytes, in three 256-byte slots.
constexpr std::uint64_t kFakeExportBytes = 768;

std::unique_ptr<ResultColumns> fake_export_columns(FakeExport& state,
                                                    SpatialMemorySnapshotFn snapshot) {
  ArrowSchema schema{};
  schema.release = fake_export_schema_release;
  schema.private_data = &state;
  ArrowDeviceArray array{};
  array.array.length = 3;
  array.array.n_buffers = 3;
  array.array.buffers = state.buffers;
  array.array.release = fake_export_array_release;
  array.array.private_data = &state;
  cugeo_geometry_cuda_geometry_export_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_export_info);
  info.rows = 3;
  info.payload_bytes = 63;
  info.allocation_bytes = kFakeExportBytes;
  auto columns = std::make_unique<ResultColumns>();
  columns->rows = 3;
  columns->spatial_snapshot = snapshot;
  auto exported = std::make_unique<cugeo::geometry::cudf_interop::geometry_export>();
  exported->adopt_for_test(reinterpret_cast<cugeo_geometry_cuda_context*>(std::uintptr_t{0x5ca1e}), schema,
                           array, info);
  columns->columns.push_back({nullptr, std::move(exported), nullptr});
  assert(columns->adopted_bytes() == kFakeExportBytes);
  return columns;
}

// The CugeoGeometryCuda context memory the snapshot seam reports; read number
// `fail_at` (1-based, 0 = never) fails.
struct SnapshotState final {
  std::uint64_t reads{};
  std::uint64_t fail_at{};
};
SnapshotState* snapshots{};

cugeo::geometry::cudf::spatial_memory_info_snapshot context_memory() {
  cugeo::geometry::cudf::spatial_memory_info_snapshot value{};
  value.provider = 1;
  value.owned_device_bytes = 4096;
  value.owned_device_peak_bytes = 4096;
  return value;
}

bool fake_snapshot(cugeo_geometry_cuda_context*, cugeo::geometry::cudf::spatial_memory_info_snapshot* output) noexcept {
  ++snapshots->reads;
  if (snapshots->reads == snapshots->fail_at) return false;
  *output = context_memory();
  return true;
}

// A closure unwinding with its query charged for adopted exports frees them
// and retires the charge, so the query releases instead of terminating. When
// the charge cannot be retired (the context's memory cannot be read, or an
// export holding part of it stays live) the closure is kept, the context is
// quarantined and spatial_retirement_errors counts it.
void adopted_spatial_charge_retires_on_unwind() {
  struct Case final {
    std::uint64_t fail_read;
    bool keep_live;
    bool retired;
  };
  for (auto const& c : {Case{0, false, true}, Case{1, false, false}, Case{2, false, false},
                        Case{0, true, false}}) {
    reset_native_result_retirement_telemetry();
    SnapshotState reads{0, c.fail_read};
    snapshots = &reads;
    std::uint64_t quarantines{};
    AllocationState allocations;
    rmm::mr::callback_memory_resource upstream{allocate, deallocate, &allocations,
                                                &allocations};
    cugeo::geometry::cudf::memory_coordinator coordinator{
        {1 << 20, 0, cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 512}};
    FakeExport exported{};
    exported.keep_live = c.keep_live;
    {
      auto ownership = make_native_projection_auxiliary();
      ownership->configure_work_quarantine(
          +[](void* count) noexcept { ++*static_cast<std::uint64_t*>(count); }, &quarantines);
      ownership->adopt_query(
          coordinator.admit({0, 4096, 0}, cugeo::geometry::cudf::rmm_upstream_resource{upstream}), nullptr);
      ownership->adopt_columns(fake_export_columns(exported, fake_snapshot));
      ownership->charge_adopted_spatial(context_memory(), context_memory(), 0);
      assert(ownership->query().telemetry().spatial_attributed_live_bytes == kFakeExportBytes);
    }
    auto const telemetry = coordinator.telemetry();
    auto const retirement = native_result_retirement_telemetry();
    // A failed first read leaves the exports unreleased with the closure.
    assert((exported.array_releases == 0) == (c.fail_read == 1));
    if (c.retired) {
      assert(telemetry.live_queries == 0 && quarantines == 0);
      assert(retirement.spatial_retirement_errors == 0);
    } else {
      assert(telemetry.live_queries == 1 && quarantines == 1);
      assert(retirement.spatial_retirement_errors == 1);
    }
  }
}

// A published result whose spatial charge is not accounted for by released
// exports (here the charged export was replaced before publication) is
// detected at drop: the result is quarantined with its reservation instead
// of terminating the process.
void unaccounted_result_spatial_charge_quarantines() {
  reset_native_result_retirement_telemetry();
  SnapshotState reads{};
  snapshots = &reads;
  cugeo::geometry::cudf::test::ResultDispatchRuntimeFixture fixture;
  FakeState state;
  active = &state;
  AllocationState allocations;
  rmm::mr::callback_memory_resource upstream{allocate, deallocate, &allocations,
                                              &allocations};
  cugeo::geometry::cudf::memory_coordinator coordinator{
      {1 << 20, 0, cugeo::geometry::cudf::pinned_host_policy::disabled, 0, 0, 0, 512}};
  FakeExport exported{};
  auto ownership = make_native_projection_auxiliary();
  ownership->adopt_query(
      coordinator.admit({0, 4096, 0}, cugeo::geometry::cudf::rmm_upstream_resource{upstream}), nullptr);
  ownership->adopt_columns(fake_export_columns(exported, fake_snapshot));
  ownership->charge_adopted_spatial(context_memory(), context_memory(), 0);
  ownership->query().transition(cugeo::geometry::cudf::execution_stage::result);
  ownership->publish_result(128);
  auto result = transformed_result(fixture, nullptr, fake_ops, std::move(ownership));
  assert(exported.array_releases == 1 && exported.schema_releases == 1);
  result.reset();
  auto const retirement = native_result_retirement_telemetry();
  assert(retirement.spatial_retirement_errors == 1 && retirement.quarantined == 1);
  assert(state.quarantines == 1);
  assert(coordinator.telemetry().live_result_reservations == 1);
}

}

// A failed geometry export raises the SDK's message under the cugeo_geometry_cudf_status
// sdk_status_expectations.hpp expects in the geometry_export context.
void geometry_export_failures_map_to_cugeo_geometry_cudf_codes() {
  for (auto const& row : cugeo::geometry::cudf::detail::kSdkStatusRows) {
    auto const status = row.status;
    auto const expected = sdk_status_expectations::expected(
        status, &cugeo::geometry::cudf::detail::SdkStatusMap::geometry_export);
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    std::snprintf(diagnostic.message, sizeof(diagnostic.message), "provider message");
    try {
      cugeo::geometry::cudf::detail::raise_geometry_export_failure(status, diagnostic);
      assert(false);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      assert(error.status() == expected);
      assert(std::strcmp(error.what(), "provider message") == 0);
    }
  }
  try {
    cugeo::geometry::cudf::detail::raise_geometry_export_failure(
        CUGEO_GEOMETRY_CUDA_UNSUPPORTED, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>());
    assert(false);
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    assert(std::strcmp(error.what(), "CugeoGeometryCuda geometry export") == 0);
  }

  cugeo::geometry::cudf_interop::geometry_export exported;
  try {
    cugeo::geometry::cudf::detail::run_geometry_export(exported, nullptr, nullptr, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB,
                                              0, 0, 0, {});
    assert(false);
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  }
}

int main() {
  geometry_export_failures_map_to_cugeo_geometry_cudf_codes();
  adopted_spatial_charge_retires_on_unwind();
  unaccounted_result_spatial_charge_quarantines();
  public_native_routing_clears_outputs();
  transformed_stage_post_adoption_failure_quarantines_as_one();
  transformed_stage_work_quarantines_until_completion_retirement();
  event_failure_rollback_and_quarantine();
  construction_leave_failure_never_pops_twice();
  one_failed_result_contains_later_retirement();
}
