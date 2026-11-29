// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include <rmm/mr/callback_memory_resource.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <cassert>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

struct AllocationState {
  std::uint64_t live_bytes{};
  std::uint64_t allocations{};
  std::uint64_t deallocations{};
};

void* allocate(std::size_t bytes, ::cuda::stream_ref, void* opaque) {
  auto& state = *static_cast<AllocationState*>(opaque);
  state.live_bytes += bytes;
  ++state.allocations;
  return ::operator new(bytes, std::align_val_t{256});
}

void deallocate(void* pointer, std::size_t bytes, ::cuda::stream_ref, void* opaque) {
  auto& state = *static_cast<AllocationState*>(opaque);
  assert(state.live_bytes >= bytes);
  state.live_bytes -= bytes;
  ++state.deallocations;
  ::operator delete(pointer, std::align_val_t{256});
}

template <class Function>
cugeo::geometry::cudf::memory_error expect_memory_error(
    Function&& function, cugeo::geometry::cudf::memory_error_code expected) {
  try {
    function();
  } catch (cugeo::geometry::cudf::memory_error const& error) {
    assert(error.code() == expected);
    return error;
  }
  assert(false);
  throw std::logic_error{"unreachable"};
}

cugeo::geometry::cudf::spatial_memory_info_snapshot spatial_snapshot(
    std::uint64_t live, std::uint64_t peak) {
  cugeo::geometry::cudf::spatial_memory_info_snapshot value{};
  value.provider = 1;
  value.device_ordinal = 0;
  value.owned_device_bytes = live;
  value.owned_device_peak_bytes = peak;
  value.owned_device_limit = 200;
  value.host_limit = 64;
  return value;
}

void result_and_export_lifetimes() {
  using namespace cugeo::geometry::cudf;

  static_assert(!std::is_copy_constructible_v<result_reservation>);
  static_assert(std::is_nothrow_move_constructible_v<result_reservation>);
  static_assert(!std::is_move_assignable_v<result_reservation>);
  static_assert(!std::is_copy_constructible_v<export_reservation>);
  static_assert(std::is_nothrow_move_constructible_v<export_reservation>);
  static_assert(!std::is_move_assignable_v<export_reservation>);

  AllocationState allocations{};
  rmm::mr::callback_memory_resource upstream{
      allocate, deallocate, &allocations, &allocations};
  memory_coordinator coordinator{bootstrap_envelope{
      2000, 100, pinned_host_policy::disabled, 0, 0, 0, 600}};
  cudaStream_t raw_stream{};
  ::cuda::stream_ref stream{raw_stream};

  auto invalid_export_limit = expect_memory_error(
      [] {
        memory_coordinator invalid{bootstrap_envelope{
            100, 0, pinned_host_policy::disabled, 0, 0, 0, 101}};
        (void)invalid;
      },
      memory_error_code::invalid_configuration);
  assert(invalid_export_limit.category() == memory_category::export_device);

  auto gate_query = coordinator.admit(
      query_envelope{0, 0, 256}, rmm_upstream_resource{upstream});
  auto gate_resource = gate_query.relational_resource();
  expect_memory_error([&] { (void)gate_query.publish_result(100); },
                      memory_error_code::invalid_stage_transition);
  auto* after_wrong_stage = gate_resource.allocate(stream, 64, 256);
  gate_resource.deallocate(stream, after_wrong_stage, 64, 256);
  gate_query.transition(execution_stage::result);
  expect_memory_error([&] { (void)gate_query.publish_result(601); },
                      memory_error_code::capacity_exceeded);
  auto* after_failed_promotion = gate_resource.allocate(stream, 64, 256);
  gate_resource.deallocate(stream, after_failed_promotion, 64, 256);
  gate_query.cancel();

  auto query = coordinator.admit(
      query_envelope{50, 100, 700}, rmm_upstream_resource{upstream});
  auto relational_resource = query.relational_resource();
  auto* first = relational_resource.allocate(stream, 128, 256);
  auto* second = relational_resource.allocate(stream, 64, 256);
  assert(allocations.live_bytes == 192);
  auto const live_spatial = spatial_snapshot(80, 80);
  auto const empty_spatial = spatial_snapshot(0, 0);
  query.reconcile_spatial(
      spatial_reconciliation_input{empty_spatial, live_spatial, 80, 80, 80});

  auto wrong_stage = expect_memory_error(
      [&] { (void)query.publish_result(400); },
      memory_error_code::invalid_stage_transition);
  assert(wrong_stage.stage() == execution_stage::result);
  assert(query.active() && coordinator.telemetry().live_queries == 1);

  query.transition(execution_stage::result);
  auto ceiling_error = expect_memory_error(
      [&] { (void)query.publish_result(601); },
      memory_error_code::capacity_exceeded);
  assert(ceiling_error.category() == memory_category::export_device);
  auto before_publish = coordinator.telemetry();
  assert(query.active() && before_publish.live_queries == 1);
  assert(before_publish.live_result_reservations == 0);
  // Query envelopes reserve nothing; only retained result bytes are charged.
  assert(before_publish.admitted_device_bytes == 100);

  auto result = query.publish_result(400);
  assert(!query.active() && result.active());
  bool sealed_allocation_rejected = false;
  try {
    (void)relational_resource.allocate(stream, 1, 256);
  } catch (std::bad_alloc const&) {
    sealed_allocation_rejected = true;
  }
  assert(sealed_allocation_rejected);
  bool sealed_sync_allocation_rejected = false;
  try {
    (void)relational_resource.allocate_sync(1, 256);
  } catch (std::bad_alloc const&) {
    sealed_sync_allocation_rejected = true;
  }
  assert(sealed_sync_allocation_rejected);
  auto published = result.telemetry();
  assert(published.result_id == result.id());
  assert(published.execution_envelope.external_device_bytes == 50);
  assert(published.execution_envelope.spatial_device_bytes == 100);
  assert(published.execution_envelope.relational_device_bytes == 700);
  assert(published.retained_spatial_device_bytes == 80);
  assert(published.peak_spatial_device_bytes == 80);
  assert(published.retained_relational_device_bytes == 192);
  assert(published.unique_relational_allocations == 2);
  assert(published.export_device_ceiling_bytes == 400);
  auto after_publish = coordinator.telemetry();
  assert(after_publish.admitted_device_bytes == 372);
  assert(after_publish.live_queries == 0);
  assert(after_publish.live_result_reservations == 1);
  assert(after_publish.published_result_reservations == 1);
  assert(after_publish.categories[static_cast<std::size_t>(
             memory_category::query_external)].live == 0);
  assert(after_publish.categories[static_cast<std::size_t>(
             memory_category::query_spatial)].live == 0);
  assert(after_publish.categories[static_cast<std::size_t>(
             memory_category::query_relational)].live == 0);
  assert(after_publish.categories[static_cast<std::size_t>(
             memory_category::result_spatial)].live == 80);
  assert(after_publish.categories[static_cast<std::size_t>(
             memory_category::result_relational)].live == 192);
  assert(after_publish.stages[static_cast<std::size_t>(
             execution_stage::result)].live == 0);
  assert(after_publish.stages[static_cast<std::size_t>(
             execution_stage::completed)].total == 1);
  expect_memory_error([&] { (void)query.telemetry(); },
                      memory_error_code::inactive_reservation);
  expect_memory_error([&] { result.release(); },
                      memory_error_code::live_allocations);

  auto per_export_limit = expect_memory_error(
      [&] {
        (void)result.admit_export(export_request{401},
                                  rmm_upstream_resource{upstream});
      },
      memory_error_code::capacity_exceeded);
  assert(per_export_limit.category() == memory_category::export_device);

  auto export_owner = result.admit_export(
      export_request{350}, rmm_upstream_resource{upstream});
  auto context_export_limit = expect_memory_error(
      [&] {
        (void)result.admit_export(export_request{251},
                                  rmm_upstream_resource{upstream});
      },
      memory_error_code::capacity_exceeded);
  assert(context_export_limit.category() == memory_category::export_device);
  assert(context_export_limit.available_bytes() == 250);
  auto export_resource = export_owner.resource();
  auto* exported = export_resource.allocate(stream, 350, 256);
  auto export_info = export_owner.telemetry();
  assert(export_info.source_result_id == result.id());
  assert(export_info.admitted_device_bytes == 350);
  assert(export_info.device.charged_live_bytes == 350);
  expect_memory_error([&] { export_owner.release(); },
                      memory_error_code::live_allocations);

  relational_resource.deallocate(stream, first, 128, 256);
  relational_resource.deallocate(stream, second, 64, 256);
  auto spatial_still_live = expect_memory_error(
      [&] { result.release(); }, memory_error_code::live_allocations);
  assert(spatial_still_live.category() == memory_category::result_spatial);
  auto const retired_spatial = spatial_snapshot(0, 80);
  result.reconcile_spatial(
      spatial_reconciliation_input{live_spatial, retired_spatial, 0, 80, 80});

  auto moved_result = std::move(result);
  assert(!result.active() && moved_result.active());
  moved_result.release();
  assert(!moved_result.active());
  auto export_only = coordinator.telemetry();
  assert(export_only.live_result_reservations == 0);
  assert(export_only.retired_result_reservations == 1);
  assert(export_only.live_export_reservations == 1);
  assert(export_only.admitted_device_bytes == 450);
  assert(export_only.categories[static_cast<std::size_t>(
             memory_category::export_device)].live == 350);

  auto moved_export = std::move(export_owner);
  assert(!export_owner.active() && moved_export.active());
  export_resource.deallocate(stream, exported, 350, 256);
  moved_export.release();
  auto final = coordinator.telemetry();
  assert(final.admitted_device_bytes == 100);
  assert(final.live_export_reservations == 0);
  assert(final.admitted_export_reservations == 1);
  assert(final.rejected_export_reservations == 2);
  assert(allocations.live_bytes == 0);
}

void export_failure_rollback() {
  using namespace cugeo::geometry::cudf;

  auto exercise = [](memory_failure_injection injection) {
    AllocationState allocations{};
    rmm::mr::callback_memory_resource upstream{
        allocate, deallocate, &allocations, &allocations};
    memory_coordinator coordinator{
        bootstrap_envelope{
            1000, 100, pinned_host_policy::disabled, 0, 0, 0, 500},
        injection};
    auto query = coordinator.admit(
        query_envelope{0, 0, 0}, rmm_upstream_resource{upstream});
    query.transition(execution_stage::result);
    auto result = query.publish_result(200);
    auto const before = coordinator.telemetry();

    auto failure = expect_memory_error(
        [&] {
          (void)result.admit_export(export_request{128},
                                    rmm_upstream_resource{upstream});
        },
        memory_error_code::resource_initialization_failed);
    assert(failure.category() == memory_category::export_device);
    auto const rolled_back = coordinator.telemetry();
    assert(rolled_back.admitted_device_bytes == before.admitted_device_bytes);
    assert(rolled_back.available_device_bytes == before.available_device_bytes);
    assert(rolled_back.live_result_reservations ==
           before.live_result_reservations);
    assert(rolled_back.live_export_reservations == 0);
    assert(rolled_back.categories[static_cast<std::size_t>(
               memory_category::export_device)].live == 0);
    assert(rolled_back.admitted_export_reservations == 0);
    assert(rolled_back.rejected_export_reservations == 1);
    assert(rolled_back.live_export_resource_adaptors == 0);
    assert(rolled_back.constructed_export_resource_adaptors == 1);
    assert(rolled_back.destroyed_export_resource_adaptors == 1);

    // Each injection fires once. A subsequent admission proves the result and
    // coordinator remained usable after both rollback boundaries.
    auto recovered = result.admit_export(
        export_request{128}, rmm_upstream_resource{upstream});
    auto const live = coordinator.telemetry();
    assert(live.live_export_reservations == 1);
    assert(live.admitted_export_reservations == 1);
    assert(live.rejected_export_reservations == 1);
    assert(live.live_export_resource_adaptors == 1);
    assert(live.constructed_export_resource_adaptors == 2);
    assert(live.destroyed_export_resource_adaptors == 1);
    recovered.release();
    result.release();
    auto const retired = coordinator.telemetry();
    assert(retired.admitted_device_bytes == 100);
    assert(retired.live_export_resource_adaptors == 0);
    assert(retired.constructed_export_resource_adaptors == 2);
    assert(retired.destroyed_export_resource_adaptors == 2);
    assert(allocations.allocations == 0);
  };

  exercise(memory_failure_injection{1, 0});
  exercise(memory_failure_injection{0, 1});
}

void zero_allocation_and_concurrent_exports() {
  using namespace cugeo::geometry::cudf;

  AllocationState allocations{};
  rmm::mr::callback_memory_resource upstream{
      allocate, deallocate, &allocations, &allocations};
  memory_coordinator coordinator{bootstrap_envelope{
      1000, 100, pinned_host_policy::disabled, 0, 0, 300, 500}};
  external_input_allocation source_allocation{1, 0x3000, 200, 0x1234};
  auto source = coordinator.admit_input(
      persistent_input_request{0, std::span{&source_allocation, 1}});
  auto query = coordinator.admit(
      query_envelope{0, 30, 40}, rmm_upstream_resource{upstream});
  query.transition(execution_stage::result);
  auto result = query.publish_result(100);
  auto projection = coordinator.telemetry();
  // The persistent source allocation remains charged exactly once; projection
  // publication adds no second input or RMM ownership charge.
  assert(projection.admitted_device_bytes == 300);
  assert(projection.live_result_reservations == 1);
  assert(projection.categories[static_cast<std::size_t>(
             memory_category::result_spatial)].live == 0);
  assert(projection.categories[static_cast<std::size_t>(
             memory_category::result_relational)].live == 0);
  assert(allocations.allocations == 0);

  constexpr std::size_t worker_count = 8;
  std::barrier start{static_cast<std::ptrdiff_t>(worker_count)};
  std::atomic<std::uint64_t> admitted{};
  std::atomic<std::uint64_t> rejected{};
  std::vector<std::unique_ptr<export_reservation>> reservations(worker_count);
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  for (std::size_t index = 0; index < worker_count; ++index) {
    workers.emplace_back([&, index] {
      start.arrive_and_wait();
      try {
        auto reservation = result.admit_export(
            export_request{100}, rmm_upstream_resource{upstream});
        reservations[index] =
            std::make_unique<export_reservation>(std::move(reservation));
        admitted.fetch_add(1, std::memory_order_relaxed);
      } catch (memory_error const& error) {
        assert(error.code() == memory_error_code::capacity_exceeded);
        rejected.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (auto& worker : workers) worker.join();
  assert(admitted.load() == 5 && rejected.load() == 3);
  auto contended = coordinator.telemetry();
  assert(contended.live_export_reservations == 5);
  assert(contended.peak_live_export_reservations == 5);
  assert(contended.admitted_export_reservations == 5);
  assert(contended.rejected_export_reservations == 3);
  assert(contended.admitted_device_bytes == 800);
  assert(contended.categories[static_cast<std::size_t>(
             memory_category::export_device)].live == 500);

  // Export reservations are independent after admission and may outlive the
  // source result when they own conversion storage rather than aliases.
  result.release();
  reservations.clear();
  auto retired = coordinator.telemetry();
  assert(retired.admitted_device_bytes == 300);
  assert(retired.live_result_reservations == 0);
  assert(retired.live_export_reservations == 0);
  assert(allocations.allocations == 0);
  source.release();
  assert(coordinator.telemetry().admitted_device_bytes == 100);

  memory_coordinator composite_limited{bootstrap_envelope{
      400, 100, pinned_host_policy::disabled, 0, 0, 0, 350}};
  auto bounded_query = composite_limited.admit(
      query_envelope{0, 0, 0}, rmm_upstream_resource{upstream});
  bounded_query.transition(execution_stage::result);
  auto bounded_result = bounded_query.publish_result(350);
  auto composite_error = expect_memory_error(
      [&] {
        (void)bounded_result.admit_export(
            export_request{301}, rmm_upstream_resource{upstream});
      },
      memory_error_code::capacity_exceeded);
  assert(composite_error.category() == memory_category::process_device);
  assert(composite_error.available_bytes() == 300);
  auto rolled_back = composite_limited.telemetry();
  assert(rolled_back.admitted_device_bytes == 100);
  assert(rolled_back.live_export_reservations == 0);
  assert(rolled_back.rejected_export_reservations == 1);
  bounded_result.release();
}

void bootstrap_and_query_lifecycle() {
  using namespace cugeo::geometry::cudf;

  auto invalid_pool = expect_memory_error(
      [] {
        memory_coordinator invalid{bootstrap_envelope{
            1024, 0, pinned_host_policy::libcudf_default_pool, 0, 1024}};
        (void)invalid;
      },
      memory_error_code::invalid_configuration);
  assert(invalid_pool.category() == memory_category::process_pinned_host);

  memory_coordinator coordinator{bootstrap_envelope{
      4096, 1024, pinned_host_policy::application_managed, 512, 2048}};
  auto const initial = coordinator.telemetry();
  assert(initial.bootstrap.pinned_host == pinned_host_policy::application_managed);
  assert(initial.bootstrap.pinned_host_reserved_bytes == 512);
  assert(initial.categories[static_cast<std::size_t>(
             memory_category::process_device)].live == 1024);
  assert(initial.categories[static_cast<std::size_t>(
             memory_category::process_pinned_host)].live == 512);

  AllocationState allocations{};
  rmm::mr::callback_memory_resource upstream{
      allocate, deallocate, &allocations, &allocations};

  auto query = coordinator.admit(
      query_envelope{0, 0, 0}, rmm_upstream_resource{upstream});
  query.transition(execution_stage::filter);
  query.transition(execution_stage::filter);
  auto backwards = expect_memory_error(
      [&] { query.transition(execution_stage::decode); },
      memory_error_code::invalid_stage_transition);
  assert(backwards.stage() == execution_stage::decode);
  assert(query.telemetry().stage == execution_stage::filter);
  expect_memory_error([&] { query.transition(execution_stage::completed); },
                      memory_error_code::invalid_stage_transition);
  assert(query.telemetry().stage == execution_stage::filter);
  query.cancel();
  auto const cancelled = coordinator.telemetry();
  assert(cancelled.live_queries == 0);
  assert(cancelled.stages[static_cast<std::size_t>(execution_stage::filter)].live == 0);
  assert(cancelled.stages[static_cast<std::size_t>(execution_stage::cancelled)].total == 1);

  {
    auto dropped = coordinator.admit(
        query_envelope{1, 2, 3}, rmm_upstream_resource{upstream});
    dropped.transition(execution_stage::decode);
  }
  auto const destroyed = coordinator.telemetry();
  assert(destroyed.live_queries == 0);
  assert(destroyed.stages[static_cast<std::size_t>(execution_stage::decode)].live == 0);
  assert(destroyed.stages[static_cast<std::size_t>(execution_stage::cancelled)].total == 2);
  assert(destroyed.categories[static_cast<std::size_t>(
             memory_category::query_relational)].live == 0);

  auto bounded = coordinator.admit(
      query_envelope{0, 1, 0}, rmm_upstream_resource{upstream});
  expect_memory_error(
      [&] {
        bounded.reconcile_spatial(spatial_reconciliation_input{
            spatial_snapshot(0, 0), spatial_snapshot(64, 64), 64, 64, 64});
      },
      memory_error_code::spatial_envelope_exceeded);
  assert(bounded.telemetry().spatial_attributed_live_bytes == 0);
  assert(bounded.telemetry().spatial_attributed_peak_bytes == 0);
  bounded.complete();

  constexpr std::size_t query_count = 4;
  constexpr query_envelope envelope{8, 16, 32};
  auto const before = coordinator.telemetry();
  std::barrier admitted{static_cast<std::ptrdiff_t>(query_count + 1)};
  std::barrier release{static_cast<std::ptrdiff_t>(query_count + 1)};
  std::vector<std::thread> workers;
  workers.reserve(query_count);
  for (std::size_t index = 0; index < query_count; ++index) {
    workers.emplace_back([&] {
      auto live = coordinator.admit(envelope, rmm_upstream_resource{upstream});
      admitted.arrive_and_wait();
      release.arrive_and_wait();
      live.complete();
    });
  }
  admitted.arrive_and_wait();
  auto const simultaneous = coordinator.telemetry();
  release.arrive_and_wait();
  for (auto& worker : workers) worker.join();
  assert(simultaneous.live_queries == query_count);
  assert(simultaneous.admitted_device_bytes == 1024);
  assert(simultaneous.categories[static_cast<std::size_t>(
             memory_category::query_external)].live == query_count * 8);
  assert(simultaneous.categories[static_cast<std::size_t>(
             memory_category::query_spatial)].live == query_count * 16);
  assert(simultaneous.categories[static_cast<std::size_t>(
             memory_category::query_relational)].live == query_count * 32);
  auto const final = coordinator.telemetry();
  assert(final.live_queries == 0);
  assert(final.peak_live_queries == query_count);
  assert(final.admitted_queries == before.admitted_queries + query_count);
  assert(final.admitted_device_bytes == 1024);
  assert(allocations.allocations == 0);
}

}

int main() {
  using namespace cugeo::geometry::cudf;

  AllocationState allocations{};
  rmm::mr::callback_memory_resource upstream{
      allocate, deallocate, &allocations, &allocations};
  memory_coordinator coordinator{bootstrap_envelope{
      1000, 100, pinned_host_policy::disabled, 0, 0, 700}};

  external_input_allocation shared_allocation{1, 0x1000, 200, 0xabc};
  auto first_input = coordinator.admit_input(
      persistent_input_request{100, std::span{&shared_allocation, 1}});
  auto first_input_info = first_input.telemetry();
  assert(first_input_info.owned_device_bytes == 100);
  assert(first_input_info.external_device_bytes == 200);
  assert(first_input_info.unique_external_allocations == 1);
  auto second_input = coordinator.admit_input(
      persistent_input_request{50, std::span{&shared_allocation, 1}});
  auto with_inputs = coordinator.telemetry();
  assert(with_inputs.admitted_device_bytes == 450);
  assert(with_inputs.live_input_reservations == 2);
  assert(with_inputs.unique_external_input_allocations == 1);
  assert(with_inputs.categories[static_cast<std::size_t>(memory_category::input_owned)].live ==
         150);
  assert(with_inputs.categories[static_cast<std::size_t>(memory_category::input_external)].live ==
         200);

  external_input_allocation conflicting_owner{1, 0x1000, 200, 0xdef};
  auto conflict = expect_memory_error(
      [&] {
        (void)coordinator.admit_input(
            persistent_input_request{0, std::span{&conflicting_owner, 1}});
      },
      memory_error_code::invalid_configuration);
  assert(conflict.category() == memory_category::input_external);

  external_input_allocation overlap{1, 0x1080, 32, 0xabc};
  external_input_allocation overlapping[]{shared_allocation, overlap};
  auto overlap_error = expect_memory_error(
      [&] {
        (void)coordinator.admit_input(
            persistent_input_request{0, std::span{overlapping}});
      },
      memory_error_code::invalid_configuration);
  assert(overlap_error.category() == memory_category::input_external);

  external_input_allocation overlaps_live_allocation{1, 0x1080, 32, 0xabc};
  auto live_overlap_error = expect_memory_error(
      [&] {
        (void)coordinator.admit_input(
            persistent_input_request{0, std::span{&overlaps_live_allocation, 1}});
      },
      memory_error_code::invalid_configuration);
  assert(live_overlap_error.category() == memory_category::input_external);

  auto input_capacity = expect_memory_error(
      [&] {
        (void)coordinator.admit_input(persistent_input_request{351, {}});
      },
      memory_error_code::capacity_exceeded);
  assert(input_capacity.category() == memory_category::input_owned);

  auto invalid_input_limit = expect_memory_error(
      [] {
        memory_coordinator invalid{bootstrap_envelope{
            100, 0, pinned_host_policy::disabled, 0, 0, 101}};
        (void)invalid;
      },
      memory_error_code::invalid_configuration);
  assert(invalid_input_limit.category() == memory_category::process_device);

  auto reservation = coordinator.admit(
      query_envelope{50, 100, 300}, rmm_upstream_resource{upstream});
  // Each domain may use the whole shared budget; admission reserves nothing.
  auto admitted = coordinator.telemetry();
  assert(admitted.admitted_device_bytes == 450);
  assert(admitted.available_device_bytes == 550);
  assert(admitted.live_queries == 1);
  assert(admitted.categories[static_cast<std::size_t>(memory_category::query_external)].live ==
         50);
  assert(admitted.categories[static_cast<std::size_t>(memory_category::query_spatial)].live ==
         100);
  assert(admitted.categories[static_cast<std::size_t>(memory_category::query_relational)].live ==
         300);

  auto resource = reservation.relational_resource();
  cudaStream_t raw_stream{};
  ::cuda::stream_ref stream{raw_stream};
  auto* pointer = resource.allocate(stream, 128, 256);
  assert(pointer != nullptr);
  assert(allocations.live_bytes == 128 && allocations.allocations == 1);
  auto relational = reservation.relational_telemetry();
  // The RMM limit uses the configured 256-byte accounting granularity while
  // upstream statistics retain the exact caller allocation size.
  assert(relational.charged_live_bytes == 256);
  assert(relational.upstream_live_bytes == 128);
  assert(relational.upstream_live_allocations == 1);
  assert(relational.within_envelope && !relational.fully_retired);

  bool allocation_rejected = false;
  try {
    (void)resource.allocate(stream, 145, 256);
  } catch (std::bad_alloc const&) {
    allocation_rejected = true;
  }
  assert(allocation_rejected);
  assert(allocations.allocations == 1 && allocations.live_bytes == 128);

  spatial_memory_info_snapshot before{};
  before.provider = 1;
  before.device_ordinal = 0;
  before.owned_device_limit = 200;
  before.host_limit = 64;
  auto live = before;
  live.owned_device_bytes = 64;
  live.owned_device_peak_bytes = 64;
  reservation.reconcile_spatial(
      spatial_reconciliation_input{before, live, 64, 64, 64});
  auto live_error = expect_memory_error(
      [&] { reservation.complete(); }, memory_error_code::live_allocations);
  // Relational allocations are checked before spatial attribution.
  assert(live_error.category() == memory_category::query_relational);
  assert(reservation.active());

  resource.deallocate(stream, pointer, 128, 256);
  assert(allocations.live_bytes == 0 && allocations.deallocations == 1);
  live_error = expect_memory_error(
      [&] { reservation.complete(); }, memory_error_code::live_allocations);
  assert(live_error.category() == memory_category::query_spatial);

  auto retired = live;
  retired.owned_device_bytes = 0;
  reservation.reconcile_spatial(
      spatial_reconciliation_input{live, retired, 0, 64, 64});
  relational = reservation.relational_telemetry();
  assert(relational.fully_retired);
  assert(relational.upstream_peak_bytes == 128);
  assert(relational.upstream_total_bytes == 128);
  assert(relational.upstream_total_allocations == 1);
  reservation.complete();

  auto final = coordinator.telemetry();
  assert(final.admitted_device_bytes == 450);
  assert(final.available_device_bytes == 550);
  assert(final.live_queries == 0);
  assert(final.admitted_queries == 1);
  assert(final.stages[static_cast<std::size_t>(execution_stage::completed)].total == 1);

  second_input.release();
  auto one_input = coordinator.telemetry();
  assert(one_input.admitted_device_bytes == 400);
  assert(one_input.unique_external_input_allocations == 1);
  first_input.release();
  auto all_inputs_retired = coordinator.telemetry();
  assert(all_inputs_retired.admitted_device_bytes == 100);
  assert(all_inputs_retired.unique_external_input_allocations == 0);
  assert(all_inputs_retired.live_input_reservations == 0);

  result_and_export_lifetimes();
  zero_allocation_and_concurrent_exports();
  export_failure_rollback();
  bootstrap_and_query_lifecycle();
}
