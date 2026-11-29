// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "memory_coordinator_internal.hpp"

namespace cugeo::geometry::cudf {

result_reservation::result_reservation(
  std::shared_ptr<coordinator_state> state,
  std::uint64_t id,
  std::unique_ptr<query_resource_state> resource) noexcept
  : state_{std::move(state)}, id_{id}, resource_{std::move(resource)}
{
}

result_reservation::result_reservation(result_reservation&& other) noexcept
  : state_{std::move(other.state_)}, id_{std::exchange(other.id_, 0)},
    resource_{std::move(other.resource_)}
{
}

result_reservation::~result_reservation() noexcept
{
  release_noexcept();
}

rmm::device_async_resource_ref result_reservation::resource() const
{
  if (!active() || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::result_relational,
                       0,
                       0};
  }
  return rmm::device_async_resource_ref{resource_->gate};
}

result_telemetry result_reservation::telemetry() const
{
  if (!active() || !state_ || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::result_relational,
                       0,
                       0};
  }
  auto const record = state_->result(id_);
  auto const relational = resource_->telemetry();
  if (!relational.within_envelope ||
      relational.upstream_live_bytes > record.retained_relational ||
      relational.upstream_live_allocations > record.unique_relational_allocations) {
    throw memory_error{memory_error_code::telemetry_mismatch,
                       execution_stage::result,
                       memory_category::result_relational,
                       relational.upstream_live_bytes,
                       record.retained_relational};
  }
  return result_telemetry{id_,
                          record.envelope,
                          record.retained_spatial,
                          record.spatial_peak,
                          record.retained_relational,
                          record.unique_relational_allocations,
                          record.export_device_ceiling,
                          relational};
}

void result_reservation::reconcile_spatial(
  spatial_reconciliation_input const& input)
{
  if (!active() || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::result_spatial,
                       input.attributed_live_bytes,
                       0};
  }
  state_->reconcile_result_spatial(id_, input);
}

export_reservation result_reservation::admit_export(
  export_request request, rmm_upstream_resource upstream) const
{
  if (!active() || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::export_device,
                       request.device_bytes,
                       0};
  }
  std::unique_ptr<query_resource_state> resource;
  try {
    // Export requests are already exact new-allocation charges, so the adaptor
    // does not apply the query resource's conservative 256-byte granularity.
    resource = std::make_unique<query_resource_state>(
      std::move(upstream), request.device_bytes, 1,
      state_->export_resource_lifetime_handle());
    if (state_->fail_export_resource_initialization()) {
      throw std::bad_alloc{};
    }
  } catch (memory_error const&) {
    state_->reject_export();
    throw;
  } catch (std::bad_alloc const&) {
    state_->reject_export();
    throw memory_error{memory_error_code::resource_initialization_failed,
                       execution_stage::result,
                       memory_category::export_device,
                       request.device_bytes,
                       0};
  }

  std::uint64_t export_id{};
  try {
    export_id = state_->admit_export(id_, request);
  } catch (memory_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    // coordinator_state counts every failed admission, including map-node
    // allocation failure, before rethrowing.
    throw memory_error{memory_error_code::resource_initialization_failed,
                       execution_stage::result,
                       memory_category::export_device,
                       request.device_bytes,
                       0};
  }
  return export_reservation{state_, export_id, std::move(resource)};
}

void result_reservation::release()
{
  if (!active() || !state_ || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::result_relational,
                       0,
                       0};
  }
  auto const relational = telemetry().relational;
  if (!relational.fully_retired) {
    throw memory_error{memory_error_code::live_allocations,
                       execution_stage::result,
                       memory_category::result_relational,
                       relational.upstream_live_bytes,
                       0};
  }
  auto const record = state_->result(id_);
  if (record.spatial_live != 0) {
    throw memory_error{memory_error_code::live_allocations,
                       execution_stage::result,
                       memory_category::result_spatial,
                       record.spatial_live,
                       0};
  }
  state_->release_result(id_);
  id_ = 0;
  resource_.reset();
}

void result_reservation::release_noexcept() noexcept
{
  if (id_ == 0) return;
  if (!state_ || !resource_) std::terminate();
  auto const relational = resource_->telemetry();
  if (!relational.within_envelope || !relational.fully_retired) std::terminate();
  auto const record = state_->result(id_);
  if (record.spatial_live != 0) std::terminate();
  state_->release_result(id_);
  id_ = 0;
  resource_.reset();
}

export_reservation::export_reservation(
  std::shared_ptr<coordinator_state> state,
  std::uint64_t id,
  std::unique_ptr<query_resource_state> resource) noexcept
  : state_{std::move(state)}, id_{id}, resource_{std::move(resource)}
{
}

export_reservation::export_reservation(export_reservation&& other) noexcept
  : state_{std::move(other.state_)}, id_{std::exchange(other.id_, 0)},
    resource_{std::move(other.resource_)}
{
}

export_reservation::~export_reservation() noexcept
{
  release_noexcept();
}

rmm::device_async_resource_ref export_reservation::resource() const
{
  if (!active() || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::export_device,
                       0,
                       0};
  }
  return rmm::device_async_resource_ref{resource_->gate};
}

export_telemetry export_reservation::telemetry() const
{
  if (!active() || !state_ || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::export_device,
                       0,
                       0};
  }
  auto const record = state_->export_record(id_);
  auto const device = resource_->telemetry();
  if (!device.within_envelope ||
      device.envelope_bytes != record.admitted_device_bytes) {
    throw memory_error{memory_error_code::telemetry_mismatch,
                       execution_stage::result,
                       memory_category::export_device,
                       device.charged_live_bytes,
                       record.admitted_device_bytes};
  }
  return export_telemetry{id_, record.source_result_id,
                          record.admitted_device_bytes, device};
}

void export_reservation::release()
{
  if (!active() || !state_ || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::export_device,
                       0,
                       0};
  }
  auto const device = telemetry().device;
  if (!device.fully_retired) {
    throw memory_error{memory_error_code::live_allocations,
                       execution_stage::result,
                       memory_category::export_device,
                       device.upstream_live_bytes,
                       0};
  }
  state_->release_export(id_);
  id_ = 0;
  resource_.reset();
}

void export_reservation::release_noexcept() noexcept
{
  if (id_ == 0) return;
  if (!state_ || !resource_) std::terminate();
  auto const device = resource_->telemetry();
  if (!device.within_envelope || !device.fully_retired) std::terminate();
  state_->release_export(id_);
  id_ = 0;
  resource_.reset();
}

}
