// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "memory_coordinator_internal.hpp"

namespace cugeo::geometry::cudf {

query_reservation::query_reservation(std::shared_ptr<coordinator_state> state,
                                     std::uint64_t id,
                                     std::unique_ptr<query_resource_state> resource) noexcept
  : state_{std::move(state)}, id_{id}, resource_{std::move(resource)}
{
}

persistent_input_reservation::persistent_input_reservation(
  std::shared_ptr<coordinator_state> state, std::uint64_t id) noexcept
  : state_{std::move(state)}, id_{id}
{
}

persistent_input_reservation::persistent_input_reservation(
  persistent_input_reservation&& other) noexcept
  : state_{std::move(other.state_)}, id_{std::exchange(other.id_, 0)}
{
}

persistent_input_reservation::~persistent_input_reservation() noexcept
{
  if (id_ != 0 && state_) state_->release_input(id_);
}

persistent_input_telemetry persistent_input_reservation::telemetry() const
{
  if (id_ == 0 || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::input,
                       memory_category::input_owned,
                       0,
                       0};
  }
  return state_->input(id_);
}

void persistent_input_reservation::release_owned_bytes(std::uint64_t bytes)
{
  if (id_ == 0 || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::input,
                       memory_category::input_owned,
                       bytes,
                       0};
  }
  state_->release_input_owned_bytes(id_, bytes);
}

void persistent_input_reservation::release()
{
  if (id_ == 0 || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::input,
                       memory_category::input_owned,
                       0,
                       0};
  }
  state_->release_input(id_);
  id_ = 0;
}

query_reservation::query_reservation(query_reservation&& other) noexcept
  : state_{std::move(other.state_)}, id_{std::exchange(other.id_, 0)},
    resource_{std::move(other.resource_)}
{
}

query_reservation::~query_reservation() noexcept
{
  retire_noexcept(execution_stage::cancelled);
}

rmm::device_async_resource_ref query_reservation::relational_resource() const
{
  if (!active() || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::admitted,
                       memory_category::query_relational,
                       0,
                       0};
  }
  return rmm::device_async_resource_ref{resource_->gate};
}

relational_memory_telemetry query_reservation::relational_telemetry() const
{
  if (!active() || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::admitted,
                       memory_category::query_relational,
                       0,
                       0};
  }
  auto result = resource_->telemetry();
  if (!result.within_envelope) {
    throw memory_error{memory_error_code::relational_envelope_exceeded,
                       state_->query(id_).stage,
                       memory_category::query_relational,
                       std::max(result.charged_live_bytes, result.upstream_peak_bytes),
                       result.envelope_bytes};
  }
  return result;
}

query_telemetry query_reservation::telemetry() const
{
  if (!active() || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::admitted,
                       memory_category::process_device,
                       0,
                       0};
  }
  auto const record = state_->query(id_);
  return query_telemetry{id_,
                         record.envelope,
                         record.stage,
                         record.spatial_live,
                         record.spatial_peak,
                         relational_telemetry()};
}

void query_reservation::transition(execution_stage next)
{
  if (!active() || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       next,
                       memory_category::process_device,
                       0,
                       0};
  }
  state_->transition(id_, next);
}

void query_reservation::reconcile_spatial(spatial_reconciliation_input const& input)
{
  if (!active() || !state_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::exact_evaluation,
                       memory_category::query_spatial,
                       input.attributed_peak_bytes,
                       0};
  }
  state_->reconcile_spatial(id_, input);
}

result_reservation query_reservation::publish_result(
  std::uint64_t export_device_ceiling_bytes)
{
  if (!active() || !state_ || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::process_device,
                       0,
                       0};
  }
  resource_->seal_for_promotion([&](relational_memory_telemetry const& relational) {
    if (!relational.within_envelope) {
      throw memory_error{memory_error_code::relational_envelope_exceeded,
                         execution_stage::result,
                         memory_category::query_relational,
                         std::max(relational.charged_live_bytes,
                                  relational.upstream_peak_bytes),
                         relational.envelope_bytes};
    }
    state_->publish_result(id_, relational, export_device_ceiling_bytes);
  });

  // Every operation after the coordinator commit is noexcept. This makes the
  // state transition atomic from the caller's perspective and leaves the query
  // inert only after a fully formed result reservation owns its resource.
  auto const result_id = id_;
  result_reservation result{std::move(state_), result_id, std::move(resource_)};
  id_ = 0;
  return result;
}

void query_reservation::retire(execution_stage final_stage)
{
  if (!active() || !state_ || !resource_) {
    throw memory_error{memory_error_code::inactive_reservation,
                       final_stage,
                       memory_category::process_device,
                       0,
                       0};
  }
  auto const relational = relational_telemetry();
  if (!relational.fully_retired) {
    throw memory_error{memory_error_code::live_allocations,
                       state_->query(id_).stage,
                       memory_category::query_relational,
                       relational.charged_live_bytes,
                       0};
  }
  auto const record = state_->query(id_);
  if (record.spatial_live != 0) {
    throw memory_error{memory_error_code::live_allocations,
                       record.stage,
                       memory_category::query_spatial,
                       record.spatial_live,
                       0};
  }
  state_->release(id_, final_stage);
  id_ = 0;
}

void query_reservation::retire_noexcept(execution_stage final_stage) noexcept
{
  if (id_ == 0) { return; }
  if (!state_ || !resource_) { std::terminate(); }
  auto const relational = resource_->telemetry();
  if (!relational.within_envelope || !relational.fully_retired) { std::terminate(); }
  auto const record = state_->query(id_);
  if (record.spatial_live != 0) { std::terminate(); }
  state_->release(id_, final_stage);
  id_ = 0;
}

void query_reservation::complete()
{
  retire(execution_stage::completed);
}

void query_reservation::cancel()
{
  retire(execution_stage::cancelled);
}

}
