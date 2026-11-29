// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "memory_coordinator_internal.hpp"

namespace cugeo::geometry::cudf {

// A query's envelope reserves nothing: its domains share the device
// budget, and its bytes are charged only once a published result retains
// them.
std::uint64_t coordinator_state::admit(query_envelope envelope)
{
  std::lock_guard lock{mutex};
  try {
    if (values.next_query_id == 0 ||
        values.next_query_id == std::numeric_limits<std::uint64_t>::max()) {
      throw memory_error{memory_error_code::arithmetic_overflow,
                         execution_stage::admitted,
                         memory_category::process_device,
                         1,
                         0};
    }

    auto categories = values.categories;
    add_counter(categories[category_index(memory_category::query_external)],
                envelope.external_device_bytes,
                execution_stage::admitted,
                memory_category::query_external);
    add_counter(categories[category_index(memory_category::query_spatial)],
                envelope.spatial_device_bytes,
                execution_stage::admitted,
                memory_category::query_spatial);
    add_counter(categories[category_index(memory_category::query_relational)],
                envelope.relational_device_bytes,
                execution_stage::admitted,
                memory_category::query_relational);
    auto stages = values.stages;
    add_counter(stages[stage_index(execution_stage::admitted)],
                1,
                execution_stage::admitted,
                memory_category::process_device);
    auto const admitted_queries = checked_add(values.admitted_queries,
                                               1,
                                               execution_stage::admitted,
                                               memory_category::process_device);
    auto const live_queries = checked_add(values.live_queries, 1,
                                          execution_stage::admitted,
                                          memory_category::process_device);
    auto const id = values.next_query_id;
    auto const [unused, inserted] = values.active.emplace(id, active_query_record{envelope});
    (void)unused;
    if (!inserted) {
      throw memory_error{memory_error_code::arithmetic_overflow,
                         execution_stage::admitted,
                         memory_category::process_device,
                         1,
                         0};
    }
    values.categories            = categories;
    values.stages                = stages;
    values.admitted_queries      = admitted_queries;
    values.live_queries          = live_queries;
    values.peak_live_queries     = std::max(values.peak_live_queries, live_queries);
    ++values.next_query_id;
    return id;
  } catch (...) {
    increment_saturating(values.rejected_queries);
    throw;
  }
}

void coordinator_state::transition(std::uint64_t id, execution_stage next)
{
  if (static_cast<std::uint32_t>(next) >=
      static_cast<std::uint32_t>(execution_stage::completed)) {
    throw memory_error{memory_error_code::invalid_stage_transition,
                       next,
                       memory_category::process_device,
                       0,
                       0};
  }
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end() || found->second.published) {
    throw memory_error{memory_error_code::inactive_reservation,
                       next,
                       memory_category::process_device,
                       0,
                       0};
  }
  if (found->second.stage == next) { return; }
  if (static_cast<std::uint32_t>(next) <
      static_cast<std::uint32_t>(found->second.stage)) {
    throw memory_error{memory_error_code::invalid_stage_transition,
                       next,
                       memory_category::process_device,
                       0,
                       0};
  }
  auto stages = values.stages;
  subtract_counter(stages[stage_index(found->second.stage)], 1);
  add_counter(stages[stage_index(next)], 1, next, memory_category::process_device);
  values.stages       = stages;
  found->second.stage = next;
}

void coordinator_state::reconcile_spatial(std::uint64_t id, spatial_reconciliation_input const& input)
{
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end() || found->second.published) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::exact_evaluation,
                       memory_category::query_spatial,
                       0,
                       0};
  }
  auto const& before = input.before;
  auto const& after  = input.after;
  bool const identity_matches = before.provider == after.provider &&
                                before.device_ordinal == after.device_ordinal &&
                                before.owned_device_limit == after.owned_device_limit &&
                                before.host_limit == after.host_limit;
  bool const before_consistent =
    before.owned_device_bytes <= before.owned_device_peak_bytes &&
    before.host_reserved_bytes <= before.host_reserved_peak_bytes &&
    (before.owned_device_limit == 0 ||
     before.owned_device_bytes <= before.owned_device_limit) &&
    (before.host_limit == 0 || before.host_reserved_bytes <= before.host_limit);
  bool const after_consistent =
    after.owned_device_bytes <= after.owned_device_peak_bytes &&
    after.host_reserved_bytes <= after.host_reserved_peak_bytes &&
    after.owned_device_peak_bytes >= before.owned_device_peak_bytes &&
    after.host_reserved_peak_bytes >= before.host_reserved_peak_bytes &&
    (after.owned_device_limit == 0 || after.owned_device_bytes <= after.owned_device_limit) &&
    (after.host_limit == 0 || after.host_reserved_bytes <= after.host_limit) &&
    input.attributed_live_bytes <= after.owned_device_bytes &&
    input.physical_union_peak_bytes <= after.owned_device_peak_bytes &&
    input.attributed_live_bytes <= input.attributed_peak_bytes &&
    input.attributed_live_bytes <= input.physical_union_peak_bytes;
  if (!identity_matches || !before_consistent || !after_consistent) {
    throw memory_error{memory_error_code::telemetry_mismatch,
                       found->second.stage,
                       memory_category::query_spatial,
                       input.attributed_peak_bytes,
                       found->second.envelope.spatial_device_bytes};
  }
  if (input.attributed_peak_bytes > found->second.envelope.spatial_device_bytes) {
    throw memory_error{memory_error_code::spatial_envelope_exceeded,
                       found->second.stage,
                       memory_category::query_spatial,
                       input.attributed_peak_bytes,
                       found->second.envelope.spatial_device_bytes};
  }
  found->second.spatial_live = input.attributed_live_bytes;
  found->second.spatial_peak =
    std::max(found->second.spatial_peak, input.attributed_peak_bytes);
}

active_query_record coordinator_state::query(std::uint64_t id) const
{
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end() || found->second.published) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::admitted,
                       memory_category::process_device,
                       0,
                       0};
  }
  return found->second;
}

void coordinator_state::release(std::uint64_t id, execution_stage final_stage) noexcept
{
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end()) { return; }
  if (found->second.published) { std::terminate(); }
  auto const envelope = found->second.envelope;
  subtract_counter(values.categories[category_index(memory_category::query_external)],
                   envelope.external_device_bytes);
  subtract_counter(values.categories[category_index(memory_category::query_spatial)],
                   envelope.spatial_device_bytes);
  subtract_counter(values.categories[category_index(memory_category::query_relational)],
                   envelope.relational_device_bytes);
  subtract_counter(values.stages[stage_index(found->second.stage)], 1);
  enter_terminal_stage(values.stages[stage_index(final_stage)]);
  if (values.live_queries == 0) std::terminate();
  --values.live_queries;
  values.active.erase(found);
}

coordinator_telemetry coordinator_state::telemetry() const
{
  std::lock_guard lock{mutex};
  coordinator_telemetry result{};
  result.bootstrap              = bootstrap;
  result.admitted_device_bytes = values.admitted_device_bytes;
  result.available_device_bytes = available_device_bytes();
  result.live_queries          = values.live_queries;
  result.peak_live_queries     = values.peak_live_queries;
  result.admitted_queries      = values.admitted_queries;
  result.rejected_queries      = values.rejected_queries;
  result.live_input_reservations = values.active_inputs.size();
  result.peak_live_input_reservations = values.peak_live_inputs;
  result.admitted_input_reservations = values.admitted_inputs;
  result.rejected_input_reservations = values.rejected_inputs;
  result.unique_external_input_allocations = values.external_inputs.size();
  result.live_result_reservations = values.live_results;
  result.peak_live_result_reservations = values.peak_live_results;
  result.published_result_reservations = values.published_results;
  result.retired_result_reservations = values.retired_results;
  result.live_export_reservations = values.live_exports;
  result.peak_live_export_reservations = values.peak_live_exports;
  result.admitted_export_reservations = values.admitted_exports;
  result.rejected_export_reservations = values.rejected_exports;
  auto const resources = export_lifetime->snapshot();
  result.live_export_resource_adaptors = resources[0];
  result.constructed_export_resource_adaptors = resources[1];
  result.destroyed_export_resource_adaptors = resources[2];
  result.categories            = values.categories;
  result.stages                = values.stages;
  return result;
}

}
