// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "memory_coordinator_internal.hpp"

namespace cugeo::geometry::cudf {

void coordinator_state::publish_result(std::uint64_t id,
                                       relational_memory_telemetry const& relational,
                                       std::uint64_t export_device_ceiling)
{
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end() || found->second.published) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::process_device,
                       0,
                       0};
  }
  auto const& query = found->second;
  if (query.stage != execution_stage::result) {
    throw memory_error{memory_error_code::invalid_stage_transition,
                       execution_stage::result,
                       memory_category::process_device,
                       static_cast<std::uint64_t>(query.stage),
                       static_cast<std::uint64_t>(execution_stage::result)};
  }
  if (export_device_ceiling > bootstrap.export_device_limit_bytes) {
    throw memory_error{memory_error_code::capacity_exceeded,
                       execution_stage::result,
                       memory_category::export_device,
                       export_device_ceiling,
                       bootstrap.export_device_limit_bytes};
  }
  bool const allocation_shape_valid =
    (relational.upstream_live_bytes == 0) ==
      (relational.upstream_live_allocations == 0);
  if (!relational.within_envelope ||
      relational.envelope_bytes != query.envelope.relational_device_bytes ||
      relational.upstream_live_bytes > relational.charged_live_bytes ||
      !allocation_shape_valid) {
    throw memory_error{memory_error_code::telemetry_mismatch,
                       execution_stage::result,
                       memory_category::query_relational,
                       relational.upstream_live_bytes,
                       query.envelope.relational_device_bytes};
  }

  auto const retained_total = checked_add(query.spatial_live,
                                          relational.upstream_live_bytes,
                                          execution_stage::result,
                                          memory_category::result_relational);
  if (query.spatial_live > query.envelope.spatial_device_bytes ||
      relational.upstream_live_bytes > query.envelope.relational_device_bytes) {
    throw memory_error{memory_error_code::telemetry_mismatch,
                       execution_stage::result,
                       memory_category::process_device,
                       retained_total,
                       query.envelope.relational_device_bytes};
  }
  // The retained bytes already exist, so they are charged without a cap check.
  auto const admitted = checked_add(values.admitted_device_bytes, retained_total,
                                    execution_stage::result,
                                    memory_category::process_device);

  auto categories = values.categories;
  subtract_counter(categories[category_index(memory_category::query_external)],
                   query.envelope.external_device_bytes);
  subtract_counter(categories[category_index(memory_category::query_spatial)],
                   query.envelope.spatial_device_bytes);
  subtract_counter(categories[category_index(memory_category::query_relational)],
                   query.envelope.relational_device_bytes);
  add_counter(categories[category_index(memory_category::result_spatial)],
              query.spatial_live, execution_stage::result,
              memory_category::result_spatial);
  add_counter(categories[category_index(memory_category::result_relational)],
              relational.upstream_live_bytes, execution_stage::result,
              memory_category::result_relational);
  auto stages = values.stages;
  subtract_counter(stages[stage_index(execution_stage::result)], 1);
  enter_terminal_stage(stages[stage_index(execution_stage::completed)]);
  auto const published = checked_add(values.published_results, 1,
                                     execution_stage::result,
                                     memory_category::process_device);
  auto const live_results = checked_add(values.live_results, 1,
                                        execution_stage::result,
                                        memory_category::process_device);

  values.categories = categories;
  values.stages = stages;
  values.admitted_device_bytes = admitted;
  if (values.live_queries == 0) std::terminate();
  --values.live_queries;
  values.live_results = live_results;
  values.peak_live_results = std::max(values.peak_live_results, live_results);
  values.published_results = published;
  found->second.published = true;
  found->second.retained_spatial = query.spatial_live;
  found->second.retained_relational = relational.upstream_live_bytes;
  found->second.unique_relational_allocations = relational.upstream_live_allocations;
  found->second.export_device_ceiling = export_device_ceiling;
}

active_query_record coordinator_state::result(std::uint64_t id) const
{
  std::lock_guard lock{mutex};
  auto const found = values.active.find(id);
  if (found == values.active.end() || !found->second.published) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::result_relational,
                       0,
                       0};
  }
  return found->second;
}

void coordinator_state::reconcile_result_spatial(std::uint64_t id,
                                                 spatial_reconciliation_input const& input)
{
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end() || !found->second.published) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::result_spatial,
                       0,
                       0};
  }
  auto const& before = input.before;
  auto const& after = input.after;
  bool const identity_matches = before.provider == after.provider &&
                                before.device_ordinal == after.device_ordinal &&
                                before.owned_device_limit == after.owned_device_limit &&
                                before.host_limit == after.host_limit;
  bool const snapshots_valid =
    before.owned_device_bytes <= before.owned_device_peak_bytes &&
    after.owned_device_bytes <= after.owned_device_peak_bytes &&
    after.owned_device_peak_bytes >= before.owned_device_peak_bytes &&
    before.host_reserved_bytes <= before.host_reserved_peak_bytes &&
    after.host_reserved_bytes <= after.host_reserved_peak_bytes &&
    after.host_reserved_peak_bytes >= before.host_reserved_peak_bytes &&
    (before.owned_device_limit == 0 ||
     before.owned_device_bytes <= before.owned_device_limit) &&
    (after.owned_device_limit == 0 ||
     after.owned_device_bytes <= after.owned_device_limit) &&
    (before.host_limit == 0 || before.host_reserved_bytes <= before.host_limit) &&
    (after.host_limit == 0 || after.host_reserved_bytes <= after.host_limit) &&
    input.attributed_live_bytes <= after.owned_device_bytes &&
    input.attributed_live_bytes <= input.attributed_peak_bytes &&
    input.attributed_live_bytes <= input.physical_union_peak_bytes &&
    input.physical_union_peak_bytes <= after.owned_device_peak_bytes;
  if (!identity_matches || !snapshots_valid ||
      input.attributed_live_bytes > found->second.spatial_live ||
      input.attributed_peak_bytes > found->second.envelope.spatial_device_bytes) {
    throw memory_error{memory_error_code::telemetry_mismatch,
                       execution_stage::result,
                       memory_category::result_spatial,
                       input.attributed_live_bytes,
                       found->second.spatial_live};
  }
  found->second.spatial_live = input.attributed_live_bytes;
  found->second.spatial_peak =
    std::max(found->second.spatial_peak, input.attributed_peak_bytes);
}

void coordinator_state::release_result(std::uint64_t id) noexcept
{
  std::lock_guard lock{mutex};
  auto found = values.active.find(id);
  if (found == values.active.end()) return;
  if (!found->second.published || found->second.spatial_live != 0 ||
      values.live_results == 0) {
    std::terminate();
  }
  auto const released = found->second.retained_spatial +
                        found->second.retained_relational;
  if (released < found->second.retained_spatial ||
      released > values.admitted_device_bytes) {
    std::terminate();
  }
  subtract_counter(values.categories[category_index(memory_category::result_spatial)],
                   found->second.retained_spatial);
  subtract_counter(values.categories[category_index(memory_category::result_relational)],
                   found->second.retained_relational);
  values.admitted_device_bytes -= released;
  --values.live_results;
  increment_saturating(values.retired_results);
  values.active.erase(found);
}

std::uint64_t coordinator_state::admit_export(std::uint64_t result_id,
                                              export_request request)
{
  std::lock_guard lock{mutex};
  try {
    auto const source = values.active.find(result_id);
    if (source == values.active.end() || !source->second.published) {
      throw memory_error{memory_error_code::inactive_reservation,
                         execution_stage::result,
                         memory_category::export_device,
                         request.device_bytes,
                         0};
    }
    if (request.device_bytes > source->second.export_device_ceiling) {
      throw memory_error{memory_error_code::capacity_exceeded,
                         execution_stage::result,
                         memory_category::export_device,
                         request.device_bytes,
                         source->second.export_device_ceiling};
    }
    auto const export_live =
      values.categories[category_index(memory_category::export_device)].live;
    if (request.device_bytes > bootstrap.export_device_limit_bytes - export_live) {
      throw memory_error{memory_error_code::capacity_exceeded,
                         execution_stage::result,
                         memory_category::export_device,
                         request.device_bytes,
                         bootstrap.export_device_limit_bytes - export_live};
    }
    auto const available = available_device_bytes();
    if (request.device_bytes > available) {
      throw memory_error{memory_error_code::capacity_exceeded,
                         execution_stage::result,
                         memory_category::process_device,
                         request.device_bytes,
                         available};
    }
    if (values.next_export_id == 0 ||
        values.next_export_id == std::numeric_limits<std::uint64_t>::max()) {
      throw memory_error{memory_error_code::arithmetic_overflow,
                         execution_stage::result,
                         memory_category::export_device,
                         1,
                         0};
    }
    auto categories = values.categories;
    add_counter(categories[category_index(memory_category::export_device)],
                request.device_bytes, execution_stage::result,
                memory_category::export_device);
    auto const admitted_device = checked_add(values.admitted_device_bytes,
                                             request.device_bytes,
                                             execution_stage::result,
                                             memory_category::process_device);
    auto const admitted_exports = checked_add(values.admitted_exports, 1,
                                              execution_stage::result,
                                              memory_category::export_device);
    auto const live_exports = checked_add(values.live_exports, 1,
                                          execution_stage::result,
                                          memory_category::export_device);
    auto const export_id = values.next_export_id;
    increment_saturating(export_record_insertion_attempts);
    if (failure_injection.fail_export_record_insertion_on_attempt != 0 &&
        export_record_insertion_attempts ==
          failure_injection.fail_export_record_insertion_on_attempt) {
      throw std::bad_alloc{};
    }
    auto const [unused, inserted] = values.active_exports.emplace(
      export_id, active_export_record{result_id, request.device_bytes});
    (void)unused;
    if (!inserted) {
      throw memory_error{memory_error_code::arithmetic_overflow,
                         execution_stage::result,
                         memory_category::export_device,
                         1,
                         0};
    }
    values.categories = categories;
    values.admitted_device_bytes = admitted_device;
    values.admitted_exports = admitted_exports;
    values.live_exports = live_exports;
    values.peak_live_exports = std::max(values.peak_live_exports, live_exports);
    ++values.next_export_id;
    return export_id;
  } catch (...) {
    increment_saturating(values.rejected_exports);
    throw;
  }
}

active_export_record coordinator_state::export_record(std::uint64_t id) const
{
  std::lock_guard lock{mutex};
  auto const found = values.active_exports.find(id);
  if (found == values.active_exports.end()) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::result,
                       memory_category::export_device,
                       0,
                       0};
  }
  return found->second;
}

void coordinator_state::reject_export() noexcept
{
  std::lock_guard lock{mutex};
  increment_saturating(values.rejected_exports);
}

void coordinator_state::release_export(std::uint64_t id) noexcept
{
  std::lock_guard lock{mutex};
  auto const found = values.active_exports.find(id);
  if (found == values.active_exports.end()) return;
  subtract_counter(values.categories[category_index(memory_category::export_device)],
                   found->second.admitted_device_bytes);
  if (found->second.admitted_device_bytes > values.admitted_device_bytes ||
      values.live_exports == 0) {
    std::terminate();
  }
  values.admitted_device_bytes -= found->second.admitted_device_bytes;
  --values.live_exports;
  values.active_exports.erase(found);
}

}
