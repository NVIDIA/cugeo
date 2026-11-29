// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "memory_coordinator_internal.hpp"

namespace cugeo::geometry::cudf {

std::uint64_t coordinator_state::admit_input(normalized_input_request request)
{
  std::lock_guard lock{mutex};
  try {
    if (bootstrap.input_device_limit_bytes == 0 &&
        (request.owned_device_bytes != 0 || !request.external.empty())) {
      throw memory_error{memory_error_code::capacity_exceeded,
                         execution_stage::input,
                         memory_category::input_owned,
                         request.owned_device_bytes,
                         0};
    }
    std::uint64_t newly_charged_external = 0;
    for (auto const& [key, requested] : request.external) {
      auto const found = values.external_inputs.find(key);
      if (found == values.external_inputs.end()) {
        auto const next = values.external_inputs.lower_bound(key);
        if (next != values.external_inputs.end() &&
            next->first.cuda_context == key.cuda_context &&
            next->first.allocation_base <
              key.allocation_base + requested.allocation_bytes) {
          throw memory_error{memory_error_code::invalid_configuration,
                             execution_stage::input,
                             memory_category::input_external,
                             requested.allocation_bytes,
                             next->second.allocation_bytes};
        }
        if (next != values.external_inputs.begin()) {
          auto const previous = std::prev(next);
          if (previous->first.cuda_context == key.cuda_context &&
              key.allocation_base <
                previous->first.allocation_base +
                  previous->second.allocation_bytes) {
            throw memory_error{memory_error_code::invalid_configuration,
                               execution_stage::input,
                               memory_category::input_external,
                               requested.allocation_bytes,
                               previous->second.allocation_bytes};
          }
        }
        newly_charged_external = checked_add(
          newly_charged_external, requested.allocation_bytes,
          execution_stage::input, memory_category::input_external);
      } else if (found->second.allocation_bytes != requested.allocation_bytes ||
                 found->second.owner_key != requested.owner_key ||
                 found->second.references ==
                   std::numeric_limits<std::uint64_t>::max()) {
        throw memory_error{memory_error_code::invalid_configuration,
                           execution_stage::input,
                           memory_category::input_external,
                           requested.allocation_bytes,
                           found->second.allocation_bytes};
      }
    }
    auto const added = checked_add(request.owned_device_bytes,
                                   newly_charged_external,
                                   execution_stage::input,
                                   memory_category::input_owned);
    auto const input_live = checked_add(
      values.categories[category_index(memory_category::input_owned)].live,
      values.categories[category_index(memory_category::input_external)].live,
      execution_stage::input, memory_category::input_owned);
    auto const requested_input_live = checked_add(
      input_live, added, execution_stage::input, memory_category::input_owned);
    if (requested_input_live > bootstrap.input_device_limit_bytes) {
      throw memory_error{memory_error_code::capacity_exceeded,
                         execution_stage::input,
                         memory_category::input_owned,
                         added,
                         bootstrap.input_device_limit_bytes - input_live};
    }
    auto const available = available_device_bytes();
    if (added > available) {
      throw memory_error{memory_error_code::capacity_exceeded,
                         execution_stage::input,
                         memory_category::process_device,
                         added,
                         available};
    }
    if (values.next_input_id == 0 ||
        values.next_input_id == std::numeric_limits<std::uint64_t>::max()) {
      throw memory_error{memory_error_code::arithmetic_overflow,
                         execution_stage::input,
                         memory_category::process_device,
                         1,
                         0};
    }

    auto categories = values.categories;
    add_counter(categories[category_index(memory_category::input_owned)],
                request.owned_device_bytes, execution_stage::input,
                memory_category::input_owned);
    add_counter(categories[category_index(memory_category::input_external)],
                newly_charged_external, execution_stage::input,
                memory_category::input_external);
    auto const admitted = checked_add(values.admitted_device_bytes, added,
                                      execution_stage::input,
                                      memory_category::process_device);
    auto const admitted_inputs = checked_add(values.admitted_inputs, 1,
                                              execution_stage::input,
                                              memory_category::process_device);
    auto const live_inputs = checked_add(
      static_cast<std::uint64_t>(values.active_inputs.size()), 1,
      execution_stage::input, memory_category::process_device);

    active_input_record active{};
    active.owned_device_bytes = request.owned_device_bytes;
    active.external_device_bytes = request.external_device_bytes;
    active.external_allocations.reserve(request.external.size());
    for (auto const& [key, unused] : request.external) {
      (void)unused;
      active.external_allocations.push_back(key);
    }
    std::vector<std::pair<external_input_key, bool>> modified;
    modified.reserve(request.external.size());
    auto const id = values.next_input_id;
    auto const [active_at, inserted] = values.active_inputs.emplace(id, std::move(active));
    (void)active_at;
    if (!inserted) {
      throw memory_error{memory_error_code::arithmetic_overflow,
                         execution_stage::input,
                         memory_category::process_device,
                         1,
                         0};
    }
    try {
      for (auto const& [key, requested] : request.external) {
        auto found = values.external_inputs.find(key);
        if (found == values.external_inputs.end()) {
          auto const [created, created_ok] = values.external_inputs.emplace(key, requested);
          if (!created_ok) std::terminate();
          (void)created;
          modified.emplace_back(key, true);
        } else {
          ++found->second.references;
          modified.emplace_back(key, false);
        }
      }
    } catch (...) {
      for (auto it = modified.rbegin(); it != modified.rend(); ++it) {
        auto found = values.external_inputs.find(it->first);
        if (found == values.external_inputs.end()) std::terminate();
        if (it->second) {
          values.external_inputs.erase(found);
        } else {
          if (found->second.references <= 1) std::terminate();
          --found->second.references;
        }
      }
      values.active_inputs.erase(id);
      throw;
    }
    values.categories = categories;
    values.admitted_device_bytes = admitted;
    values.admitted_inputs = admitted_inputs;
    values.peak_live_inputs = std::max(values.peak_live_inputs, live_inputs);
    ++values.next_input_id;
    return id;
  } catch (...) {
    increment_saturating(values.rejected_inputs);
    throw;
  }
}

persistent_input_telemetry coordinator_state::input(std::uint64_t id) const
{
  std::lock_guard lock{mutex};
  auto const found = values.active_inputs.find(id);
  if (found == values.active_inputs.end()) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::input,
                       memory_category::input_owned,
                       0,
                       0};
  }
  return persistent_input_telemetry{
    id, found->second.owned_device_bytes, found->second.external_device_bytes,
    static_cast<std::uint64_t>(found->second.external_allocations.size())};
}

void coordinator_state::release_input_owned_bytes(std::uint64_t id, std::uint64_t bytes)
{
  std::lock_guard lock{mutex};
  auto found = values.active_inputs.find(id);
  if (found == values.active_inputs.end()) {
    throw memory_error{memory_error_code::inactive_reservation,
                       execution_stage::input,
                       memory_category::input_owned,
                       bytes,
                       0};
  }
  if (bytes > found->second.owned_device_bytes ||
      bytes > values.admitted_device_bytes) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::input,
                       memory_category::input_owned,
                       bytes,
                       found->second.owned_device_bytes};
  }
  found->second.owned_device_bytes -= bytes;
  subtract_counter(values.categories[category_index(memory_category::input_owned)],
                   bytes);
  values.admitted_device_bytes -= bytes;
}

void coordinator_state::release_input(std::uint64_t id) noexcept
{
  std::lock_guard lock{mutex};
  auto found = values.active_inputs.find(id);
  if (found == values.active_inputs.end()) return;
  std::uint64_t released_external = 0;
  for (auto const& key : found->second.external_allocations) {
    auto allocation = values.external_inputs.find(key);
    if (allocation == values.external_inputs.end() || allocation->second.references == 0) {
      std::terminate();
    }
    --allocation->second.references;
    if (allocation->second.references == 0) {
      if (allocation->second.allocation_bytes >
          std::numeric_limits<std::uint64_t>::max() - released_external) {
        std::terminate();
      }
      released_external += allocation->second.allocation_bytes;
      values.external_inputs.erase(allocation);
    }
  }
  auto const released = found->second.owned_device_bytes + released_external;
  subtract_counter(values.categories[category_index(memory_category::input_owned)],
                   found->second.owned_device_bytes);
  subtract_counter(values.categories[category_index(memory_category::input_external)],
                   released_external);
  if (released > values.admitted_device_bytes) std::terminate();
  values.admitted_device_bytes -= released;
  values.active_inputs.erase(found);
}

}
