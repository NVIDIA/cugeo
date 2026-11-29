// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cudf/memory_coordinator.hpp"

#include "memory_coordinator_internal.hpp"

namespace cugeo::geometry::cudf {
namespace {

std::string error_message(memory_error_code code,
                          execution_stage stage,
                          memory_category category,
                          std::uint64_t requested,
                          std::uint64_t available)
{
  return "cugeo-geometry-cudf memory error code=" + std::to_string(static_cast<std::uint32_t>(code)) +
         " stage=" + std::string{name(stage)} + " category=" + std::string{name(category)} +
         " requested=" + std::to_string(requested) + " available=" +
         std::to_string(available);
}

normalized_input_request normalize_input_request(persistent_input_request request)
{
  normalized_input_request result{};
  result.owned_device_bytes = request.owned_device_bytes;
  std::map<external_input_key, external_input_record> unique;
  for (auto const& claim : request.external_allocations) {
    if (claim.cuda_context == 0 || claim.allocation_base == 0 ||
        claim.allocation_bytes == 0 || claim.owner_key == 0 ||
        claim.allocation_bytes >
          std::numeric_limits<std::uintptr_t>::max() - claim.allocation_base) {
      throw memory_error{memory_error_code::invalid_configuration,
                         execution_stage::input,
                         memory_category::input_external,
                         claim.allocation_bytes,
                         0};
    }
    external_input_key key{claim.cuda_context, claim.allocation_base};
    auto const [found, inserted] = unique.emplace(
      key, external_input_record{claim.allocation_bytes, claim.owner_key, 1});
    if (!inserted && (found->second.allocation_bytes != claim.allocation_bytes ||
                      found->second.owner_key != claim.owner_key)) {
      throw memory_error{memory_error_code::invalid_configuration,
                         execution_stage::input,
                         memory_category::input_external,
                         claim.allocation_bytes,
                         found->second.allocation_bytes};
    }
  }
  external_input_key previous_key{};
  std::uint64_t previous_bytes{};
  bool have_previous = false;
  result.external.reserve(unique.size());
  for (auto const& [key, value] : unique) {
    if (have_previous && previous_key.cuda_context == key.cuda_context &&
        key.allocation_base < previous_key.allocation_base + previous_bytes) {
      throw memory_error{memory_error_code::invalid_configuration,
                         execution_stage::input,
                         memory_category::input_external,
                         value.allocation_bytes,
                         0};
    }
    result.external_device_bytes = checked_add(
      result.external_device_bytes, value.allocation_bytes,
      execution_stage::input, memory_category::input_external);
    result.external.emplace_back(key, value);
    previous_key = key;
    previous_bytes = value.allocation_bytes;
    have_previous = true;
  }
  return result;
}

}

std::string_view name(memory_error_code value) noexcept
{
  switch (value) {
    case memory_error_code::invalid_configuration: return "invalid_configuration";
    case memory_error_code::arithmetic_overflow: return "arithmetic_overflow";
    case memory_error_code::capacity_exceeded: return "capacity_exceeded";
    case memory_error_code::inactive_reservation: return "inactive_reservation";
    case memory_error_code::invalid_stage_transition: return "invalid_stage_transition";
    case memory_error_code::relational_envelope_exceeded: return "relational_envelope_exceeded";
    case memory_error_code::spatial_envelope_exceeded: return "spatial_envelope_exceeded";
    case memory_error_code::live_allocations: return "live_allocations";
    case memory_error_code::telemetry_mismatch: return "telemetry_mismatch";
    case memory_error_code::resource_initialization_failed:
      return "resource_initialization_failed";
  }
  return "unknown";
}

std::string_view name(memory_category value) noexcept
{
  switch (value) {
    case memory_category::process_device: return "process_device";
    case memory_category::query_external: return "query_external";
    case memory_category::query_spatial: return "query_spatial";
    case memory_category::query_relational: return "query_relational";
    case memory_category::process_pinned_host: return "process_pinned_host";
    case memory_category::input_owned: return "input_owned";
    case memory_category::input_external: return "input_external";
    case memory_category::result_spatial: return "result_spatial";
    case memory_category::result_relational: return "result_relational";
    case memory_category::export_device: return "export_device";
    case memory_category::count: break;
  }
  return "unknown";
}

std::string_view name(execution_stage value) noexcept
{
  switch (value) {
    case execution_stage::admitted: return "admitted";
    case execution_stage::input: return "input";
    case execution_stage::decode: return "decode";
    case execution_stage::prune: return "prune";
    case execution_stage::candidates: return "candidates";
    case execution_stage::exact_evaluation: return "exact_evaluation";
    case execution_stage::filter: return "filter";
    case execution_stage::aggregate: return "aggregate";
    case execution_stage::encode: return "encode";
    case execution_stage::result: return "result";
    case execution_stage::completed: return "completed";
    case execution_stage::cancelled: return "cancelled";
    case execution_stage::count: break;
  }
  return "unknown";
}

std::string_view name(pinned_host_policy value) noexcept
{
  switch (value) {
    case pinned_host_policy::disabled: return "disabled";
    case pinned_host_policy::application_managed: return "application_managed";
    case pinned_host_policy::libcudf_default_pool: return "libcudf_default_pool";
  }
  return "unknown";
}

memory_error::memory_error(memory_error_code code,
                           execution_stage stage,
                           memory_category category,
                           std::uint64_t requested_bytes,
                           std::uint64_t available_bytes)
  : std::runtime_error{error_message(code, stage, category, requested_bytes, available_bytes)},
    code_{code},
    stage_{stage},
    category_{category},
    requested_bytes_{requested_bytes},
    available_bytes_{available_bytes}
{
}

memory_coordinator::memory_coordinator(bootstrap_envelope bootstrap)
  : memory_coordinator{bootstrap, memory_failure_injection{}}
{
}

memory_coordinator::memory_coordinator(
  bootstrap_envelope bootstrap, memory_failure_injection failure_injection)
{
  if (bootstrap.device_cap_bytes == 0 ||
      bootstrap.process_device_obligations_bytes > bootstrap.device_cap_bytes ||
      bootstrap.input_device_limit_bytes > bootstrap.device_cap_bytes) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::admitted,
                       memory_category::process_device,
                       bootstrap.process_device_obligations_bytes,
                       bootstrap.device_cap_bytes};
  }
  if (bootstrap.export_device_limit_bytes > bootstrap.device_cap_bytes) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::result,
                       memory_category::export_device,
                       bootstrap.export_device_limit_bytes,
                       bootstrap.device_cap_bytes};
  }
  bool valid_host_policy = false;
  switch (bootstrap.pinned_host) {
    case pinned_host_policy::disabled:
      valid_host_policy = bootstrap.pinned_host_reserved_bytes == 0 &&
                          bootstrap.pinned_host_limit_bytes == 0;
      break;
    case pinned_host_policy::application_managed:
      valid_host_policy = bootstrap.pinned_host_limit_bytes > 0 &&
                          bootstrap.pinned_host_reserved_bytes <=
                            bootstrap.pinned_host_limit_bytes;
      break;
    case pinned_host_policy::libcudf_default_pool:
      valid_host_policy = bootstrap.pinned_host_reserved_bytes > 0 &&
                          bootstrap.pinned_host_reserved_bytes <=
                            bootstrap.pinned_host_limit_bytes;
      break;
  }
  if (!valid_host_policy) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::admitted,
                       memory_category::process_pinned_host,
                       bootstrap.pinned_host_reserved_bytes,
                       bootstrap.pinned_host_limit_bytes};
  }
  try {
    state_ = std::make_shared<coordinator_state>(bootstrap, failure_injection);
  } catch (std::bad_alloc const&) {
    throw memory_error{memory_error_code::resource_initialization_failed,
                       execution_stage::admitted,
                       memory_category::process_device,
                       sizeof(coordinator_state),
                       bootstrap.device_cap_bytes};
  }
}

persistent_input_reservation memory_coordinator::admit_input(
  persistent_input_request request)
{
  if (!state_) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::input,
                       memory_category::process_device,
                       0,
                       0};
  }
  try {
    auto normalized = normalize_input_request(request);
    auto const id = state_->admit_input(std::move(normalized));
    return persistent_input_reservation{state_, id};
  } catch (memory_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw memory_error{memory_error_code::resource_initialization_failed,
                       execution_stage::input,
                       memory_category::input_external,
                       0,
                       0};
  }
}

query_reservation memory_coordinator::admit(query_envelope envelope,
                                            rmm_upstream_resource upstream)
{
  if (!state_) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::admitted,
                       memory_category::process_device,
                       0,
                       0};
  }
  std::unique_ptr<query_resource_state> resource;
  try {
    resource = std::make_unique<query_resource_state>(std::move(upstream),
                                                      envelope.relational_device_bytes);
  } catch (memory_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw memory_error{memory_error_code::resource_initialization_failed,
                       execution_stage::admitted,
                       memory_category::query_relational,
                       envelope.relational_device_bytes,
                       0};
  }
  std::uint64_t id{};
  try {
    id = state_->admit(envelope);
  } catch (memory_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw memory_error{memory_error_code::resource_initialization_failed,
                       execution_stage::admitted,
                       memory_category::process_device,
                       sizeof(active_query_record),
                       0};
  }
  return query_reservation{state_, id, std::move(resource)};
}

coordinator_telemetry memory_coordinator::telemetry() const
{
  if (!state_) {
    throw memory_error{memory_error_code::invalid_configuration,
                       execution_stage::admitted,
                       memory_category::process_device,
                       0,
                       0};
  }
  return state_->telemetry();
}

}
