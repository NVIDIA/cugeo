// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checked_gather.hpp"

#include "api_boundary.hpp"
#include "zeroing_device_resource.hpp"

#include <cuda_runtime_api.h>

#include <limits>
#include <memory>
#include <new>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr auto kMaximumRows =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

bool identity_equal(cugeo_geometry_cudf_identity const& left,
                    cugeo_geometry_cudf_identity const& right) noexcept {
  return left.hi == right.hi && left.lo == right.lo;
}

bool gather_side(std::uint32_t side) noexcept {
  return side == CUGEO_GEOMETRY_CUDF_INDEX_ROLE_LEFT || side == CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT;
}

void require_success(cugeo_geometry_cudf_status status, char const* subject) {
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, subject);
}

void require_ops(NativeRelationalOps const& ops) {
  if (ops.projected_row_count == nullptr || ops.allocate == nullptr ||
      ops.destroy_buffer == nullptr || ops.clear_status == nullptr ||
      ops.launch_validate_narrow == nullptr || ops.read_status == nullptr ||
      ops.synchronize_status == nullptr || ops.gather == nullptr ||
      ops.destroy_gathered == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "checked gather operations");
  }
}

void require_buffer(GatherDeviceBuffer const& buffer, std::uint64_t bytes,
                    char const* subject) {
  if (buffer.owner == nullptr || buffer.data == nullptr ||
      buffer.size_bytes != bytes || buffer.capacity_bytes < bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
  }
}

void require_lifetime(CheckedGatherLifetimeOps const& lifetime) {
  if (lifetime.retain_context == nullptr ||
      lifetime.release_context == nullptr ||
      lifetime.retain_resource == nullptr ||
      lifetime.release_resource == nullptr ||
      lifetime.enter_primary == nullptr || lifetime.leave_primary == nullptr ||
      lifetime.quarantine == nullptr || lifetime.resource_owner == nullptr ||
      lifetime.context_state == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "checked gather lifetime");
  }
}

}

struct CheckedGatherQuarantine final {
  NativeRelationalOps ops{};
  CheckedGatherLifetimeOps lifetime{};
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref query_resource;
  ZeroingDeviceResource zeroing_resource;
  GatherDeviceBuffer narrowed{};
  GatherDeviceBuffer device_status{};
  std::unique_ptr<std::uint32_t> host_status;
  void* gathered{};
  bool resource_retained{};
  bool context_retained{};
  bool work_submitted{};

  CheckedGatherQuarantine(NativeRelationalOps const& selected_ops,
                          CheckedGatherLifetimeOps const& selected_lifetime,
                          ::cuda::stream_ref selected_stream,
                          rmm::device_async_resource_ref selected_resource)
      : ops(selected_ops), lifetime(selected_lifetime), stream(selected_stream),
        query_resource(selected_resource),
        zeroing_resource(selected_resource, selected_stream) {}

  rmm::device_async_resource_ref working_resource() noexcept {
    return ops.zero_initialize_allocations
               ? rmm::device_async_resource_ref{zeroing_resource}
               : query_resource;
  }
};

namespace {

bool closure_empty(CheckedGatherQuarantine const& closure) noexcept {
  return closure.narrowed.owner == nullptr && closure.narrowed.data == nullptr &&
         closure.device_status.owner == nullptr &&
         closure.device_status.data == nullptr && closure.host_status == nullptr &&
         closure.gathered == nullptr && !closure.resource_retained &&
         !closure.context_retained;
}

bool physical_storage_empty(CheckedGatherQuarantine const& closure) noexcept {
  return closure.narrowed.owner == nullptr && closure.narrowed.data == nullptr &&
         closure.device_status.owner == nullptr &&
         closure.device_status.data == nullptr && closure.gathered == nullptr;
}

bool execution_storage_empty(CheckedGatherQuarantine const& closure) noexcept {
  return physical_storage_empty(closure) && closure.host_status == nullptr &&
         !closure.resource_retained;
}

cugeo_geometry_cudf_status cleanup_physical_once(
    CheckedGatherQuarantine& closure) noexcept {
  if (closure.gathered != nullptr) {
    // A native destructor may enqueue its deallocation on this stream. Keep the
    // resource and host closure retained until a later synchronization proves
    // that deallocation retired.
    closure.work_submitted = true;
    auto const status = closure.ops.destroy_gathered(closure.gathered);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
    closure.gathered = nullptr;
  }
  if (closure.device_status.owner != nullptr ||
      closure.device_status.data != nullptr) {
    closure.work_submitted = true;
    auto const status =
      closure.ops.destroy_buffer(&closure.device_status, closure.stream);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
    if (closure.device_status.owner != nullptr ||
        closure.device_status.data != nullptr) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
  }
  if (closure.narrowed.owner != nullptr || closure.narrowed.data != nullptr) {
    closure.work_submitted = true;
    auto const status = closure.ops.destroy_buffer(&closure.narrowed,
                                                   closure.stream);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
    if (closure.narrowed.owner != nullptr || closure.narrowed.data != nullptr) {
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    }
  }
  return physical_storage_empty(closure) ? CUGEO_GEOMETRY_CUDF_SUCCESS
                                         : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

cugeo_geometry_cudf_status retire_while_current(CheckedGatherQuarantine& closure) noexcept {
  cugeo_geometry_cudf_status last = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  for (unsigned attempt = 0; attempt < 2; ++attempt) {
    if (closure.work_submitted) {
      last = closure.ops.synchronize_status(closure.stream);
      if (last != CUGEO_GEOMETRY_CUDF_SUCCESS) continue;
      closure.work_submitted = false;
    }

    last = cleanup_physical_once(closure);
    if (last != CUGEO_GEOMETRY_CUDF_SUCCESS) continue;

    // Successful native destructors may themselves be asynchronous. Confirm
    // their stream retirement before dropping the query resource or host state.
    if (closure.work_submitted) {
      last = closure.ops.synchronize_status(closure.stream);
      if (last != CUGEO_GEOMETRY_CUDF_SUCCESS) continue;
      closure.work_submitted = false;
    }

    if (closure.resource_retained) {
      last =
          closure.lifetime.release_resource(closure.lifetime.resource_owner);
      if (last != CUGEO_GEOMETRY_CUDF_SUCCESS) continue;
      closure.resource_retained = false;
    }
    closure.host_status.reset();
    return execution_storage_empty(closure) ? CUGEO_GEOMETRY_CUDF_SUCCESS
                                            : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return last;
}

void quarantine(CheckedGatherQuarantine* closure) noexcept {
  closure->lifetime.quarantine(closure->lifetime.quarantine_state, closure);
}

bool release_context_and_delete(CheckedGatherQuarantine* closure) noexcept {
  if (closure->context_retained) {
    auto const status =
        closure->lifetime.release_context(closure->lifetime.context_state);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      quarantine(closure);
      return false;
    }
    closure->context_retained = false;
  }
  if (!closure_empty(*closure)) {
    quarantine(closure);
    return false;
  }
  delete closure;
  return true;
}

bool retire_detached(CheckedGatherQuarantine* closure) noexcept {
  for (unsigned enter_attempt = 0; enter_attempt < 2; ++enter_attempt) {
    if (closure->lifetime.enter_primary(closure->lifetime.context_state) !=
        CUGEO_GEOMETRY_CUDF_SUCCESS) {
      continue;
    }
    auto const retired = retire_while_current(*closure);
    auto const left =
      closure->lifetime.leave_primary(closure->lifetime.context_state);
    if (retired == CUGEO_GEOMETRY_CUDF_SUCCESS && left == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      return release_context_and_delete(closure);
    }
    // A failed leave has unspecified current-context state. Do not attempt a
    // second entry or touch the retained closure again.
    if (left != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      quarantine(closure);
      return false;
    }
    break;
  }
  quarantine(closure);
  return false;
}

void retire_active_after_failure(CheckedGatherQuarantine* closure) noexcept {
  auto const retired = retire_while_current(*closure);
  auto const left =
    closure->lifetime.leave_primary(closure->lifetime.context_state);
  if (retired == CUGEO_GEOMETRY_CUDF_SUCCESS && left == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    (void)release_context_and_delete(closure);
    return;
  }
  // Storage remains live. Regardless of leave status, transfer the complete
  // bounded closure without invoking another destructor.
  (void)left;
  quarantine(closure);
}

}

std::uint64_t checked_gather_extent(std::uint64_t count,
                                    std::uint64_t width) {
  if (width != 0 && count > std::numeric_limits<std::uint64_t>::max() / width) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "checked gather byte extent");
  }
  auto const result = count * width;
  if (result > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "checked gather size_t extent");
  }
  return result;
}

CheckedGatherPreflight preflight_checked_gather(
    CheckedGatherRequest const& request) {
  auto const input_bytes =
      checked_gather_extent(request.map_rows, sizeof(std::uint64_t));
  auto const narrowed_bytes =
      checked_gather_extent(request.map_rows, sizeof(std::int32_t));
  if (request.source_rows > kMaximumRows || request.map_rows > kMaximumRows ||
      request.result_rows > kMaximumRows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "checked gather row limit");
  }
  if (request.map_index_type != CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "checked gather map type");
  }
  if (request.map_nullable > 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "checked gather map nullability encoding");
  }
  if (request.map_nullable != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
                      "checked gather nullable map");
  }
  if (request.map_value_bytes != input_bytes ||
      ((request.map_values == 0) != (input_bytes == 0))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "checked gather map extent");
  }
  if (request.result_rows != request.map_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "checked gather result rows");
  }
  if (!gather_side(request.source_side) ||
      !gather_side(request.map_side) ||
      request.source_side != request.map_side) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "checked gather side");
  }
  if (!identity_nonzero(request.source_domain) ||
      !identity_nonzero(request.map_domain) ||
      !identity_equal(request.source_domain, request.map_domain)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "checked gather row domain");
  }
  if (request.missing_sentinel_present > 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "checked gather sentinel encoding");
  }
  if (request.missing_sentinel_present != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "checked gather inner sentinel");
  }
  if (request.reserved != 0 || request.missing_sentinel != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "checked gather reserved");
  }

  return {static_cast<std::int32_t>(request.source_rows),
          static_cast<std::int32_t>(request.map_rows), input_bytes,
          narrowed_bytes, request.map_values};
}

CheckedGatherResult::CheckedGatherResult(CheckedGatherResult&& other) noexcept
    : closure_(std::exchange(other.closure_, nullptr)) {}

CheckedGatherResult& CheckedGatherResult::operator=(
    CheckedGatherResult&& other) noexcept {
  if (this != &other) {
    reset();
    closure_ = std::exchange(other.closure_, nullptr);
  }
  return *this;
}

CheckedGatherResult::~CheckedGatherResult() noexcept { reset(); }

void CheckedGatherResult::reset() noexcept {
  auto* closure = std::exchange(closure_, nullptr);
  if (closure != nullptr) (void)retire_detached(closure);
}

void* CheckedGatherResult::owner() const noexcept {
  return closure_ == nullptr ? nullptr : closure_->gathered;
}

bool retry_quarantined_checked_gather(
    CheckedGatherQuarantine* closure) noexcept {
  return closure != nullptr && retire_detached(closure);
}

CheckedGatherResult execute_checked_gather(
    CheckedGatherRequest const& request, void const* projected_table,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    NativeRelationalOps const& ops,
    CheckedGatherLifetimeOps const& lifetime) {
  auto const checked = preflight_checked_gather(request);
  require_ops(ops);
  require_lifetime(lifetime);
  if (projected_table == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "checked gather projected table");
  }

  auto* closure = new CheckedGatherQuarantine{
      ops, lifetime, execution_stream, query_resource};
  auto const context_retain_status =
      lifetime.retain_context(lifetime.context_state);
  if (context_retain_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    delete closure;
    throw StatusError(context_retain_status, "checked gather context retain");
  }
  closure->context_retained = true;
  auto const retain_status =
      lifetime.retain_resource(lifetime.resource_owner);
  if (retain_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    (void)retire_detached(closure);
    throw StatusError(retain_status, "checked gather resource retain");
  }
  closure->resource_retained = true;

  bool primary_current = false;
  try {
    // The callback may retain this pointer after read_status returns, so it is
    // closure-owned rather than stack-owned.
    closure->host_status = std::make_unique<std::uint32_t>(0);
    require_success(lifetime.enter_primary(lifetime.context_state),
                    "checked gather primary context entry");
    primary_current = true;

    std::uint64_t projected_rows{};
    require_success(ops.projected_row_count(projected_table, &projected_rows),
                    "checked gather projected rows");
    if (projected_rows != request.source_rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                        "checked gather projected row count");
    }

    void const* narrowed_map{};
    if (checked.map_rows != 0) {
      // Allocation and every operation below may enqueue work or leave a
      // partially initialized owner. Mark the closure before making the call.
      closure->work_submitted = true;
      require_success(
          ops.allocate(checked.narrowed_bytes, alignof(std::int32_t),
                       execution_stream, closure->working_resource(),
                       &closure->narrowed),
          "checked gather narrowed allocation");
      require_buffer(closure->narrowed, checked.narrowed_bytes,
                     "checked gather narrowed buffer");
      require_success(
          ops.allocate(sizeof(std::uint32_t), alignof(std::uint32_t),
                       execution_stream, closure->working_resource(),
                       &closure->device_status),
          "checked gather status allocation");
      require_buffer(closure->device_status, sizeof(std::uint32_t),
                     "checked gather status buffer");

      require_success(ops.clear_status(closure->device_status.data,
                                       sizeof(std::uint32_t), execution_stream),
                      "checked gather status clear");
      DeviceCheckedGatherRequest const device_request{
          static_cast<std::uint64_t>(checked.source_rows),
          static_cast<std::uint64_t>(checked.map_rows), checked.map_values,
          reinterpret_cast<std::uintptr_t>(closure->narrowed.data)};
      require_success(
          ops.launch_validate_narrow(device_request,
                                     closure->device_status.data,
                                     execution_stream),
          "checked gather validation launch");
      require_success(ops.read_status(closure->device_status.data,
                                      closure->host_status.get(),
                                      execution_stream),
                      "checked gather status read");
      require_success(ops.synchronize_status(execution_stream),
                      "checked gather status synchronization");
      if (*closure->host_status == kDeviceGatherInvalidIndex) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                          "checked gather map value");
      }
      if (*closure->host_status != kDeviceGatherValid) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "checked gather device status");
      }
      narrowed_map = closure->narrowed.data;
    }

    closure->work_submitted = true;
    require_success(
        ops.gather(projected_table, narrowed_map, checked.map_rows,
                   GatherBoundsPolicy::dont_check,
                   GatherNegativeIndexPolicy::not_allowed, execution_stream,
                   closure->working_resource(), &closure->gathered),
        "checked gather libcudf call");
    if (closure->gathered == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "checked gather missing result");
    }

    auto const leave_status =
        lifetime.leave_primary(lifetime.context_state);
    primary_current = false;
    if (leave_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      // Current-context state is unspecified and storage is live. The callback
      // is now the only owner and may retry from a known thread/context later.
      quarantine(closure);
      closure = nullptr;
      throw StatusError(leave_status,
                        "checked gather primary context exit");
    }
    return CheckedGatherResult{std::exchange(closure, nullptr)};
  } catch (...) {
    if (closure != nullptr) {
      if (primary_current) {
        retire_active_after_failure(closure);
      } else {
        (void)retire_detached(closure);
      }
    }
    throw;
  }
}

}
