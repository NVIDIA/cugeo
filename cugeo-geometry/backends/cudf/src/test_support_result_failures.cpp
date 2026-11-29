// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../tests/test_support.h"

#include "api_boundary.hpp"
#include "native_arrow_export.hpp"
#include "native_result_state.hpp"
#include "result_export.hpp"
#include "result_handle.hpp"
#include "runtime_bridge.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cuda/stream_ref>

#include <cstdint>

namespace {

struct LeaseFailureInjection final {
  cugeo::geometry::cudf::detail::ResultLeaseOps const* real_ops{};
  std::uint32_t stage{};
  bool fired{};
};

thread_local LeaseFailureInjection* active_lease_failure{};

bool fail_lease_stage(std::uint32_t stage) noexcept {
  if (active_lease_failure == nullptr || active_lease_failure->stage != stage ||
      active_lease_failure->fired) {
    return false;
  }
  active_lease_failure->fired = true;
  return true;
}

CUresult injected_event_create(CUevent* event) noexcept {
  if (fail_lease_stage(CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_CREATE)) {
    return CUDA_ERROR_UNKNOWN;
  }
  return active_lease_failure->real_ops->event_create(event);
}

CUresult injected_event_record(CUevent event, CUstream stream) noexcept {
  if (fail_lease_stage(CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_RECORD)) {
    return CUDA_ERROR_UNKNOWN;
  }
  return active_lease_failure->real_ops->event_record(event, stream);
}

CUresult injected_stream_synchronize(CUstream stream) noexcept {
  if (fail_lease_stage(CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_STREAM_SYNCHRONIZE)) {
    return CUDA_ERROR_UNKNOWN;
  }
  return active_lease_failure->real_ops->stream_synchronize(stream);
}

CUresult injected_event_destroy(CUevent event) noexcept {
  if (fail_lease_stage(CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_DESTROY)) {
    return CUDA_ERROR_UNKNOWN;
  }
  return active_lease_failure->real_ops->event_destroy(event);
}

class ScopedLeaseFailure final {
 public:
  explicit ScopedLeaseFailure(LeaseFailureInjection& injection) {
    if (active_lease_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested lease failure injection");
    }
    active_lease_failure = &injection;
  }

  ScopedLeaseFailure(ScopedLeaseFailure const&) = delete;
  ScopedLeaseFailure& operator=(ScopedLeaseFailure const&) = delete;

  ~ScopedLeaseFailure() { active_lease_failure = nullptr; }
};

bool valid_lease_failure_stage(std::uint32_t stage) noexcept {
  return stage >= CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_CREATE &&
         stage <= CUGEO_GEOMETRY_CUDF_TEST_LEASE_FAIL_EVENT_DESTROY;
}

struct ResultStateFailureInjection final {
  cugeo::geometry::cudf::detail::NativeResultOps const* real_ops{};
  std::uint32_t stage{};
  std::uint64_t enter_calls{};
  std::uint64_t leave_calls{};
  std::uint64_t create_calls{};
  std::uint64_t record_calls{};
  std::uint64_t synchronize_calls{};
  std::uint64_t destroy_calls{};
  std::uint64_t quarantine_calls{};
  bool fired{};
};

thread_local ResultStateFailureInjection* active_result_state_failure{};

bool fail_result_state_stage(std::uint32_t stage) noexcept {
  if (active_result_state_failure == nullptr ||
      active_result_state_failure->stage != stage ||
      active_result_state_failure->fired) {
    return false;
  }
  active_result_state_failure->fired = true;
  return true;
}

cugeo_geometry_cudf_status injected_result_state_enter(void* context) noexcept {
  if (active_result_state_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_result_state_failure->enter_calls;
  if (active_result_state_failure->enter_calls == 2 &&
      fail_result_state_stage(
          CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_ENTRY)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_result_state_failure->real_ops->enter_context(context);
}

cugeo_geometry_cudf_status injected_result_state_leave(void* context) noexcept {
  if (active_result_state_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_result_state_failure->leave_calls;
  auto const stage = active_result_state_failure->leave_calls == 1
                         ? CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_CONTEXT_POP
                         : CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_POP;
  if (fail_result_state_stage(stage)) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  return active_result_state_failure->real_ops->leave_context(context);
}

cugeo_geometry_cudf_status injected_result_state_create(void* context,
                                          CUevent* event) noexcept {
  if (active_result_state_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_result_state_failure->create_calls;
  if (fail_result_state_stage(
          CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_result_state_failure->real_ops->create_event(context, event);
}

cugeo_geometry_cudf_status injected_result_state_record(void* context, CUevent event,
                                          ::cuda::stream_ref stream) noexcept {
  if (active_result_state_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_result_state_failure->record_calls;
  if (fail_result_state_stage(
          CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_result_state_failure->real_ops->record_event(context, event,
                                                              stream);
}

cugeo_geometry_cudf_status injected_result_state_synchronize(
    void* context, ::cuda::stream_ref stream) noexcept {
  if (active_result_state_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_result_state_failure->synchronize_calls;
  if (fail_result_state_stage(
          CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_STREAM_SYNCHRONIZE)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_result_state_failure->real_ops->synchronize(context, stream);
}

cugeo_geometry_cudf_status injected_result_state_destroy(void* context,
                                           CUevent event) noexcept {
  if (active_result_state_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_result_state_failure->destroy_calls;
  if (fail_result_state_stage(
          CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_EVENT_DESTROY)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_result_state_failure->real_ops->destroy_event(context, event);
}

void injected_result_state_quarantine(void* context) noexcept {
  if (active_result_state_failure == nullptr) return;
  ++active_result_state_failure->quarantine_calls;
  active_result_state_failure->real_ops->quarantine(context);
}

class ScopedResultStateFailure final {
 public:
  explicit ScopedResultStateFailure(ResultStateFailureInjection& injection) {
    if (active_result_state_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested result-state failure injection");
    }
    active_result_state_failure = &injection;
  }

  ScopedResultStateFailure(ScopedResultStateFailure const&) = delete;
  ScopedResultStateFailure& operator=(ScopedResultStateFailure const&) = delete;

  ~ScopedResultStateFailure() { active_result_state_failure = nullptr; }
};

struct ResultStateExpectedCalls final {
  std::uint64_t enter{};
  std::uint64_t leave{};
  std::uint64_t create{};
  std::uint64_t record{};
  std::uint64_t synchronize{};
  std::uint64_t destroy{};
  std::uint64_t quarantine{};
  std::uint64_t synchronization_errors{};
  std::uint64_t event_errors{};
  std::uint64_t context_errors{};
};

ResultStateExpectedCalls expected_result_state_calls(std::uint32_t stage) {
  switch (stage) {
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_CREATE:
      return {2, 2, 1, 0, 1, 0, 0, 0, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_EVENT_RECORD:
      return {2, 2, 1, 1, 1, 1, 0, 0, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_CONTEXT_POP:
      return {1, 1, 1, 1, 0, 0, 1, 0, 0, 1};
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_ENTRY:
      return {2, 1, 1, 1, 0, 0, 1, 0, 0, 1};
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_STREAM_SYNCHRONIZE:
      return {2, 2, 1, 1, 1, 0, 1, 1, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_EVENT_DESTROY:
      return {2, 2, 1, 1, 1, 1, 1, 0, 1, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_RETIREMENT_CONTEXT_POP:
      return {2, 2, 1, 1, 1, 1, 1, 0, 0, 1};
    default:
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result-state failure stage");
  }
}

struct ArrowRetirementFailureInjection final {
  cugeo::geometry::cudf::detail::NativeArrowExportOps const* real_ops{};
  std::uint32_t stage{};
  std::uint64_t enter_calls{};
  std::uint64_t leave_calls{};
  std::uint64_t record_calls{};
  std::uint64_t synchronize_calls{};
  std::uint64_t destroy_calls{};
  std::uint64_t schema_release_calls{};
  std::uint64_t device_release_calls{};
  std::uint64_t reservation_release_calls{};
  bool fired{};
};

thread_local ArrowRetirementFailureInjection*
    active_arrow_retirement_failure{};

// A bound export enters and leaves the context twice, to check the consumer
// stream and to convert; the array's retirement makes the third of each call.
constexpr std::uint64_t kArrowRetirementContextCall = 3;

bool fail_arrow_retirement_stage(std::uint32_t stage) noexcept {
  if (active_arrow_retirement_failure == nullptr ||
      active_arrow_retirement_failure->stage != stage ||
      active_arrow_retirement_failure->fired) {
    return false;
  }
  active_arrow_retirement_failure->fired = true;
  return true;
}

CUresult injected_arrow_retirement_enter(CUcontext context) noexcept {
  if (active_arrow_retirement_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_arrow_retirement_failure->enter_calls;
  if (active_arrow_retirement_failure->enter_calls ==
          kArrowRetirementContextCall &&
      fail_arrow_retirement_stage(
          CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_ENTRY)) {
    return CUDA_ERROR_UNKNOWN;
  }
  return active_arrow_retirement_failure->real_ops->enter_context(context);
}

CUresult injected_arrow_retirement_leave(CUcontext* context) noexcept {
  if (active_arrow_retirement_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_arrow_retirement_failure->leave_calls;
  if (active_arrow_retirement_failure->leave_calls ==
          kArrowRetirementContextCall &&
      fail_arrow_retirement_stage(CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_POP)) {
    return CUDA_ERROR_UNKNOWN;
  }
  return active_arrow_retirement_failure->real_ops->leave_context(context);
}

CUresult injected_arrow_retirement_record(CUevent event,
                                          CUstream stream) noexcept {
  if (active_arrow_retirement_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_arrow_retirement_failure->record_calls;
  auto const stage = active_arrow_retirement_failure->record_calls == 1
                         ? CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_EVENT_RECORD
                         : CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_EVENT_RECORD;
  if (fail_arrow_retirement_stage(stage)) return CUDA_ERROR_UNKNOWN;
  return active_arrow_retirement_failure->real_ops->event_record(event, stream);
}

CUresult injected_arrow_retirement_synchronize(CUstream stream) noexcept {
  if (active_arrow_retirement_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_arrow_retirement_failure->synchronize_calls;
  auto const stage =
      active_arrow_retirement_failure->synchronize_calls == 1
          ? CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_STREAM_SYNCHRONIZE
          : CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_STREAM_SYNCHRONIZE;
  if (fail_arrow_retirement_stage(stage)) return CUDA_ERROR_UNKNOWN;
  return active_arrow_retirement_failure->real_ops->stream_synchronize(stream);
}

CUresult injected_arrow_retirement_destroy(CUevent event) noexcept {
  if (active_arrow_retirement_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_arrow_retirement_failure->destroy_calls;
  auto const stage = active_arrow_retirement_failure->destroy_calls == 1
                         ? CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_EVENT_DESTROY
                         : CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_EVENT_DESTROY;
  if (fail_arrow_retirement_stage(stage)) return CUDA_ERROR_UNKNOWN;
  return active_arrow_retirement_failure->real_ops->event_destroy(event);
}

cugeo_geometry_cudf_status injected_arrow_schema_release(
    cugeo::geometry::cudf::detail::NativeArrowSchemaRoot* root) noexcept {
  if (active_arrow_retirement_failure == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++active_arrow_retirement_failure->schema_release_calls;
  if (fail_arrow_retirement_stage(
          CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_SCHEMA_RELEASE)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_arrow_retirement_failure->real_ops->interop.release_schema(root);
}

cugeo_geometry_cudf_status injected_arrow_device_release(
    cugeo::geometry::cudf::detail::NativeArrowDeviceRoot* root) noexcept {
  if (active_arrow_retirement_failure == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++active_arrow_retirement_failure->device_release_calls;
  if (fail_arrow_retirement_stage(
          CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_DEVICE_ROOT_RELEASE)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_arrow_retirement_failure->real_ops->interop.release_device(root);
}

cugeo_geometry_cudf_status injected_arrow_reservation_release(void* reservation) noexcept {
  if (active_arrow_retirement_failure == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++active_arrow_retirement_failure->reservation_release_calls;
  if (fail_arrow_retirement_stage(
          CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_RESERVATION_RELEASE)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_arrow_retirement_failure->real_ops->release_reservation(
      reservation);
}

class ScopedArrowRetirementFailure final {
 public:
  explicit ScopedArrowRetirementFailure(
      ArrowRetirementFailureInjection& injection) {
    if (active_arrow_retirement_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested Arrow retirement failure injection");
    }
    active_arrow_retirement_failure = &injection;
  }

  ScopedArrowRetirementFailure(ScopedArrowRetirementFailure const&) = delete;
  ScopedArrowRetirementFailure& operator=(
      ScopedArrowRetirementFailure const&) = delete;

  ~ScopedArrowRetirementFailure() {
    active_arrow_retirement_failure = nullptr;
  }
};

struct ArrowRetirementExpectedCalls final {
  std::uint64_t enter{};
  std::uint64_t leave{};
  std::uint64_t record{};
  std::uint64_t synchronize{};
  std::uint64_t destroy{};
  std::uint64_t schema_release{1};
  std::uint64_t device_release{};
  std::uint64_t reservation_release{};
};

ArrowRetirementExpectedCalls expected_arrow_retirement_calls(
    std::uint32_t stage) {
  switch (stage) {
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_NONE:
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_SCHEMA_RELEASE:
      return {3, 3, 2, 2, 2, 1, 1, 1};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_ENTRY:
      return {3, 2, 0, 0, 0, 1, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_EVENT_RECORD:
      return {3, 3, 1, 0, 0, 1, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_STREAM_SYNCHRONIZE:
      return {3, 3, 1, 1, 0, 1, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONSUMER_EVENT_DESTROY:
      return {3, 3, 1, 1, 1, 1, 0, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_DEVICE_ROOT_RELEASE:
      return {3, 3, 1, 1, 1, 1, 1, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_EVENT_RECORD:
      return {3, 3, 2, 1, 1, 1, 1, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_STREAM_SYNCHRONIZE:
      return {3, 3, 2, 2, 1, 1, 1, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_ALLOCATION_EVENT_DESTROY:
      return {3, 3, 2, 2, 2, 1, 1, 0};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_RESERVATION_RELEASE:
      return {3, 3, 2, 2, 2, 1, 1, 1};
    case CUGEO_GEOMETRY_CUDF_TEST_ARROW_RETIRE_FAIL_CONTEXT_POP:
      return {3, 3, 2, 2, 2, 1, 1, 1};
    default:
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Arrow retirement failure stage");
  }
}

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_lease_release_fail_once(
    cugeo_geometry_cudf_result_lease* lease, std::uint32_t failure_stage,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (lease == nullptr || !valid_lease_failure_stage(failure_stage)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "lease failure injection input");
    }
    auto const& real_ops = real_result_lease_ops();
    auto injected_ops = real_ops;
    injected_ops.event_create = injected_event_create;
    injected_ops.event_record = injected_event_record;
    injected_ops.stream_synchronize = injected_stream_synchronize;
    injected_ops.event_destroy = injected_event_destroy;
    LeaseFailureInjection injection{&real_ops, failure_stage, false};
    ScopedLeaseFailure scope{injection};
    auto const status = release_result_lease(lease, &injected_ops);
    if (!injection.fired || status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "lease failure injection was not observed");
    }
    throw StatusError(status, "injected CUDA lease release failure");
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_execute_fail_result_state_once(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor, std::uint32_t failure_stage,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (context == nullptr || program == nullptr || descriptor == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "result-state failure injection input");
    }
    auto const expected = expected_result_state_calls(failure_stage);
    auto const& real_ops = real_native_result_ops();
    auto injected_ops = real_ops;
    injected_ops.enter_context = injected_result_state_enter;
    injected_ops.leave_context = injected_result_state_leave;
    injected_ops.create_event = injected_result_state_create;
    injected_ops.record_event = injected_result_state_record;
    injected_ops.synchronize = injected_result_state_synchronize;
    injected_ops.destroy_event = injected_result_state_destroy;
    injected_ops.quarantine = injected_result_state_quarantine;

    reset_native_result_retirement_telemetry();
    ResultStateFailureInjection injection{&real_ops, failure_stage};
    ScopedResultStateFailure scope{injection};
    cugeo_geometry_cudf_result* output{};
    auto const status = runtime_execute_with_result_ops(
        context, program, descriptor, &output, diagnostic, injected_ops);
    auto const construction_failure =
        failure_stage <= CUGEO_GEOMETRY_CUDF_TEST_RESULT_FAIL_CONSTRUCTION_CONTEXT_POP;
    if (construction_failure) {
      if (status == CUGEO_GEOMETRY_CUDF_SUCCESS || output != nullptr) {
        throw StatusError(
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            "result-state construction failure published a result");
      }
    } else {
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS || output == nullptr) {
        throw StatusError(
            CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
            "result-state retirement failure did not publish a result");
      }
      runtime_result_release(output);
      output = nullptr;
    }

    auto const telemetry = native_result_retirement_telemetry();
    if (!injection.fired || injection.enter_calls != expected.enter ||
        injection.leave_calls != expected.leave ||
        injection.create_calls != expected.create ||
        injection.record_calls != expected.record ||
        injection.synchronize_calls != expected.synchronize ||
        injection.destroy_calls != expected.destroy ||
        injection.quarantine_calls != expected.quarantine ||
        telemetry.quarantined != expected.quarantine ||
        telemetry.synchronization_errors != expected.synchronization_errors ||
        telemetry.event_errors != expected.event_errors ||
        telemetry.context_errors != expected.context_errors) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "result-state failure injection was not observed in order");
    }
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "injected result-state publication failure");
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_execute_fail_stage_spatial_call(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor, std::uint64_t fail_call,
    std::uint64_t* calls_reached, cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  if (context == nullptr || program == nullptr || descriptor == nullptr ||
      calls_reached == nullptr || fail_call == 0) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  stage::StageRuntimeTestHooks hooks;
  hooks.faults.fail_spatial_call = fail_call;
  auto* const previous = stage::stage_runtime_test_hooks();
  stage::set_stage_runtime_test_hooks(&hooks);
  cugeo_geometry_cudf_result* output{};
  auto const status = runtime_execute_with_result_ops(
      context, program, descriptor, &output, diagnostic,
      real_native_result_ops());
  stage::set_stage_runtime_test_hooks(previous);
  *calls_reached = hooks.faults.spatial_calls;
  if (output != nullptr) runtime_result_release(output);
  return status;
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_export_arrow_device_fail_retirement_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_cuda_consumer const* consumer,
    std::uint32_t failure_stage, cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || consumer == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "Arrow retirement failure injection input");
    }
    auto const expected = expected_arrow_retirement_calls(failure_stage);
    auto const& real_ops = real_native_arrow_export_ops();
    auto injected_ops = real_ops;
    injected_ops.enter_context = injected_arrow_retirement_enter;
    injected_ops.leave_context = injected_arrow_retirement_leave;
    injected_ops.event_record = injected_arrow_retirement_record;
    injected_ops.stream_synchronize = injected_arrow_retirement_synchronize;
    injected_ops.event_destroy = injected_arrow_retirement_destroy;
    injected_ops.release_reservation = injected_arrow_reservation_release;
    injected_ops.interop.release_schema = injected_arrow_schema_release;
    injected_ops.interop.release_device = injected_arrow_device_release;

    ArrowRetirementFailureInjection injection{&real_ops, failure_stage};
    ScopedArrowRetirementFailure scope{injection};
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    char const* detail{};
    auto const status = export_result_arrow_device(
        result, consumer, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION, &schema, &array, injected_ops,
        &detail);
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && schema.release != nullptr) {
      schema.release(&schema);
    }
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && array.array.release != nullptr) {
      array.array.release(&array.array);
    }
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS || !injection.fired ||
        schema.release != nullptr || array.array.release != nullptr ||
        injection.enter_calls != expected.enter ||
        injection.leave_calls != expected.leave ||
        injection.record_calls != expected.record ||
        injection.synchronize_calls != expected.synchronize ||
        injection.destroy_calls != expected.destroy ||
        injection.schema_release_calls != expected.schema_release ||
        injection.device_release_calls != expected.device_release ||
        injection.reservation_release_calls !=
            expected.reservation_release) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "Arrow retirement failure injection was not observed in order");
    }
  });
}
