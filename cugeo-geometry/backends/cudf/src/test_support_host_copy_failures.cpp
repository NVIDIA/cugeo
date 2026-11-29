// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../tests/test_support.h"

#include "api_boundary.hpp"
#include "result_export.hpp"

#include <cstdint>

namespace {

struct HostCopyFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  std::uint64_t copy_calls{};
  bool fired{};
  // Event synchronizations after the failed copy: the one wait for the
  // copies enqueued before it.
  std::uint64_t waits_after_failure{};
};

thread_local HostCopyFailureInjection* active_host_copy_failure{};

CUresult injected_host_copy_to_host(void* output, CUdeviceptr input,
                                    std::size_t bytes, CUstream stream) noexcept {
  if (active_host_copy_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_copy_failure->copy_calls;
  if (active_host_copy_failure->copy_calls == 2) {
    active_host_copy_failure->fired = true;
    return CUDA_ERROR_UNKNOWN;
  }
  return active_host_copy_failure->real_ops->copy_to_host(output, input, bytes, stream);
}

CUresult observed_host_copy_event_synchronize(CUevent event) noexcept {
  if (active_host_copy_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  if (active_host_copy_failure->fired) ++active_host_copy_failure->waits_after_failure;
  return active_host_copy_failure->real_ops->event_synchronize(event);
}

class ScopedHostCopyFailure final {
 public:
  explicit ScopedHostCopyFailure(HostCopyFailureInjection& injection) {
    if (active_host_copy_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested host-copy failure injection");
    }
    active_host_copy_failure = &injection;
  }

  ScopedHostCopyFailure(ScopedHostCopyFailure const&) = delete;
  ScopedHostCopyFailure& operator=(ScopedHostCopyFailure const&) = delete;

  ~ScopedHostCopyFailure() { active_host_copy_failure = nullptr; }
};

struct HostEventCreateFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  std::uint64_t create_calls{};
  bool fired{};
};

thread_local HostEventCreateFailureInjection* active_host_event_create_failure{};

CUresult injected_host_event_create(CUevent* output) noexcept {
  if (active_host_event_create_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_event_create_failure->create_calls;
  if (!active_host_event_create_failure->fired) {
    active_host_event_create_failure->fired = true;
    return CUDA_ERROR_UNKNOWN;
  }
  return active_host_event_create_failure->real_ops->event_create(output);
}

class ScopedHostEventCreateFailure final {
 public:
  explicit ScopedHostEventCreateFailure(
      HostEventCreateFailureInjection& injection) {
    if (active_host_event_create_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested host event-create failure injection");
    }
    active_host_event_create_failure = &injection;
  }

  ScopedHostEventCreateFailure(ScopedHostEventCreateFailure const&) = delete;
  ScopedHostEventCreateFailure& operator=(
      ScopedHostEventCreateFailure const&) = delete;

  ~ScopedHostEventCreateFailure() {
    active_host_event_create_failure = nullptr;
  }
};

struct HostEventRecordFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  std::uint64_t record_calls{};
  std::uint64_t fail_on_call{1};
  std::uint64_t free_calls{};
  bool fired{};
};

thread_local HostEventRecordFailureInjection* active_host_event_record_failure{};

CUresult injected_host_event_record(CUevent event, CUstream stream) noexcept {
  if (active_host_event_record_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_event_record_failure->record_calls;
  if (!active_host_event_record_failure->fired &&
      active_host_event_record_failure->record_calls ==
          active_host_event_record_failure->fail_on_call) {
    active_host_event_record_failure->fired = true;
    return CUDA_ERROR_UNKNOWN;
  }
  return active_host_event_record_failure->real_ops->event_record(event,
                                                                   stream);
}

cugeo_geometry_cudf_status observed_host_temporary_free(void* reservation,
                                          CUdeviceptr pointer,
                                          std::uint64_t bytes,
                                          CUstream stream) noexcept {
  if (active_host_event_record_failure == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++active_host_event_record_failure->free_calls;
  return active_host_event_record_failure->real_ops->free(
      reservation, pointer, bytes, stream);
}

class ScopedHostEventRecordFailure final {
 public:
  explicit ScopedHostEventRecordFailure(
      HostEventRecordFailureInjection& injection) {
    if (active_host_event_record_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested host event-record failure injection");
    }
    active_host_event_record_failure = &injection;
  }

  ScopedHostEventRecordFailure(ScopedHostEventRecordFailure const&) = delete;
  ScopedHostEventRecordFailure& operator=(
      ScopedHostEventRecordFailure const&) = delete;

  ~ScopedHostEventRecordFailure() {
    active_host_event_record_failure = nullptr;
  }
};

struct HostEventSynchronizeFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  std::uint64_t record_calls{};
  std::uint64_t synchronize_calls{};
  std::uint64_t fail_on_call{1};
  std::uint64_t free_calls{};
  bool fired{};
};

thread_local HostEventSynchronizeFailureInjection*
    active_host_event_synchronize_failure{};

CUresult injected_host_event_synchronize(CUevent event) noexcept {
  if (active_host_event_synchronize_failure == nullptr) {
    return CUDA_ERROR_UNKNOWN;
  }
  ++active_host_event_synchronize_failure->synchronize_calls;
  if (!active_host_event_synchronize_failure->fired &&
      active_host_event_synchronize_failure->synchronize_calls ==
          active_host_event_synchronize_failure->fail_on_call) {
    active_host_event_synchronize_failure->fired = true;
    return CUDA_ERROR_UNKNOWN;
  }
  return active_host_event_synchronize_failure->real_ops->event_synchronize(
      event);
}

CUresult observed_host_event_record_for_synchronize(CUevent event,
                                                    CUstream stream) noexcept {
  if (active_host_event_synchronize_failure == nullptr) {
    return CUDA_ERROR_UNKNOWN;
  }
  ++active_host_event_synchronize_failure->record_calls;
  return active_host_event_synchronize_failure->real_ops->event_record(event,
                                                                        stream);
}

cugeo_geometry_cudf_status observed_host_temporary_free_for_synchronize(
    void* reservation, CUdeviceptr pointer, std::uint64_t bytes,
    CUstream stream) noexcept {
  if (active_host_event_synchronize_failure == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++active_host_event_synchronize_failure->free_calls;
  return active_host_event_synchronize_failure->real_ops->free(
      reservation, pointer, bytes, stream);
}

class ScopedHostEventSynchronizeFailure final {
 public:
  explicit ScopedHostEventSynchronizeFailure(
      HostEventSynchronizeFailureInjection& injection) {
    if (active_host_event_synchronize_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "nested host event-synchronize failure injection");
    }
    active_host_event_synchronize_failure = &injection;
  }

  ScopedHostEventSynchronizeFailure(
      ScopedHostEventSynchronizeFailure const&) = delete;
  ScopedHostEventSynchronizeFailure& operator=(
      ScopedHostEventSynchronizeFailure const&) = delete;

  ~ScopedHostEventSynchronizeFailure() {
    active_host_event_synchronize_failure = nullptr;
  }
};

enum class HostCleanupFailureStage : std::uint32_t {
  event_destroy = 1,
  reservation_release = 2,
  context_pop = 3,
};

struct HostCleanupFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  HostCleanupFailureStage stage{};
  std::uint64_t record_calls{};
  std::uint64_t synchronize_calls{};
  std::uint64_t free_calls{};
  std::uint64_t destroy_calls{};
  std::uint64_t release_calls{};
  std::uint64_t leave_calls{};
  bool fired{};
};

thread_local HostCleanupFailureInjection* active_host_cleanup_failure{};

CUresult observed_host_cleanup_event_record(CUevent event,
                                            CUstream stream) noexcept {
  if (active_host_cleanup_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_cleanup_failure->record_calls;
  return active_host_cleanup_failure->real_ops->event_record(event, stream);
}

CUresult observed_host_cleanup_event_synchronize(CUevent event) noexcept {
  if (active_host_cleanup_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_cleanup_failure->synchronize_calls;
  return active_host_cleanup_failure->real_ops->event_synchronize(event);
}

cugeo_geometry_cudf_status observed_host_cleanup_temporary_free(
    void* reservation, CUdeviceptr pointer, std::uint64_t bytes,
    CUstream stream) noexcept {
  if (active_host_cleanup_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_host_cleanup_failure->free_calls;
  return active_host_cleanup_failure->real_ops->free(reservation, pointer,
                                                      bytes, stream);
}

CUresult injected_host_cleanup_event_destroy(CUevent event) noexcept {
  if (active_host_cleanup_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_cleanup_failure->destroy_calls;
  if (!active_host_cleanup_failure->fired &&
      active_host_cleanup_failure->stage ==
          HostCleanupFailureStage::event_destroy) {
    active_host_cleanup_failure->fired = true;
    return CUDA_ERROR_UNKNOWN;
  }
  return active_host_cleanup_failure->real_ops->event_destroy(event);
}

cugeo_geometry_cudf_status injected_host_cleanup_reservation_release(
    void* reservation) noexcept {
  if (active_host_cleanup_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_host_cleanup_failure->release_calls;
  if (!active_host_cleanup_failure->fired &&
      active_host_cleanup_failure->stage ==
          HostCleanupFailureStage::reservation_release) {
    active_host_cleanup_failure->fired = true;
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_host_cleanup_failure->real_ops->release(reservation);
}

CUresult injected_host_cleanup_context_pop(CUcontext* context) noexcept {
  if (active_host_cleanup_failure == nullptr) return CUDA_ERROR_UNKNOWN;
  ++active_host_cleanup_failure->leave_calls;
  if (!active_host_cleanup_failure->fired &&
      active_host_cleanup_failure->stage == HostCleanupFailureStage::context_pop) {
    active_host_cleanup_failure->fired = true;
    return CUDA_ERROR_UNKNOWN;
  }
  return active_host_cleanup_failure->real_ops->leave_context(context);
}

class ScopedHostCleanupFailure final {
 public:
  explicit ScopedHostCleanupFailure(HostCleanupFailureInjection& injection) {
    if (active_host_cleanup_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested host cleanup failure injection");
    }
    active_host_cleanup_failure = &injection;
  }

  ScopedHostCleanupFailure(ScopedHostCleanupFailure const&) = delete;
  ScopedHostCleanupFailure& operator=(ScopedHostCleanupFailure const&) = delete;

  ~ScopedHostCleanupFailure() { active_host_cleanup_failure = nullptr; }
};

cugeo_geometry_cudf_status run_host_cleanup_failure(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic, HostCleanupFailureStage stage,
    char const* input_message, char const* observation_message,
    char const* failure_message) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, input_message);
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.event_record = observed_host_cleanup_event_record;
    injected_ops.event_synchronize = observed_host_cleanup_event_synchronize;
    injected_ops.free = observed_host_cleanup_temporary_free;
    injected_ops.event_destroy = injected_host_cleanup_event_destroy;
    injected_ops.release = injected_host_cleanup_reservation_release;
    injected_ops.leave_context = injected_host_cleanup_context_pop;
    HostCleanupFailureInjection injection{&real_ops, stage};
    ScopedHostCleanupFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    auto const expected_release_calls =
        stage == HostCleanupFailureStage::event_destroy ? 0U : 1U;
    if (!injection.fired || injection.record_calls != 2 ||
        injection.synchronize_calls != 2 || injection.free_calls != 1 ||
        injection.destroy_calls != 1 ||
        injection.release_calls != expected_release_calls ||
        injection.leave_calls != 1 || status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, observation_message);
    }
    throw StatusError(status, failure_message);
  });
}

struct HostTemporaryFreeFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  std::uint64_t free_calls{};
  bool fired{};
};

thread_local HostTemporaryFreeFailureInjection*
    active_host_temporary_free_failure{};

cugeo_geometry_cudf_status injected_host_temporary_free(void* reservation,
                                          CUdeviceptr pointer,
                                          std::uint64_t bytes,
                                          CUstream stream) noexcept {
  if (active_host_temporary_free_failure == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++active_host_temporary_free_failure->free_calls;
  if (!active_host_temporary_free_failure->fired) {
    active_host_temporary_free_failure->fired = true;
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return active_host_temporary_free_failure->real_ops->free(
      reservation, pointer, bytes, stream);
}

class ScopedHostTemporaryFreeFailure final {
 public:
  explicit ScopedHostTemporaryFreeFailure(
      HostTemporaryFreeFailureInjection& injection) {
    if (active_host_temporary_free_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "nested host temporary-free failure injection");
    }
    active_host_temporary_free_failure = &injection;
  }

  ScopedHostTemporaryFreeFailure(
      ScopedHostTemporaryFreeFailure const&) = delete;
  ScopedHostTemporaryFreeFailure& operator=(
      ScopedHostTemporaryFreeFailure const&) = delete;

  ~ScopedHostTemporaryFreeFailure() {
    active_host_temporary_free_failure = nullptr;
  }
};

struct HostAllocateFailureInjection final {
  cugeo::geometry::cudf::detail::HostExportOps const* real_ops{};
  std::uint64_t allocate_calls{};
  bool fired{};
};

thread_local HostAllocateFailureInjection* active_host_allocate_failure{};

cugeo_geometry_cudf_status injected_host_allocate(void* reservation, std::uint64_t bytes,
                                    CUstream stream,
                                    CUdeviceptr* output) noexcept {
  if (active_host_allocate_failure == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  ++active_host_allocate_failure->allocate_calls;
  if (!active_host_allocate_failure->fired) {
    active_host_allocate_failure->fired = true;
    if (output != nullptr) *output = 0;
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
  return active_host_allocate_failure->real_ops->allocate(
      reservation, bytes, stream, output);
}

class ScopedHostAllocateFailure final {
 public:
  explicit ScopedHostAllocateFailure(HostAllocateFailureInjection& injection) {
    if (active_host_allocate_failure != nullptr) {
      throw cugeo::geometry::cudf::detail::StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "nested host allocation failure injection");
    }
    active_host_allocate_failure = &injection;
  }

  ScopedHostAllocateFailure(ScopedHostAllocateFailure const&) = delete;
  ScopedHostAllocateFailure& operator=(
      ScopedHostAllocateFailure const&) = delete;

  ~ScopedHostAllocateFailure() { active_host_allocate_failure = nullptr; }
};

}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_second_copy(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host-copy failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.copy_to_host = injected_host_copy_to_host;
    injected_ops.event_synchronize = observed_host_copy_event_synchronize;
    HostCopyFailureInjection injection{&real_ops, 0, false, 0};
    ScopedHostCopyFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.copy_calls != 2 || status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "host-copy failure injection was not observed");
    }
    // A distinct status: the injected failure itself is CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
    if (injection.waits_after_failure != 1) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                        "host export returned without one wait for its enqueued copies");
    }
    throw StatusError(status, "injected second host copy failure");
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_event_create_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host event-create failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.event_create = injected_host_event_create;
    HostEventCreateFailureInjection injection{&real_ops, 0, false};
    ScopedHostEventCreateFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.create_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "host event-create failure injection was not observed");
    }
    throw StatusError(status, "injected host event-create failure");
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_event_record_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host event-record failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.event_record = injected_host_event_record;
    HostEventRecordFailureInjection injection{&real_ops, 0, 1, 0, false};
    ScopedHostEventRecordFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.record_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "host event-record failure injection was not observed");
    }
    throw StatusError(status, "injected host event-record failure");
  });
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_to_host_fail_event_synchronize_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host event-synchronize failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.event_synchronize = injected_host_event_synchronize;
    HostEventSynchronizeFailureInjection injection{&real_ops, 0, 0, 1, 0,
                                                    false};
    ScopedHostEventSynchronizeFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.synchronize_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "host event-synchronize failure injection was not observed");
    }
    throw StatusError(status, "injected host event-synchronize failure");
  });
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_synchronize_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
          "host cleanup event-synchronize failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.event_record = observed_host_event_record_for_synchronize;
    injected_ops.event_synchronize = injected_host_event_synchronize;
    injected_ops.free = observed_host_temporary_free_for_synchronize;
    HostEventSynchronizeFailureInjection injection{&real_ops, 0, 0, 2, 0,
                                                    false};
    ScopedHostEventSynchronizeFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.record_calls != 2 ||
        injection.synchronize_calls != 2 || injection.free_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "host cleanup event-synchronize failure injection was not observed");
    }
    throw StatusError(status,
                      "injected host cleanup event-synchronize failure");
  });
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_destroy_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return run_host_cleanup_failure(
      result, output, diagnostic, HostCleanupFailureStage::event_destroy,
      "host cleanup event-destroy failure injection input",
      "host cleanup event-destroy failure injection was not observed",
      "injected host cleanup event-destroy failure");
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_to_host_fail_reservation_release_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return run_host_cleanup_failure(
      result, output, diagnostic,
      HostCleanupFailureStage::reservation_release,
      "host reservation-release failure injection input",
      "host reservation-release failure injection was not observed",
      "injected host reservation-release failure");
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_context_pop_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  return run_host_cleanup_failure(
      result, output, diagnostic, HostCleanupFailureStage::context_pop,
      "host context-pop failure injection input",
      "host context-pop failure injection was not observed",
      "injected host context-pop failure");
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_to_host_fail_temporary_free_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host temporary-free failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.free = injected_host_temporary_free;
    HostTemporaryFreeFailureInjection injection{&real_ops, 0, false};
    ScopedHostTemporaryFreeFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.free_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "host temporary-free failure injection was not observed");
    }
    throw StatusError(status, "injected host temporary-free failure");
  });
}

extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_test_result_to_host_fail_cleanup_event_record_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host cleanup event-record failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.event_record = injected_host_event_record;
    injected_ops.free = observed_host_temporary_free;
    HostEventRecordFailureInjection injection{&real_ops, 0, 2, 0, false};
    ScopedHostEventRecordFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.record_calls != 2 ||
        injection.free_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) {
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
          "host cleanup event-record failure injection was not observed");
    }
    throw StatusError(status, "injected host cleanup event-record failure");
  });
}

extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_test_result_to_host_fail_allocate_once(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_mutable_host_table_desc* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) {
  using namespace cugeo::geometry::cudf::detail;
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "host allocation failure injection input");
    }
    auto const& real_ops = real_host_export_ops();
    auto injected_ops = real_ops;
    injected_ops.allocate = injected_host_allocate;
    HostAllocateFailureInjection injection{&real_ops, 0, false};
    ScopedHostAllocateFailure scope{injection};
    auto const status = export_result_to_host(result, output, injected_ops);
    if (!injection.fired || injection.allocate_calls != 1 ||
        status != CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "host allocation failure injection was not observed");
    }
    throw StatusError(status, "injected host allocation failure");
  });
}
